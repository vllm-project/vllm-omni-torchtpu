# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""TPU model runner for autoregressive vLLM-Omni stages."""

import functools
from typing import Any

import numpy as np
import torch
from vllm.sequence import IntermediateTensors
from vllm_omni.model_executor.models.output_templates import OmniOutput
from vllm_omni.worker.omni_connector_model_runner_mixin import (
    OmniConnectorModelRunnerMixin,
    needs_omni_connector,
)
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.utils import synchronize_tensors

from vllm_omni_torchtpu.mm_static_rows import row_slice
from vllm_omni_torchtpu.patches import (
    apply_omni_ar_model_patches,
    omni_ar_encoder_output_rows,
    precompile_omni_ar_encoders,
)
from vllm_omni_torchtpu.patches.qwen3omni_thinker import patched_audio_tower
from vllm_omni_torchtpu.worker.tpu_model_runner import OmniTPUModelRunner

logger = init_logger(__name__)

# Model capability flags that ``GPUARModelRunner`` reads (through
# ``_model_omni_flag``) to drive the per-step preprocess / postprocess hooks.
# vLLM-Omni models set them in ``__init__``: the Qwen3-Omni thinker sets both
# to False, the talker sets both to True.
_UNSUPPORTED_HOOK_FLAGS = ("has_preprocess", "has_postprocess")


@functools.cache
def _row_handles_supported(device: torch.device) -> bool:
    """Whether multimodal rows can reach the merge as vllm-torchtpu row handles.

    Needs vllm-torchtpu's ``EncoderEmbeds`` (``runner.mm_encoder_rows``), its
    static ``_merge_multimodal_embeddings`` and ``padded_embeddings``, which
    lets that merge read only the valid rows of a token-bucket gather.
    """
    if device.type != "tpu":
        return False
    import vllm.model_executor.models.utils as vllm_model_utils

    try:
        from vllm_torchtpu.layers.adapter.multimodal_utils import (  # noqa: F401
            padded_embeddings,
        )
        from vllm_torchtpu.runner.mm_encoder_rows import EncoderEmbeds  # noqa: F401
    except ImportError:
        logger.info("vllm-torchtpu has no multimodal row handles; rows stay tensors.")
        return False
    return bool(getattr(vllm_model_utils, "_tpu_static_merge_mm_patch", False))


class TPUARModelRunner(OmniTPUModelRunner, OmniConnectorModelRunnerMixin):
    """TPU runner for autoregressive stages; counterpart of ``GPUARModelRunner``.

    Serves stages that vLLM's own execute-and-sample loop covers, which is
    what the Qwen3-Omni thinker-only pipeline needs. What ``GPUARModelRunner``
    adds on top of that loop is refused with ``NotImplementedError`` rather
    than approximated, each where it can first be seen:

    - at construction, a stage config that needs inter-stage connectors
      (``needs_omni_connector``): every stage of a multi-stage pipeline sends
      or receives payloads through them, and they are not wired on TPU;
    - at construction, speculative decoding (``speculative_config``): draft-model
      auxiliary hidden states are not verified or wired on ``TPUARModelRunner``;
    - at ``load_model``, a model that declares the per-step
      ``preprocess`` / ``postprocess`` hooks (``has_preprocess`` /
      ``has_postprocess``): the talker path, which runs multi-token
      prediction around every step.

    ``OmniConnectorModelRunnerMixin`` sits on this leaf, as upstream, so the
    connector methods have their home when the multi-stage work lands.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        if needs_omni_connector(self.model_config):
            raise NotImplementedError(
                f"Stage {self.stage_id} ({self.model_stage!r}) needs inter-stage Omni "
                "connectors, which are not wired on TPU yet. Run the thinker-only "
                "pipeline (qwen3_omni_moe_thinking.yaml) or another single-stage "
                "deployment."
            )
        if self.speculative_config is not None:
            raise NotImplementedError(
                f"Stage {self.stage_id} ({self.model_stage!r}): speculative decoding "
                "(speculative_config) is not supported by TPUARModelRunner yet."
            )

    def load_model(self) -> None:
        """Load the stage model, then refuse one whose hooks nobody would call."""
        apply_omni_ar_model_patches(
            self.model_config.architectures,
            enforce_eager=self.enforce_eager,
        )
        super().load_model()
        model = self.get_model()
        has_unsupported_flags = [
            flag
            for flag in _UNSUPPORTED_HOOK_FLAGS
            if bool(getattr(model, flag, False))
        ]
        if len(has_unsupported_flags) > 0:
            raise NotImplementedError(
                f"Stage {self.stage_id} ({self.model_stage!r}): "
                f"{type(model).__name__} declares {', '.join(has_unsupported_flags)}, "
                "so it relies on the per-step preprocess/postprocess hooks (the "
                "talker's multi-token prediction), which TPUARModelRunner does not "
                "run yet."
            )

    def capture_model(self) -> None:
        """Precompile backbone, static encoder buckets and the row-handle merge."""
        super().capture_model()
        if self.enforce_eager or not self._pp_is_first:
            return
        max_encoder_tokens = (
            self.mm_budget.get_encoder_budget()
            if self.mm_budget is not None
            else self.scheduler_config.max_num_encoder_input_tokens
        )
        precompile_omni_ar_encoders(
            self.get_model(),
            max_encoder_tokens,
            multimodal_config=self.model_config.multimodal_config,
            timed=self._precompile_timed,
        )
        if self._audio_row_handles():
            with self._precompile_timed("multimodal row handles"):
                self._precompile_mm_row_handles(max_encoder_tokens)

    def _audio_row_handles(self) -> bool:
        """Whether this stage's audio rows reach the merge as row handles.

        Only for the patched Qwen3-Omni audio encoder: its output shapes are
        the ones warmed up, and its model merges audio rows through the vLLM
        merge that ``padded_embeddings`` applies to. ``False`` when the audio
        limit per prompt is 0: the stage then has no audio rows.
        """
        mm_config = self.model_config.multimodal_config
        return (
            self.supports_mm_inputs
            and (mm_config is None or mm_config.get_limit_per_prompt("audio") != 0)
            and _row_handles_supported(self.device)
            and patched_audio_tower(self.get_model()) is not None
        )

    def post_profile_hbm_reserves(self) -> Any:
        """Reserve HBM for the padding of cached audio encoder outputs too.

        ``mm_encoder_rows.hbm_reserve_bytes`` covers ``MMEncoderManager``
        outputs only. ``gather_rows_padded`` pads a call of N >= 64 rows by
        fewer than N, so one encoder cache size in rows covers it. Not
        covered: smaller calls, padded to 64 rows, and outputs that stay whole
        while one of their items is cached (as without row handles); copying
        items out, as ``MMEncoderManager.own_rows`` does, would compile per
        item length.
        """
        reserves = super().post_profile_hbm_reserves()
        if (
            not self._pp_is_first
            or self.mm_budget is None
            or not self._audio_row_handles()
            or reserves.encoder_rows
        ):
            return reserves
        row_bytes = (
            self.model_config.get_hidden_size() * self.model_config.dtype.itemsize
        )
        return reserves._replace(
            encoder_rows=self.mm_budget.encoder_cache_size * row_bytes
        )

    def _gather_mm_embeddings(
        self, *args: Any, **kwargs: Any
    ) -> tuple[list[Any], torch.Tensor]:
        """Return the step's multimodal rows as row handles.

        Upstream: ``GPUModelRunner._gather_mm_embeddings`` returns one row slice
        of an encoder output per scheduled item; ``TPUModelRunner.execute_model``
        then ``torch.cat``s them and the merge gathers from the result, both
        keyed on the step's multimodal row count, so every new mix of clip
        lengths compiled them again. As vllm-torchtpu's ``EncoderRows`` (the
        encoder output plus host row indices), ``execute_model`` slices them on
        the host and merges them with ``EncoderEmbeds.gather``, whose programs
        take their shapes from the encoder output and the token bucket only.
        """
        mm_embeds, is_mm_embed = super()._gather_mm_embeddings(*args, **kwargs)
        if mm_embeds and self._audio_row_handles():
            handles = self._as_row_handles(mm_embeds)
            if handles is not None:
                return handles, is_mm_embed
        return mm_embeds, is_mm_embed

    def _as_row_handles(self, mm_embeds: list[Any]) -> list[Any] | None:
        """``mm_embeds`` as ``EncoderRows``, or ``None`` to keep them as they are.

        Only row slices of audio encoder outputs become handles. A step with
        anything else (vision items, prompt embeddings) keeps the upstream path.
        Items that an ``MMEncoderManager`` encoded are row handles already.
        """
        from vllm_torchtpu.runner.mm_encoder_rows import EncoderRows

        # One tensor per source: EncoderEmbeds groups rows by source identity.
        sources: dict[int, torch.Tensor] = {}
        handles = []
        for embeds in mm_embeds:
            if isinstance(embeds, EncoderRows):
                handles.append(embeds)
                continue
            # vLLM's gather tags every encoder output with its modality.
            is_audio = getattr(embeds, "modality", None) == "audio"
            view = row_slice(embeds) if is_audio else None
            if view is None:
                return None
            base, base_2d, first_row = view
            source = sources.setdefault(id(base), base_2d)
            rows = np.arange(first_row, first_row + embeds.shape[0], dtype=np.int64)
            handles.append(EncoderRows(source, rows))
        return handles

    @torch.no_grad()
    def _precompile_mm_row_handles(self, max_encoder_tokens: int) -> None:
        """Compile the merge of row handles for every encoder output shape.

        Mirrors ``vllm_torchtpu.runner.mm_encoder_rows.precompile`` for encoder
        outputs that do not come from an ``MMEncoderManager``: one source's
        gather fused into the merge, at every token bucket; several sources'
        per-source gathers; and the merge of their rows at every token bucket.
        """
        from vllm_torchtpu.runner.mm_encoder_rows import EncoderEmbeds, EncoderRows

        output_rows = sorted(
            omni_ar_encoder_output_rows(
                self.get_model(),
                max_encoder_tokens,
                multimodal_config=self.model_config.multimodal_config,
            )
        )
        if not output_rows:
            return
        hidden_size = self.model_config.get_hidden_size()
        dtype = self.model_config.dtype
        one = np.zeros(1, dtype=np.int64)

        def merge(sources: list[torch.Tensor], num_tokens: int) -> None:
            # A serving chunk's fence discipline (see mm_encoder_rows.precompile).
            self._wait_input_staging_fence()
            is_mm = torch.zeros(num_tokens, dtype=torch.bool)
            is_mm[: len(sources)] = True
            ids = torch.zeros(num_tokens, dtype=torch.int32).to(self.device)
            parts = [EncoderRows(source, one) for source in sources]
            _, embeds = self._get_model_inputs(ids, ([EncoderEmbeds(parts)], is_mm))
            assert embeds is not None
            synchronize_tensors([embeds])
            self._record_input_staging_fence()

        def outputs(rows: int, count: int) -> list[torch.Tensor]:
            return [
                torch.zeros((rows, hidden_size), dtype=dtype).to(self.device)
                for _ in range(count)
            ]

        # Two sources fill two placeholders, which a 1-token bucket lacks.
        shared = [n for n in self.num_tokens_paddings if n >= 2]
        for rows in output_rows:
            source = outputs(rows, 1)
            for num_tokens in self.num_tokens_paddings:
                merge(source, num_tokens)
            if shared:
                merge(outputs(rows, 2), shared[0])
        for num_tokens in shared[1:]:
            merge(outputs(output_rows[0], 2), num_tokens)
        logger.info(
            "Precompiled the multimodal row-handle merge for encoder outputs of "
            "%s rows.",
            output_rows,
        )

    def forward_model(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
        intermediate_tensors: IntermediateTensors | None = None,
    ) -> tuple[torch.Tensor | IntermediateTensors, torch.Tensor | None]:
        """Run the stage model and return ``(hidden_states, aux_hidden_states)``.

        vLLM-Omni's runner (``OmniGPUModelRunner._model_forward``) normalises
        whatever an Omni stage model returns through ``model.make_omni_output``
        into an ``OmniOutput``: the text hidden states to sample from plus the
        multimodal sidecar the next stage consumes. ``TPUModelRunner.forward_model``
        instead unwraps by shape, for vLLM's ``(hidden_states,
        aux_hidden_states)`` draft-model convention, which an ``OmniOutput``
        (a four-field NamedTuple) or a staged thinker's ``(hidden_states,
        captured_layers)`` would match by accident. This override applies the
        Omni contract when ``make_omni_output`` is present (pipeline-parallel
        ``IntermediateTensors`` pass through, everything else goes through
        ``make_omni_output`` and only ``text_hidden_states`` continues; the
        sidecar is dropped because ``__init__`` refuses multi-stage configs),
        and falls back to ``TPUModelRunner.forward_model``'s unwrapping for
        plain vLLM models that do not define ``make_omni_output``.
        """
        kwargs: dict[str, Any] = {}
        if intermediate_tensors is not None:
            kwargs["intermediate_tensors"] = intermediate_tensors
        out = self.model(
            input_ids=input_ids,
            positions=positions,
            inputs_embeds=inputs_embeds,
            **kwargs,
        )
        if isinstance(out, IntermediateTensors):
            return out, None
        # @support_torch_compile may hand a single tensor back as a 1-element
        # list or tuple; the same unwrap as TPUModelRunner.forward_model.
        if isinstance(out, (list, tuple)) and len(out) == 1:
            out = out[0]
        if isinstance(out, OmniOutput):
            return out.text_hidden_states, None
        make_omni_output = getattr(self.model, "make_omni_output", None)
        if callable(make_omni_output):
            omni_out = make_omni_output(out)
            return omni_out.text_hidden_states, None
        if isinstance(out, (list, tuple)) and len(out) == 2:
            return out[0], out[1]
        return out, None
