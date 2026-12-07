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

import time
from typing import Any

import torch
from vllm.sequence import IntermediateTensors
from vllm_omni.model_executor.models.output_templates import OmniOutput
from vllm_omni.worker.omni_connector_model_runner_mixin import (
    OmniConnectorModelRunnerMixin,
    needs_omni_connector,
)
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.utils import synchronize_tensors

from vllm_omni_torchtpu.mm_static_rows import (
    MIN_MM_ROW_BUCKET,
    gather_rows_padded,
    mm_row_buckets,
)
from vllm_omni_torchtpu.patches.qwen3omni_thinker import (
    audio_encoder_output_rows,
    maybe_patch_qwen3_omni_thinker,
)
from vllm_omni_torchtpu.worker.tpu_model_runner import OmniTPUModelRunner

logger = init_logger(__name__)

# Model capability flags that ``GPUARModelRunner`` reads (through
# ``_model_omni_flag``) to drive the per-step preprocess / postprocess hooks.
# vLLM-Omni models set them in ``__init__``: the Qwen3-Omni thinker sets both
# to False, the talker sets both to True.
_UNSUPPORTED_HOOK_FLAGS = ("has_preprocess", "has_postprocess")


def _static_merge_active() -> bool:
    """Whether vllm-torchtpu's static ``_merge_multimodal_embeddings`` is installed.

    Only the static merge tolerates padded multimodal rows: its gather index is
    bounded by the number of multimodal positions, while upstream's
    ``inputs_embeds[is_multimodal] = mm_embeds`` requires an exact row count.
    """
    import vllm.model_executor.models.utils as vllm_model_utils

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
        maybe_patch_qwen3_omni_thinker(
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

    def _pad_mm_rows(self, mm_embeds: list[torch.Tensor]) -> torch.Tensor | None:
        """Gather ``mm_embeds`` into one power-of-2 row bucket, or ``None``.

        Only single-width embeddings at the model hidden size are padded (the
        audio path). DeepStack vision embeddings (wider rows that are split
        downstream) keep the upstream path.
        """
        if not mm_embeds or self.device.type != "tpu":
            return None
        hidden_size = self.model_config.get_hidden_size()
        if any(e.shape[-1] != hidden_size for e in mm_embeds):
            return None
        return gather_rows_padded(mm_embeds)

    def _gather_mm_embeddings(
        self, *args: Any, **kwargs: Any
    ) -> tuple[list[torch.Tensor], torch.Tensor]:
        """Return the step's multimodal rows as one bucket-shaped tensor.

        Upstream: ``GPUModelRunner._gather_mm_embeddings`` returns one row slice
        per scheduled item, which ``TPUModelRunner.execute_model`` then
        ``torch.cat``s; that graph's shape is the sum of the item lengths, so it
        recompiled for every new mix of clips. Here the items are gathered into
        a ``mm_row_bucket`` tensor whose leading rows are the real ones;
        ``execute_model`` slices per chunk with host-side offsets, which only
        ever reach those leading rows.
        """
        mm_embeds, is_mm_embed = super()._gather_mm_embeddings(*args, **kwargs)
        if _static_merge_active():
            packed = self._pad_mm_rows(list(mm_embeds))
            if packed is not None:
                return [packed], is_mm_embed
        return mm_embeds, is_mm_embed

    def _get_model_inputs(
        self,
        input_ids: torch.Tensor,
        mm_embed_inputs: tuple[list[torch.Tensor], torch.Tensor] | None,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """Feed the static merge a bucket-shaped multimodal tensor.

        ``execute_model`` hands over per-chunk row slices whose length is the
        chunk's multimodal token count. The merge graph (prefix sum, gather,
        ``where``) is keyed on that length, so it is first gathered into a
        ``mm_row_bucket`` tensor: the merge then only sees
        (token bucket, row bucket) shapes, all compiled in ``capture_model``.
        """
        if mm_embed_inputs is not None and _static_merge_active():
            chunk_embeds, is_mm_embed = mm_embed_inputs
            packed = self._pad_mm_rows(list(chunk_embeds))
            if packed is not None:
                mm_embed_inputs = ([packed], is_mm_embed)
        return super()._get_model_inputs(input_ids, mm_embed_inputs)

    def capture_model(self) -> None:
        super().capture_model()
        if (
            self.enforce_eager
            or not self.supports_mm_inputs
            or self.device.type != "tpu"
            or not _static_merge_active()
        ):
            return
        self._precompile_mm_row_buckets()

    @torch.no_grad()
    def _precompile_mm_row_buckets(self) -> None:
        """Compile every multimodal row-bucket graph before serving.

        Covers, for each power-of-2 row bucket up to the largest token bucket:
        packing audio-encoder outputs into a bucket (``_padded_audio_forward``),
        ``execute_model``'s ``torch.cat`` of the packed tensor, re-gathering
        per-chunk slices of it, combining items from several sources, and the
        static merge for every token bucket.
        """
        start = time.perf_counter()
        hidden_size = self.model_config.get_hidden_size()
        dtype = self.model_config.dtype
        token_buckets = sorted(n for n in self.num_tokens_paddings if n > 0)
        row_buckets = mm_row_buckets(token_buckets[-1])
        num_graphs = 0
        last: torch.Tensor | None = None

        def zeros(rows: int) -> torch.Tensor:
            return torch.zeros((rows, hidden_size), dtype=dtype).to(self.device)

        # Audio encoder bucket outputs -> packed valid spans.
        for rows in audio_encoder_output_rows(self.get_model()):
            source = zeros(rows)
            for bucket in mm_row_buckets(rows):
                last = gather_rows_padded([source[: min(rows, bucket)]])
                num_graphs += 1
        for bucket in row_buckets:
            # execute_model's torch.cat of the packed tensor, then per-chunk
            # re-gathers into every smaller-or-equal bucket.
            flat = torch.cat([zeros(bucket)])
            synchronize_tensors(flat, wait=False)
            for chunk_bucket in row_buckets:
                if chunk_bucket > bucket:
                    break
                last = gather_rows_padded([flat[:chunk_bucket]])
                num_graphs += 1
            # Items from two sources are combined with host-built masks.
            last = gather_rows_padded([zeros(bucket)[:1], zeros(bucket)[1:]])
            num_graphs += 1
        # Static merge for every (token bucket, row bucket).
        for num_tokens in token_buckets:
            input_ids = torch.zeros((num_tokens,), dtype=torch.int32).to(self.device)
            for bucket in row_buckets:
                if bucket > max(num_tokens, MIN_MM_ROW_BUCKET):
                    break
                is_multimodal = torch.zeros((num_tokens,), dtype=torch.bool)
                is_multimodal[: min(num_tokens, bucket)] = True
                _, last = self._get_model_inputs(
                    input_ids, ([zeros(bucket)], is_multimodal)
                )
                if last is not None:
                    synchronize_tensors(last, wait=False)
                num_graphs += 1
        if last is not None:
            synchronize_tensors(last)
        logger.info(
            "Precompiled %d multimodal row-bucket graphs in %.1f s (row buckets %s).",
            num_graphs,
            time.perf_counter() - start,
            row_buckets,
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
