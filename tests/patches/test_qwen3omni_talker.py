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
"""CPU unit tests for the Qwen3-Omni Talker and Code Predictor TPU patches."""

from __future__ import annotations

from collections.abc import Iterator
from types import SimpleNamespace

import pytest
import torch
from vllm_omni.model_executor.models.common.qwen3_code_predictor import (
    CodePredictorWrapper,
    CodePredictorWrapperConfig,
)
from vllm_omni.model_executor.models.qwen3_omni.qwen3_omni import (
    Qwen3OmniMoeForConditionalGeneration,
)

from tests.models.qwen3_omni.utils import (
    TINY_CP_CONFIG,
    init_linear_weights,
    isolate_talker_patch_targets,
)
from vllm_omni_torchtpu.patches.qwen3omni_talker import (
    _cpu_offloaded_cp_forward,
    _detach_talker_preprocess,
    _validate_cpu_offload_preconditions,
    maybe_patch_qwen3_omni_talker,
)


@pytest.fixture
def restore_talker_patch() -> Iterator[None]:
    with isolate_talker_patch_targets():
        yield


@pytest.mark.parametrize(
    ("architectures", "patch_cp", "patch_omni_preprocess"),
    [
        (None, False, False),
        ([], False, False),
        (["LlamaForCausalLM"], False, False),
        (["Qwen3OmniMoeForConditionalGeneration"], True, True),
        (["Qwen3OmniMoeTalkerForConditionalGeneration"], True, True),
        (["Qwen3TTSTalkerForConditionalGeneration"], True, False),
    ],
    ids=[
        "none",
        "empty",
        "other",
        "full_omni",
        "standalone_omni_talker",
        "qwen3_tts_talker",
    ],
)
def test_maybe_patch_qwen3_omni_talker_scoping_and_idempotence(
    restore_talker_patch: None,
    architectures: list[str] | None,
    patch_cp: bool,
    patch_omni_preprocess: bool,
) -> None:
    should_patch = patch_cp or patch_omni_preprocess
    assert maybe_patch_qwen3_omni_talker(architectures) is should_patch
    assert maybe_patch_qwen3_omni_talker(architectures) is False
    assert (CodePredictorWrapper.forward is _cpu_offloaded_cp_forward) is patch_cp
    assert (
        Qwen3OmniMoeForConditionalGeneration.talker_preprocess
        is _detach_talker_preprocess
    ) is patch_omni_preprocess


def test_patched_code_predictor_wrapper_runs_on_cpu(
    omni_ctx: None,
    restore_talker_patch: None,
) -> None:
    assert (
        maybe_patch_qwen3_omni_talker(["Qwen3OmniMoeForConditionalGeneration"]) is True
    )
    torch.manual_seed(0)
    wrapper = CodePredictorWrapper(
        vllm_config=SimpleNamespace(model_config=SimpleNamespace()),
        cp_config=TINY_CP_CONFIG,
        wrapper_config=CodePredictorWrapperConfig(
            use_parallel_embedding=True,
            use_projection=False,
            use_cuda_graphs=False,
            return_proj_buf=True,
        ),
        talker_hidden_size=TINY_CP_CONFIG.hidden_size,
    ).eval()
    init_linear_weights(wrapper, seed=0)
    wrapper.set_sampling_params(do_sample=False)

    layer0_code = torch.tensor([[3], [5]], dtype=torch.long)
    layer0_embed = torch.randn(2, 1, TINY_CP_CONFIG.hidden_size)
    last_talker_hidden = torch.randn(2, 1, TINY_CP_CONFIG.hidden_size)

    with torch.no_grad():
        codes, proj_buf = wrapper(
            layer0_code=layer0_code,
            layer0_embed=layer0_embed,
            last_talker_hidden=last_talker_hidden,
            do_sample=False,
        )
    assert codes.shape == (2, TINY_CP_CONFIG.num_code_groups, 1)
    assert proj_buf.shape == (
        2,
        TINY_CP_CONFIG.num_code_groups + 1,
        TINY_CP_CONFIG.hidden_size,
    )
    assert codes[:, 0, 0].tolist() == [3, 5]


def test_validate_cpu_offload_preconditions_rejects_tp_gt_1() -> None:
    _validate_cpu_offload_preconditions(
        [SimpleNamespace(tp_size=1)], torch.Generator(device="cpu"), None
    )
    with pytest.raises(NotImplementedError, match="tensor_parallel_size=1"):
        _validate_cpu_offload_preconditions([SimpleNamespace(tp_size=2)], None, None)


def test_validate_cpu_offload_preconditions_rejects_non_cpu_generator() -> None:
    meta_gen = SimpleNamespace(device=torch.device("meta"))
    with pytest.raises(NotImplementedError, match="CPU RNG generators"):
        _validate_cpu_offload_preconditions(
            [],
            None,
            [meta_gen],  # type: ignore[list-item]
        )


@pytest.mark.parametrize("has_codes", [True, False], ids=["prefill", "decode"])
def test_patched_talker_preprocess_detaches_codes_to_cpu(
    monkeypatch: pytest.MonkeyPatch,
    restore_talker_patch: None,
    has_codes: bool,
) -> None:
    events: list[str] = []
    source = torch.randn(2, 16, requires_grad=True)

    class _TrackingTensor:
        def detach(self) -> _TrackingTensor:
            events.append("detach")
            return self

        def cpu(self) -> torch.Tensor:
            events.append("cpu")
            return source.detach().cpu()

    def _fake_orig(self, input_ids, input_embeds, *args, **kwargs):
        payload = {"codes": {"audio": _TrackingTensor()}} if has_codes else {"meta": {}}
        return input_ids, input_embeds, payload

    monkeypatch.setattr(
        Qwen3OmniMoeForConditionalGeneration,
        "talker_preprocess",
        _fake_orig,
    )
    assert (
        maybe_patch_qwen3_omni_talker(["Qwen3OmniMoeForConditionalGeneration"]) is True
    )
    in_ids = torch.tensor([4, 9], dtype=torch.long)
    in_embeds = torch.randn(2, 8)
    ids, embeds, update_dict = Qwen3OmniMoeForConditionalGeneration.talker_preprocess(
        SimpleNamespace(), in_ids, in_embeds
    )
    assert torch.equal(ids, in_ids)
    assert torch.equal(embeds, in_embeds)
    if has_codes:
        assert events == ["detach", "cpu"]
        assert isinstance(update_dict["codes"]["audio"], torch.Tensor)
        assert not update_dict["codes"]["audio"].requires_grad
        assert update_dict["codes"]["audio"].device.type == "cpu"
        assert torch.equal(update_dict["codes"]["audio"], source.detach())
    else:
        assert events == []
        assert update_dict == {"meta": {}}


@pytest.mark.parametrize(
    "arch",
    [
        "Qwen3OmniMoeTalkerForConditionalGeneration",
        "Qwen3TTSTalkerForConditionalGeneration",
    ],
    ids=["qwen3_omni_talker", "qwen3_tts_talker"],
)
def test_apply_omni_ar_model_patches_routes_talker_patch(
    restore_talker_patch: None,
    arch: str,
) -> None:
    from vllm_omni_torchtpu.patches import apply_omni_ar_model_patches

    assert apply_omni_ar_model_patches([arch]) is True
    assert apply_omni_ar_model_patches([arch]) is False
