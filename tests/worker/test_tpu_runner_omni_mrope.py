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
"""CPU tests: TPUModelRunner honors precomputed_mrope_decode M-RoPE positions."""

from types import SimpleNamespace

import numpy as np
import torch

from vllm_omni_torchtpu.worker.omni_mrope import (
    fixup_precomputed_mrope_decode_positions,
    init_precomputed_mrope_positions,
)


class _PlainMRoPEModel:
    supports_mrope = True

    def get_mrope_input_positions(self, input_tokens, mm_features=None):
        n = len(input_tokens)
        return torch.arange(n, dtype=torch.long).unsqueeze(0).expand(3, -1), 0


class _PrecomputedDecodeMRoPEModel:
    supports_mrope = True
    precomputed_mrope_decode = True

    def __init__(self) -> None:
        self.calls: list[tuple[list[int], dict]] = []

    def get_mrope_input_positions(
        self,
        input_tokens,
        mm_features=None,
        image_grid_thw=None,
        **kwargs,
    ):
        self.calls.append(
            (
                list(input_tokens),
                {
                    "mm_features": mm_features,
                    "image_grid_thw": image_grid_thw,
                    **kwargs,
                },
            )
        )
        prefill = torch.arange(len(input_tokens), dtype=torch.long).repeat(3, 1)
        decode = torch.tensor(
            [
                [10, 10, 10, 10, 14],
                [10, 10, 11, 11, 14],
                [10, 11, 10, 11, 14],
            ],
            dtype=torch.long,
        )
        full = torch.cat([prefill, decode], dim=1)
        delta = int(full.max().item() + 1 - len(input_tokens))
        return full, delta


def test_init_skips_models_without_precomputed_mrope_decode():
    runner = SimpleNamespace(
        get_model=lambda: _PlainMRoPEModel(),
        model_config=SimpleNamespace(hf_config=SimpleNamespace()),
    )
    req_state = SimpleNamespace(
        prompt_token_ids=[1, 2, 3],
        prompt_embeds=None,
        mm_features=[],
        sampling_params=SimpleNamespace(extra_args={"target_h": 512, "target_w": 512}),
        mrope_positions=None,
        mrope_position_delta=None,
    )
    assert init_precomputed_mrope_positions(runner, req_state) is False
    assert req_state.mrope_positions is None


def test_init_forwards_target_shape_and_mm_grids():
    model = _PrecomputedDecodeMRoPEModel()
    hf_cfg = SimpleNamespace(image_token_id=167855)
    runner = SimpleNamespace(
        get_model=lambda: model,
        model_config=SimpleNamespace(hf_config=hf_cfg),
    )
    grid_feat = SimpleNamespace(
        modality="image",
        data=SimpleNamespace(
            get_data=lambda: {"image_grid_thw": torch.tensor([1, 16, 16])}
        ),
    )
    embed_feat = SimpleNamespace(modality="prompt_embeds", data=None)
    req_state = SimpleNamespace(
        prompt_token_ids=[100, 101, 16384],
        prompt_embeds=None,
        mm_features=[grid_feat, embed_feat],
        sampling_params=SimpleNamespace(extra_args={"target_h": 1024, "target_w": 768}),
        mrope_positions=None,
        mrope_position_delta=None,
    )
    assert init_precomputed_mrope_positions(runner, req_state) is True
    assert req_state.mrope_positions.shape == (3, 8)
    assert req_state.mrope_position_delta == 12
    tokens, kw = model.calls[0]
    assert tokens == [100, 101, 16384]
    assert kw["mm_features"] == [grid_feat]
    assert kw["image_grid_thw"] == [[1, 16, 16]]
    assert kw["hf_config"] is hf_cfg
    assert kw["target_h"] == 1024
    assert kw["target_w"] == 768


def test_fixup_overwrites_int32_decode_slice_and_keeps_prefill():
    model = _PrecomputedDecodeMRoPEModel()
    precomputed, delta = model.get_mrope_input_positions([10, 11, 12])
    req = SimpleNamespace(
        prompt_token_ids=[10, 11, 12],
        prompt_embeds=None,
        mrope_positions=precomputed,  # int64 [3, 8] (3 prefill + 5 decode)
        mrope_position_delta=delta,
    )
    # TPUModelRunner allocates mrope_positions.cpu as int32.
    cpu_buf = torch.full((3, 16), -1, dtype=torch.int32)
    runner = SimpleNamespace(
        get_model=lambda: model,
        requests={"r0": req},
        input_batch=SimpleNamespace(
            req_ids=["r0"],
            num_computed_tokens_cpu=np.array([0], dtype=np.int32),
        ),
        mrope_positions=SimpleNamespace(cpu=cpu_buf),
    )

    # 1. Pure prefill (3 tokens): untouched by decode fixup.
    cpu_buf[:, :3] = precomputed[:, :3].to(torch.int32)
    fixup_precomputed_mrope_decode_positions(
        runner, SimpleNamespace(num_scheduled_tokens={"r0": 3})
    )
    assert cpu_buf.dtype == torch.int32
    assert cpu_buf[:, :3].tolist() == [[0, 1, 2], [0, 1, 2], [0, 1, 2]]

    # 2. Pure decode steps 0..4: linear fallback [99, 99, 99] is replaced by
    #    the 2D spatial grid positions [10,10,10], [10,10,11], ..., [14,14,14].
    expected_decode = [
        [10, 10, 10],
        [10, 10, 11],
        [10, 11, 10],
        [10, 11, 11],
        [14, 14, 14],
    ]
    for step, expected in enumerate(expected_decode):
        runner.input_batch.num_computed_tokens_cpu[0] = 3 + step
        cpu_buf[:, 0] = 99
        fixup_precomputed_mrope_decode_positions(
            runner, SimpleNamespace(num_scheduled_tokens={"r0": 1})
        )
        assert [int(x) for x in cpu_buf[:, 0].tolist()] == expected

    # 3. Past precomputed ceiling: linear fallback stays untouched.
    runner.input_batch.num_computed_tokens_cpu[0] = 8
    cpu_buf[:, 0] = 77
    fixup_precomputed_mrope_decode_positions(
        runner, SimpleNamespace(num_scheduled_tokens={"r0": 1})
    )
    assert cpu_buf[:, 0].tolist() == [77, 77, 77]

    # 4. Chunked boundary (last prefill token + first 2 decode tokens).
    runner.input_batch.num_computed_tokens_cpu[0] = 2
    cpu_buf[:, 0] = 2
    cpu_buf[:, 1:3] = 88
    fixup_precomputed_mrope_decode_positions(
        runner, SimpleNamespace(num_scheduled_tokens={"r0": 3})
    )
    assert cpu_buf[:, :3].tolist() == [
        [2, 10, 10],
        [2, 10, 10],
        [2, 10, 11],
    ]


def test_omni_runner_mrope_overrides_delegate_and_fixup(monkeypatch):
    from vllm_torchtpu.runner.tpu_runner import TPUModelRunner

    from vllm_omni_torchtpu.worker.tpu_model_runner import OmniTPUModelRunner

    super_init_calls: list[object] = []
    super_calc_calls: list[object] = []
    monkeypatch.setattr(
        TPUModelRunner,
        "_init_mrope_positions",
        lambda self, req_state: super_init_calls.append(req_state),
    )
    monkeypatch.setattr(
        TPUModelRunner,
        "_calc_mrope_positions",
        lambda self, sched: super_calc_calls.append(sched),
    )

    runner = OmniTPUModelRunner.__new__(OmniTPUModelRunner)
    runner.model_config = SimpleNamespace(hf_config=SimpleNamespace())

    # Plain M-RoPE model falls through to super()._init_mrope_positions.
    plain = _PlainMRoPEModel()
    runner.get_model = lambda: plain
    plain_req = SimpleNamespace(
        prompt_token_ids=[1, 2],
        prompt_embeds=None,
        mm_features=[],
        sampling_params=None,
        mrope_positions=None,
        mrope_position_delta=None,
    )
    runner._init_mrope_positions(plain_req)
    assert super_init_calls == [plain_req]

    # Precomputed decode model is handled directly without calling super().
    pre_model = _PrecomputedDecodeMRoPEModel()
    runner.get_model = lambda: pre_model
    pre_req = SimpleNamespace(
        prompt_token_ids=[10, 11, 12],
        prompt_embeds=None,
        mm_features=[],
        sampling_params=SimpleNamespace(extra_args={"target_h": 512, "target_w": 512}),
        mrope_positions=None,
        mrope_position_delta=None,
    )
    runner._init_mrope_positions(pre_req)
    assert len(super_init_calls) == 1
    assert pre_req.mrope_positions.shape == (3, 8)

    # _calc_mrope_positions calls super() then overwrites decode positions.
    cpu_buf = torch.full((3, 8), 99, dtype=torch.int32)
    runner.requests = {"r0": pre_req}
    runner.input_batch = SimpleNamespace(
        req_ids=["r0"],
        num_computed_tokens_cpu=np.array([3], dtype=np.int32),
    )
    runner.mrope_positions = SimpleNamespace(cpu=cpu_buf)
    sched = SimpleNamespace(num_scheduled_tokens={"r0": 1})
    runner._calc_mrope_positions(sched)
    assert super_calc_calls == [sched]
    assert cpu_buf[:, 0].tolist() == [10, 10, 10]
