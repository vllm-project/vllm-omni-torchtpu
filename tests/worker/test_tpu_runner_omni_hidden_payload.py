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
"""CPU tests: latent-output AR stages emit per-step hidden-state payloads.

MammothModa2's ar2diffusion needs completion.multimodal_output["latent"] with
one row per prompt token and per generated token except the last.
"""

from types import SimpleNamespace

import pytest
import torch
from vllm.model_executor.models.interfaces import supports_mrope

from vllm_omni_torchtpu.worker.omni_hidden_payload import (
    HiddenPayloadCollector,
    OmniRuntimeInfoTracker,
    decode_additional_information,
    delegate_wrapped_mrope,
    wants_hidden_payload,
)

HIDDEN = 8


@pytest.mark.parametrize(
    ("output_type", "expected"),
    [("latent", True), ("LATENT", True), ("text", False), ("token_ids", False)],
)
def test_wants_hidden_payload(output_type, expected):
    config = SimpleNamespace(engine_output_type=output_type)
    assert wants_hidden_payload(config) is expected


def test_wants_hidden_payload_without_omni_config():
    assert not wants_hidden_payload(SimpleNamespace())
    assert not wants_hidden_payload(SimpleNamespace(engine_output_type=None))


def test_collector_splits_padded_chunks_by_request():
    collector = HiddenPayloadCollector()
    assert collector.per_request_outputs(["a"], {"a": 0}) is None
    # Chunk 1: requests a (3 tokens) and b (1 token), padded to 8 rows.
    chunk1 = torch.arange(8 * HIDDEN, dtype=torch.float32).reshape(8, HIDDEN)
    collector.add_chunk(chunk1, ["a", "b"], [0, 3, 4])
    # Chunk 2: request c (2 tokens), padded to 4 rows.
    chunk2 = -torch.arange(4 * HIDDEN, dtype=torch.float32).reshape(4, HIDDEN)
    collector.add_chunk(chunk2, ["c"], [0, 2])

    outputs = collector.per_request_outputs(
        ["b", "a", "c", "d"], {"b": 0, "a": 1, "c": 2, "d": 3}
    )
    assert outputs is not None and len(outputs) == 4
    assert torch.equal(outputs[1]["hidden"], chunk1[0:3])
    assert torch.equal(outputs[0]["hidden"], chunk1[3:4])
    assert torch.equal(outputs[2]["hidden"], chunk2[0:2])
    assert outputs[3] is None
    # Each request owns its storage, not a view of the chunk.
    rows = outputs[1]["hidden"]
    assert rows.untyped_storage().nbytes() == rows.numel() * rows.element_size()


def test_steps_accumulate_into_mammoth_moda2_latent():
    mm_outputs = pytest.importorskip("vllm_omni.outputs.mm_outputs")
    output_modality = pytest.importorskip("vllm_omni.outputs.output_modality")
    stage_processor = pytest.importorskip(
        "vllm_omni.model_executor.stage_input_processors.mammoth_moda2"
    )
    payload_cls = mm_outputs.MultimodalPayload

    prompt_ids = [11, 12, 13, 14, 15]
    generated = [21, 22, 23, 24]  # 24 is sampled last and never computed.
    # Prefill computes the prompt; each decode step computes one token.
    step_tokens = [len(prompt_ids), 1, 1, 1]

    accumulated = payload_cls()
    for step, num_tokens in enumerate(step_tokens):
        collector = HiddenPayloadCollector()
        hidden = torch.full((num_tokens + 2, HIDDEN), float(step))
        collector.add_chunk(hidden, ["r"], [0, num_tokens])
        (payload,) = collector.per_request_outputs(["r"], {"r": 0})
        # What OmniRequestState.add_multimodal_tensor does per step.
        incoming = payload_cls.from_raw(payload, "latent")
        accumulated = accumulated.merged_with(incoming)
    accumulated.consolidate_tensors(
        output_modality.OutputModality.from_string("latent")
    )

    assert accumulated["latent"].shape == (len(prompt_ids) + len(generated) - 1, HIDDEN)
    ar_output = SimpleNamespace(
        request_id="r",
        prompt_token_ids=prompt_ids,
        outputs=[
            SimpleNamespace(
                cumulative_token_ids=generated, multimodal_output=accumulated
            )
        ],
    )
    stage_input = stage_processor.ar2diffusion([ar_output], prompt={})
    info = stage_input["additional_information"]
    assert info["full_token_ids"] == prompt_ids + generated[:-1]
    assert info["answer_start_index"] == len(prompt_ids)
    assert info["full_hidden_states"].shape[0] == len(prompt_ids) + 3


def test_delegate_wrapped_mrope_forwards_inner_protocol():
    class InnerMRoPEModel(torch.nn.Module):
        supports_mrope = True

        def get_mrope_input_positions(self, input_tokens, mm_features):
            return torch.zeros((3, len(input_tokens)), dtype=torch.int64), 0

        def recompute_mrope_positions(self, input_tokens, mm_features, offset):
            return torch.ones((3, len(input_tokens)), dtype=torch.int64), offset

    class OuterWrapper(torch.nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.ar = inner
            self.model = inner

    wrapper = OuterWrapper(InnerMRoPEModel())
    assert not supports_mrope(wrapper)
    delegate_wrapped_mrope(wrapper)
    assert supports_mrope(wrapper)
    pos, delta = wrapper.get_mrope_input_positions([1, 2, 3], [])
    assert pos.shape == (3, 3) and delta == 0
    pos2, delta2 = wrapper.recompute_mrope_positions([1, 2], [], 5)
    assert pos2.shape == (3, 2) and delta2 == 5


def test_delegate_wrapped_mrope_ignores_non_mrope_models():
    class PlainInner(torch.nn.Module):
        pass

    class OuterWrapper(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = PlainInner()

    wrapper = OuterWrapper()
    delegate_wrapped_mrope(wrapper)
    assert not supports_mrope(wrapper)


def test_decode_additional_information_payload_and_nested_keys():
    tensor_val = torch.tensor([[1.5, -2.0]], dtype=torch.float32)
    payload = SimpleNamespace(
        entries={
            "omni_task": SimpleNamespace(
                tensor_data=None, list_data=["t2i"], scalar_data=None
            ),
            "ar_width": SimpleNamespace(
                tensor_data=None, list_data=None, scalar_data=4
            ),
            "nested.tensor": SimpleNamespace(
                tensor_data=tensor_val.numpy().tobytes(),
                tensor_dtype="float32",
                tensor_shape=[1, 2],
                list_data=None,
                scalar_data=None,
            ),
        }
    )
    decoded = decode_additional_information(payload)
    assert decoded["omni_task"] == ["t2i"]
    assert decoded["ar_width"] == 4
    assert torch.allclose(decoded["nested"]["tensor"], tensor_val)


def test_omni_runtime_info_tracker_applies_t2i_constraints_without_recompiles():
    mammoth_mod = pytest.importorskip(
        "vllm_omni.model_executor.models.mammoth_moda2.mammoth_moda2"
    )
    ar_cls = mammoth_mod.MammothModa2ARForConditionalGeneration

    # Build a lightweight AR stub sharing MammothModa2's real constraint logic.
    ar_stub = object.__new__(ar_cls)
    ar_stub.__dict__["_last_runtime_additional_information"] = None
    ar_stub.__dict__["model"] = SimpleNamespace(config=SimpleNamespace(vocab_size=10))
    outer_model = SimpleNamespace(ar=ar_stub, model=ar_stub)

    tracker = OmniRuntimeInfoTracker()
    sched_out = SimpleNamespace(
        finished_req_ids=set(),
        scheduled_new_reqs=[
            SimpleNamespace(
                req_id="req-1",
                additional_information={
                    "omni_task": ["t2i"],
                    "ar_width": [2],
                    "ar_height": [2],
                    "eol_token_id": [10],
                    "visual_token_start_id": [12],
                    "visual_token_end_id": [15],
                },
                model_intermediate_buffer=None,
            )
        ],
        scheduled_cached_reqs=None,
    )
    tracker.update_from_scheduler_output(sched_out)
    assert tracker.any_in({"req-1": 0})

    generated_counts = {"req-1": 0}
    raw_logits = torch.zeros((4, 18), dtype=torch.float32)

    # Step 0 (column 0 of width 2): only visual tokens [12..15] allowed on row 0;
    # padded rows 1..3 remain untouched; _last_runtime_additional_information resets.
    masked0 = tracker.apply_logits_constraints(
        outer_model, raw_logits, ["req-1"], generated_counts.get
    )
    assert ar_stub._last_runtime_additional_information is None
    assert masked0.shape == (4, 18)
    assert torch.isneginf(masked0[0, :12]).all()
    assert torch.isfinite(masked0[0, 12:16]).all()
    assert torch.isneginf(masked0[0, 16:]).all()
    assert torch.equal(masked0[1:], raw_logits[1:])

    # Step 2 (column 2 == ar_width): only eol_token_id (10) allowed on row 0.
    generated_counts["req-1"] = 2
    masked2 = tracker.apply_logits_constraints(
        outer_model, raw_logits, ["req-1"], generated_counts.get
    )
    assert ar_stub._last_runtime_additional_information is None
    assert torch.isfinite(masked2[0, 10])
    assert int(torch.isfinite(masked2[0]).sum().item()) == 1

    # Finishing the request clears its state.
    tracker.update_from_scheduler_output(
        SimpleNamespace(
            finished_req_ids={"req-1"},
            scheduled_new_reqs=[],
            scheduled_cached_reqs=None,
        )
    )
    assert not tracker.any_in({"req-1": 0})


def test_tpu_ar_runner_execute_model_and_sample_tokens_latent_and_constraints(
    monkeypatch,
):
    import numpy as np
    from vllm_omni.config import OmniModelConfig
    from vllm_torchtpu.runner.tpu_runner import ExecuteModelState, TPUModelRunner

    from vllm_omni_torchtpu.worker.tpu_ar_model_runner import TPUARModelRunner

    mammoth_mod = pytest.importorskip(
        "vllm_omni.model_executor.models.mammoth_moda2.mammoth_moda2"
    )
    ar_cls = mammoth_mod.MammothModa2ARForConditionalGeneration

    class _InnerAR(ar_cls):
        supports_mrope = True

        def __init__(self):
            torch.nn.Module.__init__(self)
            self._last_runtime_additional_information = None
            self.model = SimpleNamespace(config=SimpleNamespace(vocab_size=10))

        def get_mrope_input_positions(self, input_tokens, mm_features):
            return torch.zeros((3, len(input_tokens)), dtype=torch.int64), 0

    class _OuterWrapper(torch.nn.Module):
        def __init__(self):
            super().__init__()
            inner = _InnerAR()
            self.ar = inner
            self.model = inner

    def _fake_init(self, vllm_config, device, *args, **kwargs):
        self.vllm_config = vllm_config
        self.model_config = vllm_config.model_config
        self.speculative_config = vllm_config.speculative_config
        self.device = device
        self.is_pooling_model = False
        self.execute_model_state = None
        self.input_batch = SimpleNamespace(
            req_ids=["r0", "r1", "r2"],
            req_id_to_index={"r0": 0, "r1": 1, "r2": 2},
            generators={},
        )
        self.query_start_loc_np = np.zeros(8, dtype=np.int32)
        self.requests = {
            "r0": SimpleNamespace(output_token_ids=[]),
            "r1": SimpleNamespace(output_token_ids=[12, 13]),
            "r2": SimpleNamespace(output_token_ids=[]),
        }

    monkeypatch.setattr(TPUModelRunner, "__init__", _fake_init)
    monkeypatch.setattr(
        "vllm_omni_torchtpu.worker.tpu_ar_model_runner.maybe_patch_qwen3_omni_thinker",
        lambda *_: False,
    )

    model_config = OmniModelConfig.__new__(OmniModelConfig)
    for k, v in {
        "model_arch_config": SimpleNamespace(
            architectures=["MammothModa2ForConditionalGeneration"]
        ),
        "model_stage": "ar",
        "stage_id": 0,
        "engine_output_type": "latent",
        "requires_full_payload_input": False,
        "custom_process_next_stage_input_func": None,
        "stage_connector_config": None,
    }.items():
        object.__setattr__(model_config, k, v)

    vllm_config = SimpleNamespace(model_config=model_config, speculative_config=None)
    runner = TPUARModelRunner(vllm_config, torch.device("cpu"))

    # 1. load_model delegates wrapped M-RoPE protocol from inner AR backbone.
    wrapper = _OuterWrapper()
    monkeypatch.setattr(
        TPUModelRunner, "load_model", lambda self: setattr(self, "model", wrapper)
    )
    assert not supports_mrope(wrapper)
    runner.load_model()
    assert supports_mrope(wrapper)

    # 2. _update_states tracks additional_information and disables greedy top_tokens.
    monkeypatch.setattr(TPUModelRunner, "_update_states", lambda self, s: None)
    monkeypatch.setattr(
        TPUModelRunner, "_greedy_top_tokens_this_step", lambda self: True
    )
    assert runner._greedy_top_tokens_this_step() is True

    t2i_info = {
        "omni_task": ["t2i"],
        "ar_width": [2],
        "ar_height": [2],
        "eol_token_id": [10],
        "visual_token_start_id": [12],
        "visual_token_end_id": [15],
    }
    sched_out = SimpleNamespace(
        finished_req_ids=set(),
        scheduled_new_reqs=[
            SimpleNamespace(
                req_id="r0",
                additional_information=t2i_info,
                model_intermediate_buffer=None,
            ),
            SimpleNamespace(
                req_id="r1",
                additional_information=t2i_info,
                model_intermediate_buffer=None,
            ),
        ],
        scheduled_cached_reqs=None,
    )
    runner._update_states(sched_out)
    assert runner._greedy_top_tokens_this_step() is False

    # 3. execute_model captures 2 chunks (both standard and PCP-selected paths)
    #    and applies logits constraints to each chunk in execute_model_state.
    chunk0_hidden = torch.arange(6 * HIDDEN, dtype=torch.float32).reshape(6, HIDDEN)
    chunk1_hidden = -torch.arange(4 * HIDDEN, dtype=torch.float32).reshape(4, HIDDEN)
    finalize_calls = 0

    def _fake_prepare(self, sched, start_index, num_decode, num_windowed=None):
        if start_index == 0:
            self.query_start_loc_np[:3] = [0, 3, 4]
            return (None, None, 2, 2, 2, None, None, None, None, None)
        self.query_start_loc_np[:2] = [0, 2]
        return (None, None, 1, 1, 3, None, None, None, None, None)

    def _fake_select(self, hidden, layout_plan, logits_indices):
        # Chunk 0 uses standard path (None); chunk 1 uses selected path (tensor).
        return None if layout_plan == "standard" else hidden[:1]

    def _fake_finalize(self, hidden, layout_plan):
        nonlocal finalize_calls
        finalize_calls += 1
        return hidden

    def _fake_execute_model(self, sched, intermediate_tensors=None):
        # Chunk 0: r0 (3 tokens), r1 (1 token), standard path.
        self._prepare_inputs(sched, 0, 0)
        sel0 = self._maybe_select_logits_hidden_states(chunk0_hidden, "standard", None)
        assert sel0 is None
        _ = self._finalize_hidden_states(chunk0_hidden, "standard")
        logits0 = torch.zeros((4, 18), dtype=torch.float32)

        # Chunk 1: r2 (2 tokens), PCP selected-logits path.
        self._prepare_inputs(sched, 2, 0)
        sel1 = self._maybe_select_logits_hidden_states(chunk1_hidden, "pcp", None)
        assert sel1 is not None
        logits1 = torch.zeros((2, 18), dtype=torch.float32)

        self.execute_model_state = ExecuteModelState(
            scheduler_output=sched,
            logits_list=[logits0, logits1],
            pooler_output_list=[],
            num_reqs_list=[2, 1],
            spec_decode_metadata_list=[None, None],
            top_tokens=False,
        )
        return None

    monkeypatch.setattr(TPUModelRunner, "_prepare_inputs", _fake_prepare)
    monkeypatch.setattr(
        TPUModelRunner, "_maybe_select_logits_hidden_states", _fake_select
    )
    monkeypatch.setattr(TPUModelRunner, "_finalize_hidden_states", _fake_finalize)
    monkeypatch.setattr(TPUModelRunner, "execute_model", _fake_execute_model)

    runner.execute_model(sched_out)
    # Chunk 0 finalized once (no double-finalize); chunk 1 finalized once on flush.
    assert finalize_calls == 2
    state = runner.execute_model_state
    assert state is not None
    # r0 (step 0): visual tokens [12..15] allowed; r1 (step 2): eol_token_id=10 allowed.
    c_logits0, c_logits1 = state.logits_list
    assert torch.isfinite(c_logits0[0, 12:16]).all()
    assert torch.isneginf(c_logits0[0, :12]).all()
    assert torch.isfinite(c_logits0[1, 10])
    assert int(torch.isfinite(c_logits0[1]).sum().item()) == 1
    assert torch.equal(c_logits0[2:], torch.zeros((2, 18)))
    # r2 has no runtime constraints -> untouched.
    assert torch.equal(c_logits1, torch.zeros((2, 18)))

    # 4. sample_tokens attaches multimodal_outputs on sync ModelRunnerOutput.
    sync_mro = SimpleNamespace(
        req_ids=["r0", "r1", "r2"],
        req_id_to_index={"r0": 0, "r1": 1, "r2": 2},
    )
    monkeypatch.setattr(TPUModelRunner, "sample_tokens", lambda self, g: sync_mro)
    out = runner.sample_tokens(None)
    assert out is sync_mro
    assert runner._omni_hidden_payload is None
    assert torch.equal(out.multimodal_outputs[0]["hidden"], chunk0_hidden[0:3])
    assert torch.equal(out.multimodal_outputs[1]["hidden"], chunk0_hidden[3:4])
    assert torch.equal(out.multimodal_outputs[2]["hidden"], chunk1_hidden[0:2])

    # 5. sample_tokens also attaches multimodal_outputs on AsyncTPUModelRunnerOutput.
    runner.execute_model(sched_out)
    inner_mro = SimpleNamespace(
        req_ids=["r0", "r1", "r2"],
        req_id_to_index={"r0": 0, "r1": 1, "r2": 2},
    )
    async_out = SimpleNamespace(_model_runner_output=inner_mro)
    monkeypatch.setattr(TPUModelRunner, "sample_tokens", lambda self, g: async_out)
    out_async = runner.sample_tokens(None)
    assert out_async is async_out
    assert torch.equal(inner_mro.multimodal_outputs[0]["hidden"], chunk0_hidden[0:3])


def test_tpu_ar_runner_sample_tokens_hides_generators_for_partial_prefill(monkeypatch):
    from vllm_torchtpu.runner.tpu_runner import TPUModelRunner

    from vllm_omni_torchtpu.worker.tpu_ar_model_runner import TPUARModelRunner

    class _NoOffsetGenerator:
        def get_offset(self):
            raise AssertionError("CUDA-only generator.get_offset must not be called")

        def set_offset(self, _offset):
            raise AssertionError("CUDA-only generator.set_offset must not be called")

    runner = TPUARModelRunner.__new__(TPUARModelRunner)
    gen = _NoOffsetGenerator()
    runner.input_batch = SimpleNamespace(generators={0: gen})
    runner._omni_hidden_payload = None

    seen_generators: list[dict] = []

    def _fake_sample_tokens(self, grammar_output):
        seen_generators.append(dict(self.input_batch.generators))
        return SimpleNamespace(req_ids=[], req_id_to_index={})

    monkeypatch.setattr(TPUModelRunner, "sample_tokens", _fake_sample_tokens)
    runner.sample_tokens(None)
    assert seen_generators == [{}]
    assert runner.input_batch.generators == {0: gen}

    # Restores generators even on exception.
    monkeypatch.setattr(
        TPUModelRunner,
        "sample_tokens",
        lambda self, g: (_ for _ in ()).throw(RuntimeError("boom")),
    )
    with pytest.raises(RuntimeError, match="boom"):
        runner.sample_tokens(None)
    assert runner.input_batch.generators == {0: gen}


def test_glm_image_and_mammoth_moda2_stage0_use_tpu_ar_worker_and_runner(monkeypatch):
    from pathlib import Path

    import vllm_omni
    from vllm_omni.config import OmniModelConfig
    from vllm_omni.config.stage_config import load_deploy_config, merge_pipeline_deploy
    from vllm_omni.engine import stage_init_utils
    from vllm_omni.model_executor.models.glm_image.pipeline import GLM_IMAGE_PIPELINE
    from vllm_omni.model_executor.models.mammoth_moda2.pipeline import (
        MAMMOTH_MODA2_PIPELINE,
    )
    from vllm_omni.worker.omni_connector_model_runner_mixin import needs_omni_connector
    from vllm_torchtpu.runner.tpu_runner import TPUModelRunner

    from vllm_omni_torchtpu.platform import OmniTpuPlatform
    from vllm_omni_torchtpu.worker.tpu_ar_model_runner import TPUARModelRunner
    from vllm_omni_torchtpu.worker.tpu_ar_worker import TPUARWorker

    monkeypatch.setattr(stage_init_utils, "current_omni_platform", OmniTpuPlatform())

    def _fake_init(self, vllm_config, device, *args, **kwargs):
        self.vllm_config = vllm_config
        self.model_config = vllm_config.model_config
        self.speculative_config = vllm_config.speculative_config
        self.device = device

    monkeypatch.setattr(TPUModelRunner, "__init__", _fake_init)

    deploy_dir = Path(vllm_omni.__file__).parent / "deploy"
    for pipeline, yaml_name, expected_output_type in (
        (GLM_IMAGE_PIPELINE, "glm_image.yaml", "token_ids"),
        (MAMMOTH_MODA2_PIPELINE, "mammoth_moda2.yaml", "latent"),
    ):
        deploy = load_deploy_config(deploy_dir / yaml_name)
        stages = merge_pipeline_deploy(pipeline, deploy)
        stage0 = stages[0]
        assert stage0.worker_type == "ar"

        ea = dict(stage0.yaml_engine_args)
        ea["worker_type"] = stage0.worker_type
        stage_init_utils.resolve_worker_cls(ea)
        assert ea["worker_cls"] == "vllm_omni_torchtpu.worker.tpu_ar_worker.TPUARWorker"
        assert TPUARWorker.model_runner_cls is TPUARModelRunner
        assert ea["engine_output_type"] == expected_output_type

        mc = OmniModelConfig.__new__(OmniModelConfig)
        for k, v in {
            "model_stage": stage0.model_stage,
            "stage_id": stage0.stage_id,
            "engine_output_type": ea["engine_output_type"],
            "requires_full_payload_input": ea.get("requires_full_payload_input", False),
            "custom_process_next_stage_input_func": ea.get(
                "custom_process_next_stage_input_func"
            ),
            "stage_connector_config": None,
        }.items():
            object.__setattr__(mc, k, v)
        assert needs_omni_connector(mc) is False

        runner = TPUARModelRunner(
            SimpleNamespace(model_config=mc, speculative_config=None),
            torch.device("cpu"),
        )
        assert runner.model_stage == "ar"
        assert runner.stage_id == 0
        assert wants_hidden_payload(runner.model_config) is (
            expected_output_type == "latent"
        )
