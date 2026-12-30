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
"""Unit tests for src/vllm_omni_torchtpu/worker/inter_stage_payload.py."""

from __future__ import annotations

import logging
from types import SimpleNamespace

import pytest
import torch
from vllm.v1.outputs import EMPTY_MODEL_RUNNER_OUTPUT, ModelRunnerOutput
from vllm_omni.outputs import OmniConnectorOutput, OmniModelRunnerOutput

from vllm_omni_torchtpu.worker.inter_stage_payload import (
    ChunkReqSpan,
    cut_chunk_outputs_by_request,
    decode_additional_info,
    has_client_payload_keys,
    merge_chunk_payload,
    slice_inter_stage_payload,
    split_stage_and_client_payloads,
    stage_chunk_outputs_d2h,
    to_omni_model_runner_output,
    unwrap_model,
)


def test_unwrap_model_returns_orig_mod_or_self() -> None:
    inner = SimpleNamespace(name="inner")
    wrapped = SimpleNamespace(_orig_mod=inner)
    assert unwrap_model(wrapped) is inner
    assert unwrap_model(inner) is inner


def test_to_omni_model_runner_output_preserves_fields_without_mutating_singleton() -> (
    None
):
    base = ModelRunnerOutput(
        req_ids=["r1"],
        sampled_token_ids=[[42]],
    )
    conn_out = OmniConnectorOutput(stage_recv_req_ids={"r1"})
    base.omni_connector_output = conn_out  # type: ignore[attr-defined]
    base.full_payload_token_ranges = {"r1": (0, 3)}  # type: ignore[attr-defined]

    promoted = to_omni_model_runner_output(base)
    assert isinstance(promoted, OmniModelRunnerOutput)
    assert promoted.req_ids == ["r1"]
    assert promoted.sampled_token_ids == [[42]]
    assert promoted.omni_connector_output is conn_out
    assert promoted.full_payload_token_ranges == {"r1": (0, 3)}
    assert to_omni_model_runner_output(promoted) is promoted

    idle_promoted = to_omni_model_runner_output(EMPTY_MODEL_RUNNER_OUTPUT)
    assert isinstance(idle_promoted, OmniModelRunnerOutput)
    assert idle_promoted is not EMPTY_MODEL_RUNNER_OUTPUT
    assert getattr(EMPTY_MODEL_RUNNER_OUTPUT, "omni_connector_output", None) is None


def test_slice_inter_stage_payload_clones_narrow_cpu_views_and_slices_meta() -> None:
    padded_hidden = torch.arange(32, dtype=torch.float32).reshape(8, 4)
    codes_audio = torch.arange(24, dtype=torch.long).reshape(6, 4)
    frame_valid = torch.tensor([0, 0, 1, 1, 1, 0], dtype=torch.int8)
    ref_codes = [torch.tensor([1, 2]), torch.tensor([3, 4, 5])]
    raw_mm = {
        "hidden_states": {"layers": {24: padded_hidden}},
        "codes": {"audio": codes_audio, "ref": ref_codes},
        "embed": {
            "tts_bos": [torch.tensor([1.0, 2.0])],
            "per_req": [torch.tensor([10.0]), torch.tensor([20.0])],
        },
        "meta": {"codec_frame_valid": frame_valid, "codec_streaming": True},
    }

    sliced = slice_inter_stage_payload(raw_mm, req_idx=1, tok_start=2, tok_end=5)

    hs = sliced["hidden_states"]["layers"][24]
    assert torch.equal(hs, padded_hidden[2:5])
    # Cloned narrow view must not pin the larger padded staging buffer.
    assert hs.untyped_storage().nbytes() == hs.numel() * hs.element_size()

    ca = sliced["codes"]["audio"]
    assert torch.equal(ca, codes_audio[2:5])
    assert ca.untyped_storage().nbytes() == ca.numel() * ca.element_size()
    assert torch.equal(sliced["codes"]["ref"], ref_codes[1])

    assert torch.equal(sliced["embed"]["tts_bos"], torch.tensor([1.0, 2.0]))
    assert torch.equal(sliced["embed"]["per_req"], torch.tensor([20.0]))

    fv = sliced["meta"]["codec_frame_valid"]
    assert torch.equal(fv, torch.tensor([1, 1, 1], dtype=torch.int8))
    assert fv.untyped_storage().nbytes() == fv.numel() * fv.element_size()
    assert sliced["meta"]["codec_streaming"] is True


@pytest.mark.parametrize(
    ("raw_mm", "tok_start", "tok_end", "match"),
    [
        (
            {"hidden_states": {"layers": {24: torch.zeros(2, 4)}}},
            0,
            4,
            "smaller than slice end 4",
        ),
        (
            {"codes": {"audio": torch.zeros(2, 16, dtype=torch.long)}},
            0,
            4,
            "smaller than slice end 4",
        ),
        (
            {"meta": {"codec_frame_valid": torch.ones(2, dtype=torch.int8)}},
            0,
            4,
            "smaller than slice end 4",
        ),
        (
            {"codes": {"audio": torch.zeros(4, 16, dtype=torch.long)}},
            3,
            1,
            r"Invalid token slice \[3, 1\)",
        ),
        (
            {"codes": {"audio": torch.zeros(4, 16, dtype=torch.long)}},
            -1,
            2,
            r"Invalid token slice \[-1, 2\)",
        ),
    ],
)
def test_slice_inter_stage_payload_rejects_out_of_bounds_spans(
    raw_mm: dict[str, object],
    tok_start: int,
    tok_end: int,
    match: str,
) -> None:
    with pytest.raises(ValueError, match=match):
        slice_inter_stage_payload(
            raw_mm, req_idx=0, tok_start=tok_start, tok_end=tok_end
        )


def test_slice_inter_stage_payload_drops_misaligned_per_req_list(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.ERROR):
        sliced = slice_inter_stage_payload(
            {"embed": {"bad": [torch.tensor([1.0]), torch.tensor([2.0])]}},
            req_idx=3,
            tok_start=0,
            tok_end=1,
        )
    assert "bad" not in sliced["embed"]
    assert "Misaligned embed['bad']" in caplog.text


def test_cut_and_merge_multi_chunk_outputs_across_requests() -> None:
    chunk0_spans = [
        ChunkReqSpan(req_id="r1", batch_idx=0, tok_start=0, tok_end=2),
        ChunkReqSpan(req_id="r2", batch_idx=1, tok_start=2, tok_end=3),
    ]
    chunk0_mm = {
        "codes": {"audio": torch.arange(12, dtype=torch.long).reshape(3, 4)},
        "meta": {"codec_frame_valid": torch.tensor([0, 1, 1], dtype=torch.int8)},
    }
    chunk1_spans = [
        ChunkReqSpan(req_id="r1", batch_idx=0, tok_start=0, tok_end=1),
    ]
    chunk1_mm = {
        "codes": {"audio": torch.full((1, 4), 99, dtype=torch.long)},
        "meta": {"codec_frame_valid": torch.tensor([1], dtype=torch.int8)},
    }

    per_req = cut_chunk_outputs_by_request(
        ["r2", "r1", "r3"], [(chunk0_spans, chunk0_mm), (chunk1_spans, chunk1_mm)]
    )
    assert per_req is not None
    assert len(per_req) == 3

    # r2 comes first according to req_ids order.
    assert torch.equal(per_req[0]["codes"]["audio"], chunk0_mm["codes"]["audio"][2:3])
    assert torch.equal(
        per_req[0]["meta"]["codec_frame_valid"], torch.tensor([1], dtype=torch.int8)
    )
    # r1 merged chunk0 [0:2] + chunk1 [0:1].
    assert per_req[1]["codes"]["audio"].shape == (3, 4)
    assert torch.equal(per_req[1]["codes"]["audio"][2], torch.full((4,), 99))
    assert torch.equal(
        per_req[1]["meta"]["codec_frame_valid"],
        torch.tensor([0, 1, 1], dtype=torch.int8),
    )
    # r3 had no multimodal outputs in either chunk.
    assert per_req[2] == {}


def test_merge_chunk_payload_concatenates_hidden_states_and_preserves_ref_codes() -> (
    None
):
    ref_code = torch.tensor([[1, 2], [3, 4]], dtype=torch.long)
    p1 = {
        "hidden_states": {"layers": {24: torch.ones(2, 4)}},
        "codes": {"audio": torch.ones(2, 16, dtype=torch.long), "ref": ref_code},
    }
    p2 = {
        "hidden_states": {"layers": {24: torch.zeros(1, 4)}},
        "codes": {
            "audio": torch.zeros(1, 16, dtype=torch.long),
            "ref": torch.empty(0, dtype=torch.long),
        },
    }
    merged = merge_chunk_payload(p1, p2)
    assert merged["hidden_states"]["layers"][24].shape == (3, 4)
    assert merged["codes"]["audio"].shape == (3, 16)
    # Per-request Qwen3-TTS reference codes must stay intact (not doubled or cleared).
    assert torch.equal(merged["codes"]["ref"], ref_code)


@pytest.mark.parametrize(
    ("raw_mm", "expected"),
    [
        ({}, False),
        ({"hidden_states": {"layers": {24: torch.ones(2, 4)}}}, False),
        ({"codes": {"audio": torch.ones(1, 16, dtype=torch.long)}}, False),
        ({"audio": [torch.zeros(160)], "sr": [torch.tensor(24000)]}, True),
        (
            {
                "codes": {"audio": torch.ones(1, 16, dtype=torch.long)},
                "meta": {"tts_is_last_chunk": True},
            },
            True,
        ),
    ],
)
def test_has_client_payload_keys(
    raw_mm: dict[str, object],
    expected: bool,
) -> None:
    assert has_client_payload_keys(raw_mm) is expected


def test_split_stage_and_client_payloads_separates_routes() -> None:
    # Request 0: Thinker-style inter-stage only.
    # Request 1: Mixed Talker codec + client audio + shared meta flag.
    # Request 2: Empty payload.
    per_req = [
        {
            "hidden_states": {"layers": {24: torch.ones(2, 4)}},
            "embed": {"tts_bos": torch.zeros(1, 4)},
        },
        {
            "codes": {"audio": torch.ones(1, 16, dtype=torch.long)},
            "audio": torch.zeros(1920),
            "sr": 24000,
            "meta": {"codec_frame_valid": torch.tensor([1]), "tts_is_last_chunk": True},
        },
        {},
    ]
    inter_stage, client_mm = split_stage_and_client_payloads(per_req)
    assert inter_stage is not None
    assert client_mm is not None
    assert len(inter_stage) == 3
    assert len(client_mm) == 3

    # Req 0: all inter-stage, no client output.
    assert set(inter_stage[0].keys()) == {"hidden_states.layer_24", "embed.tts_bos"}
    assert client_mm[0] is None

    # Req 1: codes.audio & meta.codec_frame_valid go to next stage;
    # audio & sr go to client; meta.tts_is_last_chunk rides with both.
    assert set(inter_stage[1].keys()) == {
        "codes.audio",
        "meta.codec_frame_valid",
        "meta.tts_is_last_chunk",
    }
    assert set(client_mm[1].keys()) == {"audio", "sr", "meta.tts_is_last_chunk"}

    # Req 2: both None.
    assert inter_stage[2] is None
    assert client_mm[2] is None

    # Inter-stage-only batch returns client_mm=None.
    only_stage, no_client = split_stage_and_client_payloads([per_req[0]])
    assert only_stage is not None
    assert no_client is None

    assert split_stage_and_client_payloads(None) == (None, None)


def test_stage_chunk_outputs_d2h_skips_d2h_on_non_transfer_rank() -> None:
    chunks = [
        (
            [ChunkReqSpan(req_id="r1", batch_idx=0, tok_start=0, tok_end=1)],
            {"codes": {"audio": torch.ones(1, 4, dtype=torch.long)}},
        )
    ]
    assert stage_chunk_outputs_d2h(chunks, needs_d2h=False) is None
    staged = stage_chunk_outputs_d2h(chunks, needs_d2h=True)
    assert staged is not None
    cpu_chunks = staged.wait()
    assert len(cpu_chunks) == 1
    assert cpu_chunks[0][1]["codes"]["audio"].device.type == "cpu"


def test_decode_additional_info_unflattens_dotted_keys() -> None:
    decoded = decode_additional_info(
        {"meta.speaker": "vivian", "codes.audio": torch.ones(1, 4, dtype=torch.long)}
    )
    assert decoded["meta"]["speaker"] == "vivian"
    assert torch.equal(decoded["codes"]["audio"], torch.ones(1, 4, dtype=torch.long))
    assert decode_additional_info(None) == {}
