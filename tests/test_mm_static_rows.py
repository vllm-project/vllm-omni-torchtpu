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
"""Unit tests for src/vllm_omni_torchtpu/mm_static_rows.py."""

from collections.abc import Iterator

import numpy as np
import pytest
import torch

from vllm_omni_torchtpu import mm_static_rows
from vllm_omni_torchtpu.mm_static_rows import (
    MIN_MM_ROW_BUCKET,
    gather_rows_padded,
    mm_row_bucket,
    mm_row_buckets,
    precompile_gather_rows_padded,
)


@pytest.fixture
def graph_shapes(monkeypatch: pytest.MonkeyPatch) -> Iterator[set[tuple]]:
    """Record the operand shapes of every graph ``gather_rows_padded`` runs."""
    shapes: set[tuple] = set()
    gather_source = mm_static_rows._gather_source
    overlay = mm_static_rows._overlay

    def _record_gather(base_2d: torch.Tensor, index: np.ndarray) -> torch.Tensor:
        shapes.add(("index_select", base_2d.shape[0], len(index)))
        return gather_source(base_2d, index)

    def _record_overlay(
        rows: torch.Tensor, mask: np.ndarray, out: torch.Tensor | None
    ) -> torch.Tensor:
        assert rows is not out  # Serving never passes one tensor as both.
        shapes.add(("where", rows.shape[0], out is None))
        return overlay(rows, mask, out)

    monkeypatch.setattr(mm_static_rows, "_gather_source", _record_gather)
    monkeypatch.setattr(mm_static_rows, "_overlay", _record_overlay)
    yield shapes


@pytest.mark.parametrize(
    ("rows", "bucket"), [(1, 64), (64, 64), (65, 128), (198, 256), (1664, 2048)]
)
def test_mm_row_bucket(rows: int, bucket: int) -> None:
    assert mm_row_bucket(rows) == bucket


def test_mm_row_buckets() -> None:
    assert mm_row_buckets(8192) == [64, 128, 256, 512, 1024, 2048, 4096, 8192]
    assert mm_row_buckets(1) == [MIN_MM_ROW_BUCKET]


def test_single_source_matches_cat_and_pads_with_row_zero() -> None:
    # Valid spans of one audio-encoder bucket output (32 windows x 13 tokens).
    encoder_out = torch.randn(416, 8)
    spans = [encoder_out[0:66], encoder_out[78:153], encoder_out[156:213]]
    packed = gather_rows_padded(spans)
    assert packed is not None
    assert packed.shape == (256, 8)
    torch.testing.assert_close(packed[:198], torch.cat(spans), rtol=0, atol=0)
    torch.testing.assert_close(
        packed[198:], encoder_out[:1].expand(58, 8), rtol=0, atol=0
    )


def test_bucket_independent_of_span_lengths() -> None:
    encoder_out = torch.randn(416, 8)
    a = gather_rows_padded([encoder_out[0:66], encoder_out[78:153]])
    b = gather_rows_padded([encoder_out[0:70], encoder_out[78:150]])
    assert a is not None and b is not None
    assert a.shape == b.shape == (256, 8)


def test_multiple_sources_keep_order_and_pad_with_zeros() -> None:
    first, second = torch.randn(104, 8), torch.randn(208, 8)
    items = [first[10:40], second[0:50], first[60:61]]
    packed = gather_rows_padded(items)
    assert packed is not None
    assert packed.shape == (128, 8)
    torch.testing.assert_close(packed[:81], torch.cat(items), rtol=0, atol=0)
    assert not packed[81:].any()


def test_whole_tensor_and_reshaped_view_are_row_slices() -> None:
    whole = torch.randn(10, 4)
    reshaped = torch.randn(3, 2, 2).reshape(3, 4)
    packed = gather_rows_padded([whole, reshaped])
    assert packed is not None
    assert packed.shape == (64, 4)
    torch.testing.assert_close(
        packed[:13], torch.cat([whole, reshaped]), rtol=0, atol=0
    )


def test_non_row_slice_falls_back() -> None:
    base = torch.randn(16, 8)
    assert gather_rows_padded([base[:, :4]]) is None
    assert gather_rows_padded([base.t()]) is None
    assert gather_rows_padded([]) is None


def test_precompile_covers_multi_source_serving_shapes(
    graph_shapes: set[tuple],
) -> None:
    # Encoder outputs of 13-token chunks in 8/16/32-chunk buckets, plus packed
    # buffers of every row bucket (earlier steps, execute_model's torch.cat).
    encoder_rows = (104, 208, 416)
    buckets = mm_row_buckets(1024)
    num_graphs = precompile_gather_rows_padded(
        (*encoder_rows, *buckets), buckets, 8, torch.float32, torch.device("cpu")
    )
    assert num_graphs == len(buckets) * (len(encoder_rows) + len(buckets) + 2)
    warmed = set(graph_shapes)
    graph_shapes.clear()

    # Two encoder groups (one encoder call over more windows than one bucket).
    group_a, group_b = torch.randn(416, 8), torch.randn(104, 8)
    two_groups = gather_rows_padded([group_a[0:400], group_b[0:90]])
    # One step mixing items from three earlier packed buffers and an encoder
    # output of a different bucket.
    packed_64, packed_256 = torch.randn(64, 8), torch.randn(256, 8)
    packed_1024, encoder_208 = torch.randn(1024, 8), torch.randn(208, 8)
    mixed = gather_rows_padded(
        [packed_64[0:40], packed_256[10:250], packed_1024[0:600], encoder_208[0:5]]
    )
    assert two_groups is not None and mixed is not None
    assert two_groups.shape == (512, 8) and mixed.shape == (1024, 8)
    assert graph_shapes and graph_shapes <= warmed
