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

import pytest
import torch

from vllm_omni_torchtpu.mm_static_rows import (
    MIN_MM_ROW_BUCKET,
    gather_rows_padded,
    mm_row_bucket,
    mm_row_buckets,
)


@pytest.mark.parametrize(
    ("rows", "bucket"), [(1, 64), (64, 64), (65, 128), (198, 256), (1664, 2048)]
)
def test_mm_row_bucket(rows: int, bucket: int) -> None:
    assert mm_row_bucket(rows) == bucket


def test_mm_row_buckets() -> None:
    assert mm_row_buckets(8192) == [64, 128, 256, 512, 1024, 2048, 4096, 8192]
    assert mm_row_buckets(1) == [MIN_MM_ROW_BUCKET]


def test_single_source_matches_cat_and_pads_to_bucket() -> None:
    # Valid spans of one audio-encoder bucket output (32 windows x 13 tokens).
    encoder_out = torch.randn(416, 8)
    spans = [encoder_out[0:66], encoder_out[78:153], encoder_out[156:213]]
    packed = gather_rows_padded(spans)
    assert packed is not None
    assert packed.shape == (256, 8)
    torch.testing.assert_close(packed[:198], torch.cat(spans), rtol=0, atol=0)


def test_bucket_independent_of_span_lengths() -> None:
    encoder_out = torch.randn(416, 8)
    a = gather_rows_padded([encoder_out[0:66], encoder_out[78:153]])
    b = gather_rows_padded([encoder_out[0:70], encoder_out[78:150]])
    assert a is not None and b is not None
    assert a.shape == b.shape == (256, 8)


def test_multiple_sources_keep_order() -> None:
    first, second = torch.randn(104, 8), torch.randn(208, 8)
    items = [first[10:40], second[0:50], first[60:61]]
    packed = gather_rows_padded(items)
    assert packed is not None
    assert packed.shape == (128, 8)
    torch.testing.assert_close(packed[:81], torch.cat(items), rtol=0, atol=0)


def test_whole_tensor_and_reshaped_view_are_row_slices() -> None:
    whole = torch.randn(10, 4)
    packed = gather_rows_padded([whole, torch.randn(3, 2, 2).reshape(3, 4)])
    assert packed is not None
    assert packed.shape == (64, 4)
    torch.testing.assert_close(packed[:10], whole, rtol=0, atol=0)


def test_non_row_slice_falls_back() -> None:
    base = torch.randn(16, 8)
    assert gather_rows_padded([base[:, :4]]) is None
    assert gather_rows_padded([base.t()]) is None
    assert gather_rows_padded([]) is None
