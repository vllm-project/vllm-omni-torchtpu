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
"""Static-shape assembly of multimodal embedding rows on TPU.

Multimodal embeddings reach the language model as per-item row slices of a few
encoder output tensors. Upstream concatenates those slices (``torch.cat``) and
merges them into ``inputs_embeds``. On TPU every eager graph is compiled for
its exact shapes, and the row count of those slices depends on each clip's
length and on which requests share a step, so every new combination compiled
a fresh ``tt_jit_cat`` / ``tt_jit_where`` graph (60-400 ms each, TPU idle)
while serving.

``gather_rows_padded`` builds the row index on host, pads it to a power-of-2
bucket, and gathers with one ``index_select``. The device graph then depends
only on (source tensor rows, bucket), both drawn from small fixed sets, so the
graphs can be compiled once at startup. Real rows stay contiguous at the front;
padding rows repeat row 0 and are never selected by the static merge, whose
gather index is bounded by the number of multimodal positions.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch
from vllm_torchtpu.utils import synchronize_tensors

MIN_MM_ROW_BUCKET = 64


def mm_row_bucket(num_rows: int) -> int:
    """Smallest power-of-2 bucket (``>= MIN_MM_ROW_BUCKET``) holding ``num_rows``."""
    bucket = MIN_MM_ROW_BUCKET
    while bucket < num_rows:
        bucket *= 2
    return bucket


def mm_row_buckets(max_rows: int) -> list[int]:
    """All buckets up to the one holding ``max_rows``."""
    buckets = [MIN_MM_ROW_BUCKET]
    while buckets[-1] < max_rows:
        buckets.append(buckets[-1] * 2)
    return buckets


def _row_slice(t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, int] | None:
    """Return ``(base, base_2d, first_row)`` when ``t`` is a contiguous row slice."""
    if t.dim() != 2:
        return None
    width = t.shape[1]
    base = t._base if t._base is not None else t
    if t.stride() != (width, 1) or not base.is_contiguous() or base.numel() % width:
        return None
    offset = t.storage_offset() - base.storage_offset()
    if offset % width:
        return None
    return base, base.reshape(-1, width), offset // width


def gather_rows_padded(items: Sequence[torch.Tensor]) -> torch.Tensor | None:
    """Concatenate ``items`` into a ``[mm_row_bucket(n), width]`` tensor.

    Each item must be a contiguous row slice of some source tensor (an encoder
    output, or a previously gathered buffer). Items of one source are gathered
    with a single host-indexed ``index_select``; items of several sources are
    combined with host-built masks. The result is materialized as its own graph
    (``synchronize_tensors(wait=False)``) so that TorchTPU does not fuse the
    variable-length slicing of the producers into the consumer's graph.

    Returns ``None`` when an item is not a row slice; callers keep their
    upstream path then.
    """
    if not items:
        return None
    views = [_row_slice(t) for t in items]
    if any(v is None for v in views):
        return None
    num_rows = sum(int(t.shape[0]) for t in items)
    bucket = mm_row_bucket(num_rows)

    sources: dict[int, tuple[torch.Tensor, np.ndarray, np.ndarray]] = {}
    pos = 0
    for t, view in zip(items, views):
        assert view is not None
        base, base_2d, first_row = view
        rows = int(t.shape[0])
        src = sources.setdefault(
            id(base),
            (base_2d, np.zeros(bucket, np.int32), np.zeros(bucket, np.bool_)),
        )
        src[1][pos : pos + rows] = np.arange(first_row, first_row + rows)
        src[2][pos : pos + rows] = True
        pos += rows

    out: torch.Tensor | None = None
    for base_2d, index, mask in sources.values():
        device = base_2d.device
        rows = base_2d.index_select(0, torch.from_numpy(index).to(device))
        if len(sources) == 1:
            out = rows
            break
        keep = torch.from_numpy(mask).to(device).unsqueeze(-1)
        out = torch.where(keep, rows, torch.zeros_like(rows) if out is None else out)
    assert out is not None
    if out.device.type == "tpu":
        synchronize_tensors(out, wait=False)
    return out
