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
bucket, and gathers each source tensor with its own ``index_select`` into that
bucket. Every device graph then depends only on (source rows, bucket) or on
the bucket alone, both drawn from small fixed sets, so
``precompile_gather_rows_padded`` can compile all of them once at startup.
Real rows stay contiguous at the front; padding rows hold source row 0 (one
source) or zeros (several sources) and are never selected by the static merge,
whose gather index is bounded by the number of multimodal positions.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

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


def _materialize(t: torch.Tensor) -> None:
    """Close the current TorchTPU graph at ``t`` without waiting for it.

    Keeps each graph below keyed only on its own operand shapes; otherwise
    TorchTPU fuses the variable-length producers into the consumer's graph.
    """
    if t.device.type == "tpu":
        synchronize_tensors(t, wait=False)


def _gather_source(base_2d: torch.Tensor, index: np.ndarray) -> torch.Tensor:
    """Rows of one source at ``index``; graph keyed on (source rows, bucket)."""
    rows = base_2d.index_select(0, torch.from_numpy(index).to(base_2d.device))
    _materialize(rows)
    return rows


def _overlay(
    rows: torch.Tensor, mask: np.ndarray, out: torch.Tensor | None
) -> torch.Tensor:
    """Take ``rows`` where ``mask`` is set, else ``out`` (zeros if ``None``).

    All operands are bucket-shaped, so the graph is keyed on the bucket only,
    whatever the number or sizes of the sources.
    """
    keep = torch.from_numpy(mask).to(rows.device).unsqueeze(-1)
    out = torch.where(keep, rows, torch.zeros_like(rows) if out is None else out)
    _materialize(out)
    return out


def gather_rows_padded(items: Sequence[torch.Tensor]) -> torch.Tensor | None:
    """Concatenate ``items`` into a ``[mm_row_bucket(n), width]`` tensor.

    Each item must be a contiguous row slice of some source tensor (an encoder
    output, or a previously gathered buffer). Each source is gathered with one
    host-indexed ``index_select`` straight into the bucket; with several
    sources the bucket-shaped pieces are then combined with host-built masks.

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

    if len(sources) == 1:
        base_2d, index, _ = next(iter(sources.values()))
        return _gather_source(base_2d, index)
    out: torch.Tensor | None = None
    for base_2d, index, mask in sources.values():
        out = _overlay(_gather_source(base_2d, index), mask, out)
    assert out is not None
    return out


@torch.no_grad()
def precompile_gather_rows_padded(
    source_rows: Iterable[int],
    buckets: Iterable[int],
    width: int,
    dtype: torch.dtype,
    device: torch.device,
) -> int:
    """Compile every ``gather_rows_padded`` graph for the given shapes.

    Runs the same ``_gather_source`` / ``_overlay`` calls as serving: one
    ``index_select`` per (source rows, bucket), which covers any number and
    mix of sources, plus the two ``where`` forms per bucket.

    Returns:
        The number of graphs run.
    """
    sources = [
        torch.zeros((rows, width), dtype=dtype).to(device)
        for rows in sorted(set(source_rows))
    ]
    num_graphs = 0
    last: torch.Tensor | None = None
    for bucket in buckets:
        index = np.zeros(bucket, np.int32)
        mask = np.zeros(bucket, np.bool_)
        for source in sources:
            last = _gather_source(source, index)
            num_graphs += 1
        if last is not None:
            last = _overlay(last, mask, None)
            last = _overlay(last, mask, last)
            num_graphs += 2
    if last is not None and last.device.type == "tpu":
        synchronize_tensors(last)
    return num_graphs
