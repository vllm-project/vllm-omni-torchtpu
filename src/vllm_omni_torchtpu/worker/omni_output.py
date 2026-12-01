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
"""vLLM-Omni ``OmniOutput`` handling for the TPU model runner.

vLLM-Omni AR stage models (GLM-Image, MammothModa2, ...) return an
``OmniOutput`` NamedTuple from ``forward`` instead of a hidden-states tensor:
``(text_hidden_states, multimodal_outputs, intermediate_tensors,
next_token_id)``. The runner samples from ``text_hidden_states``; the full
output stays available to the stage's consumers.

Detection is structural so the runner does not import vllm_omni.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch
from vllm.sequence import IntermediateTensors

_HIDDEN_FIELD = "text_hidden_states"


def is_omni_output(out: Any) -> bool:
    """True for an ``OmniOutput``-shaped NamedTuple."""
    fields = getattr(type(out), "_fields", None)
    return isinstance(out, tuple) and fields is not None and _HIDDEN_FIELD in fields


def split_omni_output(out: Any) -> tuple[Any, Any]:
    """Split a model output into (runner output, OmniOutput or None).

    The runner output is ``text_hidden_states`` for an ``OmniOutput``, or its
    ``intermediate_tensors`` when a stage before the last returns those
    instead; any other output is returned unchanged with ``None``.
    """
    if not is_omni_output(out):
        return out, None
    hidden = getattr(out, _HIDDEN_FIELD)
    if hidden is None:
        intermediate = getattr(out, "intermediate_tensors", None)
        if isinstance(intermediate, IntermediateTensors):
            return intermediate, out
    if not isinstance(hidden, torch.Tensor):
        raise TypeError(
            f"{type(out).__name__}.{_HIDDEN_FIELD} must be a torch.Tensor, "
            f"got {type(hidden).__name__}"
        )
    return hidden, out


def omni_output_tensors(
    omni_out: Any, device_type: str | None = None
) -> list[torch.Tensor]:
    """Every tensor an ``OmniOutput`` holds, optionally on one device type.

    Walks fields, mappings, sequences and ``IntermediateTensors`` so that
    deferred device tensors in ``multimodal_outputs`` are materialized with
    the hidden states.
    """
    found: list[torch.Tensor] = []
    seen: set[int] = set()

    def visit(value: Any) -> None:
        if isinstance(value, torch.Tensor):
            if id(value) in seen:
                return
            seen.add(id(value))
            if device_type is None or value.device.type == device_type:
                found.append(value)
        elif isinstance(value, IntermediateTensors):
            visit(value.tensors)
        elif isinstance(value, Mapping):
            for item in value.values():
                visit(item)
        elif isinstance(value, (list, tuple)):
            for item in value:
                visit(item)

    if omni_out is not None:
        visit(tuple(omni_out))
    return found
