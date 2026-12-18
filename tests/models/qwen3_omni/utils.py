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
"""Shared test helpers for Qwen3-Omni Talker and Code Predictor tests."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import ExitStack, contextmanager

import torch
import torch.nn as nn
from transformers.models.qwen3_omni_moe.configuration_qwen3_omni_moe import (
    Qwen3OmniMoeTalkerCodePredictorConfig,
)
from vllm_omni.model_executor.models.common.qwen3_code_predictor import (
    CodePredictorWrapper,
)
from vllm_omni.model_executor.models.qwen3_omni.qwen3_omni import (
    Qwen3OmniMoeForConditionalGeneration,
)

from tests.omni_test_utils import restore_class_attrs

TINY_CP_CONFIG = Qwen3OmniMoeTalkerCodePredictorConfig(
    hidden_size=32,
    intermediate_size=64,
    num_hidden_layers=1,
    num_attention_heads=4,
    num_key_value_heads=2,
    head_dim=8,
    vocab_size=64,
    num_code_groups=4,
)


def init_linear_weights(module: nn.Module, seed: int = 0) -> None:
    """Seed ``nn.Linear`` parameters deterministically."""
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for submodule in module.modules():
            if isinstance(submodule, nn.Linear):
                for param in submodule.parameters(recurse=False):
                    if param.dim() > 1:
                        param.copy_(
                            torch.randn(param.shape, generator=generator) * 0.02
                        )
                    else:
                        param.zero_()


@contextmanager
def isolate_talker_patch_targets() -> Iterator[None]:
    """Snapshot and restore Qwen3-Omni Talker/Code Predictor patch targets."""
    with ExitStack() as stack:
        stack.enter_context(
            restore_class_attrs(CodePredictorWrapper, ("forward", "_tpu_orig_forward"))
        )
        stack.enter_context(
            restore_class_attrs(
                Qwen3OmniMoeForConditionalGeneration,
                ("talker_preprocess", "_tpu_orig_talker_preprocess"),
            )
        )
        yield
