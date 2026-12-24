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
"""CPU tests of the compiler options scoped to the Wan transformer."""

import contextlib

import pytest
import torch
import torch_tpu  # noqa: F401
from diffusers.models.modeling_outputs import Transformer2DModelOutput
from vllm_omni.diffusion.models.wan2_2.wan2_2_transformer import WanTransformer3DModel

from vllm_omni_torchtpu.patches import wan_dit_compiler_options as mod


@pytest.fixture
def events(monkeypatch):
    """Records flushes and option scopes; every tensor counts as a TPU tensor."""
    log = []

    @contextlib.contextmanager
    def _scope(options):
        log.append(("enter", options))
        yield
        log.append("exit")

    def _forward(self, x, *, t):
        log.append("forward")
        return Transformer2DModelOutput(sample=x + t)

    monkeypatch.setattr(torch.tpu.compiler, "custom_compiler_options", _scope)
    monkeypatch.setattr(
        mod,
        "synchronize_tensors",
        lambda ts, wait: log.append(("flush", len(ts), wait)),
    )
    monkeypatch.setattr(WanTransformer3DModel, "forward", _forward)
    monkeypatch.delenv(mod.OPT_LEVEL_ENV, raising=False)
    monkeypatch.delenv(mod.VMEM_KIB_ENV, raising=False)
    return log


def _call():
    return WanTransformer3DModel.forward(None, torch.ones(2), t=torch.ones(2))


def test_off_by_default(events):
    before = WanTransformer3DModel.forward
    mod.patch_wan_dit_compiler_options()
    assert WanTransformer3DModel.forward is before


@pytest.mark.parametrize(
    ("env", "value"), [(mod.OPT_LEVEL_ENV, "O9"), (mod.VMEM_KIB_ENV, "-1")]
)
def test_invalid_values_raise(monkeypatch, events, env, value):
    monkeypatch.setenv(env, value)
    with pytest.raises(ValueError, match=env):
        mod.patch_wan_dit_compiler_options()


def test_inputs_and_outputs_are_flushed_outside_and_inside_the_scope(
    monkeypatch, events
):
    monkeypatch.setenv(mod.OPT_LEVEL_ENV, "O2")
    monkeypatch.setenv(mod.VMEM_KIB_ENV, "60416")
    mod.patch_wan_dit_compiler_options()
    patched = WanTransformer3DModel.forward
    mod.patch_wan_dit_compiler_options()
    assert WanTransformer3DModel.forward is patched

    # CPU tensors: nothing to compile.
    assert torch.equal(_call().sample, torch.full((2,), 2.0))
    assert events == ["forward"]
    events.clear()

    monkeypatch.setattr(
        mod,
        "_tpu_tensors",
        lambda tree: [x for x in mod.tree_leaves(tree) if isinstance(x, torch.Tensor)],
    )
    _call()
    options = {"xla_optimization_level": "O2", "xla_tpu_scoped_vmem_limit_kib": "60416"}
    assert events == [
        ("flush", 2, False),
        ("enter", options),
        "forward",
        ("flush", 1, False),
        "exit",
    ]
