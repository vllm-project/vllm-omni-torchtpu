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
"""CPU tests for the on-device gather of the whole-VAE decoder."""

from __future__ import annotations

from contextlib import nullcontext
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch
from jax.sharding import Mesh, PartitionSpec

from vllm_omni_torchtpu.kernels.megakernels.wan import wan_vae_whole as kernels
from vllm_omni_torchtpu.patches import wan_vae_whole as hooks

_T_LAT, _T_OUT = 5, 17


def test_all_gather_video_matches_host_assembly() -> None:
    if len(jax.devices("cpu")) < 8:
        pytest.skip("needs 8 CPU devices")
    mesh = Mesh(np.array(jax.devices("cpu")[:8]), ("sp",))
    tiles = np.arange(8 * 2 * 360 * 320 * 3, dtype=np.int32)
    tiles = tiles.reshape(8, 2, 360, 320, 3)
    got = jax.shard_map(
        lambda t: kernels._all_gather_video_jax(t[0])[None],
        mesh=mesh,
        in_specs=PartitionSpec("sp"),
        out_specs=PartitionSpec("sp"),
        check_vma=False,
    )(jnp.asarray(tiles))
    want = hooks._assemble_video([torch.from_numpy(t) for t in tiles]).numpy()
    assert want.shape == (1, 3, 2, 720, 1280)
    for rank in range(8):
        np.testing.assert_array_equal(np.asarray(got[rank]), want)


@pytest.mark.parametrize("fast_u8", [False, True])
@pytest.mark.parametrize("rank", [0, 3])
def test_fast_u8_d2h_selects_device_gather(
    monkeypatch: pytest.MonkeyPatch, rank: int, fast_u8: bool
) -> None:
    """``VLLM_OMNI_TPU_FAST_U8_D2H`` keeps the video where the op returned it."""
    if fast_u8:
        monkeypatch.setenv(hooks._FAST_U8_D2H_ENV, "1")
    else:
        monkeypatch.delenv(hooks._FAST_U8_D2H_ENV, raising=False)
    built: list[tuple[object, ...]] = []
    video = torch.ones((1, 3, _T_OUT, 8, 8), dtype=torch.bfloat16)
    host_video = torch.zeros((1, 3, _T_OUT, 8, 8), dtype=torch.bfloat16)

    def fake_build(t_lat, vmem, **kwargs):
        built.append((t_lat, vmem, kwargs))
        return lambda *args: video

    monkeypatch.setattr(hooks, "_build_whole_vae_jax_op", fake_build)
    monkeypatch.setattr(
        hooks,
        "_gather_video_to_rank0",
        lambda out, r: host_video if r == 0 else None,
    )
    monkeypatch.setattr(
        hooks, "_can_use_whole_vae_fast_path", lambda *args: (True, rank)
    )
    monkeypatch.setattr(hooks, "_runtime_unsupported_reason", lambda vmem: None)
    monkeypatch.setattr(hooks, "_get_or_pack_weights", lambda vae: ())
    monkeypatch.setattr(hooks, "synchronize_tensors", lambda t, wait=False: None)
    monkeypatch.setitem(
        __import__("sys").modules,
        "torch.tpu.compiler",
        SimpleNamespace(custom_compiler_options=lambda opts: nullcontext()),
    )
    z = torch.zeros((1, 16, _T_LAT, 90, 160), dtype=torch.bfloat16)
    vae = SimpleNamespace(
        _tpu_wan_vae_jax_whole_rank_cache={(rank, "cpu"): torch.tensor([rank])}
    )
    handled, (out,) = hooks._try_whole_vae_decode(
        vae,
        z,
        group=None,
        return_dict=False,
        on_chunk=None,
        vmem_limit_bytes=56,
        compiler_opts={},
    )
    assert handled
    assert built == [(_T_LAT, 56, {"gather_on_device": True} if fast_u8 else {})]
    if rank != 0:
        assert out.numel() == 0
    else:
        assert out is (video if fast_u8 else host_video)
