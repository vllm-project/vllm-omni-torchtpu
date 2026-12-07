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
"""Unit and CPU parity tests for the TPU-wide VAE GroupNorm patch."""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from diffusers.models.autoencoders import AutoencoderKL
from diffusers.models.autoencoders.autoencoder_kl_flux2 import AutoencoderKLFlux2

from vllm_omni_torchtpu.patches import vae_group_norm as gn_mod
from vllm_omni_torchtpu.patches.vae_group_norm import (
    _GROUP_NORM_PATCHED,
    install_group_norm_forward,
    install_vae_group_norm,
    tpu_group_norm_nd,
)
from vllm_omni_torchtpu.platform import OmniTpuPlatform


def _make_tiny_flux2_vae() -> AutoencoderKLFlux2:
    return AutoencoderKLFlux2(
        in_channels=3,
        out_channels=3,
        down_block_types=("DownEncoderBlock2D", "DownEncoderBlock2D"),
        up_block_types=("UpDecoderBlock2D", "UpDecoderBlock2D"),
        block_out_channels=(8, 16),
        layers_per_block=1,
        norm_num_groups=4,
        latent_channels=4,
        mid_block_add_attention=True,
        use_quant_conv=True,
        use_post_quant_conv=True,
    ).eval()


def _make_tiny_flux1_vae() -> AutoencoderKL:
    return AutoencoderKL(
        in_channels=3,
        out_channels=3,
        down_block_types=("DownEncoderBlock2D", "DownEncoderBlock2D"),
        up_block_types=("UpDecoderBlock2D", "UpDecoderBlock2D"),
        block_out_channels=(8, 16),
        layers_per_block=1,
        norm_num_groups=4,
        latent_channels=4,
        mid_block_add_attention=True,
    ).eval()


def _group_norms(module: torch.nn.Module) -> list[torch.nn.GroupNorm]:
    return [m for m in module.modules() if isinstance(m, torch.nn.GroupNorm)]


def _install_call_counter(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    calls = [0]
    orig_fn = gn_mod.tpu_group_norm_nd

    def _counted(*args, **kwargs):
        calls[0] += 1
        return orig_fn(*args, **kwargs)

    monkeypatch.setattr(gn_mod, "tpu_group_norm_nd", _counted)
    return calls


def _as_tpu(monkeypatch: pytest.MonkeyPatch) -> None:
    # Take the TPU branch on CPU tensors.
    monkeypatch.setattr(gn_mod, "_is_tpu_tensor", lambda _t: True)


def _to_u8_rgb_f64(image: torch.Tensor) -> torch.Tensor:
    """Convert (1, 3, H, W) VAE output in [-1, 1] to u8-quantized [0, 1] f64."""
    img = (image[0].detach().cpu().float() * 0.5 + 0.5).clamp(0.0, 1.0)
    img_u8 = torch.round(img * 255.0).to(torch.uint8)
    return img_u8.to(torch.float64) / 255.0


def _compute_psnr_ssim_rgb(
    cand: torch.Tensor, ref: torch.Tensor
) -> tuple[float, float]:
    """Compute RGB PSNR (dB) and Wang (2004) 11x11 Gaussian SSIM on (3, H, W)."""
    mse = float(torch.mean((cand - ref) ** 2).item())
    psnr = 100.0 if mse <= 0.0 else min(100.0, 10.0 * math.log10(1.0 / mse))

    win_size = 11
    sigma = 1.5
    coords = torch.arange(win_size, dtype=torch.float64) - (win_size - 1) / 2.0
    g1d = torch.exp(-0.5 * (coords / sigma) ** 2)
    g1d = g1d / g1d.sum()
    g2d = torch.outer(g1d, g1d).view(1, 1, win_size, win_size)
    kernel = g2d.expand(3, 1, win_size, win_size).contiguous()

    x = cand.unsqueeze(0)
    y = ref.unsqueeze(0)
    mu_x = F.conv2d(x, kernel, groups=3)
    mu_y = F.conv2d(y, kernel, groups=3)
    mu_x2 = mu_x * mu_x
    mu_y2 = mu_y * mu_y
    mu_xy = mu_x * mu_y
    sigma_x2 = torch.clamp(F.conv2d(x * x, kernel, groups=3) - mu_x2, min=0.0)
    sigma_y2 = torch.clamp(F.conv2d(y * y, kernel, groups=3) - mu_y2, min=0.0)
    sigma_xy = F.conv2d(x * y, kernel, groups=3) - mu_xy

    c1 = 0.01**2
    c2 = 0.03**2
    ssim_map = ((2.0 * mu_xy + c1) * (2.0 * sigma_xy + c2)) / (
        (mu_x2 + mu_y2 + c1) * (sigma_x2 + sigma_y2 + c2)
    )
    ssim = float(ssim_map.mean().item())
    return psnr, ssim


@pytest.mark.parametrize(
    ("shape", "num_groups", "non_contiguous"),
    [
        ((1, 128, 32, 32), 32, False),
        ((1, 256, 16, 16), 32, False),
        ((2, 128, 16, 16), 32, False),
        ((1, 512, 256), 32, True),
        ((1, 32, 8, 8), 32, False),
    ],
)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("distribution", ["normal", "shifted"])
@pytest.mark.parametrize("affine", [True, False])
def test_tpu_group_norm_nd_matches_functional_group_norm(
    shape: tuple[int, ...],
    num_groups: int,
    non_contiguous: bool,
    dtype: torch.dtype,
    distribution: str,
    affine: bool,
) -> None:
    gen = torch.Generator().manual_seed(123)
    if non_contiguous:
        n, c, length = shape
        base = torch.randn((n, length, c), generator=gen, dtype=torch.float32)
        if distribution == "shifted":
            base = base * 0.1 + 10.0
        x = base.to(dtype).transpose(1, 2)
        assert not x.is_contiguous()
    else:
        base = torch.randn(shape, generator=gen, dtype=torch.float32)
        if distribution == "shifted":
            base = base * 0.1 + 10.0
        x = base.to(dtype)

    channels = shape[1]
    weight = (
        (torch.randn(channels, generator=gen) * 0.25 + 1.0).to(dtype)
        if affine
        else None
    )
    bias = (torch.randn(channels, generator=gen) * 0.25).to(dtype) if affine else None
    eps = 1e-6

    actual = tpu_group_norm_nd(x, num_groups, weight, bias, eps)
    expected = F.group_norm(x, num_groups, weight, bias, eps)

    assert actual.shape == expected.shape
    assert actual.dtype == dtype
    if dtype == torch.bfloat16:
        atol = 2e-2 if distribution == "shifted" else 1e-2
        rtol = 2e-2
    else:
        atol = 5e-4 if distribution == "shifted" else 1e-5
        rtol = 1e-4 if distribution == "shifted" else 1e-5
    torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)


def test_non_tpu_tensor_uses_upstream_group_norm(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _install_call_counter(monkeypatch)
    gn = torch.nn.GroupNorm(4, 16, eps=1e-6)
    assert install_group_norm_forward(torch.nn.Sequential(gn)) == 1
    x = torch.randn(1, 16, 4, 4)
    with torch.no_grad():
        out = gn(x)
    assert calls[0] == 0
    torch.testing.assert_close(out, F.group_norm(x, 4, gn.weight, gn.bias, 1e-6))


def test_guards_fall_back_to_upstream_group_norm(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _as_tpu(monkeypatch)
    calls = _install_call_counter(monkeypatch)
    gn = torch.nn.GroupNorm(4, 16, eps=1e-6)
    gn_f64 = torch.nn.GroupNorm(4, 16, eps=1e-6).double()
    gn_bad_groups = torch.nn.GroupNorm(4, 16, eps=1e-6)
    assert (
        install_group_norm_forward(torch.nn.Sequential(gn, gn_f64, gn_bad_groups)) == 3
    )

    with torch.no_grad():
        assert gn_f64(torch.randn(1, 16, 4, 4, dtype=torch.float64)).dtype == (
            torch.float64
        )
        assert gn(torch.randn(2, 16)).shape == (2, 16)
        assert gn(torch.empty(1, 16, 0, 4)).shape == (1, 16, 0, 4)
        with pytest.raises(RuntimeError):
            gn(torch.randn(1, 12, 4, 4))
        gn_bad_groups.num_groups = 3
        with pytest.raises(RuntimeError):
            gn_bad_groups(torch.randn(1, 16, 4, 4))
        assert calls[0] == 0

        # The N-D path runs on a valid 4-D no_grad tensor.
        gn(torch.randn(1, 16, 4, 4))
        assert calls[0] == 1

    # Grad enabled with weight/bias requiring grad: upstream path, backward works.
    x = torch.randn(1, 16, 4, 4)
    gn(x).sum().backward()
    assert calls[0] == 1
    assert gn.weight.grad is not None
    assert gn.bias.grad is not None

    # Only the input requires grad.
    gn.weight.requires_grad_(False)
    gn.bias.requires_grad_(False)
    x_req = torch.randn(1, 16, 4, 4, requires_grad=True)
    gn(x_req).sum().backward()
    assert calls[0] == 1
    assert x_req.grad is not None

    # Grad enabled but nothing requires grad: N-D path.
    gn(x)
    assert calls[0] == 2


def test_install_skips_patched_and_custom_forward_group_norms() -> None:
    class _OwnForwardGroupNorm(torch.nn.GroupNorm):
        def forward(self, input: torch.Tensor) -> torch.Tensor:
            return input

    plain = torch.nn.GroupNorm(4, 16)
    custom_cls = _OwnForwardGroupNorm(4, 16)
    custom_instance = torch.nn.GroupNorm(4, 16)

    def _own(x: torch.Tensor) -> torch.Tensor:
        return x

    custom_instance.forward = _own
    root = torch.nn.Sequential(plain, custom_cls, custom_instance)

    assert install_group_norm_forward(root) == 1
    assert getattr(plain.forward, _GROUP_NORM_PATCHED, False) is True
    assert "forward" not in custom_cls.__dict__
    assert custom_instance.forward is _own
    # Idempotent.
    assert install_group_norm_forward(root) == 0


def test_install_vae_group_norm_patches_encoder_and_decoder(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch.manual_seed(7)
    vae = _make_tiny_flux2_vae()
    group_norms = _group_norms(vae)
    assert _group_norms(vae.encoder) and _group_norms(vae.decoder)
    orig_state_keys = list(vae.state_dict().keys())
    z = torch.randn(1, 4, 8, 8)
    img = torch.randn(1, 3, 16, 16)
    with torch.no_grad():
        ref_dec = vae.decode(z, return_dict=False)[0]
        ref_enc = vae.encode(img).latent_dist.mean

    pipeline = torch.nn.Module()
    pipeline.vae = vae
    assert install_vae_group_norm(pipeline) == len(group_norms)
    assert install_vae_group_norm(pipeline) == 0

    _as_tpu(monkeypatch)
    calls = _install_call_counter(monkeypatch)
    hook_events: list[str] = []
    handle = vae.decoder.conv_norm_out.register_forward_hook(
        lambda _m, _inp, _out: hook_events.append("post")
    )
    try:
        with torch.no_grad():
            dec = vae.decode(z, return_dict=False)[0]
            n_dec = calls[0]
            enc = vae.encode(img).latent_dist.mean
    finally:
        handle.remove()

    assert n_dec == len(_group_norms(vae.decoder))
    assert calls[0] == len(group_norms)
    assert hook_events == ["post"]
    torch.testing.assert_close(dec, ref_dec, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(enc, ref_enc, atol=1e-4, rtol=1e-4)
    assert list(vae.state_dict().keys()) == orig_state_keys
    assert all(type(m) is torch.nn.GroupNorm for m in group_norms)


def test_platform_hook_covers_flux1_vae_and_skips_pipelines_without_vae(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    vae = _make_tiny_flux1_vae()
    pipeline = torch.nn.Module()
    pipeline.vae = vae
    od_config = SimpleNamespace(model_class_name="FluxPipeline")

    OmniTpuPlatform.apply_diffusion_model_patches(pipeline, od_config)
    assert all(
        getattr(m.forward, _GROUP_NORM_PATCHED, False) for m in _group_norms(vae)
    )

    # Pipelines without a VAE (or with a non-module one) are left alone.
    OmniTpuPlatform.apply_diffusion_model_patches(torch.nn.Module(), od_config)
    no_module_vae = torch.nn.Module()
    no_module_vae.__dict__["vae"] = None
    assert install_vae_group_norm(no_module_vae) == 0

    _as_tpu(monkeypatch)
    calls = _install_call_counter(monkeypatch)
    with torch.no_grad():
        vae.decode(torch.randn(1, 4, 8, 8), return_dict=False)
    assert calls[0] == len(_group_norms(vae.decoder))


def test_full_topology_flux2_vae_bf16_channels_last_decode_parity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch.manual_seed(42)
    vae = (
        AutoencoderKLFlux2(
            in_channels=3,
            out_channels=3,
            down_block_types=("DownEncoderBlock2D",) * 4,
            up_block_types=("UpDecoderBlock2D",) * 4,
            block_out_channels=(32, 64, 64, 64),
            layers_per_block=2,
            norm_num_groups=32,
            latent_channels=32,
            mid_block_add_attention=True,
            use_quant_conv=True,
            use_post_quant_conv=True,
        )
        .eval()
        .to(dtype=torch.bfloat16, memory_format=torch.channels_last)
    )
    assert len(_group_norms(vae.decoder)) == 30

    z = torch.randn(
        (1, 32, 8, 8),
        generator=torch.Generator().manual_seed(42),
        dtype=torch.bfloat16,
    ).to(memory_format=torch.channels_last)
    with torch.no_grad():
        ref = vae.decode(z, return_dict=False)[0]

    pipeline = torch.nn.Module()
    pipeline.vae = vae
    install_vae_group_norm(pipeline)
    _as_tpu(monkeypatch)
    calls = _install_call_counter(monkeypatch)
    with torch.no_grad():
        cand = vae.decode(z, return_dict=False)[0]

    # All 30 decoder GroupNorms ran the N-D path.
    assert calls[0] == 30
    assert cand.dtype == torch.bfloat16
    assert cand.shape == (1, 3, 64, 64)

    cosine = F.cosine_similarity(
        cand.float().flatten(), ref.float().flatten(), dim=0
    ).item()
    assert cosine >= 0.999, f"cosine {cosine:.6f} < 0.999"

    psnr_db, ssim = _compute_psnr_ssim_rgb(_to_u8_rgb_f64(cand), _to_u8_rgb_f64(ref))
    assert psnr_db >= 42.0, f"u8 PSNR {psnr_db:.2f} dB < 42.0 dB"
    assert ssim >= 0.995, f"u8 SSIM {ssim:.6f} < 0.995"
