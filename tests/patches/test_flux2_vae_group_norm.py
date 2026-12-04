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
"""Unit and CPU parity tests for FLUX.2 VAE decoder GroupNorm patch."""

from __future__ import annotations

import math
import sys
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from diffusers.models.autoencoders import AutoencoderKL
from diffusers.models.autoencoders.autoencoder_kl_flux2 import AutoencoderKLFlux2

from vllm_omni_torchtpu.patches import flux2_vae_group_norm as gn_mod
from vllm_omni_torchtpu.patches.flux2_vae_group_norm import (
    _DECODER_GN_PATCHED,
    _FLUX2_VAE_GN_PATCHED,
    _GROUP_NORM_PATCHED,
    install_decoder_group_norm_patch,
    patch_flux2_vae_group_norm,
    restore_flux2_vae_group_norm,
    tpu_group_norm_nd,
)


@pytest.fixture(autouse=True)
def _restore_patch_after_test():
    restore_flux2_vae_group_norm()
    yield
    restore_flux2_vae_group_norm()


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


def _install_call_counter(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    calls = [0]
    orig_fn = gn_mod.tpu_group_norm_nd

    def _counted(*args, **kwargs):
        calls[0] += 1
        return orig_fn(*args, **kwargs)

    monkeypatch.setattr(gn_mod, "tpu_group_norm_nd", _counted)
    return calls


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


def test_guards_fallback_to_original_forward(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _install_call_counter(monkeypatch)

    # 1. CPU tensor with require_tpu=True falls back to original forward.
    gn_tpu_only = torch.nn.GroupNorm(4, 16, eps=1e-6)
    orig_called = [0]
    raw_forward = gn_tpu_only.forward

    def _spy_forward(x: torch.Tensor) -> torch.Tensor:
        orig_called[0] += 1
        return raw_forward(x)

    gn_tpu_only.forward = _spy_forward
    container = torch.nn.Sequential(gn_tpu_only)
    assert install_decoder_group_norm_patch(container, require_tpu=True) == 1
    with torch.no_grad():
        x_cpu = torch.randn(1, 16, 4, 4)
        out = gn_tpu_only(x_cpu)
    assert calls[0] == 0
    assert orig_called[0] == 1
    torch.testing.assert_close(
        out, F.group_norm(x_cpu, 4, gn_tpu_only.weight, gn_tpu_only.bias, 1e-6)
    )

    # Restore puts custom instance forward back intact.
    restore_flux2_vae_group_norm()
    assert gn_tpu_only.__dict__.get("forward") is _spy_forward
    assert getattr(container, _DECODER_GN_PATCHED, False) is False

    # 2. float64, ndim < 3, numel == 0, bad channels fall back even with
    # require_tpu=False.
    gn = torch.nn.GroupNorm(4, 16, eps=1e-6)
    container2 = torch.nn.Sequential(gn)
    assert install_decoder_group_norm_patch(container2, require_tpu=False) == 1

    with torch.no_grad():
        gn_f64 = torch.nn.GroupNorm(4, 16, eps=1e-6).double()
        install_decoder_group_norm_patch(torch.nn.Sequential(gn_f64), require_tpu=False)
        out_f64 = gn_f64(torch.randn(1, 16, 4, 4, dtype=torch.float64))
        assert out_f64.dtype == torch.float64
        assert calls[0] == 0

        out_2d = gn(torch.randn(2, 16))
        assert out_2d.shape == (2, 16)
        assert calls[0] == 0

        out_empty = gn(torch.empty(1, 16, 0, 4))
        assert out_empty.shape == (1, 16, 0, 4)
        assert calls[0] == 0

        with pytest.raises(RuntimeError):
            gn(torch.randn(1, 12, 4, 4))
        assert calls[0] == 0

        gn_bad_groups = torch.nn.GroupNorm(4, 16, eps=1e-6)
        install_decoder_group_norm_patch(
            torch.nn.Sequential(gn_bad_groups), require_tpu=False
        )
        gn_bad_groups.num_groups = 3
        with pytest.raises(RuntimeError):
            gn_bad_groups(torch.randn(1, 16, 4, 4))
        assert calls[0] == 0

        # Confirm patched path DOES run on a valid 4-D no_grad tensor.
        gn(torch.randn(1, 16, 4, 4))
        assert calls[0] == 1

    # 3. Autograd enabled with requires_grad=True on input, weight, or bias
    # falls back to original forward and supports backward().
    gn_grad = torch.nn.GroupNorm(4, 16, eps=1e-6)
    install_decoder_group_norm_patch(torch.nn.Sequential(gn_grad), require_tpu=False)

    # Weight/bias require grad by default.
    x_nograd = torch.randn(1, 16, 4, 4)
    out_wgrad = gn_grad(x_nograd)
    assert calls[0] == 1
    out_wgrad.sum().backward()
    assert gn_grad.weight.grad is not None
    assert gn_grad.bias.grad is not None

    # Only bias requires grad.
    gn_grad.weight.requires_grad_(False)
    gn_grad.bias.grad = None
    out_bgrad = gn_grad(x_nograd)
    assert calls[0] == 1
    out_bgrad.sum().backward()
    assert gn_grad.bias.grad is not None

    # Only input requires grad.
    gn_grad.bias.requires_grad_(False)
    x_req = torch.randn(1, 16, 4, 4, requires_grad=True)
    out_xgrad = gn_grad(x_req)
    assert calls[0] == 1
    out_xgrad.sum().backward()
    assert x_req.grad is not None

    # Grad enabled, but neither input nor params require grad -> patched runs.
    gn_grad(x_nograd)
    assert calls[0] == 2


def test_patch_idempotency_restore_and_missing_diffusers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    orig_base_decode = AutoencoderKLFlux2.decode

    assert patch_flux2_vae_group_norm() is True
    wrapped_base = AutoencoderKLFlux2.decode
    assert getattr(wrapped_base, _FLUX2_VAE_GN_PATCHED, False) is True

    # Second call is idempotent.
    assert patch_flux2_vae_group_norm() is False
    assert AutoencoderKLFlux2.decode is wrapped_base

    # Restore clears sentinels and puts original method back.
    restore_flux2_vae_group_norm()
    assert AutoencoderKLFlux2.decode is orig_base_decode
    assert getattr(AutoencoderKLFlux2.decode, _FLUX2_VAE_GN_PATCHED, False) is False

    # Re-patching after restore succeeds.
    assert patch_flux2_vae_group_norm() is True
    restore_flux2_vae_group_norm()

    # Missing diffusers does not raise.
    monkeypatch.setitem(
        sys.modules, "diffusers.models.autoencoders.autoencoder_kl_flux2", None
    )
    assert patch_flux2_vae_group_norm() is False
    restore_flux2_vae_group_norm()


def test_preexisting_vae_lazy_patch_isolation_state_dict_and_hooks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch.manual_seed(7)
    # Build instances BEFORE patching (mirrors Flux2KleinPipeline init order).
    flux2_vae = _make_tiny_flux2_vae()
    flux1_vae = _make_tiny_flux1_vae()
    standalone_gn = torch.nn.GroupNorm(4, 16, eps=1e-6).eval()

    decoder_gns = [
        m for m in flux2_vae.decoder.modules() if isinstance(m, torch.nn.GroupNorm)
    ]
    encoder_gns = [
        m for m in flux2_vae.encoder.modules() if isinstance(m, torch.nn.GroupNorm)
    ]
    expected_gn_count = len(decoder_gns)
    assert expected_gn_count > 0
    assert len(encoder_gns) > 0

    orig_state_keys = list(flux2_vae.state_dict().keys())
    z = torch.randn(1, 4, 8, 8)
    img = torch.randn(1, 3, 16, 16)

    with torch.no_grad():
        ref_out = flux2_vae.decode(z, return_dict=False)[0]

    # Apply the production patch and monkeypatch device guard to exercise TPU
    # branch on CPU while proving every decoder GroupNorm runs patched math.
    assert patch_flux2_vae_group_norm() is True
    monkeypatch.setattr(gn_mod, "_is_tpu_tensor", lambda _t: True)
    calls = _install_call_counter(monkeypatch)

    # Lazy installation: decoder is not yet patched before first decode.
    assert getattr(flux2_vae.decoder, _DECODER_GN_PATCHED, False) is False

    # Register nn.Module forward pre/post hooks and @apply_forward_hook _hf_hook.
    hook_events: list[str] = []
    h_pre = flux2_vae.decoder.conv_norm_out.register_forward_pre_hook(
        lambda _m, _inp: hook_events.append("pre")
    )
    h_post = flux2_vae.decoder.conv_norm_out.register_forward_hook(
        lambda _m, _inp, _out: hook_events.append("post")
    )
    hf_pre_called: list[object] = []
    flux2_vae._hf_hook = SimpleNamespace(
        pre_forward=lambda module: hf_pre_called.append(module)
    )

    try:
        with torch.no_grad():
            patched_out = flux2_vae.decode(z, return_dict=False)[0]
    finally:
        h_pre.remove()
        h_post.remove()
        del flux2_vae._hf_hook

    assert calls[0] == expected_gn_count
    assert getattr(flux2_vae.decoder, _DECODER_GN_PATCHED, False) is True
    assert hook_events == ["pre", "post"]
    assert hf_pre_called == [flux2_vae]
    torch.testing.assert_close(patched_out, ref_out, atol=1e-4, rtol=1e-4)

    # State dict keys and module types are completely preserved.
    assert list(flux2_vae.state_dict().keys()) == orig_state_keys
    assert all(isinstance(m, torch.nn.GroupNorm) for m in decoder_gns)
    assert all(getattr(m.forward, _GROUP_NORM_PATCHED, False) for m in decoder_gns)

    # Second decode reuses already-installed forwards and hits all GroupNorms.
    with torch.no_grad():
        _ = flux2_vae.decode(z, return_dict=False)[0]
    assert calls[0] == 2 * expected_gn_count

    # Encoder GroupNorms, FLUX.1 AutoencoderKL, and standalone nn.GroupNorm
    # remain completely untouched.
    assert all(not getattr(m.forward, _GROUP_NORM_PATCHED, False) for m in encoder_gns)
    with torch.no_grad():
        _ = flux2_vae.encode(img)
        _ = flux1_vae.decode(z, return_dict=False)[0]
        _ = standalone_gn(torch.randn(1, 16, 4, 4))
    assert calls[0] == 2 * expected_gn_count
    assert getattr(flux1_vae.decoder, _DECODER_GN_PATCHED, False) is False

    # Gracefully skips when decoder is None.
    no_decoder_stub = SimpleNamespace(
        decoder=None,
        use_slicing=False,
        _decode=lambda t: SimpleNamespace(sample=t),
    )
    stub_out = AutoencoderKLFlux2.decode(no_decoder_stub, z, return_dict=False)[0]
    assert stub_out is z

    # Restore also cleans up instance-level GroupNorm forwards and decoder flag.
    restore_flux2_vae_group_norm()
    assert getattr(flux2_vae.decoder, _DECODER_GN_PATCHED, False) is False
    assert all("forward" not in m.__dict__ for m in decoder_gns)
    assert all(not getattr(m.forward, _GROUP_NORM_PATCHED, False) for m in decoder_gns)
    with torch.no_grad():
        _ = flux2_vae.decode(z, return_dict=False)[0]
    assert calls[0] == 2 * expected_gn_count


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
    num_decoder_gns = sum(
        1 for m in vae.decoder.modules() if isinstance(m, torch.nn.GroupNorm)
    )
    assert num_decoder_gns == 30

    z = torch.randn(
        (1, 32, 8, 8),
        generator=torch.Generator().manual_seed(42),
        dtype=torch.bfloat16,
    ).to(memory_format=torch.channels_last)
    with torch.no_grad():
        ref = vae.decode(z, return_dict=False)[0]

    assert patch_flux2_vae_group_norm(require_tpu=False) is True
    calls = _install_call_counter(monkeypatch)
    with torch.no_grad():
        cand = vae.decode(z, return_dict=False)[0]

    # Prove all 30 decoder GroupNorms ran patched math.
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


def test_apply_omni_model_specific_patches_calls_flux2_gn(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm_omni_torchtpu import patches as patches_mod

    for name in dir(patches_mod):
        if name.startswith("_patch_") or (
            name.startswith("apply_")
            and name
            not in {
                "apply_omni_model_specific_patches",
                "apply_omni_tpu_patches",
            }
        ):
            monkeypatch.setattr(patches_mod, name, lambda: None)

    patches_mod.apply_omni_model_specific_patches.cache_clear()
    try:
        patches_mod.apply_omni_model_specific_patches()
        assert getattr(AutoencoderKLFlux2.decode, _FLUX2_VAE_GN_PATCHED, False) is True
    finally:
        restore_flux2_vae_group_norm()
        patches_mod.apply_omni_model_specific_patches.cache_clear()
