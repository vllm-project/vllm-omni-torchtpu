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
"""TPU runtime patches for vLLM-Omni models.

vLLM-Omni diffusion workers run in separate worker processes spawned by
vLLM-Omni's DiffusionEngine rather than through TPUWorker's worker_init /
model_load lifecycle stages, so OmniTpuPlatform applies the diffusion patches
itself: apply_omni_tpu_patches() when the platform is constructed, and
apply_omni_model_specific_patches() at attention backend selection
(get_diffusion_attn_backend_cls). Patches that must run in the engine process
before startup warmup also run from the vllm_omni.general_plugins entry point
(apply_omni_general_plugin_patches).

Patches for autoregressive stages served by TPUARWorker live in one submodule
per model of this package and are applied from TPUARModelRunner.load_model()
until Omni patches are unified with patch_registry.py (tracked in #1862); see
qwen3omni_thinker.py.
"""

from functools import cache as run_once
from typing import Any

import torch
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)


@run_once
def _optimization_barrier_op() -> Any:
    from vllm_torchtpu.layers.adapter.custom_ops.optimization_barrier_op import (
        optimization_barrier_op,
    )

    return optimization_barrier_op()


@run_once
def apply_omni_tpu_patches() -> None:
    """Extend the async output timeout for TPU compilation and execution."""

    # -------------------------------------------------------------------------
    # Upstream torch_tpu Root Cause Tracking:
    # 1. Lazy execution attributes failure to sync point: In PyTorch/XLA
    #    and torch_tpu, forward passes are queued lazily in the computation
    #    graph. diffusion_worker emits COMPUTE_DONE prematurely before the TPU
    #    hardware finishes execution. When the async output background loop
    #    triggers host synchronization (.cpu()), it blocks on multi-step diffusion
    #    graph execution and initial compilation.
    # 2. Recompilation storms & JIT compile latency: Initial JIT/AOT
    #    compilation and weight distribution for large diffusion models (e.g.
    #    Wan 14B) take >600s, exceeding vLLM-Omni's default 600s timeout.
    #
    # REMOVAL / FIX CONDITION:
    # This patch can be removed/reduced once:
    # 1. OmniTpuPlatform.record_device_event() implements hardware
    #    synchronization (torch.accelerator.synchronize()) to ensure execution
    #    completes before COMPUTE_DONE.
    # 2. AOT compilation caching stabilizes startup compile times.
    # -------------------------------------------------------------------------
    import os

    os.environ.setdefault("VLLM_OMNI_ASYNC_OUTPUT_TIMEOUT", "1800.0")
    logger.info("Applied TPU patch: extended VLLM_OMNI_ASYNC_OUTPUT_TIMEOUT to 1800s.")
    _register_hy_nomas_hooks()
    _register_flux3_hooks()
    _register_pan2_hooks()
    from vllm_omni_torchtpu.minimax_h3 import (
        patch_minimax_h3_checkpoint_modular,
        patch_video_vae_device_module,
        patch_video_vae_tile_gather,
    )
    from vllm_omni_torchtpu.quantization import register_omni_tpu_quantization

    register_omni_tpu_quantization()
    _register_open_h3_regenerate_hooks()
    patch_minimax_h3_checkpoint_modular(import_if_missing=False)
    if patch_video_vae_tile_gather(import_if_missing=False):
        patch_video_vae_device_module()
    _register_minimax_h3_image_hooks()


@run_once
def apply_omni_model_specific_patches() -> None:
    """Apply model-specific runtime patches."""
    _patch_diffusion_ipc_cpu_pack()
    _patch_qwen_image_rope_txt_freqs_clone()
    _patch_wan_pair_swap_rope()
    _patch_wan_ffn_gelu_fence()
    _patch_diffusion_worker_d2h_stream()
    _patch_diffusion_startup_warmup_sync()
    _patch_ltx2_split_rope()
    _patch_wan_fused_qk_norm_rope()
    _patch_wan_fresh_timestep()
    _patch_sdpa_fallback_dispatch()
    _patch_ltx2_vocoder_cpu_init()
    from vllm_omni_torchtpu.minimax_h3 import apply_minimax_h3_patches

    apply_minimax_h3_patches()


def apply_omni_general_plugin_patches() -> None:
    """Apply the patches that must be in place before a diffusion engine starts.

    Run from the vllm_omni.general_plugins entry point in every vLLM-Omni
    process (see register_omni_general_plugins). Each patch is idempotent, and
    apply_omni_model_specific_patches() applies them again.
    """
    _patch_diffusion_startup_warmup_sync()
    _register_hy_nomas_hooks()
    _register_flux3_hooks()
    _register_pan2_hooks()
    _register_open_h3_regenerate_hooks()
    _register_minimax_h3_image_hooks()


def _patch_diffusion_ipc_cpu_pack() -> None:
    # -------------------------------------------------------------------------
    # Upstream torch_tpu Root Cause Tracking:
    # 1. Pickling a device tensor aborts process: In torch_tpu, calling
    #    pickle.dumps on a device tensor hits
    #    ABSL_CHECK(tensor.storage().allocator() == nullptr) in
    #    csrc/eager/tensor_to_buffer.cc:260-261, terminating the worker process
    #    with SIGABRT (exit code 134) with no Python traceback.
    # 2. libtpu per-process lockfile prevents cross-process init:
    #    Holding TPU tensors across process boundaries causes the CPU-only
    #    orchestrator process to trigger PJRT backend initialization during
    #    unpickling, colliding with the worker on /tmp/libtpu_lockfile.
    #
    # REMOVAL / FIX CONDITION:
    # This patch can be removed once torch_tpu supports safe inter-process tensor
    # serialization / proxy unpickling without triggering PJRT initialization
    # in host processes that do not own TPU hardware.
    # -------------------------------------------------------------------------
    from vllm_omni.diffusion import ipc

    orig_pack_tensor = ipc._pack_tensor_if_large

    def _safe_pack_tensor_if_large(val: torch.Tensor, *args: Any, **kwargs: Any) -> Any:
        return orig_pack_tensor(val.cpu(), *args, **kwargs)

    ipc._pack_tensor_if_large = _safe_pack_tensor_if_large
    logger.info("Applied TPU patch: safe CPU serialization for diffusion IPC tensors.")


def _patch_qwen_image_rope_txt_freqs_clone() -> None:
    # -------------------------------------------------------------------------
    # TODO: Remove this patch once torch_tpu supports torch.real/torch.imag
    # inside torch.inference_mode() on a complex tensor created outside it.
    #
    # Qwen-Image RoPE modules return txt_freqs as a slice of pos_freqs, which
    # is created outside inference mode. The attention blocks take
    # torch.real/torch.imag of that slice inside inference mode, which fails
    # on TPU with "RuntimeError: Cannot set version_counter for inference
    # tensor". vid_freqs comes from torch.cat inside inference mode and is not
    # affected. Cloning txt_freqs once per transformer forward gives the
    # attention blocks an inference tensor of the same values.
    # -------------------------------------------------------------------------
    from vllm_omni.diffusion.models.qwen_image import qwen_image_transformer

    for rope_cls in (
        qwen_image_transformer.QwenEmbedRope,
        qwen_image_transformer.QwenEmbedLayer3DRope,
    ):
        rope_cls.forward = _clone_txt_freqs(rope_cls.forward)
    logger.info("Applied TPU patch: Qwen-Image RoPE txt_freqs clone.")


def _clone_txt_freqs(forward: Any) -> Any:
    def _forward(self: Any, *args: Any, **kwargs: Any):
        vid_freqs, txt_freqs = forward(self, *args, **kwargs)
        return vid_freqs, txt_freqs.clone()

    return _forward


def _patch_wan_pair_swap_rope() -> None:
    # -------------------------------------------------------------------------
    # TODO: Remove this patch once torch_tpu lowers size-2 minor unflatten/stack
    # without relayouts. vLLM-Omni's CustomOp.register_oot (0.33) is not used
    # because its registry is keyed by exact class: RotaryEmbeddingWanS2V would
    # need its own registration, while this class patch covers it through
    # super().forward.
    #
    # RotaryEmbeddingWan.forward_native (the CustomOp path non-CUDA platforms
    # take) rotates interleaved pairs via unflatten(-1, (-1, 2)) / stack(-1).
    # torch_tpu lowers the size-2 minor dimension to sequence-minor layouts
    # plus strided relayout copies around every q/k rotation, costing ~7 ms
    # per Wan2.2-A14B layer at 480p on v7x (~9% of the layer).
    # The replacement computes the same rotation on the (..., head_dim)
    # layout with an exact signed pair-swap matmul (see omni/rope.py). It is
    # installed on the class because CustomOp binds _forward_method at init
    # and the rotary op is constructed before the attention layer that
    # triggers these patches.
    #
    # Complex sliced views crash on TPU under inference mode, which rules
    # out the complex-number RoPE form.
    # -------------------------------------------------------------------------
    from vllm_omni.diffusion.layers.rope import RotaryEmbeddingWan

    from vllm_omni_torchtpu.rope import rotary_embedding_wan_forward

    RotaryEmbeddingWan.forward = rotary_embedding_wan_forward
    logger.info("Applied TPU patch: pair-swap matmul RotaryEmbeddingWan.")


def _patch_wan_ffn_gelu_fence() -> None:
    # -------------------------------------------------------------------------
    # TODO: Remove this patch once XLA stops duplicating the elementwise producer
    # into the matmul operand fusion here, or torch_tpu exposes a fusion fence.
    #
    # XLA fuses the Wan FFN up-projection's bias add and tanh-GELU into the
    # operand fusion of the down-projection matmul, so the GELU of the
    # (tokens, 13824) activation is recomputed for every output tile of the
    # down-projection instead of once. torch_tpu has no way to stop a
    # producer fusion. An XLA optimization barrier on the GELU output (an
    # identity that fusion passes cannot see through) makes XLA materialize
    # it once, in bf16, which is also the value eager PyTorch produces.
    # Measured on v7x, Wan2.2-I2V-A14B: 72.72 -> 71.39 ms per block at
    # 32,760 tokens on one core; 0.939 -> 0.927 s/step end to end at
    # 480x832x81 on 8 cores (CFG 2 x Ulysses 4).
    # -------------------------------------------------------------------------
    from vllm_omni.diffusion.models.wan2_2.wan2_2_transformer import (
        ColumnParallelGELU,
    )

    orig_forward = getattr(
        ColumnParallelGELU, "_tpu_orig_forward", ColumnParallelGELU.forward
    )
    ColumnParallelGELU._tpu_orig_forward = orig_forward

    def _fenced_gelu_forward(self: Any, x: torch.Tensor) -> torch.Tensor:
        return _optimization_barrier_op()(orig_forward(self, x))

    ColumnParallelGELU.forward = _fenced_gelu_forward
    logger.info("Applied TPU patch: fusion fence after Wan FFN GELU.")


_D2H_STREAM_PATCHED = "_tpu_d2h_stream_patched"


def _patch_diffusion_worker_d2h_stream() -> None:
    # -------------------------------------------------------------------------
    # TODO: Remove once vLLM-Omni creates the D2H stream of
    # WorkerProc._async_output_loop (vllm_omni/diffusion/worker/diffusion_worker.py)
    # on the current device index instead of
    # torch.device(torch.accelerator.current_accelerator().type, self.gpu_id).
    #
    # Problem: WorkerProc._async_output_loop creates its D2H stream on device
    #   index self.gpu_id. On TPU, OmniTpuPlatform.set_device selects device
    #   index 0 in every worker process, so a worker with gpu_id >= 1 asks for
    #   a stream on a device index that its process did not select.
    # Fix: run the loop with a proxy as self whose gpu_id is the current
    #   device index; other attribute reads and writes go to the worker.
    # Effect: the output thread of a worker with gpu_id >= 1 gets its stream
    #   instead of failing at startup.
    # Scope: the proxy is live for the whole output-thread lifetime, not only
    #   while the stream is created. Only attribute reads/writes are
    #   forwarded, so identity/type checks on self inside the loop would see
    #   the proxy (the upstream loop does none).
    # -------------------------------------------------------------------------
    from vllm_omni.diffusion.worker.diffusion_worker import WorkerProc

    orig_async_output_loop = WorkerProc._async_output_loop
    if getattr(orig_async_output_loop, _D2H_STREAM_PATCHED, False):
        return

    def _tpu_async_output_loop(self: Any) -> None:
        orig_async_output_loop(_CurrentDeviceWorkerProxy(self))

    setattr(_tpu_async_output_loop, _D2H_STREAM_PATCHED, True)
    WorkerProc._async_output_loop = _tpu_async_output_loop
    logger.info("Applied TPU patch: diffusion D2H stream on the current device.")


class _CurrentDeviceWorkerProxy:
    """Forward attribute access to a worker, reporting the current device as
    ``gpu_id``."""

    def __init__(self, worker: Any) -> None:
        object.__setattr__(self, "_worker", worker)

    def __getattr__(self, name: str) -> Any:
        if name == "gpu_id":
            return torch.accelerator.current_device_index()
        return getattr(self._worker, name)

    def __setattr__(self, name: str, value: Any) -> None:
        setattr(self._worker, name, value)


_WARMUP_SYNC_PATCHED = "_tpu_warmup_sync_patched"


# TODO(vllm-omni#9462): Remove once vLLM-Omni synchronizes the device at the
# end of its startup warmup (e.g.
# self.executor.collective_rpc("synchronize_device") in _dummy_run).
def _patch_diffusion_startup_warmup_sync() -> None:
    """Synchronize every worker's device after vLLM-Omni's diffusion startup warmup.

    Root cause: ``DiffusionEngine._dummy_run`` (startup warmup) drops its output
    without a host sync. Under torch_tpu DEFER_AND_FUSE the warmup's tail ops
    (VAE decode) stay pending in torch_tpu's process-global deferred-op queue and
    are materialized together with the first real request, which then gets cut
    into different fused programs than later identical requests (those start
    from an empty queue because the previous output's ``.cpu()`` flushed it).
    The first request after startup therefore differs numerically from later
    same-seed requests.

    The sync goes through ``DiffusionEngine.collective_rpc``, so it reaches the
    workers of both the uniproc and the mp executor. The patch is installed
    from the vllm_omni.general_plugins entry point, which runs in the process
    that builds the engine.
    """
    from vllm_omni.diffusion.diffusion_engine import DiffusionEngine

    orig_run_startup_warmup = DiffusionEngine.run_startup_warmup
    if getattr(orig_run_startup_warmup, _WARMUP_SYNC_PATCHED, False):
        return

    def _synced_run_startup_warmup(self: Any, *args: Any, **kwargs: Any) -> Any:
        result = orig_run_startup_warmup(self, *args, **kwargs)
        self.collective_rpc("synchronize_device")
        return result

    setattr(_synced_run_startup_warmup, _WARMUP_SYNC_PATCHED, True)
    DiffusionEngine.run_startup_warmup = _synced_run_startup_warmup
    logger.info("Applied TPU patch: device sync after diffusion startup warmup.")


def _patch_wan_fused_qk_norm_rope() -> None:
    # -------------------------------------------------------------------------
    # TODO: Remove this patch once XLA fuses the q/k RMSNorm and RoPE into one
    # pass at HBM bandwidth, or vLLM-Omni's CustomOp gains an out-of-tree dispatch
    # hook for a fused q/k norm + RoPE op.
    #
    # WanSelfAttention normalizes q and k (RMSNorm over all heads) and then
    # rotates them. XLA splits this into a row-reduction fusion for the norm
    # statistics, an apply fusion and the RoPE fusion, each streaming the
    # (tokens, 5120) q and k through HBM; the row reduction also runs well
    # below HBM bandwidth. Together ~0.78 ms per block at 8190 tokens per
    # core on v7x. A Pallas kernel that reads q and k once and writes them
    # once takes 0.23 ms and is closer to an f64 reference (single rounding).
    # -------------------------------------------------------------------------
    from vllm_omni.diffusion.models.wan2_2.wan2_2_transformer import (
        WanSelfAttention,
    )

    from vllm_omni_torchtpu.rope import (
        can_fuse_qk_norm_rope,
        wan_self_attention_fused,
    )

    if hasattr(WanSelfAttention, "_tpu_orig_forward"):
        return
    WanSelfAttention._tpu_orig_forward = WanSelfAttention.forward

    def _fused_self_attention_forward(
        self: Any,
        hidden_states: torch.Tensor,
        rotary_emb: Any = None,
        attn_metadata: Any = None,
    ) -> torch.Tensor:
        if not can_fuse_qk_norm_rope(self, hidden_states, rotary_emb):
            return WanSelfAttention._tpu_orig_forward(
                self, hidden_states, rotary_emb, attn_metadata
            )
        return wan_self_attention_fused(self, hidden_states, rotary_emb, attn_metadata)

    WanSelfAttention.forward = _fused_self_attention_forward
    logger.info("Applied TPU patch: fused q/k RMSNorm + RoPE for Wan attention.")


def _patch_wan_fresh_timestep() -> None:
    # Wan: give the transformer its own copy of the timestep.
    #
    # Problem: Wan pipelines pass `t.expand(batch)`, a view into
    #   scheduler.timesteps. torch_tpu bakes a view's offset into every graph
    #   that reads it, so the transformer recompiles at every denoising step.
    # Fix: clone the timestep on entry and flush the clone right away, so only
    #   a tiny copy graph sees the view.
    # Effect (v7x, 480x832x81, 8 cores): first 12-step request 53.0 s -> 26.9 s
    #   (warm: 15.3 s); output is bit-identical.
    # Scope: WanTransformer3DModel (T2V, I2V, TI2V, both A14B experts),
    #   WanVACETransformer3DModel (overrides forward) and
    #   WanS2VTransformer3DModel (separate class). The numbers above are T2V;
    #   the VACE and S2V classes are covered but not measured on TPU.
    # TODO: remove once torch_tpu passes view offsets as runtime inputs.
    from vllm_omni.diffusion.models.wan2_2.wan2_2_s2v_transformer import (
        WanS2VTransformer3DModel,
    )
    from vllm_omni.diffusion.models.wan2_2.wan2_2_transformer import (
        WanTransformer3DModel,
    )
    from vllm_omni.diffusion.models.wan2_2.wan2_2_vace_transformer import (
        WanVACETransformer3DModel,
    )

    for cls in (
        WanTransformer3DModel,
        WanVACETransformer3DModel,
        WanS2VTransformer3DModel,
    ):
        _wrap_fresh_timestep(cls)
    logger.info(
        "Applied TPU patch: fresh timestep buffer for WanTransformer3DModel, "
        "WanVACETransformer3DModel and WanS2VTransformer3DModel."
    )


_FRESH_TIMESTEP_PATCHED = "_tpu_fresh_timestep_patched"


def _wrap_fresh_timestep(cls: type) -> None:
    # The flag lives on the forward function, not the class:
    # WanVACETransformer3DModel subclasses WanTransformer3DModel but has its
    # own forward, which still needs the wrapper.
    if getattr(cls.forward, _FRESH_TIMESTEP_PATCHED, False):
        return
    forward = cls.forward

    def _fresh_timestep_forward(
        self: Any, hidden_states: Any, timestep: Any, *args: Any, **kwargs: Any
    ) -> Any:
        if isinstance(timestep, torch.Tensor):
            from vllm_torchtpu.utils import synchronize_tensors

            timestep = timestep.clone()
            synchronize_tensors(timestep, wait=False)
        return forward(self, hidden_states, timestep, *args, **kwargs)

    setattr(_fresh_timestep_forward, _FRESH_TIMESTEP_PATCHED, True)
    cls.forward = _fresh_timestep_forward


_SDPA_FALLBACK_PATCHED = "_tpu_sdpa_fallback_patched"


def _patch_sdpa_fallback_dispatch() -> None:
    # -------------------------------------------------------------------------
    # TODO: Remove once vLLM-Omni's AttentionImpl.forward dispatches
    # out-of-tree platforms instead of raising NotImplementedError.
    #
    # Problem: Attention builds `sdpa_fallback` from vLLM-Omni's SDPAImpl,
    #   whatever the selected backend. AttentionImpl.forward picks
    #   forward_cuda/_npu/... from the platform and raises NotImplementedError
    #   on TPU, so every sdpa_fallback call fails there.
    # Fix: SDPAImpl.forward is replaced by TpuSDPAImpl.forward, which runs
    #   SDPAImpl._forward_impl with broadcast key masks, as forward_cuda does.
    # Effect: sdpa_fallback calls run on TPU instead of raising
    #   NotImplementedError. LTX-2's _LTX2ParallelAttention sends masked calls
    #   to sdpa_fallback: with sequence parallelism the audio latents are
    #   padded to a multiple of the SP size, so audio self-attention and
    #   audio-to-video cross-attention carry a key-padding mask. SANA-Video,
    #   LingBot-Video and SenseNova-U1 also call sdpa_fallback.
    # -------------------------------------------------------------------------
    from vllm_omni.diffusion.attention.backends.sdpa import SDPAImpl

    from vllm_omni_torchtpu.attention import TpuSDPAImpl

    if getattr(SDPAImpl.forward, _SDPA_FALLBACK_PATCHED, False):
        return
    # The flag lands on TpuSDPAImpl.forward, the function shared by both classes.
    setattr(TpuSDPAImpl.forward, _SDPA_FALLBACK_PATCHED, True)
    SDPAImpl.forward = TpuSDPAImpl.forward
    logger.info("Applied TPU patch: SDPAImpl.forward routes to TpuSDPAImpl.")


_VOCODER_CPU_INIT_PATCHED = "_tpu_vocoder_cpu_init_patched"


def _patch_ltx2_vocoder_cpu_init() -> None:
    # -------------------------------------------------------------------------
    # TODO: Remove once torch_tpu implements kaiser_window and sinc, or
    # vLLM-Omni builds the vocoder and runs
    # ltx2_runtime._restore_ltx_bwe_resampler_filter on CPU.
    #
    # Problem: DiffusersPipelineLoader._init_from_load_format constructs the
    #   pipeline under a `with torch.device("tpu:N"):` context. LTX-2.3 and
    #   LTX-2.5 use Diffusers LTX2VocoderWithBWE (`act_fn="snakebeta"`,
    #   `antialias=True`), whose __init__ builds AntiAliasAct1d -> UpSample1d
    #   -> kaiser_sinc_filter1d and calls torch.kaiser_window(...) on the
    #   active default device before weights are loaded, failing on TPU with
    #   `DispatchStub: missing kernel for tpu`. At decode,
    #   ltx2_runtime._restore_ltx_bwe_resampler_filter rebuilds the BWE
    #   resampler's FP32 Hann filter with torch.sinc on the filter's device,
    #   failing on TPU with `operator 'aten::sinc.out' is not implemented`.
    # Fix: Constructing the vocoder on CPU (matching text_encoder and
    #   latent_upsampler in ltx2_components.py) builds the filter buffers on
    #   the host before _place_aux_components moves the module to
    #   pipeline.device. The restore helper runs upstream's rebuild on a CPU
    #   stand-in filter and moves the result to the filter's device, so later
    #   decodes hit upstream's identity check and skip the rebuild.
    # Effect: LTX-2.3 loads and decodes on TPU.
    # -------------------------------------------------------------------------
    from vllm_omni.diffusion.models.ltx2 import ltx2_components, ltx2_runtime

    _wrap_ltx2_bwe_filter_restore(ltx2_runtime)
    if getattr(ltx2_components._load_component, _VOCODER_CPU_INIT_PATCHED, False):
        return
    orig_load_component = ltx2_components._load_component

    def _cpu_vocoder_load_component(
        component_cls: Any,
        model: str,
        subfolder: str,
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        if subfolder == "vocoder":
            with torch.device("cpu"):
                return orig_load_component(
                    component_cls, model, subfolder, *args, **kwargs
                )
        return orig_load_component(component_cls, model, subfolder, *args, **kwargs)

    setattr(_cpu_vocoder_load_component, _VOCODER_CPU_INIT_PATCHED, True)
    ltx2_components._load_component = _cpu_vocoder_load_component
    logger.info("Applied TPU patch: CPU-context init for LTX-2 vocoder.")


_BWE_FILTER_CPU_RESTORE_PATCHED = "_tpu_bwe_filter_cpu_restore_patched"


def _wrap_ltx2_bwe_filter_restore(ltx2_runtime: Any) -> None:
    # _run_ltx_vocoder resolves the helper as an ltx2_runtime global at call
    # time, so replacing the module attribute covers every caller.
    restore = ltx2_runtime._restore_ltx_bwe_resampler_filter
    if getattr(restore, _BWE_FILTER_CPU_RESTORE_PATCHED, False):
        return

    def _cpu_restore_ltx_bwe_resampler_filter(vocoder: Any) -> None:
        resampler: Any = getattr(vocoder, "resampler", None)
        current: Any = getattr(resampler, "filter", None)
        previous = getattr(resampler, "_ltx_restored_filter", None)
        if (
            not isinstance(current, torch.Tensor)
            or current.device.type == "cpu"
            or current is previous
        ):
            return restore(vocoder)
        # Upstream reads only the filter's device, never its values.
        resampler.filter = torch.empty_like(current, device="cpu")
        try:
            restore(vocoder)
        finally:
            rebuilt: Any = getattr(resampler, "_ltx_restored_filter", None)
            if rebuilt is previous or resampler.filter is not rebuilt:
                resampler.filter = current
            else:
                rebuilt = rebuilt.to(current.device)
                resampler.filter = rebuilt
                resampler._ltx_restored_filter = rebuilt

    setattr(
        _cpu_restore_ltx_bwe_resampler_filter, _BWE_FILTER_CPU_RESTORE_PATCHED, True
    )
    ltx2_runtime._restore_ltx_bwe_resampler_filter = (
        _cpu_restore_ltx_bwe_resampler_filter
    )
    logger.info("Applied TPU patch: CPU rebuild of the LTX-2 BWE resampler filter.")


_SPLIT_ROPE_PATCHED = "_tpu_split_rope_patched"


def _patch_ltx2_split_rope() -> None:
    # -------------------------------------------------------------------------
    # TODO: Remove this patch once vLLM-Omni's LTX-2 split RoPE rotates q and
    # k in their (B, T, H * D) layout instead of reshaping them per head.
    #
    # Problem: LTX2AudioVideoRotaryPosEmbed builds split-RoPE tables as
    #   (B, H, T, D/2), so apply_split_rotary_emb transposes every (B, T, H * D)
    #   q and k to (B, H, T, D) and back in each attention layer. The pipeline
    #   passes the same coords tensor at every denoising step, and the rope
    #   modules rebuild the tables each time.
    # Fix: the rope module returns the tables in the layout of q and k,
    #   (B, 1, T, H * D) with the sign of each half folded into sin
    #   (split_rope_natural_tables), and apply_split_rotary_emb rotates them
    #   elementwise. Each rope module keeps the tables of its last split-RoPE
    #   call and returns them while the key matches, until a call with
    #   another key replaces them.
    # Effect: LTX-2 T2V 704x1280x121, 40 steps, on TPU v7x: 0.770 -> 0.482
    #   s/step (-37%).
    # Scope:
    #   - T stays at dim 2, where the split-RoPE sequence-parallel (SP) plan
    #     shards the tables.
    #   - TP: _slice_rope_for_tp slices 4-D tables by heads on dim 1 and so
    #     passes these (B, 1, T, H * D) tables through whole; the rotation
    #     takes the lanes of the local heads.
    #   - Cache key: the storage of coords (its data pointer; Tensor.is_set_to
    #     is not implemented for TPU), the layout of coords on it (storage
    #     offset, shape, stride), its dtype, device and version counter, and
    #     the device and out_dtype arguments. Fresh views with the same layout,
    #     such as the cross-attention ropes' coords[:, 0:1, :] each step, hit
    #     in and out of inference mode. The cache holds the coords view, which
    #     keeps the storage alive, so its address is not reused while cached.
    #     Inference tensors have no version counter, so in-place edits of
    #     coords in inference mode are not seen (vLLM-Omni does not edit
    #     coords after building them).
    #   - Interleaved RoPE and (B, H, T, D/2) tables use the original
    #     functions.
    #   - synchronize_tensors materializes the cached tables once.
    # -------------------------------------------------------------------------
    from vllm_omni.diffusion.models.ltx2 import ltx2_transformer
    from vllm_torchtpu.utils import synchronize_tensors

    from vllm_omni_torchtpu.rope import (
        apply_split_rotary_half_swap,
        split_rope_natural_tables,
    )

    rope_cls = ltx2_transformer.LTX2AudioVideoRotaryPosEmbed
    if getattr(rope_cls.forward, _SPLIT_ROPE_PATCHED, False):
        return
    orig_rope_forward = rope_cls.forward
    orig_apply_split_rotary_emb = ltx2_transformer.apply_split_rotary_emb

    def _cached_rope_forward(
        self: Any,
        coords: torch.Tensor,
        device: str | torch.device | None = None,
        out_dtype: torch.dtype | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.rope_type != "split":
            return orig_rope_forward(self, coords, device, out_dtype)
        storage = coords.untyped_storage().data_ptr()
        version = None if coords.is_inference() else coords._version
        key = (
            version,
            coords.storage_offset(),
            tuple(coords.shape),
            coords.stride(),
            coords.dtype,
            coords.device,
            device,
            out_dtype,
        )
        cached = getattr(self, "_tpu_split_rope_cache", None)
        if (
            cached is not None
            and storage != 0
            and cached[0].untyped_storage().data_ptr() == storage
            and cached[1] == key
        ):
            return cached[2]
        tables = orig_rope_forward(self, coords, device, out_dtype)
        if tables[0].ndim != 4:
            return tables
        tables = split_rope_natural_tables(*tables)
        synchronize_tensors(list(tables), wait=False)
        self._tpu_split_rope_cache = (coords, key, tables)
        return tables

    def _apply_split_rotary_emb(
        x: torch.Tensor,
        freqs: tuple[torch.Tensor, torch.Tensor],
        *,
        head_dim: int,
    ) -> torch.Tensor:
        cos, sin = freqs
        if cos.ndim != 4 or cos.shape[1] != 1 or cos.shape[-1] == head_dim // 2:
            return orig_apply_split_rotary_emb(x, freqs, head_dim=head_dim)
        width = x.shape[-1]
        if cos.shape[-1] != width:
            tp_size = ltx2_transformer.get_tensor_model_parallel_world_size()
            if cos.shape[-1] != width * tp_size:
                raise ValueError(
                    f"LTX-2 split RoPE tables of width {cos.shape[-1]} do not "
                    f"match q/k of width {width} on {tp_size} tensor-parallel "
                    "ranks; the tables must cover all heads of all ranks."
                )
            start = ltx2_transformer.get_tensor_model_parallel_rank() * width
            cos = cos[..., start : start + width]
            sin = sin[..., start : start + width]
        return apply_split_rotary_half_swap(x, cos, sin, head_dim)

    setattr(_cached_rope_forward, _SPLIT_ROPE_PATCHED, True)
    rope_cls.forward = _cached_rope_forward
    ltx2_transformer.apply_split_rotary_emb = _apply_split_rotary_emb
    logger.info("Applied TPU patch: cached LTX-2 split RoPE on the q/k layout.")


class _PostImportLoader:
    def __init__(self, orig_loader: Any, finder: Any, fullname: str) -> None:
        self._orig = orig_loader
        self._finder = finder
        self._fullname = fullname

    def create_module(self, spec: Any) -> Any:
        cm = getattr(self._orig, "create_module", None)
        return cm(spec) if cm is not None else None

    def exec_module(self, module: Any) -> None:
        module.__loader__ = self._orig
        if module.__spec__ is not None:
            module.__spec__.loader = self._orig
        self._orig.exec_module(module)
        self._finder._run_hooks(self._fullname, module)

    def __getattr__(self, attr: str) -> Any:
        return getattr(self._orig, attr)


class _OmniPostImportFinder:
    """Run module patch callbacks immediately after target module execution."""

    def __init__(self) -> None:
        self.hooks: dict[str, list[Any]] = {}
        self._applied: set[tuple[str, int]] = set()
        self._active: set[str] = set()

    def register(self, fullname: str, hook: Any) -> None:
        import sys

        self.hooks.setdefault(fullname, []).append(hook)
        mod = sys.modules.get(fullname)
        spec = getattr(mod, "__spec__", None) if mod is not None else None
        if mod is not None and not getattr(spec, "_initializing", False):
            self._run_hooks(fullname, mod)

    def _run_hooks(self, fullname: str, mod: Any) -> None:
        for hook in list(self.hooks.get(fullname, ())):
            key = (fullname, id(hook))
            if key not in self._applied:
                self._applied.add(key)
                hook(mod)

    def find_spec(self, fullname: str, path: Any, target: Any = None) -> Any:
        import sys

        if fullname not in self.hooks or fullname in self._active:
            return None
        self._active.add(fullname)
        try:
            for finder in sys.meta_path:
                if finder is self:
                    continue
                find = getattr(finder, "find_spec", None)
                if find is None:
                    continue
                spec = find(fullname, path, target)
                if spec is not None and spec.loader is not None:
                    spec.loader = _PostImportLoader(  # type: ignore[assignment]
                        spec.loader, self, fullname
                    )
                    return spec
            return None
        finally:
            self._active.discard(fullname)


@run_once
def _omni_post_import_finder() -> _OmniPostImportFinder:
    import sys

    finder = _OmniPostImportFinder()
    sys.meta_path.insert(0, finder)
    return finder


def _register_post_import_hook(fullname: str, hook: Any) -> None:
    _omni_post_import_finder().register(fullname, hook)


class _TpuTileLayout:
    def __init__(
        self,
        center_h: torch.Tensor,
        tile_h: torch.Tensor,
        center_w: torch.Tensor,
        tile_w: torch.Tensor,
    ) -> None:
        self.center_h = center_h
        self.tile_h = tile_h
        self.center_w = center_w
        self.tile_w = tile_w


class _OneShotCudaDeviceProxy:
    def __init__(self, real_device: torch.device) -> None:
        self._real = real_device
        self._first = True

    @property
    def type(self) -> str:
        if self._first:
            self._first = False
            return "cuda"
        return self._real.type

    def __getattr__(self, name: str) -> Any:
        return getattr(self._real, name)


def _hy_nomas_sdpa_range_forward(
    attn_mod: Any,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    ranges: Any = None,
    query_mask: torch.Tensor | None = None,
    key_mask: torch.Tensor | None = None,
    block_mask: Any = None,
) -> torch.Tensor:
    import numpy as np
    from torch.nn.attention import SDPBackend, sdpa_kernel

    q_t = q.transpose(1, 2)
    k_t = k.transpose(1, 2)
    v_t = v.transpose(1, 2)
    if q_t.shape[1] != k_t.shape[1]:
        rep = q_t.shape[1] // k_t.shape[1]
        k_t = k_t.repeat_interleave(rep, dim=1)
        v_t = v_t.repeat_interleave(rep, dim=1)

    q_len = q.shape[1]
    k_len = k.shape[1]
    chunk = 1024

    if isinstance(block_mask, _TpuTileLayout):
        out_parts = []
        with sdpa_kernel(SDPBackend.MATH):
            for q0 in range(0, q_len, chunk):
                q1 = min(q_len, q0 + chunk)
                mask = (
                    (
                        block_mask.center_h[q0:q1, None] - block_mask.tile_h[None, :]
                    ).abs()
                    <= 1
                ) & (
                    (
                        block_mask.center_w[q0:q1, None] - block_mask.tile_w[None, :]
                    ).abs()
                    <= 1
                )
                has_k = mask.any(dim=-1, keepdim=True)
                safe = (mask | (~has_k)).unsqueeze(0).unsqueeze(0)
                part = torch.nn.functional.scaled_dot_product_attention(
                    q_t[:, :, q0:q1, :],
                    k_t,
                    v_t,
                    attn_mask=safe,
                    scale=attn_mod.softmax_scale,
                )
                out_parts.append(part * has_k.unsqueeze(0).unsqueeze(0).to(part.dtype))
        return torch.cat(out_parts, dim=2).transpose(1, 2).contiguous()

    output = torch.empty_like(q)
    with sdpa_kernel(SDPBackend.MATH):
        for batch in range(q.shape[0]):
            if not q_len or not k_len:
                output[batch].zero_()
                continue
            qr = (
                np.ones(q_len, dtype=bool)
                if query_mask is None
                else query_mask[batch].detach().cpu().numpy()
            )
            kr = (
                np.ones(k_len, dtype=bool)
                if key_mask is None
                else key_mask[batch].detach().cpu().numpy()
            )
            rects = [(0, q_len, 0, k_len)] if ranges is None else ranges[batch]
            rect_np = np.zeros((q_len, k_len), dtype=bool)
            for qs, qe, ks, ke in rects:
                if qs < qe and ks < ke:
                    rect_np[int(qs) : int(qe), int(ks) : int(ke)] = True
            rect_np &= qr[:, None] & kr[None, :]
            full_mask = torch.from_numpy(rect_np).to(device=q.device)
            parts = []
            for q0 in range(0, q_len, chunk):
                q1 = min(q_len, q0 + chunk)
                m = full_mask[q0:q1]
                has_k = m.any(dim=-1, keepdim=True)
                safe = (m | (~has_k)).unsqueeze(0).unsqueeze(0)
                part = torch.nn.functional.scaled_dot_product_attention(
                    q_t[batch : batch + 1, :, q0:q1, :],
                    k_t[batch : batch + 1],
                    v_t[batch : batch + 1],
                    attn_mask=safe,
                    scale=attn_mod.softmax_scale,
                )
                parts.append(part * has_k.unsqueeze(0).unsqueeze(0).to(part.dtype))
            output[batch].copy_(torch.cat(parts, dim=2)[0].transpose(0, 1))
    return output


def _patch_hy_nomas_sdpa_mod(sdpa_mod: Any) -> None:
    from torch.nn.attention import SDPBackend, sdpa_kernel

    orig = sdpa_mod._sdpa_attention
    if getattr(orig, "_tpu_hy_nomas_patched", False):
        return

    def _tpu_sdpa_attention(
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attention_mask: torch.Tensor | None,
        causal: bool,
        scale: float,
    ) -> torch.Tensor:
        if query.device.type == "tpu" and attention_mask is not None:
            with sdpa_kernel(SDPBackend.MATH):
                return orig(query, key, value, attention_mask, causal, scale)
        return orig(query, key, value, attention_mask, causal, scale)

    _tpu_sdpa_attention._tpu_hy_nomas_patched = True  # type: ignore[attr-defined]
    sdpa_mod._sdpa_attention = _tpu_sdpa_attention


def _patch_hy_nomas_pixelumm(mod: Any) -> None:
    orig_layout = mod.local_attention_layout
    if getattr(orig_layout, "_tpu_hy_nomas_patched", False):
        return

    def _tpu_local_attention_layout(
        grid: tuple[int, int, int], tile: int, device: Any
    ) -> Any:
        dev = torch.device(device)
        if dev.type != "tpu":
            return orig_layout(grid, tile, device)
        frames, height, width = grid
        tiles_h, tiles_w = -(-height // tile), -(-width // tile)
        if tiles_h <= 3 and tiles_w <= 3:
            return None
        key = ("tpu", grid, tile, str(dev))
        if key not in mod._LOCAL_LAYOUTS:
            t, h, w = torch.meshgrid(
                *(torch.arange(n, device=dev) for n in grid), indexing="ij"
            )
            tile_h, tile_w = (h // tile).flatten(), (w // tile).flatten()
            order = (
                ((tile_h * tiles_w + tile_w) * frames + t.flatten()) * tile
                + (h % tile).flatten()
            ) * tile
            perm = torch.argsort(order + (w % tile).flatten())
            th_p, tw_p = tile_h[perm], tile_w[perm]
            ch = th_p.clamp(1, max(tiles_h - 2, 1))
            cw = tw_p.clamp(1, max(tiles_w - 2, 1))
            mod._LOCAL_LAYOUTS[key] = (
                perm,
                torch.argsort(perm),
                _TpuTileLayout(ch, th_p, cw, tw_p),
            )
            while len(mod._LOCAL_LAYOUTS) > 32:
                mod._LOCAL_LAYOUTS.popitem(last=False)
        mod._LOCAL_LAYOUTS.move_to_end(key)
        return mod._LOCAL_LAYOUTS[key]

    _tpu_local_attention_layout._tpu_hy_nomas_patched = True  # type: ignore[attr-defined]
    mod.local_attention_layout = _tpu_local_attention_layout


def _patch_hy_nomas_attention(mod: Any) -> None:
    orig_fwd = mod.RangeAttention.forward
    if getattr(orig_fwd, "_tpu_hy_nomas_patched", False):
        return

    def _tpu_range_fwd(
        self: Any,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        ranges: Any = None,
        query_mask: torch.Tensor | None = None,
        key_mask: torch.Tensor | None = None,
        block_mask: Any = None,
    ) -> torch.Tensor:
        if q.device.type != "tpu" and not isinstance(block_mask, _TpuTileLayout):
            return orig_fwd(
                self,
                q,
                k,
                v,
                ranges=ranges,
                query_mask=query_mask,
                key_mask=key_mask,
                block_mask=block_mask,
            )
        return _hy_nomas_sdpa_range_forward(
            self,
            q,
            k,
            v,
            ranges=ranges,
            query_mask=query_mask,
            key_mask=key_mask,
            block_mask=block_mask,
        )

    _tpu_range_fwd._tpu_hy_nomas_patched = True  # type: ignore[attr-defined]
    mod.RangeAttention.forward = _tpu_range_fwd


def _patch_hy_nomas_pipeline(mod: Any) -> None:
    cls = mod.HyNomasPipeline
    orig_init = cls.__init__
    if getattr(orig_init, "_tpu_hy_nomas_patched", False):
        return
    orig_init_ar = cls.initialize_ar

    def _tpu_initialize_ar(self: Any, *args: Any, **kwargs: Any) -> Any:
        if isinstance(getattr(self, "device", None), _OneShotCudaDeviceProxy):
            self.device = self.device._real
        return orig_init_ar(self, *args, **kwargs)

    def _tpu_hy_nomas_init(self: Any, *, od_config: Any, prefix: str = "") -> None:
        orig_get_dev = mod.get_local_device
        real_dev = orig_get_dev()
        if getattr(real_dev, "type", None) == "tpu":
            mod.get_local_device = lambda: _OneShotCudaDeviceProxy(real_dev)
        try:
            orig_init(self, od_config=od_config, prefix=prefix)
        finally:
            mod.get_local_device = orig_get_dev
            if isinstance(getattr(self, "device", None), _OneShotCudaDeviceProxy):
                self.device = real_dev

    _tpu_hy_nomas_init._tpu_hy_nomas_patched = True  # type: ignore[attr-defined]
    cls.initialize_ar = _tpu_initialize_ar
    cls.__init__ = _tpu_hy_nomas_init
    logger.info("Applied TPU patch: Hy-Nomas SDPA RangeAttention and TPU init.")


@run_once
def _register_hy_nomas_hooks() -> None:
    _register_post_import_hook(
        "vllm_omni.diffusion.attention.backends.sdpa", _patch_hy_nomas_sdpa_mod
    )
    _register_post_import_hook(
        "vllm_omni.diffusion.models.hy_nomas.attention", _patch_hy_nomas_attention
    )
    _register_post_import_hook(
        "vllm_omni.diffusion.models.hy_nomas.pixelumm_model", _patch_hy_nomas_pixelumm
    )
    _register_post_import_hook(
        "vllm_omni.diffusion.models.hy_nomas.pipeline_hy_nomas",
        _patch_hy_nomas_pipeline,
    )


def _tpu_flux3_rope(
    pos: torch.Tensor, dim: int, theta: int
) -> tuple[torch.Tensor, torch.Tensor]:
    assert dim % 2 == 0
    scale = torch.arange(0, dim, 2, dtype=torch.float64, device="cpu") / dim
    omega = (1.0 / (theta**scale)).to(device=pos.device, dtype=torch.float32)
    out = torch.einsum("...n,d->...nd", pos.float(), omega)
    return torch.cos(out).float(), torch.sin(out).float()


def _wrap_flux3_fresh_timestep(cls: type) -> None:
    if getattr(cls.forward, _FRESH_TIMESTEP_PATCHED, False):
        return
    orig_fwd = cls.forward

    def _flux3_fresh_forward(self: Any, *args: Any, **kwargs: Any) -> Any:
        from vllm_torchtpu.utils import synchronize_tensors

        for k, v in list(kwargs.items()):
            if "timestep" in k and isinstance(v, torch.Tensor):
                v_clone = v.clone()
                if v_clone.device.type == "tpu":
                    synchronize_tensors(v_clone, wait=False)
                kwargs[k] = v_clone
        return orig_fwd(self, *args, **kwargs)

    setattr(_flux3_fresh_forward, _FRESH_TIMESTEP_PATCHED, True)
    cls.forward = _flux3_fresh_forward


def _patch_flux3_transformer(mod: Any) -> None:
    if getattr(mod._rope, "_tpu_flux3_patched", False):
        return
    _tpu_flux3_rope._tpu_flux3_patched = True  # type: ignore[attr-defined]
    mod._rope = _tpu_flux3_rope
    for cls_name in ("Flux3Transformer2DModel", "Flux3Transformer"):
        cls = getattr(mod, cls_name, None)
        if isinstance(cls, type):
            _wrap_flux3_fresh_timestep(cls)
    logger.info("Applied TPU patch: CPU-staged float64 RoPE for FLUX 3.")


@run_once
def _register_flux3_hooks() -> None:
    if not torch.cuda.is_available():
        torch.cuda.nvtx.range_push = lambda *_a, **_kw: 0
        torch.cuda.nvtx.range_pop = lambda *_a, **_kw: 0
    _register_post_import_hook(
        "vllm_omni.diffusion.models.flux3.flux3_transformer",
        _patch_flux3_transformer,
    )


def _pan2_cpu_staged_rope(
    rope_mod: Any, hidden_states: torch.Tensor, get_1d_fn: Any
) -> tuple[torch.Tensor, torch.Tensor]:
    _, _, num_frames, height, width = hidden_states.shape
    rope_sizes = [
        num_frames // rope_mod.patch_size_t,
        height // rope_mod.patch_size,
        width // rope_mod.patch_size,
    ]
    axes_grids = [
        torch.arange(0, size, device="cpu", dtype=torch.float32) for size in rope_sizes
    ]
    grid = torch.stack(torch.meshgrid(*axes_grids, indexing="ij"), dim=0)
    grid[0] = grid[0] * rope_mod.temporal_scale

    freqs_r = []
    freqs_i = []
    for i in range(3):
        freqs_cis = get_1d_fn(
            rope_mod.rope_dim[i], grid[i].reshape(-1), rope_mod.theta, use_real=False
        )
        freqs_r.append(freqs_cis.real)
        freqs_i.append(freqs_cis.imag)
    freqs_cos = torch.cat(freqs_r, dim=1).to(
        device=hidden_states.device, dtype=torch.float32
    )
    freqs_sin = torch.cat(freqs_i, dim=1).to(
        device=hidden_states.device, dtype=torch.float32
    )
    return freqs_cos, freqs_sin


def _patch_guardrail_utils(mod: Any) -> None:
    import importlib.util

    orig = mod.is_guardrails_enabled
    if getattr(orig, "_tpu_pan2_patched", False):
        return

    def _safe_is_guardrails_enabled(
        od_config: Any, sampling_params: Any = None
    ) -> bool:
        mc = getattr(od_config, "model_config", None) or {}
        if (
            "guardrails" not in mc
            and importlib.util.find_spec("pan2_guardrail") is None
        ):
            return False
        return orig(od_config, sampling_params)

    _safe_is_guardrails_enabled._tpu_pan2_patched = True  # type: ignore[attr-defined]
    mod.is_guardrails_enabled = _safe_is_guardrails_enabled


def _patch_distributed_vae_executor(mod: Any) -> None:
    import torch.distributed as dist

    cls = mod.DistributedVaeExecutor
    orig_pad = cls._compute_global_padding_shape
    if getattr(orig_pad, "_tpu_pan2_patched", False):
        return
    orig_gather = cls.gather_tensors
    orig_sync = cls._sync_final_result

    def _tpu_compute_global_padding_shape(
        self: Any,
        local_results: list[tuple[int, torch.Tensor]],
        output_ndim: int,
        device: torch.device,
    ) -> list[int]:
        if getattr(device, "type", None) != "tpu":
            return orig_pad(self, local_results, output_ndim, device)
        with self._sync_errors("shape preparation"):
            local_tile_max_dims = [0] * output_ndim
            for _, tile_tensor in local_results:
                for dim_idx, dim_size in enumerate(tile_tensor.shape):
                    local_tile_max_dims[dim_idx] = max(
                        local_tile_max_dims[dim_idx], dim_size
                    )
            err_group = getattr(self, "_error_group", None)
            stat = torch.tensor(
                [len(local_results), *local_tile_max_dims],
                dtype=torch.int64 if err_group is not None else torch.float32,
                device="cpu" if err_group is not None else device,
            )
        if err_group is not None:
            dist.all_reduce(stat, op=dist.ReduceOp.MAX, group=err_group)
        else:
            torch.accelerator.synchronize()
            dist.all_reduce(stat, op=dist.ReduceOp.MAX, group=self.group)
            torch.accelerator.synchronize()
        return [int(x) for x in stat.tolist()]

    def _tpu_gather_tensors(
        self: Any, tensor: torch.Tensor
    ) -> list[torch.Tensor] | None:
        if getattr(tensor.device, "type", None) != "tpu":
            return orig_gather(self, tensor)
        err_group = getattr(self, "_error_group", None)
        if err_group is not None:
            with self._sync_errors("gather allocation"):
                torch.accelerator.synchronize()
                cpu_tensor = tensor.detach().to(device="cpu").contiguous()
                gather_list = [
                    torch.empty_like(cpu_tensor) for _ in range(self.world_size)
                ]
            dist.all_gather(gather_list, cpu_tensor, group=err_group)
            if self.rank == 0:
                return [t.to(device=tensor.device) for t in gather_list]
            return None
        orig_dtype = tensor.dtype
        with self._sync_errors("gather allocation"):
            work = (
                tensor.to(torch.int32)
                if orig_dtype == torch.int64
                else tensor.contiguous()
            )
            gather_list = [torch.empty_like(work) for _ in range(self.world_size)]
        torch.accelerator.synchronize()
        dist.all_gather(gather_list, work, group=self.group)
        torch.accelerator.synchronize()
        if self.rank == 0:
            return [t.to(dtype=orig_dtype) for t in gather_list]
        return None

    def _tpu_sync_final_result(
        self: Any,
        rank0_result: torch.Tensor,
        output_ndim: int,
        output_device: torch.device,
        output_dtype: torch.dtype,
    ) -> torch.Tensor:
        if getattr(output_device, "type", None) != "tpu":
            return orig_sync(
                self, rank0_result, output_ndim, output_device, output_dtype
            )
        err_group = getattr(self, "_error_group", None)
        if err_group is not None:
            with self._sync_errors("output shape preparation"):
                shape_tensor = torch.zeros(
                    (output_ndim,), device="cpu", dtype=torch.int64
                )
                if self.rank == 0:
                    shape_tensor.copy_(
                        torch.tensor(
                            tuple(rank0_result.shape),
                            device="cpu",
                            dtype=torch.int64,
                        )
                    )
            dist.broadcast(shape_tensor, src=0, group=err_group)
            with self._sync_errors("output allocation"):
                if self.rank == 0:
                    torch.accelerator.synchronize()
                    sync_cpu = (
                        rank0_result.detach()
                        .to(device="cpu", dtype=output_dtype)
                        .contiguous()
                    )
                else:
                    sync_cpu = torch.empty(
                        tuple(int(x) for x in shape_tensor.tolist()),
                        device="cpu",
                        dtype=output_dtype,
                    )
            dist.broadcast(sync_cpu, src=0, group=err_group)
            if self.rank == 0:
                return rank0_result.to(device=output_device, dtype=output_dtype)
            return sync_cpu.to(device=output_device, dtype=output_dtype)
        return orig_sync(self, rank0_result, output_ndim, output_device, output_dtype)

    _tpu_compute_global_padding_shape._tpu_pan2_patched = True  # type: ignore[attr-defined]
    cls._compute_global_padding_shape = _tpu_compute_global_padding_shape
    cls.gather_tensors = _tpu_gather_tensors
    cls._sync_final_result = _tpu_sync_final_result


def _patch_pan2_omni_base(omni_base: Any) -> None:
    orig_init = omni_base.OmniBase.__init__
    if getattr(orig_init, "_tpu_pan2_patched", False):
        return

    def _pan2_omni_init(self: Any, model: str, **kwargs: Any) -> None:
        if "PAN2" in str(model) and kwargs.get("cfg_parallel_size") == 2:
            kwargs["ulysses_degree"] = int(kwargs.get("ulysses_degree", 1)) * 2
            kwargs.pop("cfg_parallel_size", None)
        orig_init(self, model=model, **kwargs)

    _pan2_omni_init._tpu_pan2_patched = True  # type: ignore[attr-defined]
    omni_base.OmniBase.__init__ = _pan2_omni_init


def _patch_pan2_pipeline(mod: Any) -> None:
    from vllm_omni.diffusion.distributed.autoencoders import (
        distributed_vae_executor,
    )
    from vllm_omni.diffusion.utils import guardrail_utils

    _patch_guardrail_utils(guardrail_utils)
    _patch_distributed_vae_executor(distributed_vae_executor)
    mod.is_guardrails_enabled = guardrail_utils.is_guardrails_enabled
    cls = getattr(mod, "PAN2Pipeline", None)
    if cls is not None:
        orig_pred = cls.predict_noise
        if not getattr(orig_pred, "_tpu_pan2_patched", False):

            def _tpu_predict_noise(self: Any, **kwargs: Any) -> torch.Tensor:
                out = orig_pred(self, **kwargs)
                if getattr(out.device, "type", None) == "tpu":
                    torch.accelerator.synchronize()
                return out

            _tpu_predict_noise._tpu_pan2_patched = True  # type: ignore[attr-defined]
            cls.predict_noise = _tpu_predict_noise


def _patch_pan2_transformer(mod: Any) -> None:
    rope_cls = mod.PAN2RotaryPosEmbed
    orig_fwd = rope_cls.forward
    if getattr(orig_fwd, "_tpu_pan2_patched", False):
        return

    def _tpu_rope_fwd(
        self: Any, hidden_states: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if hidden_states.device.type != "tpu":
            return orig_fwd(self, hidden_states)
        return _pan2_cpu_staged_rope(self, hidden_states, mod.get_1d_rotary_pos_embed)

    _tpu_rope_fwd._tpu_pan2_patched = True  # type: ignore[attr-defined]
    rope_cls.forward = _tpu_rope_fwd
    if hasattr(mod, "PAN2Transformer3DModel"):
        _wrap_fresh_timestep(mod.PAN2Transformer3DModel)
    logger.info("Applied TPU patch: PAN 2 CPU-staged complex RoPE and guardrail check.")


@run_once
def _register_pan2_hooks() -> None:
    _register_post_import_hook("vllm_omni.entrypoints.omni_base", _patch_pan2_omni_base)
    _register_post_import_hook(
        "vllm_omni.diffusion.utils.guardrail_utils", _patch_guardrail_utils
    )
    _register_post_import_hook(
        "vllm_omni.diffusion.distributed.autoencoders.distributed_vae_executor",
        _patch_distributed_vae_executor,
    )
    _register_post_import_hook(
        "vllm_omni.diffusion.models.pan2.pipeline_pan2", _patch_pan2_pipeline
    )
    _register_post_import_hook(
        "vllm_omni.diffusion.models.pan2.pan2_transformer", _patch_pan2_transformer
    )


def _patch_open_h3_omni_base(omni_base: Any) -> None:
    import os
    from pathlib import Path

    orig_init = omni_base.OmniBase.__init__
    if getattr(orig_init, "_tpu_open_h3_patched", False):
        return

    def _open_h3_omni_init(self: Any, model: str, **kwargs: Any) -> None:
        if kwargs.get("lora_path") is None:
            resolved = omni_base.omni_snapshot_download(model)
            cand = Path(resolved)
            if not cand.is_dir():
                hf_home = Path(os.environ.get("HF_HOME", "/mnt/workspace/hf_cache"))
                safe = "models--" + str(model).replace("/", "--")
                snaps = hf_home / "hub" / safe / "snapshots"
                if snaps.is_dir():
                    dirs = sorted(d for d in snaps.iterdir() if d.is_dir())
                    if dirs:
                        cand = dirs[-1]
            if (
                cand / "lora" / "open_h3_regenerate_2k_lora.safetensors"
            ).is_file() and (
                cand / "lora" / "sharp_curve_branches.safetensors"
            ).is_file():
                model = "MiniMaxAI/MiniMax-H3"
                kwargs["lora_path"] = str(cand)
                kwargs.setdefault("task_type", "fl2va")
                kwargs["trust_remote_code"] = True
                kwargs["tensor_parallel_size"] = 2
                kwargs["ulysses_degree"] = 2
                kwargs["text_encoder_tp_size"] = 4
                kwargs["vae_patch_parallel_size"] = 4
        orig_init(self, model=model, **kwargs)

    _open_h3_omni_init._tpu_open_h3_patched = True  # type: ignore[attr-defined]
    omni_base.OmniBase.__init__ = _open_h3_omni_init


def _patch_open_h3_encoder_processing(enc_mod: Any) -> None:
    orig_prep = enc_mod.prepare_encoder_inputs
    if getattr(orig_prep, "_tpu_open_h3_patched", False):
        return
    enc_mod.MINIMAX_H3_MIN_OUTPUT_SECONDS = 0.1
    orig_prep_edit = getattr(enc_mod, "prepare_edit_video", None)
    orig_load_frames = getattr(enc_mod, "load_video_frames", None)

    def _tpu_prepare_edit_video(
        value: Any,
        target_width: int,
        target_height: int,
        target_frame_count: int,
        workdir: str,
        cover: bool = False,
    ) -> dict[str, Any]:
        from pathlib import Path

        import cv2
        import numpy as np
        from PIL import Image

        source = str(value)
        cap = cv2.VideoCapture(source)
        raw_frames: list[np.ndarray] = []
        try:
            while True:
                ok, bgr = cap.read()
                if not ok or bgr is None:
                    break
                raw_frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        finally:
            cap.release()
        if not raw_frames and callable(orig_prep_edit):
            return orig_prep_edit(
                value,
                target_width=target_width,
                target_height=target_height,
                target_frame_count=target_frame_count,
                workdir=workdir,
                cover=cover,
            )
        resized: list[np.ndarray] = []
        for rgb in raw_frames[:target_frame_count]:
            img = Image.fromarray(rgb)
            if cover:
                scale = max(target_width / img.width, target_height / img.height)
                sw = max(target_width, int(round(img.width * scale)))
                sh = max(target_height, int(round(img.height * scale)))
                img = img.resize((sw, sh), Image.Resampling.LANCZOS)
                left = (sw - target_width) // 2
                top = (sh - target_height) // 2
                img = img.crop((left, top, left + target_width, top + target_height))
            else:
                img = img.resize(
                    (target_width, target_height), Image.Resampling.LANCZOS
                )
            resized.append(np.asarray(img, dtype=np.uint8))
        while len(resized) < target_frame_count:
            resized.append(resized[-1].copy())
        arr = np.stack(resized[:target_frame_count], axis=0)
        Path(workdir).mkdir(parents=True, exist_ok=True)
        prepared_path = str(Path(workdir) / "prepared_edit.npy")
        np.save(prepared_path, arr)
        return {
            "original_path": source,
            "prepared_path": prepared_path,
            "input_has_audio": False,
            "width": target_width,
            "height": target_height,
            "frame_count": target_frame_count,
        }

    def _tpu_load_video_frames(path: str) -> Any:
        import numpy as np

        if str(path).endswith(".npy"):
            return np.load(path)
        return orig_load_frames(path) if callable(orig_load_frames) else None

    if orig_prep_edit is not None:
        enc_mod.prepare_edit_video = _tpu_prepare_edit_video
    if orig_load_frames is not None:
        enc_mod.load_video_frames = _tpu_load_video_frames

    def _open_h3_prep(prompt: Any, sampling: Any, *args: Any, **kwargs: Any) -> Any:
        extra = getattr(sampling, "extra_args", None) or {}
        if extra.get("regenerate") is True and extra.get("aspect_ratio") is None:
            extra = dict(extra)
            extra["aspect_ratio"] = "16:9"
            sampling.extra_args = extra
        if extra.get("regenerate") is True and isinstance(prompt, dict):
            mm = prompt.get("multi_modal_data")
            if isinstance(mm, dict) and "source_video" not in mm and "video" in mm:
                new_mm = dict(mm)
                new_mm["source_video"] = new_mm.pop("video")
                prompt = {**prompt, "multi_modal_data": new_mm}
        return orig_prep(prompt, sampling, *args, **kwargs)

    _open_h3_prep._tpu_open_h3_patched = True  # type: ignore[attr-defined]
    enc_mod.prepare_encoder_inputs = _open_h3_prep


def _patch_open_h3_pipeline(pipe_mod: Any) -> None:
    from vllm_omni_torchtpu.minimax_h3 import apply_minimax_h3_patches

    apply_minimax_h3_patches()
    import gc

    from vllm_omni.diffusion.models.minimax_h3 import fasth3
    from vllm_omni.model_executor.models.minimax_h3 import encoder_processing

    _patch_open_h3_encoder_processing(encoder_processing)
    orig_fuse = fasth3.MiniMaxH3WeightFusion.fuse
    if not getattr(orig_fuse, "_tpu_open_h3_patched", False):

        def _tpu_eager_release_fuse(
            self: Any, name: str, weight: torch.Tensor
        ) -> torch.Tensor:
            out = orig_fuse(self, name, weight)
            patch = self._patches.get(name)
            if patch is not None:
                patch.low_rank.clear()
                patch.diff = None
            return out

        _tpu_eager_release_fuse._tpu_open_h3_patched = True  # type: ignore[attr-defined]
        fasth3.MiniMaxH3WeightFusion.fuse = _tpu_eager_release_fuse

    orig_apply = fasth3.MiniMaxH3WeightFusion.apply
    if not getattr(orig_apply, "_tpu_open_h3_patched", False):

        def _tpu_eager_gc_apply(self: Any, weights: Any) -> Any:
            try:
                yield from orig_apply(self, weights)
            finally:
                gc.collect()

        _tpu_eager_gc_apply._tpu_open_h3_patched = True  # type: ignore[attr-defined]
        fasth3.MiniMaxH3WeightFusion.apply = _tpu_eager_gc_apply
    if hasattr(pipe_mod, "prepare_encoder_inputs"):
        pipe_mod.prepare_encoder_inputs = encoder_processing.prepare_encoder_inputs

    cls = pipe_mod.MiniMaxH3Pipeline
    orig_regen = cls._prepare_regenerate_inputs
    if getattr(orig_regen, "_tpu_open_h3_patched", False):
        return
    orig_init = cls.__init__
    if not getattr(orig_init, "_tpu_open_h3_init_patched", False):

        def _tpu_open_h3_init(self: Any, *, od_config: Any, prefix: str = "") -> None:
            od_config.trust_remote_code = True
            par = getattr(od_config, "parallel_config", None)
            if par is not None and getattr(par, "text_encoder_tp_size", 1) == 1:
                try:
                    _, _, dit_world = pipe_mod._dit_rank_world()
                    if dit_world in (2, 4, 8):
                        par.text_encoder_tp_size = dit_world
                except Exception as exc:
                    logger.debug("Skipping text_encoder_tp_size auto-tune: %s", exc)
            orig_init(self, od_config=od_config, prefix=prefix)
            if getattr(self, "_regenerate", None) is not None:
                od_config.lora_path = None

        _tpu_open_h3_init._tpu_open_h3_init_patched = True  # type: ignore[attr-defined]
        cls.__init__ = _tpu_open_h3_init

    def _tpu_prepare_regenerate_inputs(
        self: Any, conditioning: Any, sampling: Any
    ) -> dict[str, Any]:
        req_f = int(getattr(sampling, "num_frames", 0) or 0)
        self._tpu_regenerate_requested_frames = req_f
        extra = dict(getattr(sampling, "extra_args", None) or {})
        w = getattr(sampling, "width", None)
        h = getattr(sampling, "height", None)
        if (
            extra.get("latent_upscale") is None
            and w
            and h
            and not getattr(sampling, "width_not_provided", False)
            and not getattr(sampling, "height_not_provided", False)
        ):
            extra["latent_upscale"] = {"width": int(w), "height": int(h), "align": 32}
            sampling.extra_args = extra
        return orig_regen(self, conditioning, sampling)

    orig_decode = getattr(cls, "decode", None)
    if callable(orig_decode) and not getattr(
        orig_decode, "_tpu_open_h3_patched", False
    ):

        def _tpu_decode(
            self: Any,
            video_latent: torch.Tensor,
            audio_latent: torch.Tensor,
            *,
            height: int,
            width: int,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            video, audio = orig_decode(
                self, video_latent, audio_latent, height=height, width=width
            )
            req_f = int(getattr(self, "_tpu_regenerate_requested_frames", 0) or 0)
            if (
                req_f > 1
                and isinstance(video, torch.Tensor)
                and video.ndim == 5
                and video.shape[2] > req_f
            ):
                video = video[:, :, :req_f].contiguous()
            return video, audio

        _tpu_decode._tpu_open_h3_patched = True  # type: ignore[attr-defined]
        cls.decode = _tpu_decode

    _tpu_prepare_regenerate_inputs._tpu_open_h3_patched = True  # type: ignore[attr-defined]
    cls._prepare_regenerate_inputs = _tpu_prepare_regenerate_inputs
    logger.info(
        "Applied TPU patch: Open-H3-Regenerate bundle resolution and v2v input mapping."
    )


@run_once
def _register_open_h3_regenerate_hooks() -> None:
    _register_post_import_hook(
        "vllm_omni.entrypoints.omni_base", _patch_open_h3_omni_base
    )
    _register_post_import_hook(
        "vllm_omni.model_executor.models.minimax_h3.encoder_processing",
        _patch_open_h3_encoder_processing,
    )
    _register_post_import_hook(
        "vllm_omni.diffusion.models.minimax_h3.pipeline_minimax_h3",
        _patch_open_h3_pipeline,
    )


def _patch_minimax_h3_image_vae(vae_mod: Any) -> None:
    import torch.distributed as dist

    cls = vae_mod.MiniMaxH3ImageVAE
    orig_decode = cls.decode_latent
    if getattr(orig_decode, "_tpu_h3_img_patched", False):
        return
    orig_run_tiles = vae_mod._run_tiles

    def _tpu_run_tiles(
        tiles: list[torch.Tensor], fn: Any, group: Any
    ) -> list[torch.Tensor]:
        world, rank = vae_mod._group_world(group)
        if (
            world <= 1
            or len(tiles) < world
            or not tiles
            or getattr(tiles[0].device, "type", None) != "tpu"
        ):
            return orig_run_tiles(tiles, fn, group)
        padded = list(tiles) + [tiles[-1]] * ((-len(tiles)) % world)
        mine = [
            fn(tile).detach().to(device="cpu", dtype=torch.float32).contiguous()
            for tile in padded[rank::world]
        ]
        torch.accelerator.synchronize()
        local = torch.stack(mine)
        cpu_group = None
        try:
            from vllm_omni.diffusion.distributed.parallel_state import (
                get_world_group,
            )

            wg = get_world_group()
            if getattr(wg, "world_size", 0) == world:
                cpu_group = wg.cpu_group
        except Exception:
            cpu_group = None
        if cpu_group is not None:
            gathered = [torch.empty_like(local) for _ in range(world)]
            dist.all_gather(gathered, local, group=cpu_group)
        else:
            local_dev = local.to(device=tiles[0].device)
            gathered_dev = [torch.empty_like(local_dev) for _ in range(world)]
            torch.accelerator.synchronize()
            dist.all_gather(gathered_dev, local_dev, group=group)
            torch.accelerator.synchronize()
            gathered = [g.cpu() for g in gathered_dev]
        interleaved = torch.stack(gathered, dim=1).flatten(0, 1)
        return list(interleaved[: len(tiles)].unbind(0))

    def _tpu_decode_latent(
        self: Any,
        latent: torch.Tensor,
        *,
        group: Any = None,
        use_cuda_graph: bool = False,
    ) -> torch.Tensor:
        if getattr(self.device, "type", None) != "tpu":
            return orig_decode(self, latent, group=group, use_cuda_graph=use_cuda_graph)
        world = vae_mod._group_world(group)[0]
        if world <= 1:
            return orig_decode(self, latent, group=group, use_cuda_graph=False)
        raw = latent.to(device=self.device, dtype=torch.float32).contiguous()
        raw = raw * self.latents_std.to(raw.device) + self.latents_mean.to(raw.device)
        self.prepare_decoder_weights(torch.bfloat16)
        with (
            torch.no_grad(),
            torch.autocast(device_type=raw.device.type, dtype=torch.bfloat16),
        ):
            if self.decoder_tiling:
                decoded = self._tiled(
                    raw, self._decode_tile, latent_in=True, group=group
                )
            else:
                decoded = self._decode_tile(raw)
            decoded = decoded.squeeze(2)
            dev = decoded.device
            pixels = decoded * self.pixel_std.to(
                device=dev, dtype=decoded.dtype
            ) + self.pixel_mean.to(device=dev, dtype=decoded.dtype)
        return pixels.float().clamp_(0, 1)

    _tpu_run_tiles._tpu_h3_img_patched = True  # type: ignore[attr-defined]
    vae_mod._run_tiles = _tpu_run_tiles
    _tpu_decode_latent._tpu_h3_img_patched = True  # type: ignore[attr-defined]
    cls.decode_latent = _tpu_decode_latent


def _patch_minimax_h3_image_pipeline(mod: Any) -> None:
    from vllm_omni.diffusion.models.minimax_h3 import image_vae, pipeline_minimax_h3

    from vllm_omni_torchtpu.minimax_h3 import apply_minimax_h3_patches

    apply_minimax_h3_patches()
    _patch_minimax_h3_image_vae(image_vae)
    mod._broadcast_tensor = pipeline_minimax_h3._broadcast_tensor
    cls = mod.MiniMaxH3ImagePipeline
    orig_init = cls.__init__
    if not getattr(orig_init, "_tpu_h3_img_init_patched", False):

        def _tpu_h3_img_init(self: Any, *, od_config: Any, prefix: str = "") -> None:
            od_config.trust_remote_code = True
            par = getattr(od_config, "parallel_config", None)
            if par is not None and getattr(par, "text_encoder_tp_size", 1) == 1:
                try:
                    _, _, dit_world = mod._dit_rank_world()
                    if dit_world in (2, 4, 8):
                        par.text_encoder_tp_size = dit_world
                except Exception as exc:
                    logger.debug("Skipping text_encoder_tp_size auto-tune: %s", exc)
            orig_init(self, od_config=od_config, prefix=prefix)

        _tpu_h3_img_init._tpu_h3_img_init_patched = True  # type: ignore[attr-defined]
        cls.__init__ = _tpu_h3_img_init
    logger.info("Applied TPU patch: MiniMax-H3-Image TPU broadcasts and ImageVAE sync.")


@run_once
def _register_minimax_h3_image_hooks() -> None:
    _register_post_import_hook(
        "vllm_omni.diffusion.models.minimax_h3.image_vae",
        _patch_minimax_h3_image_vae,
    )
    _register_post_import_hook(
        "vllm_omni.diffusion.models.minimax_h3.pipeline_minimax_h3_image",
        _patch_minimax_h3_image_pipeline,
    )
