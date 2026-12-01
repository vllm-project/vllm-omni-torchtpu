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
(get_diffusion_attn_backend_cls).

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
    from vllm_omni_torchtpu.minimax_h3 import (
        patch_minimax_h3_checkpoint_modular,
        patch_video_vae_device_module,
        patch_video_vae_tile_gather,
    )

    patch_minimax_h3_checkpoint_modular(import_if_missing=False)
    if patch_video_vae_tile_gather(import_if_missing=False):
        patch_video_vae_device_module()
    from vllm_omni_torchtpu.quantization import register_omni_tpu_quantization

    register_omni_tpu_quantization()
    _register_fasth3_hooks()
    _register_taomate_h3_hooks()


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
    _patch_fastvideo_vsa_tpu()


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
    # without relayouts, or vLLM-Omni's CustomOp gains an out-of-tree dispatch
    # hook (then make this the TPU forward of RotaryEmbeddingWan).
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


# TODO: Remove once vLLM-Omni synchronizes the device at the end of its
# startup warmup (e.g. self.executor.collective_rpc("synchronize_device") in
# _dummy_run).
def _patch_diffusion_startup_warmup_sync() -> None:
    """Synchronize the device after vLLM-Omni's diffusion startup warmup.

    Root cause: ``DiffusionEngine._dummy_run`` (startup warmup) drops its output
    without a host sync. Under torch_tpu DEFER_AND_FUSE the warmup's tail ops
    (VAE decode) stay pending in torch_tpu's process-global deferred-op queue and
    are materialized together with the first real request, which then gets cut
    into different fused programs than later identical requests (those start
    from an empty queue because the previous output's ``.cpu()`` flushed it).
    The first request after startup therefore differs numerically from later
    same-seed requests.

    Scope: this only takes effect when the engine runs its worker in-process
    (the uniproc executor, the single-device default). With the mp executor,
    only the worker processes install this patch, and they never call
    run_startup_warmup.
    """
    from vllm_omni.diffusion.diffusion_engine import DiffusionEngine

    orig_run_startup_warmup = DiffusionEngine.run_startup_warmup

    def _synced_run_startup_warmup(self: Any) -> None:
        orig_run_startup_warmup(self)
        # TODO: Once the vllm-omni pin is >= 0.30, sync every worker with
        # self.executor.collective_rpc("synchronize_device") and install this
        # patch at platform init, so that mp engines are covered too.
        torch.accelerator.synchronize()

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


def _patch_fasth3_omni_base(omni_base: Any) -> None:
    import json
    import os
    from pathlib import Path

    orig_init = omni_base.OmniBase.__init__
    if getattr(orig_init, "_tpu_fasth3_patched", False):
        return

    def _fasth3_aware_init(self: Any, model: str, **kwargs: Any) -> None:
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
            manifest = cand / "adapter_manifest.json"
            vsa_file = cand / "vsa-datafree" / "adapter_model.safetensors"
            dense_file = cand / "dense-datafree" / "adapter_model.safetensors"
            if manifest.is_file() and (dense_file.is_file() or vsa_file.is_file()):
                meta = json.loads(manifest.read_text(encoding="utf-8"))
                base_model = meta.get("base_model", "MiniMaxAI/MiniMax-H3")
                chosen = dense_file if dense_file.is_file() else vsa_file
                model = base_model
                kwargs["lora_path"] = str(chosen)
                kwargs.setdefault("task_type", "fl2va")
                kwargs["trust_remote_code"] = True
                kwargs["tensor_parallel_size"] = 2
                kwargs["ulysses_degree"] = 2
                kwargs["text_encoder_tp_size"] = 4
                kwargs["vae_patch_parallel_size"] = 4
                if chosen == vsa_file:
                    kwargs.setdefault("diffusion_attention_backend", "FASTVIDEO_VSA")
        orig_init(self, model=model, **kwargs)

    _fasth3_aware_init._tpu_fasth3_patched = True  # type: ignore[attr-defined]
    omni_base.OmniBase.__init__ = _fasth3_aware_init


def _patch_fasth3_pipeline(pipe_mod: Any) -> None:
    from vllm_omni_torchtpu.minimax_h3 import apply_minimax_h3_patches

    apply_minimax_h3_patches()
    try:
        from vllm_omni.model_executor.models.minimax_h3 import (
            encoder_processing as enc_proc,
        )

        enc_proc.MINIMAX_H3_MIN_OUTPUT_SECONDS = 0.5
    except Exception as exc:
        logger.debug("Skipping MINIMAX_H3_MIN_OUTPUT_SECONDS patch: %s", exc)
    cls = pipe_mod.MiniMaxH3Pipeline
    orig_init = cls.__init__
    if getattr(orig_init, "_tpu_fasth3_init_patched", False):
        return

    def _tpu_fasth3_init(self: Any, *, od_config: Any, prefix: str = "") -> None:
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
        if getattr(self, "_fasth3", None) is not None:
            od_config.lora_path = None

    _tpu_fasth3_init._tpu_fasth3_init_patched = True  # type: ignore[attr-defined]
    cls.__init__ = _tpu_fasth3_init

    if hasattr(cls, "_prepare_request_inputs") and not getattr(
        cls._prepare_request_inputs, "_tpu_fasth3_req_patched", False
    ):
        orig_prep_req = cls._prepare_request_inputs

        def _tpu_prepare_request_inputs(
            self: Any, raw_prompt: Any, sampling: Any
        ) -> dict[str, Any]:
            self._tpu_requested_frames = int(getattr(sampling, "num_frames", 0) or 0)
            extra = getattr(sampling, "extra_args", None)
            if (
                isinstance(extra, dict)
                and "aspect_ratio" not in extra
                and getattr(sampling, "height", None) is not None
                and getattr(sampling, "width", None) is not None
            ):
                extra["aspect_ratio"] = "16:9"
            return orig_prep_req(self, raw_prompt, sampling)

        _tpu_prepare_request_inputs._tpu_fasth3_req_patched = True  # type: ignore[attr-defined]
        cls._prepare_request_inputs = _tpu_prepare_request_inputs

    if hasattr(cls, "decode") and not getattr(
        cls.decode, "_tpu_fasth3_decode_patched", False
    ):
        orig_decode = cls.decode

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
            req_frames = int(getattr(self, "_tpu_requested_frames", 0) or 0)
            if (
                req_frames > 0
                and isinstance(video, torch.Tensor)
                and video.ndim == 5
                and video.shape[2] > req_frames
            ):
                video = video[:, :, :req_frames, :, :].contiguous()
            return video, audio

        _tpu_decode._tpu_fasth3_decode_patched = True  # type: ignore[attr-defined]
        cls.decode = _tpu_decode


@run_once
def _register_fasth3_hooks() -> None:
    _register_post_import_hook(
        "vllm_omni.entrypoints.omni_base", _patch_fasth3_omni_base
    )
    _register_post_import_hook(
        "vllm_omni.diffusion.models.minimax_h3.pipeline_minimax_h3",
        _patch_fasth3_pipeline,
    )


def _tpu_tile64_block_sparse_attn_bshd(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    block_map: torch.Tensor,
    block_sizes: torch.Tensor | None,
    softmax_scale: float,
) -> torch.Tensor:
    from torch.nn.attention import SDPBackend, sdpa_kernel

    bsz, seq_len, heads, _ = query.shape
    blocks = seq_len // 64
    if block_sizes is None:
        valid_tok = torch.ones(seq_len, device=query.device, dtype=torch.bool)
    else:
        pos = torch.arange(64, device=query.device, dtype=block_sizes.dtype)
        valid_tok = (pos[None, :] < block_sizes[:, None]).reshape(seq_len)

    q_t = query.transpose(1, 2)
    k_t = key.transpose(1, 2)
    v_t = value.transpose(1, 2)
    key_valid = valid_tok.view(1, 1, 1, seq_len)
    out_chunks = []
    chunk_blocks = 32
    with sdpa_kernel(SDPBackend.MATH):
        for b0 in range(0, blocks, chunk_blocks):
            b1 = min(blocks, b0 + chunk_blocks)
            nb = b1 - b0
            q_slice = q_t[:, :, b0 * 64 : b1 * 64, :]
            bm_slice = (
                block_map[:, :, b0:b1, None, :, None]
                .expand(bsz, heads, nb, 64, blocks, 64)
                .reshape(bsz, heads, nb * 64, seq_len)
            )
            mask = bm_slice & key_valid
            has_key = mask.any(dim=-1, keepdim=True)
            safe_mask = mask | (~has_key)
            chunk_out = torch.nn.functional.scaled_dot_product_attention(
                q_slice, k_t, v_t, attn_mask=safe_mask, scale=softmax_scale
            )
            q_valid = valid_tok[b0 * 64 : b1 * 64].view(1, 1, nb * 64, 1)
            out_chunks.append(chunk_out * (has_key & q_valid).to(chunk_out.dtype))
    return torch.cat(out_chunks, dim=2).transpose(1, 2).contiguous()


@run_once
def _patch_fastvideo_vsa_tpu() -> None:
    from vllm_omni.diffusion.attention.backends import fastvideo_vsa
    from vllm_omni.diffusion.attention.ops import block_sparse
    from vllm_omni.diffusion.models.minimax_h3.attention import fastvideo_h3

    fastvideo_vsa.FastVideoVSABackend.supports_packed_mask_free = classmethod(
        lambda cls: True
    )
    fastvideo_vsa.FastVideoVSABackend.validate_available = classmethod(lambda cls: None)

    orig_vsa_fwd = fastvideo_vsa.FastVideoVSAImpl.forward

    def _tpu_vsa_forward(
        self: Any,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_metadata: Any = None,
    ) -> torch.Tensor:
        if query.device.type == "tpu":
            return self.forward_cuda(query, key, value, attn_metadata)
        return orig_vsa_fwd(self, query, key, value, attn_metadata)

    fastvideo_vsa.FastVideoVSAImpl.forward = _tpu_vsa_forward

    orig_bsa = block_sparse.block_sparse_attn_bshd

    def _tpu_bsa(
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        block_map: torch.Tensor,
        block_sizes: torch.Tensor | None,
        softmax_scale: float,
        *,
        provider: str = "fastvideo",
        precision: str = "bf16",
    ) -> torch.Tensor:
        if query.device.type == "tpu":
            return _tpu_tile64_block_sparse_attn_bshd(
                query, key, value, block_map, block_sizes, softmax_scale
            )
        return orig_bsa(
            query,
            key,
            value,
            block_map,
            block_sizes,
            softmax_scale,
            provider=provider,
            precision=precision,
        )

    block_sparse.block_sparse_attn_bshd = _tpu_bsa
    fastvideo_h3.block_sparse_attn_bshd = _tpu_bsa
    logger.info("Applied TPU patch: FastVideo VSA tile64 SDPA backend for FastH3.")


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


def _resolve_taomate_lora_path() -> str | None:
    import os
    from pathlib import Path

    hf_home = Path(os.environ.get("HF_HOME", "/mnt/workspace/hf_cache"))
    snaps = hf_home / "hub" / "models--TaoLiveAIGC--TaoMate-H3" / "snapshots"
    if snaps.is_dir():
        for d in sorted(snaps.iterdir()):
            if (d / "adapter_model.safetensors").is_file() and (
                d / "adapter_config.json"
            ).is_file():
                return str(d)
    return None


def _patch_taomate_omni_base(omni_base: Any) -> None:
    import os
    from pathlib import Path

    orig_omni_init = omni_base.OmniBase.__init__
    if getattr(orig_omni_init, "_tpu_taomate_patched", False):
        return

    def _taomate_omni_init(self: Any, model: str, **kwargs: Any) -> None:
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
            if (cand / "adapter_model.safetensors").is_file() and (
                cand / "adapter_config.json"
            ).is_file():
                model = "MiniMaxAI/MiniMax-H3"
                kwargs["lora_path"] = str(cand)
                kwargs.setdefault("task_type", "fl2va")
                kwargs.setdefault("trust_remote_code", True)
        orig_omni_init(self, model=model, **kwargs)

    _taomate_omni_init._tpu_taomate_patched = True  # type: ignore[attr-defined]
    omni_base.OmniBase.__init__ = _taomate_omni_init


def _patch_taomate_packed(tm_packed: Any) -> None:
    orig_audio_only = tm_packed._audio_only_common
    if getattr(orig_audio_only, "_tpu_taomate_patched", False):
        return

    def _cpu_f64_audio_only(*args: Any, **kwargs: Any) -> Any:
        with torch.device("cpu"):
            return orig_audio_only(*args, **kwargs)

    _cpu_f64_audio_only._tpu_taomate_patched = True  # type: ignore[attr-defined]
    tm_packed._audio_only_common = _cpu_f64_audio_only


def _patch_taomate_flow_euler(flow_euler: Any) -> None:
    orig_fe_init = flow_euler.FlowEuler.__init__
    if getattr(orig_fe_init, "_tpu_taomate_patched", False):
        return

    def _cpu_fe_init(self: Any, *args: Any, **kwargs: Any) -> None:
        with torch.device("cpu"):
            orig_fe_init(self, *args, **kwargs)

    _cpu_fe_init._tpu_taomate_patched = True  # type: ignore[attr-defined]
    flow_euler.FlowEuler.__init__ = _cpu_fe_init


def _patch_taomate_kv_config(kv_config_mod: Any) -> None:
    cls = kv_config_mod.ARDiffusionKVConfig
    orig_post = getattr(cls, "__post_init__", None)
    if getattr(orig_post, "_tpu_taomate_patched", False):
        return

    def _post_init(self: Any) -> None:
        if callable(orig_post):
            orig_post(self)
        self.warmup_cudagraph = False

    _post_init._tpu_taomate_patched = True  # type: ignore[attr-defined]
    cls.__post_init__ = _post_init


def _patch_taomate_paged_attn(paged_attn: Any) -> None:
    orig_paged = paged_attn.ar_diffusion_paged_attention
    if getattr(orig_paged, "_tpu_taomate_patched", False):
        return

    def _tpu_paged_attention(
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        *,
        kv_cache: Any = None,
        layer_idx: int = 0,
        scale: float | None = None,
        enable_gqa: bool = False,
        causal_within_chunk: bool = False,
        q_Tokens_per_frame: int = 0,
    ) -> torch.Tensor:
        if query.device.type != "tpu":
            return orig_paged(
                query,
                key,
                value,
                kv_cache=kv_cache,
                layer_idx=layer_idx,
                scale=scale,
                enable_gqa=enable_gqa,
                causal_within_chunk=causal_within_chunk,
                q_Tokens_per_frame=q_Tokens_per_frame,
            )
        squeeze = query.dim() == 3
        if squeeze:
            query = query.unsqueeze(0)
            key = key.unsqueeze(0)
            value = value.unsqueeze(0)
        q_t = query.transpose(1, 2)
        k_t = key.transpose(1, 2)
        v_t = value.transpose(1, 2)
        out = torch.nn.functional.scaled_dot_product_attention(
            q_t,
            k_t,
            v_t,
            is_causal=causal_within_chunk,
            scale=scale,
            enable_gqa=enable_gqa,
        ).transpose(1, 2)
        return out.squeeze(0) if squeeze else out

    _tpu_paged_attention._tpu_taomate_patched = True  # type: ignore[attr-defined]
    paged_attn.ar_diffusion_paged_attention = _tpu_paged_attention


def _patch_taomate_transformer(tm_transformer: Any) -> None:
    cls = tm_transformer.TaoMateH3DiTModel
    if getattr(cls, "_tpu_taomate_zero_video_patched", False):
        return
    orig_embed = cls._embed
    orig_forward = cls.forward

    def _tpu_embed(self: Any, **kwargs: Any) -> tuple[torch.Tensor, torch.Tensor]:
        img_pos = kwargs.get("img_pos")
        if isinstance(img_pos, torch.Tensor) and img_pos.numel() == 0:
            local_len = kwargs["local_span"][1]
            device = kwargs["device"]
            (
                _,
                audio_global_pos,
                _,
                audio_local_pos,
                text_local_pos,
                text_local_indices,
            ) = self._embed_row_indices(
                img_pos=img_pos,
                audio_pos=kwargs["audio_pos"],
                text_pos=kwargs["text_pos"],
                seq_len=kwargs["seq_len"],
                local_span=kwargs["local_span"],
            )
            audio_x = kwargs["audio_x"]
            audio_rows = (
                audio_x.view(-1, audio_x.shape[-1])
                .index_select(0, audio_global_pos)
                .to(torch.float32)
            )
            audio_embed, _ = self.audio_patch_proj(audio_rows)
            text_rows = kwargs["text_embeddings_selected"].to(
                device=device, dtype=torch.bfloat16
            )
            text_embed, _ = self.condition_proj(text_rows)
            text_embed = self.token_refiner(
                text_embed,
                cu_seqlens=kwargs["refiner_cu_seqlens"],
                max_seqlen=kwargs["refiner_max_seqlen"],
                num_requests=kwargs.get("num_requests", 1),
            )
            if text_local_indices is not None:
                text_embed = text_embed.index_select(0, text_local_indices)
            embeddings = torch.zeros(
                (local_len, self.hidden_size),
                device=device,
                dtype=torch.bfloat16,
            )
            if text_local_pos.numel() > 0:
                embeddings.index_add_(
                    0,
                    text_local_pos,
                    text_embed.to(torch.bfloat16)[: text_local_pos.shape[0]],
                )
            if audio_local_pos.numel() > 0:
                embeddings.index_add_(
                    0,
                    audio_local_pos,
                    audio_embed.to(torch.bfloat16)[: audio_local_pos.shape[0]],
                )
            t_emb = self.time_embedder(kwargs["unique_timesteps"])
            return embeddings, t_emb
        return orig_embed(self, **kwargs)

    def _tpu_forward(self: Any, **kwargs: Any) -> tuple[torch.Tensor, torch.Tensor]:
        infer_info = kwargs.get("img_pos_for_infer_output_info")
        infer_ids = (
            infer_info.get("position_ids")
            if isinstance(infer_info, dict)
            else getattr(infer_info, "position_ids", None)
        )
        if isinstance(infer_ids, torch.Tensor) and infer_ids.numel() == 0:
            dummy_info = {
                "position_ids": torch.zeros(
                    (1,), dtype=torch.long, device=infer_ids.device
                )
            }
            new_kwargs = dict(
                kwargs,
                img_pos_for_infer_output_info=dummy_info,
                skip_mask_out_condition=True,
            )
            video_logits, audio_logits = orig_forward(self, **new_kwargs)
            empty_video = video_logits.new_empty((0, video_logits.shape[-1]))
            return empty_video, audio_logits
        return orig_forward(self, **kwargs)

    cls._embed = _tpu_embed
    cls.forward = _tpu_forward
    cls._tpu_taomate_zero_video_patched = True  # type: ignore[attr-defined]


def _patch_taomate_pipeline(tm_pipeline: Any) -> None:
    cls = tm_pipeline.TaoMateH3Pipeline
    if getattr(cls.__init__, "_tpu_taomate_patched", False):
        return
    cls.ar_diffusion_warmup_eager = False
    orig_phases_for_frames = tm_pipeline.phases_for_frames

    def _tpu_phases_for_frames(num_frames: int) -> int:
        if 0 < int(num_frames) <= 39:
            return 1
        return orig_phases_for_frames(num_frames)

    tm_pipeline.phases_for_frames = _tpu_phases_for_frames
    orig_tm_init = cls.__init__

    def _tpu_tm_init(self: Any, *, od_config: Any, prefix: str = "") -> None:
        from vllm_omni_torchtpu.minimax_h3 import apply_minimax_h3_patches

        apply_minimax_h3_patches()
        od_config.trust_remote_code = True
        od_config.task_type = "fl2va"
        if not getattr(od_config, "lora_path", None):
            lora_dir = _resolve_taomate_lora_path()
            if lora_dir is not None:
                od_config.lora_path = lora_dir
        mc = dict(getattr(od_config, "model_config", None) or {})
        mc.setdefault("taomate_h3_height", 864)
        mc.setdefault("taomate_h3_width", 480)
        mc["taomate_h3_warmup_requests"] = 1
        mc["taomate_h3_fp8_quant_cuda_op"] = False
        mc.setdefault("taomate_h3_adaln_cache", False)
        kv_cfg = dict(mc.get("ar_diffusion_kv_config") or {})
        kv_cfg["warmup_cudagraph"] = False
        mc["ar_diffusion_kv_config"] = kv_cfg
        od_config.model_config = mc
        orig_tm_init(self, od_config=od_config, prefix=prefix)
        v_vae = getattr(self, "video_vae", None)
        if v_vae is not None and hasattr(v_vae, "offload_to_cpu"):
            v_vae.offload_to_cpu()

    _tpu_tm_init._tpu_taomate_patched = True  # type: ignore[attr-defined]
    cls.__init__ = _tpu_tm_init

    orig_load_weights = cls.load_weights

    def _tpu_load_weights(self: Any, weights: Any) -> Any:
        loaded = orig_load_weights(self, weights)
        te = getattr(self, "text_encoder", None)
        if te is not None and hasattr(te, "offload_to_cpu"):
            te.offload_to_cpu()
        v_vae = getattr(self, "video_vae", None)
        if v_vae is not None and hasattr(v_vae, "load_to_device"):
            v_vae.load_to_device()
        return loaded

    cls.load_weights = _tpu_load_weights

    orig_encode_hidden = cls._encode_text_hidden

    def _tpu_encode_text_hidden(
        self: Any, input_ids: torch.Tensor, vision_kwargs: dict[str, torch.Tensor]
    ) -> torch.Tensor:
        v_vae = getattr(self, "video_vae", None)
        te = getattr(self, "text_encoder", None)
        if v_vae is not None and hasattr(v_vae, "offload_to_cpu"):
            v_vae.offload_to_cpu()
        try:
            return orig_encode_hidden(self, input_ids, vision_kwargs)
        finally:
            if te is not None and hasattr(te, "offload_to_cpu"):
                te.offload_to_cpu()
            if v_vae is not None and hasattr(v_vae, "load_to_device"):
                v_vae.load_to_device()

    cls._encode_text_hidden = _tpu_encode_text_hidden

    orig_extract = cls._extract_prompt

    @staticmethod
    def _text_only_extract(prompt: Any) -> tuple[str, dict[str, Any]]:
        prompt_text, _mm = orig_extract(prompt)
        return prompt_text, {}

    cls._extract_prompt = _text_only_extract

    orig_post_decode = cls.post_decode

    def _trimmed_post_decode(self: Any, state: Any, *args: Any, **kwargs: Any) -> Any:
        out = orig_post_decode(self, state, *args, **kwargs)
        req_frames = int(getattr(state.sampling, "num_frames", None) or 0)
        if getattr(out, "finished", False):
            session = self._tm_sessions.get(self._bound_session_id(state))
            if session is not None and session.request is not None:
                session.finish_request()
            if req_frames > 0:
                out_dict = getattr(out, "output", None) or {}
                payload = out_dict.get("payload")
                meta = out_dict.get("metadata", {}).get("taomate_h3", {})
                if isinstance(payload, dict) and payload.get("video") is not None:
                    vid = payload["video"]
                    f_start = int(meta.get("frame_start", 0))
                    keep = max(0, req_frames - f_start)
                    if vid.shape[0] > keep:
                        payload["video"] = vid[:keep]
                        meta["num_frames"] = int(payload["video"].shape[0])
        return out

    cls.post_decode = _trimmed_post_decode
    logger.info("Applied TPU patch: TaoMate-H3 LoRA resolution and CPU float64 guards.")


@run_once
def _register_taomate_h3_hooks() -> None:
    _register_post_import_hook(
        "vllm_omni.entrypoints.omni_base", _patch_taomate_omni_base
    )
    _register_post_import_hook(
        "vllm_omni.diffusion.models.taomate_h3.packed", _patch_taomate_packed
    )
    _register_post_import_hook(
        "vllm_omni.experimental.ar_diffusion.flow_euler", _patch_taomate_flow_euler
    )
    _register_post_import_hook(
        "vllm_omni.experimental.ar_diffusion.kv_cache.config", _patch_taomate_kv_config
    )
    _register_post_import_hook(
        "vllm_omni.experimental.ar_diffusion.kv_cache.paged_attention",
        _patch_taomate_paged_attn,
    )
    _register_post_import_hook(
        "vllm_omni.diffusion.models.taomate_h3.transformer", _patch_taomate_transformer
    )
    _register_post_import_hook(
        "vllm_omni.diffusion.models.taomate_h3.pipeline", _patch_taomate_pipeline
    )
