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
    _patch_early_diffusion_model_specific_patches()
    _patch_seedvr2_native_model_resolution()
    _register_causvid_wan_hooks()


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
    _patch_group_norm_contiguous()
    _patch_sensenova_disable_triton_qk_norm_rope()
    _patch_sensenova_fp32_init_noise()
    _patch_cosmos3_avae_cpu_init()
    _patch_longcat_video_avatar_tpu()
    _patch_seedvr2_native_model_resolution()
    _patch_seedvr2_tpu_ops()
    _patch_helios_tpu_ops()
    _patch_kandinsky6_tpu_ops()
    _patch_bagel_shared_submodule_aliases()
    _patch_sana_wm_tpu_ops()
    _patch_ltx25_default_conv_vae()
    _patch_ltx25_snapshot_profile()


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


_GROUP_NORM_CONTIGUOUS_PATCHED = "_tpu_group_norm_contiguous_patched"


def _patch_group_norm_contiguous() -> None:
    # -------------------------------------------------------------------------
    # TODO: Remove once torch_tpu lowers aten::native_group_norm on
    # non-contiguous inputs using reshape() instead of view().
    #
    # Problem: UNet spatial-transformer blocks (e.g. SDXL Transformer2DModel)
    #   return channel-permuted tensors ``x.reshape(B, H, W, C).permute(0, 3, 1, 2)``
    #   with channels-last strides ``[H*W*C, 1, W*C, C]``. Subsequent
    #   ResnetBlock2D ``nn.GroupNorm`` calls ``torch.group_norm``, whose
    #   torch_tpu lowering calls ``input.view(N, num_groups, -1)`` and raises
    #   ``RuntimeError: view(): cannot create a view ... from the input tensor``.
    # Fix: Wrap ``torch.group_norm`` so non-contiguous TPU tensors are made
    #   contiguous prior to group normalization.
    # -------------------------------------------------------------------------
    orig_group_norm = torch.group_norm
    if getattr(orig_group_norm, _GROUP_NORM_CONTIGUOUS_PATCHED, False):
        return

    def _contiguous_group_norm(
        input: torch.Tensor,
        num_groups: int,
        weight: torch.Tensor | None = None,
        bias: torch.Tensor | None = None,
        eps: float = 1e-5,
        cudnn_enabled: bool = True,
    ) -> torch.Tensor:
        if input.device.type == "tpu" and not input.is_contiguous():
            input = input.contiguous()
        return orig_group_norm(input, num_groups, weight, bias, eps, cudnn_enabled)

    setattr(_contiguous_group_norm, _GROUP_NORM_CONTIGUOUS_PATCHED, True)
    torch.group_norm = _contiguous_group_norm
    logger.info("Applied TPU patch: contiguous input guard for torch.group_norm.")


def _patch_sensenova_disable_triton_qk_norm_rope() -> None:
    # -------------------------------------------------------------------------
    # TODO: Remove once vLLM-Omni gates SenseNova triton_qk_norm_rope on
    # query.is_cuda instead of module importability alone.
    #
    # Problem: sensenova_u1_transformer._project_and_rope imports
    #   ``triton_qk_norm_rope`` from ``fused_rmsnorm_rope`` and invokes it
    #   whenever ``triton_qk_norm_rope is not None`` without checking tensor
    #   device. On TPU without Triton CUDA driver/JIT, ``qk_norm_rope_kernel[grid]``
    #   raises ``TypeError: 'function' object is not subscriptable``.
    # Fix: Set ``fused_rmsnorm_rope.triton_qk_norm_rope = None`` on TPU so
    #   ``_project_and_rope`` takes its built-in PyTorch RMSNorm + 3D RoPE path.
    # -------------------------------------------------------------------------
    from vllm_omni.diffusion.models.sensenova_u1 import fused_rmsnorm_rope

    if getattr(fused_rmsnorm_rope, "triton_qk_norm_rope", None) is None:
        return
    fused_rmsnorm_rope.triton_qk_norm_rope = None
    logger.info("Applied TPU patch: disabled CUDA Triton QK-norm RoPE in SenseNova-U1.")


_SENSENOVA_NOISE_PATCHED = "_vllm_torchtpu_fp32_init_noise"


def _patch_sensenova_fp32_init_noise() -> None:
    # -------------------------------------------------------------------------
    # TODO: Remove once torch_tpu fixes bfloat16 torch.randn mean bias.
    #
    # Problem: SenseNovaU1Pipeline._init_noise_and_schedule samples initial
    #   pixel-space Gaussian noise directly in bfloat16 on the target device
    #   (``noise_scale * torch.randn(..., device=self.device, dtype=bfloat16)``).
    #   On torch_tpu 0.2.0, bfloat16 ``torch.randn`` exhibits a negative mean
    #   bias (~-0.0115 * noise_scale, -0.0459 at 1024x1024 noise_scale=4.0,
    #   >20 sigma across 3.1M elements). Under flow-matching CFG integration
    #   with ConvDecoder (SenseNova-U1.5), that DC bias saturates the output
    #   near -1.0 (all-black image).
    # Fix: Sample initial Gaussian noise in float32 on CPU seeded from
    #   ``p.seed``, scale by ``noise_scale``, and cast to ``(self.device,
    #   self.od_config.dtype)``.
    # -------------------------------------------------------------------------
    from vllm_omni.diffusion.models.sensenova_u1 import (
        pipeline_sensenova_u1 as snp,
    )

    cls = snp.SenseNovaU1Pipeline
    orig_init = cls._init_noise_and_schedule
    if getattr(orig_init, _SENSENOVA_NOISE_PATCHED, False):
        return

    def _fp32_init_noise_and_schedule(self: Any, p: Any) -> Any:
        ns = orig_init(self, p)
        dev_type = getattr(self.device, "type", str(self.device))
        if str(dev_type).startswith("tpu"):
            gen = torch.Generator("cpu").manual_seed(int(p.seed))
            noise = torch.randn(
                (p.batch_size, 3, p.image_size[1], p.image_size[0]),
                dtype=torch.float32,
                generator=gen,
            )
            ns.image_prediction = (float(ns.noise_scale) * noise).to(
                device=self.device,
                dtype=self.od_config.dtype,
            )
        return ns

    setattr(_fp32_init_noise_and_schedule, _SENSENOVA_NOISE_PATCHED, True)
    cls._init_noise_and_schedule = _fp32_init_noise_and_schedule
    logger.info("Applied TPU patch: float32 initial noise sampling in SenseNova-U1.")


_COSMOS3_AVAE_PATCHED = "_tpu_cosmos3_avae_cpu_init_patched"


def _patch_cosmos3_avae_cpu_init() -> None:
    # -------------------------------------------------------------------------
    # TODO: Remove once Cosmos3AVAEAudioTokenizer constructs its weight_norm
    # OobleckDecoder on CPU before moving to the target TPU device.
    # -------------------------------------------------------------------------
    from vllm_omni.diffusion.models.cosmos3.audio_tokenizer import avae

    cls = avae.Cosmos3AVAEAudioTokenizer
    orig_init = cls.__init__
    if getattr(orig_init, _COSMOS3_AVAE_PATCHED, False):
        return

    def _cpu_staged_init(
        self: Any, *args: Any, device: torch.device | str = "cuda", **kwargs: Any
    ) -> None:
        dev_str = str(device)
        if dev_str == "tpu" or dev_str.startswith("tpu:"):
            with torch.device("cpu"):
                orig_init(self, *args, device="cpu", **kwargs)
                import contextlib

                for mod in getattr(self, "modules", lambda: ())():
                    with contextlib.suppress(ValueError):
                        torch.nn.utils.remove_weight_norm(mod)
            self.device = device
            self.to(device=device, dtype=self.dtype)
            return
        orig_init(self, *args, device=device, **kwargs)

    setattr(_cpu_staged_init, _COSMOS3_AVAE_PATCHED, True)
    cls.__init__ = _cpu_staged_init
    logger.info("Applied TPU patch: CPU-staged init for Cosmos3AVAEAudioTokenizer.")


_EARLY_MODEL_PATCHES_HOOKED = "_tpu_early_model_patches_hooked"


def _patch_early_diffusion_model_specific_patches() -> None:
    from vllm_omni.platforms.interface import OmniPlatform

    orig_fn = OmniPlatform.get_diffusion_model_runner_cls
    if getattr(orig_fn, _EARLY_MODEL_PATCHES_HOOKED, False):
        return

    @classmethod
    def _get_diffusion_model_runner_cls(cls: Any) -> str:
        apply_omni_model_specific_patches()
        return orig_fn.__func__(cls)

    setattr(_get_diffusion_model_runner_cls, _EARLY_MODEL_PATCHES_HOOKED, True)
    OmniPlatform.get_diffusion_model_runner_cls = _get_diffusion_model_runner_cls


_LONGCAT_AVATAR_PATCHED = "_tpu_longcat_video_avatar_patched"


def _install_passthrough_audio_separator() -> None:
    import importlib.machinery
    import importlib.util
    import shutil
    import sys
    import types
    from pathlib import Path

    if "audio_separator.separator" in sys.modules:
        return
    if importlib.util.find_spec("audio_separator") is not None:
        return

    pkg = types.ModuleType("audio_separator")
    pkg.__spec__ = importlib.machinery.ModuleSpec(
        "audio_separator", loader=None, is_package=True
    )
    sub = types.ModuleType("audio_separator.separator")
    sub.__spec__ = importlib.machinery.ModuleSpec(
        "audio_separator.separator", loader=None
    )

    class _PassthroughSeparator:
        def __init__(self, output_dir: Any = ".", **kwargs: Any) -> None:
            self.output_dir = Path(output_dir)

        def load_model(self, *args: Any, **kwargs: Any) -> None:
            return None

        def separate(self, audio_path: str) -> list[str]:
            self.output_dir.mkdir(parents=True, exist_ok=True)
            out_name = "vocals_passthrough.wav"
            shutil.copyfile(str(audio_path), str(self.output_dir / out_name))
            return [out_name]

    sub.Separator = _PassthroughSeparator  # type: ignore[attr-defined]
    pkg.separator = sub  # type: ignore[attr-defined]
    sys.modules["audio_separator"] = pkg
    sys.modules["audio_separator.separator"] = sub


def _patch_longcat_video_avatar_tpu() -> None:
    # -------------------------------------------------------------------------
    # TODO: Remove once LongCatVideoAvatarPipeline makes audio_separator /
    # pyloudnorm optional, defaults use_int8=False on non-CUDA platforms, and
    # avoids masked_select when text_tokens_zero_pad=True.
    # -------------------------------------------------------------------------
    import math

    import numpy as np
    from vllm_omni.diffusion.models.longcat_video import (
        longcat_video_avatar_transformer as avatar_dit,
    )
    from vllm_omni.diffusion.models.longcat_video import (
        pipeline_longcat_video_avatar as avatar_pipe,
    )

    pipe_cls = avatar_pipe.LongCatVideoAvatarPipeline
    if not getattr(pipe_cls.__init__, _LONGCAT_AVATAR_PATCHED, False):
        orig_init = pipe_cls.__init__
        orig_loudness_norm = pipe_cls._loudness_norm

        def _tpu_avatar_init(self: Any, *, od_config: Any, prefix: str = "") -> None:
            add_cfg = dict(getattr(od_config, "additional_config", None) or {})
            if add_cfg.get("use_int8") is None:
                add_cfg["use_int8"] = False
                od_config.additional_config = add_cfg
            allow_passthrough = bool(add_cfg.get("allow_passthrough_audio", False))
            self._tpu_allow_passthrough_audio = allow_passthrough
            if allow_passthrough:
                logger.warning(
                    "LongCatVideoAvatarPipeline: allow_passthrough_audio=True enabled; "
                    "installing passthrough vocal separator and RMS loudness "
                    "fallback when "
                    "optional audio_separator/pyloudnorm packages are absent."
                )
                _install_passthrough_audio_separator()
            orig_init(self, od_config=od_config, prefix=prefix)

        def _tpu_loudness_norm(
            self: Any,
            audio_array: Any,
            sr: int = 16000,
            lufs: float = -23,
            threshold: float = 100,
        ) -> Any:
            try:
                return orig_loudness_norm(
                    self, audio_array, sr=sr, lufs=lufs, threshold=threshold
                )
            except ImportError:
                if not getattr(self, "_tpu_allow_passthrough_audio", False):
                    raise
                logger.warning(
                    "LongCatVideoAvatarPipeline: pyloudnorm is not installed; "
                    "falling back to RMS loudness normalization "
                    "(allow_passthrough_audio=True)."
                )
                arr = np.asarray(audio_array, dtype=np.float32)
                mean_sq = float(np.mean(np.square(arr, dtype=np.float64)))
                if mean_sq <= 1e-12:
                    return arr
                loudness = -0.691 + 10.0 * math.log10(mean_sq)
                if abs(loudness) > threshold:
                    return arr
                gain = float(10.0 ** ((float(lufs) - loudness) / 20.0))
                return arr * gain

        setattr(_tpu_avatar_init, _LONGCAT_AVATAR_PATCHED, True)
        pipe_cls.__init__ = _tpu_avatar_init
        pipe_cls._loudness_norm = _tpu_loudness_norm

    dit_cls = avatar_dit.LongCatVideoAvatarTransformer3DModel
    if not getattr(dit_cls.forward, _LONGCAT_AVATAR_PATCHED, False):
        orig_forward = dit_cls.forward

        def _tpu_dit_forward(
            self: Any,
            hidden_states: torch.Tensor,
            timestep: torch.Tensor,
            encoder_hidden_states: torch.Tensor,
            encoder_attention_mask: torch.Tensor | None = None,
            *args: Any,
            **kwargs: Any,
        ) -> Any:
            if self.text_tokens_zero_pad and encoder_attention_mask is not None:
                mask = encoder_attention_mask[:, None, :, None].to(
                    dtype=encoder_hidden_states.dtype
                )
                encoder_hidden_states = encoder_hidden_states * mask
                encoder_attention_mask = None
            return orig_forward(
                self,
                hidden_states,
                timestep,
                encoder_hidden_states,
                encoder_attention_mask,
                *args,
                **kwargs,
            )

        setattr(_tpu_dit_forward, _LONGCAT_AVATAR_PATCHED, True)
        dit_cls.forward = _tpu_dit_forward

    logger.info("Applied TPU patch: LongCat-Video-Avatar audio deps and bf16 default.")


_SEEDVR2_RESOLVE_PATCHED = "_tpu_seedvr2_resolve_patched"

_SEEDVR2_OPS_PATCHED = "_tpu_seedvr2_ops_patched"

_SEEDVR2_MODEL_ID = "bytedance-seed/seedvr2-3b"

_SEEDVR2_SIGNATURE_FILE_SETS = (
    ("seedvr2_ema_3b_fp16.safetensors", "ema_vae_fp16.safetensors", "pos_emb.pt"),
    ("seedvr2_ema_3b.pth", "ema_vae.pth", "pos_emb.pt"),
)


def _looks_like_seedvr2_3b(model_name: str) -> bool:
    import os

    normalized = str(model_name).strip().rstrip("/")
    if normalized.lower() == _SEEDVR2_MODEL_ID:
        return True
    return os.path.isdir(normalized) and any(
        all(os.path.isfile(os.path.join(normalized, fname)) for fname in file_set)
        for file_set in _SEEDVR2_SIGNATURE_FILE_SETS
    )


def _patch_seedvr2_native_model_resolution() -> None:
    from vllm_omni.diffusion.utils import hf_utils

    orig_resolve = hf_utils.resolve_native_diffusion_model_class
    if getattr(orig_resolve, _SEEDVR2_RESOLVE_PATCHED, False):
        return

    def _resolve_with_seedvr2(model_name: str) -> str | None:
        resolved = orig_resolve(model_name)
        if resolved is not None:
            return resolved
        if _looks_like_seedvr2_3b(model_name):
            return "SeedVR2Pipeline"
        return None

    setattr(_resolve_with_seedvr2, _SEEDVR2_RESOLVE_PATCHED, True)
    hf_utils.resolve_native_diffusion_model_class = _resolve_with_seedvr2
    hf_utils.is_diffusion_model.cache_clear()
    logger.info("Applied TPU patch: native checkpoint resolution for SeedVR2-3B.")


def _patch_seedvr2_tpu_ops() -> None:
    import torch.nn.functional as F
    from vllm_omni.diffusion.models.seedvr2 import nadit, pipeline_seedvr2

    if getattr(nadit.grouped_window_sdpa, _SEEDVR2_OPS_PATCHED, False):
        return

    orig_grouped_sdpa = nadit.grouped_window_sdpa
    orig_finish_video = pipeline_seedvr2.finish_video

    def _tpu_grouped_window_sdpa(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        ctx: Any,
        *,
        softmax_scale: float,
    ) -> torch.Tensor:
        if q.device.type != "tpu":
            return orig_grouped_sdpa(q, k, v, ctx, softmax_scale=softmax_scale)
        if ctx.local_windows == 0:
            return torch.empty_like(q)
        offsets_cpu = ctx.joint_cu_seqlens.detach().cpu().to(torch.int64).tolist()
        lengths_cpu = [
            offsets_cpu[i + 1] - offsets_cpu[i] for i in range(len(offsets_cpu) - 1)
        ]
        groups: dict[int, list[int]] = {}
        for idx, ln in enumerate(lengths_cpu):
            groups.setdefault(int(ln), []).append(idx)
        out = torch.empty_like(q)
        for length, window_ids in groups.items():
            rows_cpu = torch.cat(
                [
                    torch.arange(
                        offsets_cpu[i], offsets_cpu[i] + length, dtype=torch.int64
                    )
                    for i in window_ids
                ]
            )
            rows = rows_cpu.to(device=q.device)
            num = len(window_ids)
            qq = (
                q.index_select(0, rows)
                .view(num, length, q.shape[1], q.shape[2])
                .transpose(1, 2)
            )
            kk = (
                k.index_select(0, rows)
                .view(num, length, k.shape[1], k.shape[2])
                .transpose(1, 2)
            )
            vv = (
                v.index_select(0, rows)
                .view(num, length, v.shape[1], v.shape[2])
                .transpose(1, 2)
            )
            attended = F.scaled_dot_product_attention(qq, kk, vv, scale=softmax_scale)
            out.index_copy_(
                0,
                rows,
                attended.transpose(1, 2).reshape(-1, q.shape[1], q.shape[2]),
            )
        return out

    def _tpu_finish_video(
        decoded: torch.Tensor,
        sample: torch.Tensor,
        frame_count: int,
        method: str,
    ) -> torch.Tensor:
        if decoded.device.type == "tpu":
            return orig_finish_video(decoded.cpu(), sample.cpu(), frame_count, method)
        return orig_finish_video(decoded, sample, frame_count, method)

    pipe_cls = pipeline_seedvr2.SeedVR2Pipeline
    orig_pipe_init = pipe_cls.__init__
    orig_pipe_load_weights = pipe_cls.load_weights

    def _tpu_seedvr2_init(self: Any, *, od_config: Any, prefix: str = "") -> None:
        import os

        orig_pipe_init(self, od_config=od_config, prefix=prefix)
        model_dir = str(getattr(od_config, "model", ""))
        if (
            os.path.isdir(model_dir)
            and os.path.isfile(os.path.join(model_dir, "seedvr2_ema_3b.pth"))
            and not os.path.isfile(
                os.path.join(model_dir, "seedvr2_ema_3b_fp16.safetensors")
            )
        ):
            self._tpu_pth_model_dir = model_dir
            self.weights_sources = []

    def _tpu_seedvr2_load_weights(self: Any, weights: Any) -> set[str]:
        import os

        pth_dir = getattr(self, "_tpu_pth_model_dir", None)
        if pth_dir is not None:

            def _iter_pth() -> Any:
                for comp_prefix, fname in (
                    ("transformer.", "seedvr2_ema_3b.pth"),
                    ("vae.", "ema_vae.pth"),
                ):
                    sd = torch.load(
                        os.path.join(pth_dir, fname),
                        map_location="cpu",
                        weights_only=True,
                    )
                    for k, v in sd.items():
                        yield comp_prefix + k, v

            return orig_pipe_load_weights(self, _iter_pth())
        return orig_pipe_load_weights(self, weights)

    setattr(_tpu_grouped_window_sdpa, _SEEDVR2_OPS_PATCHED, True)
    nadit.grouped_window_sdpa = _tpu_grouped_window_sdpa
    pipeline_seedvr2.finish_video = _tpu_finish_video
    pipe_cls.__init__ = _tpu_seedvr2_init
    pipe_cls.load_weights = _tpu_seedvr2_load_weights
    logger.info(
        "Applied TPU patch: CPU window-group indexing and colour transfer for SeedVR2."
    )


_CHOLESKY_CPU_PATCHED = "_tpu_cholesky_cpu_patched"

_HELIOS_X0_FP32_PATCHED = "_tpu_helios_x0_fp32_patched"


def _patch_helios_tpu_ops() -> None:
    # -------------------------------------------------------------------------
    # TODO: Remove once torch_tpu implements aten::linalg_cholesky_ex.L and
    # vLLM-Omni HeliosScheduler.convert_flow_pred_to_x0 checks supports_float64().
    #
    # Problem:
    # 1. HeliosPipeline.sample_block_noise builds a 4x4 float32 covariance
    #    matrix on the TPU device and calls ``torch.linalg.cholesky(cov)``,
    #    which fails with ``aten::linalg_cholesky_ex.L is not implemented``.
    # 2. HeliosScheduler.convert_flow_pred_to_x0 unconditionally casts
    #    flow_pred/xt/sigmas/timesteps to float64 via ``.double().to(device)``.
    # Fix: Stage TPU Cholesky decompositions through CPU and compute
    #   convert_flow_pred_to_x0 in float32 on TPU.
    # -------------------------------------------------------------------------
    from vllm_omni.diffusion.models.helios.scheduling_helios import HeliosScheduler

    orig_cholesky = torch.linalg.cholesky
    if not getattr(orig_cholesky, _CHOLESKY_CPU_PATCHED, False):

        def _tpu_safe_cholesky(
            input: torch.Tensor, *, upper: bool = False, out: torch.Tensor | None = None
        ) -> torch.Tensor:
            if input.device.type == "tpu":
                res = orig_cholesky(input.cpu(), upper=upper).to(
                    device=input.device, dtype=input.dtype
                )
                if out is not None:
                    out.copy_(res)
                    return out
                return res
            return orig_cholesky(input, upper=upper, out=out)

        setattr(_tpu_safe_cholesky, _CHOLESKY_CPU_PATCHED, True)
        torch.linalg.cholesky = _tpu_safe_cholesky

    if not getattr(
        HeliosScheduler.convert_flow_pred_to_x0, _HELIOS_X0_FP32_PATCHED, False
    ):

        def _fp32_convert_flow_pred_to_x0(
            self: Any,
            flow_pred: torch.Tensor,
            xt: torch.Tensor,
            timestep: torch.Tensor,
            sigmas: torch.Tensor,
            timesteps: torch.Tensor,
        ) -> torch.Tensor:
            original_dtype = flow_pred.dtype
            device = flow_pred.device
            flow_pred, xt, sigmas, timesteps = (
                x.float().to(device) for x in (flow_pred, xt, sigmas, timesteps)
            )
            timestep_id = torch.argmin(
                (timesteps.unsqueeze(0) - timestep.unsqueeze(1)).abs(), dim=1
            )
            sigma_t = sigmas[timestep_id].reshape(-1, 1, 1, 1, 1)
            x0_pred = xt - sigma_t * flow_pred
            return x0_pred.to(original_dtype)

        setattr(_fp32_convert_flow_pred_to_x0, _HELIOS_X0_FP32_PATCHED, True)
        HeliosScheduler.convert_flow_pred_to_x0 = _fp32_convert_flow_pred_to_x0

    logger.info(
        "Applied TPU patch: CPU Cholesky fallback and FP32 x0 conversion for Helios."
    )


_KANDINSKY6_PATCHED = "_tpu_kandinsky6_patched"


def _patch_kandinsky6_tpu_ops() -> None:
    from math import ceil

    from vllm_omni.diffusion.models.kandinsky6 import (
        kandinsky6_transformer as k6t,
    )
    from vllm_omni.diffusion.models.kandinsky6 import (
        modeling_kandinsky6_vae as k6v,
    )
    from vllm_omni.diffusion.models.kandinsky6 import (
        pipeline_kandinsky6 as pk6,
    )

    if getattr(pk6._build_audio_vae, _KANDINSKY6_PATCHED, False):
        return

    orig_build_audio_vae = pk6._build_audio_vae
    orig_postprocess_audio = pk6.postprocess_audio
    orig_tf_forward = k6t.Kandinsky6Transformer3DModel.forward
    orig_attn_forward = k6t.Kandinsky6Attention.forward
    orig_tiling = k6v.AutoencoderKLHunyuanVideo.get_enc_optimal_tiling
    orig_dec_forward = k6v.HunyuanVideoDecoder3D.forward

    def _cpu_init_build_audio_vae(audio_vae_dir: str) -> Any:
        active_dev = torch.zeros((), dtype=torch.float32).device
        with torch.device("cpu"):
            audio_vae = orig_build_audio_vae(audio_vae_dir)
        if active_dev.type != "cpu":
            audio_vae = audio_vae.to(active_dev)
        return audio_vae

    def _cpu_postprocess_audio(
        bundle: Any,
        audio_vae: Any,
        normalization_mode: str = "normalize",
    ) -> Any:
        if audio_vae is not None and audio_vae.device.type == "tpu":
            audio_vae.to("cpu", dtype=torch.float32)
        if (
            getattr(bundle, "audio", None) is not None
            and bundle.audio.device.type == "tpu"
        ):
            bundle.audio = bundle.audio.cpu().float()
        return orig_postprocess_audio(
            bundle, audio_vae, normalization_mode=normalization_mode
        )

    def _tpu_enc_optimal_tiling(
        self: Any, shape: list[int], device: torch.device | str | None = None
    ) -> tuple[tuple[int, int, int, int], tuple[int, int, int]]:
        dev = (
            torch.device(device)
            if device is not None
            else next(self.parameters()).device
        )
        h, w = shape[3:]
        if dev.type == "tpu" and h * w > 256 * 256:
            ht = ceil(h / 2 / 8) * 8 + 16
            hs = ht - 32
            wt = ceil(w / 2 / 8) * 8 + 16
            ws = wt - 32
            return (1, 17, ht, wt), (8, hs, ws)
        return orig_tiling(self, shape, device=device)

    def _tpu_dec_forward(self: Any, hidden_states: torch.Tensor) -> torch.Tensor:
        out = orig_dec_forward(self, hidden_states)
        if hidden_states.device.type == "tpu":
            return out.cpu()
        return out

    def _dense_tpu_tf_forward(self: Any, *args: Any, **kwargs: Any) -> Any:
        first_param = next(self.parameters(), None)
        if first_param is not None and first_param.device.type == "tpu":
            if len(args) >= 9:
                args_list = list(args)
                args_list[8] = None
                args = tuple(args_list)
            elif "sparse_params" in kwargs:
                kwargs = {**kwargs, "sparse_params": None}
        return orig_tf_forward(self, *args, **kwargs)

    def _dense_tpu_attn_forward(
        self: Any,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor | None = None,
        attn_mask: torch.Tensor | None = None,
        rotary_emb: torch.Tensor | None = None,
        sparse_params: dict[str, Any] | None = None,
        *args: Any,
        **kwargs: Any,
    ) -> torch.Tensor:
        if hidden_states.device.type == "tpu":
            sparse_params = None
        return orig_attn_forward(
            self,
            hidden_states,
            encoder_hidden_states,
            attn_mask,
            rotary_emb,
            sparse_params,
            *args,
            **kwargs,
        )

    setattr(_cpu_init_build_audio_vae, _KANDINSKY6_PATCHED, True)
    pk6._build_audio_vae = _cpu_init_build_audio_vae
    pk6.postprocess_audio = _cpu_postprocess_audio
    k6v.AutoencoderKLHunyuanVideo.get_enc_optimal_tiling = _tpu_enc_optimal_tiling
    k6v.HunyuanVideoDecoder3D.forward = _tpu_dec_forward
    k6t.Kandinsky6Transformer3DModel.forward = _dense_tpu_tf_forward
    k6t.Kandinsky6Attention.forward = _dense_tpu_attn_forward
    logger.info(
        "Applied TPU patch: K6 AudioVAE CPU decode, tiled VideoVAE, dense attention."
    )


_BAGEL_ALIAS_PATCHED = "_tpu_bagel_alias_patched"


def _patch_bagel_shared_submodule_aliases() -> None:
    # -------------------------------------------------------------------------
    # TODO: Remove once BagelPipeline/LancePipeline avoids registering
    # ``self.language_model`` alongside ``self.bagel.language_model`` before
    # ``AutoWeightsLoader(self)``.
    #
    # Problem: BagelPipeline and LancePipeline assign ``self.language_model``
    #   and ``self.bagel = Bagel(language_model=self.language_model, ...)`` as
    #   sibling submodules referencing the same ``Qwen2MoTForCausalLM``.
    #   vLLM 0.33 ``AutoWeightsLoader`` records
    #   ``bagel.language_model.model.embed_tokens.weight`` as an alias of
    #   ``language_model.model.embed_tokens.weight``, skips the ``bagel.*``
    #   checkpoint tensor yielded by ``_filtered_weights()``, and raises
    #   ``ValueError`` in ``_check_skipped_aliases``.
    # Fix: Remove ``bagel.<rest> -> <rest>`` duplicate-registration entries from
    #   ``AutoWeightsLoader.aliased_params`` in ``pipeline_bagel``.
    # -------------------------------------------------------------------------
    from vllm_omni.diffusion.models.bagel import pipeline_bagel

    orig_loader_cls = pipeline_bagel.AutoWeightsLoader
    if getattr(orig_loader_cls, _BAGEL_ALIAS_PATCHED, False):
        return

    class _BagelAutoWeightsLoader(orig_loader_cls):
        def __init__(self, module: Any, *args: Any, **kwargs: Any) -> None:
            super().__init__(module, *args, **kwargs)
            for alias, canonical in list(self.aliased_params.items()):
                if alias == f"bagel.{canonical}":
                    del self.aliased_params[alias]

    setattr(_BagelAutoWeightsLoader, _BAGEL_ALIAS_PATCHED, True)
    pipeline_bagel.AutoWeightsLoader = _BagelAutoWeightsLoader
    logger.info("Applied TPU patch: Bagel/Lance shared submodule alias filter.")


_SANA_WM_PATCHED = "_tpu_sana_wm_patched"


def _apply_real_pair_rope(
    x_last_even: torch.Tensor,
    freqs: torch.Tensor,
    *,
    inverse: bool = False,
) -> torch.Tensor:
    cos = freqs.real.to(device=x_last_even.device, dtype=torch.float32)
    sin = freqs.imag.to(device=x_last_even.device, dtype=torch.float32)
    if inverse:
        sin = -sin
    x_f = x_last_even.float()
    x0 = x_f[..., 0::2]
    x1 = x_f[..., 1::2]
    out0 = x0 * cos - x1 * sin
    out1 = x0 * sin + x1 * cos
    return torch.stack((out0, out1), dim=-1).flatten(-2, -1)


def _patch_sana_wm_tpu_ops() -> None:
    # -------------------------------------------------------------------------
    # TODO: Remove once torch_tpu implements aten::linalg_cross.out and
    # vLLM-Omni SanaWm avoids float64 / complex128 RoPE on devices where
    # supports_float64() is False.
    #
    # Problem:
    # 1. ucpe._world_to_ray_mats calls torch.cross on TPU tensors, failing with
    #    ``aten::linalg_cross.out is not implemented for TPU``.
    # 2. SanaWmWanRotaryPosEmbed builds complex128 (float64) RoPE tables and
    #    moves them to the target device; _apply_rotary_emb and
    #    ucpe._apply_complex_rope cast hidden_states to float64 and call
    #    torch.view_as_complex / view_as_real.
    # Fix: Keep SanaWmWanRotaryPosEmbed complex tables on CPU, stage per-forward
    #   _process_camera_conditions and _prepare_ucpe_rope_tables through CPU,
    #   and evaluate rotary pair rotations in real float32 arithmetic on TPU.
    # -------------------------------------------------------------------------
    from vllm_omni.diffusion.models.sana_wm import pipeline_sana_wm as psw
    from vllm_omni.diffusion.models.sana_wm import sana_wm_transformer as swt
    from vllm_omni.diffusion.models.sana_wm import ucpe

    rope_cls = swt.SanaWmWanRotaryPosEmbed
    if getattr(rope_cls.forward, _SANA_WM_PATCHED, False):
        return

    orig_rope_forward = rope_cls.forward
    orig_process_cam = ucpe._process_camera_conditions
    orig_prep_rope_tables = ucpe._prepare_ucpe_rope_tables
    orig_apply_complex = ucpe._apply_complex_rope
    orig_apply_attn_rope = swt.SanaWmSelfAttention._apply_rotary_emb

    def _tpu_rope_forward(
        self: Any, spatial_shape: tuple[int, int, int], device: torch.device
    ) -> torch.Tensor:
        dev_type = getattr(device, "type", str(device))
        if str(dev_type).startswith("tpu"):
            return orig_rope_forward(self, spatial_shape, torch.device("cpu"))
        return orig_rope_forward(self, spatial_shape, device)

    def _tpu_process_camera_conditions(
        camera_conditions: torch.Tensor,
        hw: tuple[int, int, int],
        patch_size: tuple[int, int, int] = (1, 1, 1),
    ) -> torch.Tensor:
        if camera_conditions.device.type == "tpu":
            raymats = orig_process_cam(
                camera_conditions.cpu().float(), hw, patch_size=patch_size
            )
            return raymats.to(
                device=camera_conditions.device, dtype=camera_conditions.dtype
            )
        return orig_process_cam(camera_conditions, hw, patch_size=patch_size)

    def _tpu_prepare_cam_geometry(
        *,
        camera_conditions: torch.Tensor,
        spatial_shape: tuple[int, int, int],
        patch_size: tuple[int, int, int],
        head_dim: int,
        rotary_emb: torch.Tensor | None,
    ) -> Any:
        geom = orig_prepare_cam_geometry(
            camera_conditions=camera_conditions,
            spatial_shape=spatial_shape,
            patch_size=patch_size,
            head_dim=head_dim,
            rotary_emb=rotary_emb,
        )
        if camera_conditions.device.type == "tpu":
            return ucpe.SanaWmCamGeometry(
                proj_q=geom.proj_q.to(device=camera_conditions.device),
                proj_kv=geom.proj_kv.to(device=camera_conditions.device),
                rope_cos=geom.rope_cos.to(device=camera_conditions.device),
                rope_sin=geom.rope_sin.to(device=camera_conditions.device),
                apply_q=geom.apply_q,
                apply_kv=geom.apply_kv,
                apply_output=geom.apply_output,
            )
        return geom

    orig_prepare_cam_geometry = ucpe.prepare_cam_geometry

    def _tpu_apply_complex_rope(
        hidden_states: torch.Tensor,
        freqs: torch.Tensor,
        *,
        inverse: bool = False,
    ) -> torch.Tensor:
        if hidden_states.device.type == "tpu" or freqs.device != hidden_states.device:
            return _apply_real_pair_rope(hidden_states, freqs, inverse=inverse).to(
                hidden_states.dtype
            )
        return orig_apply_complex(hidden_states, freqs, inverse=inverse)

    def _tpu_apply_attn_rope(
        hidden_states: torch.Tensor, freqs: torch.Tensor
    ) -> torch.Tensor:
        if hidden_states.device.type == "tpu" or freqs.device != hidden_states.device:
            x_perm = hidden_states.permute(0, 1, 3, 2)
            rotated = _apply_real_pair_rope(x_perm, freqs, inverse=False)
            return rotated.permute(0, 1, 3, 2).type_as(hidden_states)
        return orig_apply_attn_rope(hidden_states, freqs)

    orig_ensure_vae = psw.SanaWmPipeline._ensure_vae

    def _tpu_ensure_vae(self: Any, *, device: torch.device, dtype: torch.dtype) -> None:
        orig_ensure_vae(self, device=device, dtype=dtype)
        if self.vae is not None:
            self.vae.use_tiling = False

    del orig_prep_rope_tables
    setattr(_tpu_rope_forward, _SANA_WM_PATCHED, True)
    rope_cls.forward = _tpu_rope_forward
    ucpe._process_camera_conditions = _tpu_process_camera_conditions
    ucpe._apply_complex_rope = _tpu_apply_complex_rope
    ucpe.prepare_cam_geometry = _tpu_prepare_cam_geometry
    swt.prepare_cam_geometry = _tpu_prepare_cam_geometry
    swt.SanaWmSelfAttention._apply_rotary_emb = staticmethod(_tpu_apply_attn_rope)
    psw.SanaWmPipeline._ensure_vae = _tpu_ensure_vae
    logger.info(
        "Applied TPU patch: CPU raymats and float32 real-pair RoPE for SANA-WM."
    )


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


def _find_cached_hf_snapshot(repo_id: str) -> str | None:
    import os
    from pathlib import Path

    hub_cache = os.environ.get("HF_HUB_CACHE")
    hf_home = Path(
        os.environ.get("HF_HOME")
        or (
            Path(hub_cache).parent
            if hub_cache
            else Path.home() / ".cache" / "huggingface"
        )
    )
    safe = "models--" + repo_id.replace("/", "--")
    search_bases = [hf_home / "hub" / safe, hf_home / safe]
    if hub_cache:
        search_bases.insert(0, Path(hub_cache) / safe)
    for base in search_bases:
        snaps = base / "snapshots"
        if snaps.is_dir():
            dirs = sorted(d for d in snaps.iterdir() if d.is_dir())
            if dirs:
                return str(dirs[-1].resolve())
    return None


_CAUSVID_CKPT_SPECS: dict[str, tuple[str, ...]] = {
    "gdhe17/Self-Forcing": ("checkpoints", "self_forcing_dmd.pt"),
    "tianweiy/CausVid": ("autoregressive_checkpoint", "model.pt"),
}


def _resolve_causvid_ckpt_path(preferred_repo: str | None = None) -> str:
    import os
    from pathlib import Path

    explicit_repo = preferred_repo or os.environ.get("VLLM_OMNI_CAUSVID_REPO")
    repos = (
        [explicit_repo]
        if explicit_repo
        else ["gdhe17/Self-Forcing", "tianweiy/CausVid"]
    )
    for repo_id in repos:
        rel_parts = _CAUSVID_CKPT_SPECS.get(repo_id)
        if not rel_parts:
            continue
        snap = _find_cached_hf_snapshot(repo_id)
        if snap:
            cand = Path(snap).joinpath(*rel_parts)
            if cand.is_file():
                return str(cand)
    raise FileNotFoundError(
        f"CausVid student checkpoint for {repos!r} not found in local "
        "HuggingFace cache (set HF_HOME or HF_HUB_CACHE)."
    )


def _patch_causvid_stage_config(stage_mod: Any) -> None:
    orig_resolve = stage_mod.resolve_deploy_yaml
    if getattr(orig_resolve, "_tpu_causvid_patched", False):
        return

    def _tpu_resolve_deploy_yaml(path: Any) -> dict[str, Any]:
        raw = orig_resolve(path)
        if raw.get("pipeline") == "causvid_wan":
            ckpt_path = _resolve_causvid_ckpt_path()
            for st in raw.get("stages", []):
                st["devices"] = "0"
                st["parallel_config"] = {"pipeline_parallel_size": 1}
                mcfg = st.setdefault("model_config", {})
                if ckpt_path and not mcfg.get("causvid_ckpt"):
                    mcfg["causvid_ckpt"] = ckpt_path
                mcfg["ar_diffusion_stage_config"] = {
                    "stage_parallel_size": 1,
                    "max_batch_size": 1,
                    "max_history_chunks": 6,
                }
        return raw

    _tpu_resolve_deploy_yaml._tpu_causvid_patched = True  # type: ignore[attr-defined]
    stage_mod.resolve_deploy_yaml = _tpu_resolve_deploy_yaml


def _patch_causvid_omni_base(omni_base: Any) -> None:
    orig_init = omni_base.OmniBase.__init__
    if getattr(orig_init, "_tpu_causvid_patched", False):
        return

    def _tpu_omni_init(self: Any, model: str, **kwargs: Any) -> None:
        import os

        model_str = str(model)
        matched_repo: str | None = None
        for repo_id in _CAUSVID_CKPT_SPECS:
            safe_id = "models--" + repo_id.replace("/", "--")
            if model == repo_id or safe_id in model_str:
                matched_repo = repo_id
                break
        if matched_repo is not None:
            os.environ["VLLM_OMNI_CAUSVID_REPO"] = matched_repo
            _resolve_causvid_ckpt_path(matched_repo)
            wan_snap = _find_cached_hf_snapshot("Wan-AI/Wan2.1-T2V-1.3B-Diffusers")
            if not wan_snap:
                raise FileNotFoundError(
                    f"Base Wan2.1-T2V-1.3B-Diffusers snapshot for {matched_repo!r} "
                    "was not found in local HuggingFace cache (HF_HOME/HF_HUB_CACHE)."
                )
            model = wan_snap
            kwargs.pop("pipeline_parallel_size", None)
        orig_init(self, model=model, **kwargs)

    _tpu_omni_init._tpu_causvid_patched = True  # type: ignore[attr-defined]
    omni_base.OmniBase.__init__ = _tpu_omni_init


def _patch_causvid_weights(weights_mod: Any) -> None:
    from collections.abc import Mapping
    from pathlib import Path

    orig_load = weights_mod.load_causvid_generator_state
    if getattr(orig_load, "_tpu_causvid_patched", False):
        return

    def _tpu_load_causvid_generator_state(
        path: str | Path,
        *,
        weights_only: bool = True,
    ) -> Mapping[str, torch.Tensor]:
        payload = torch.load(path, map_location="cpu", weights_only=weights_only)
        if isinstance(payload, Mapping):
            for key in ("generator", "generator_ema"):
                sub = payload.get(key)
                if isinstance(sub, Mapping):
                    payload = sub
                    break
        if not isinstance(payload, Mapping) or not all(
            isinstance(v, torch.Tensor) for v in payload.values()
        ):
            return orig_load(path, weights_only=weights_only)
        return payload

    _tpu_load_causvid_generator_state._tpu_causvid_patched = True  # type: ignore[attr-defined]
    weights_mod.load_causvid_generator_state = _tpu_load_causvid_generator_state


def _patch_causvid_paged_attn(pa_mod: Any) -> None:
    import torch.nn.functional as F

    orig_ref = pa_mod._reference_paged_attention
    if getattr(orig_ref, "_tpu_causvid_patched", False):
        return

    def _tpu_reference_paged_attention(
        query: torch.Tensor,
        key_cache: torch.Tensor,
        value_cache: torch.Tensor,
        block_table: torch.Tensor,
        query_start_loc: torch.Tensor,
        seq_lens: torch.Tensor,
        softmax_scale: float,
        *,
        causal: bool,
    ) -> torch.Tensor:
        if query.device.type != "tpu" or causal:
            return orig_ref(
                query,
                key_cache,
                value_cache,
                block_table,
                query_start_loc,
                seq_lens,
                softmax_scale,
                causal=causal,
            )
        outs: list[torch.Tensor] = []
        block_size = key_cache.shape[1]
        qsl_cpu = query_start_loc.cpu().tolist()
        sl_cpu = seq_lens.cpu().tolist()
        for i, kv_len in enumerate(sl_cpu):
            q = query[int(qsl_cpu[i]) : int(qsl_cpu[i + 1])]
            num_blocks = (int(kv_len) + block_size - 1) // block_size
            block_ids = block_table[i, :num_blocks].long()
            k = key_cache.index_select(0, block_ids).flatten(0, 1)[: int(kv_len)]
            v = value_cache.index_select(0, block_ids).flatten(0, 1)[: int(kv_len)]
            q_b = q.transpose(0, 1).unsqueeze(0)
            k_b = k.transpose(0, 1).unsqueeze(0)
            v_b = v.transpose(0, 1).unsqueeze(0)
            out = F.scaled_dot_product_attention(
                q_b, k_b, v_b, scale=float(softmax_scale)
            )
            outs.append(out.squeeze(0).transpose(0, 1))
        return torch.cat(outs, dim=0)

    _tpu_reference_paged_attention._tpu_causvid_patched = True  # type: ignore[attr-defined]
    pa_mod._reference_paged_attention = _tpu_reference_paged_attention


def _patch_causvid_wan_cell(cell_mod: Any) -> None:
    cls = cell_mod.WanCell
    orig_noise = cls._init_noise
    if getattr(orig_noise, "_tpu_causvid_patched", False):
        return

    def _tpu_init_noise(self: Any, chunk: int) -> torch.Tensor:
        gen = torch.Generator(device="cpu")
        gen.manual_seed(self.seed * 1_000_003 + chunk * 4096)
        return torch.randn(
            self.latent_shape, generator=gen, device="cpu", dtype=torch.float32
        ).to(device=self.device, dtype=self.dtype)

    _tpu_init_noise._tpu_causvid_patched = True  # type: ignore[attr-defined]
    cls._init_noise = _tpu_init_noise


def _patch_causvid_transformer(tf_mod: Any) -> None:
    cls = tf_mod.StageWanTransformer
    orig_emb = cls._embedding
    if getattr(orig_emb, "_tpu_causvid_patched", False):
        return

    def _tpu_embedding(
        self: Any,
        step: int,
        timestep: torch.Tensor,
        *,
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> Any:
        return orig_emb(
            self,
            step,
            timestep.clone(),
            batch_size=batch_size,
            device=device,
            dtype=dtype,
        )

    _tpu_embedding._tpu_causvid_patched = True  # type: ignore[attr-defined]
    cls._embedding = _tpu_embedding


def _patch_causvid_pipeline(pipe_mod: Any) -> None:
    from vllm_omni.diffusion.models.causvid_wan import weights as causvid_weights

    _patch_causvid_weights(causvid_weights)
    pipe_mod.load_causvid_generator_state = causvid_weights.load_causvid_generator_state

    cls = pipe_mod.CausVidWanPipeline
    orig_plan = cls._plan_for
    if getattr(orig_plan, "_tpu_causvid_patched", False):
        return

    def _tpu_plan_for(self: Any, req: Any) -> Any:
        sp = getattr(req, "sampling_params", None)
        extra = dict(getattr(sp, "extra_args", None) or {}) if sp is not None else {}
        num_frames = getattr(sp, "num_frames", None)
        if (
            extra.get("num_chunks") is None
            and isinstance(num_frames, int)
            and num_frames > 1
        ):
            latent_frames = (num_frames - 1) // 4 + 1
            extra["num_chunks"] = max(1, (latent_frames + 2) // 3)
            sp.extra_args = extra
        return orig_plan(self, req)

    _tpu_plan_for._tpu_causvid_patched = True  # type: ignore[attr-defined]
    cls._plan_for = _tpu_plan_for

    orig_video_out = cls._video_output

    def _tpu_video_output(self: Any, video: torch.Tensor) -> Any:
        if (
            not self.od_config.video_output_transport.enable_device_postprocess
            and isinstance(video, torch.Tensor)
            and video.ndim == 5
            and video.shape[1] in (3, 4)
            and video.shape[-1] not in (3, 4)
        ):
            video = video.permute(0, 2, 3, 4, 1).contiguous()
        return orig_video_out(self, video)

    cls._video_output = _tpu_video_output
    logger.info("Applied TPU patch: CausVidWan single-stage TPU execution and SDPA.")


@run_once
def _register_causvid_wan_hooks() -> None:
    _register_post_import_hook(
        "vllm_omni.config.stage_config", _patch_causvid_stage_config
    )
    _register_post_import_hook(
        "vllm_omni.entrypoints.omni_base", _patch_causvid_omni_base
    )
    _register_post_import_hook(
        "vllm_omni.experimental.ar_diffusion.kv_cache.paged_attention",
        _patch_causvid_paged_attn,
    )
    _register_post_import_hook(
        "vllm_omni.diffusion.models.causvid_wan.weights",
        _patch_causvid_weights,
    )
    _register_post_import_hook(
        "vllm_omni.diffusion.models.causvid_wan.wan_cell", _patch_causvid_wan_cell
    )
    _register_post_import_hook(
        "vllm_omni.diffusion.models.causvid_wan.transformer",
        _patch_causvid_transformer,
    )
    _register_post_import_hook(
        "vllm_omni.diffusion.models.causvid_wan.pipeline_causvid_wan",
        _patch_causvid_pipeline,
    )


_LTX25_CONV_VAE_PATCHED = "_tpu_ltx25_conv_vae_patched"


def _patch_ltx25_default_conv_vae() -> None:
    # -------------------------------------------------------------------------
    # TODO: Remove once vLLM-Omni defaults LTX-2.5 to ConvVAE on non-CUDA
    # platforms or implements a TPU neighborhood-attention kernel for DiffVAE.
    #
    # Problem: LTX-2.5 defaults ``_ltx2_use_diffusion_decoder`` to True unless
    #   ``extras["ltx2_use_conv_vae"]`` is explicitly True. DiffVAE requires
    #   the CUDA-only ``shi-labs/natten`` kernel and raises RuntimeError at
    #   startup on TPU.
    # Fix: Default ``ltx2_use_conv_vae`` to True on TPU when the caller has not
    #   explicitly set ``extras["ltx2_use_conv_vae"]``.
    # -------------------------------------------------------------------------
    from vllm_omni.diffusion.models.ltx2 import ltx2_components, ltx2_runtime

    orig_fn = ltx2_components._ltx2_use_diffusion_decoder
    if getattr(orig_fn, _LTX25_CONV_VAE_PATCHED, False):
        return

    def _tpu_ltx2_use_diffusion_decoder(od_config: Any, model_version: str) -> bool:
        extras = getattr(od_config, "extras", None) or {}
        if "ltx2_use_conv_vae" not in extras:
            return False
        return orig_fn(od_config, model_version)

    setattr(_tpu_ltx2_use_diffusion_decoder, _LTX25_CONV_VAE_PATCHED, True)
    ltx2_components._ltx2_use_diffusion_decoder = _tpu_ltx2_use_diffusion_decoder
    ltx2_runtime._ltx2_use_diffusion_decoder = _tpu_ltx2_use_diffusion_decoder
    logger.info("Applied TPU patch: default LTX-2.5 to ConvVAE when unset.")


_LTX25_SNAPSHOT_PROFILE_PATCHED = "_tpu_ltx25_snapshot_profile_patched"


def _select_ltx25_snapshot_profile(
    profile: Any, model: str, revision: str | None = None
) -> tuple[Any, bool]:
    from dataclasses import replace

    from vllm_omni.diffusion.models.ltx2 import ltx2_components

    if getattr(profile, "transformer_subfolder", None) != "transformer_full":
        return profile, False
    has_full = bool(
        ltx2_components._load_ltx_metadata_json(
            model, "transformer_full/config.json", revision
        )
    )
    if has_full:
        return profile, False
    has_distilled = bool(
        ltx2_components._load_ltx_metadata_json(
            model, "transformer/config.json", revision
        )
    )
    if not has_distilled:
        return profile, False
    sched_cfg = ltx2_components._load_ltx_metadata_json(
        model, "scheduler/scheduler_config.json", revision
    )
    use_dyn = bool(
        sched_cfg.get(
            "use_dynamic_shifting",
            getattr(profile, "scheduler_use_dynamic_shifting", False),
        )
    )
    shift_term = (
        sched_cfg.get(
            "shift_terminal", getattr(profile, "scheduler_shift_terminal", None)
        )
        if use_dyn
        else sched_cfg.get("shift_terminal")
    )
    return (
        replace(
            profile,
            transformer_subfolder="transformer",
            scheduler_use_dynamic_shifting=use_dyn,
            scheduler_shift_terminal=shift_term,
        ),
        not use_dyn,
    )


def _patch_ltx25_snapshot_profile() -> None:
    from vllm_omni.diffusion.models.ltx2 import ltx2_components, ltx2_runtime

    orig_init = ltx2_components.initialize_pipeline_components
    if getattr(orig_init, _LTX25_SNAPSHOT_PROFILE_PATCHED, False):
        return

    def _tpu_initialize_pipeline_components(pipeline: Any, od_config: Any) -> None:
        model = str(getattr(od_config, "model", ""))
        revision = getattr(od_config, "revision", None)
        new_profile, distilled_scheduler = _select_ltx25_snapshot_profile(
            pipeline.component_profile, model, revision
        )
        pipeline.component_profile = new_profile
        if not distilled_scheduler:
            orig_init(pipeline, od_config)
            return
        orig_validate = ltx2_components.validate_ltx_checkpoint
        try:
            ltx2_components.validate_ltx_checkpoint = (
                lambda scheduler_config, *, expected_kind, pipeline_name: orig_validate(
                    scheduler_config,
                    expected_kind="distilled"
                    if expected_kind == "regular"
                    else expected_kind,
                    pipeline_name=pipeline_name,
                )
            )
            orig_init(pipeline, od_config)
        finally:
            ltx2_components.validate_ltx_checkpoint = orig_validate

    setattr(_tpu_initialize_pipeline_components, _LTX25_SNAPSHOT_PROFILE_PATCHED, True)
    ltx2_components.initialize_pipeline_components = _tpu_initialize_pipeline_components
    ltx2_runtime.initialize_pipeline_components = _tpu_initialize_pipeline_components
    logger.info(
        "Applied TPU patch: select LTX-2.5 transformer subfolder and scheduler "
        "dynamic shifting from snapshot."
    )
