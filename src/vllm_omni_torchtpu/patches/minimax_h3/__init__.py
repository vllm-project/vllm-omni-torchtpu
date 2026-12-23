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
"""TPU runtime patches for the vLLM-Omni MiniMax-H3 pipeline."""

from __future__ import annotations

import sys

from vllm_torchtpu.logger import init_logger

from vllm_omni_torchtpu.patches.minimax_h3.collectives import (
    patch_pipeline_object_collectives,
    patch_pipeline_tensor_broadcasts,
)
from vllm_omni_torchtpu.patches.minimax_h3.compat import (
    PIPELINE_MODULE,
    patch_indexed_modulation,
    patch_video_vae_device_module,
)
from vllm_omni_torchtpu.patches.minimax_h3.compile import (
    disable_tpu_adaln_cache,
    patch_packed_attention_compile_through,
    restore_tpu_adaln_cache,
)
from vllm_omni_torchtpu.patches.minimax_h3.denoise import (
    patch_adaln_projection_cache,
    patch_denoise_branch_timestep_rows,
    patch_denoise_loop_rope_table,
    patch_scheduler_finite_checks,
)
from vllm_omni_torchtpu.patches.minimax_h3.parallelism import (
    patch_ulysses_full_span_embed,
    patch_video_vae_tile_gather,
)
from vllm_omni_torchtpu.patches.minimax_h3.qk_rope import (
    patch_attention_fused_qk_norm_rope,
)

logger = init_logger(__name__)


def apply_minimax_h3_patches() -> bool:
    """Patch the MiniMax-H3 pipeline module if it is already loaded.

    ``apply_omni_model_specific_patches`` runs for every Omni model, so the
    pipeline is looked up in ``sys.modules`` rather than imported: unrelated
    workers never import MiniMax-H3. In an H3 worker the diffusion registry
    imports ``pipeline_minimax_h3`` (and with it ``minimax_h3_transformer``
    and ``indexed_modulation``) before ``MiniMaxH3Pipeline.__init__`` builds
    the attention layers that trigger these patches.
    """
    pipeline = sys.modules.get(PIPELINE_MODULE)
    if pipeline is None:
        logger.debug(
            "Skipping MiniMax-H3 TPU patches: %s is not loaded.", PIPELINE_MODULE
        )
        return False
    patched = patch_pipeline_tensor_broadcasts(pipeline)
    patched = patch_pipeline_object_collectives(pipeline) or patched
    patched = patch_video_vae_device_module(pipeline) or patched
    patched = patch_video_vae_tile_gather(pipeline) or patched
    patched = patch_indexed_modulation() or patched
    patched = patch_adaln_projection_cache() or patched
    patched = patch_denoise_branch_timestep_rows() or patched
    patched = patch_scheduler_finite_checks() or patched
    patched = patch_attention_fused_qk_norm_rope() or patched
    patched = patch_packed_attention_compile_through() or patched
    patched = patch_ulysses_full_span_embed() or patched
    return patch_denoise_loop_rope_table() or patched


__all__ = [
    "PIPELINE_MODULE",
    "apply_minimax_h3_patches",
    "disable_tpu_adaln_cache",
    "patch_adaln_projection_cache",
    "patch_attention_fused_qk_norm_rope",
    "patch_denoise_branch_timestep_rows",
    "patch_denoise_loop_rope_table",
    "patch_indexed_modulation",
    "patch_packed_attention_compile_through",
    "patch_pipeline_object_collectives",
    "patch_pipeline_tensor_broadcasts",
    "patch_scheduler_finite_checks",
    "patch_ulysses_full_span_embed",
    "patch_video_vae_device_module",
    "patch_video_vae_tile_gather",
    "restore_tpu_adaln_cache",
]
