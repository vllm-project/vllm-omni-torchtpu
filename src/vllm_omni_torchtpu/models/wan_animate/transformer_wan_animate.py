# Copyright 2025 The Wan Team and The HuggingFace Team. All rights reserved.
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
"""Wan2.2-Animate transformer on vLLM-Omni's Wan2.2 transformer.

Adapted from diffusers' WanAnimateTransformer3DModel
(src/diffusers/models/transformers/transformer_wan_animate.py, v0.42.0).

The 40 transformer blocks, the RoPE, the condition embedder, the weight loader
and the sequence-parallel plan are those of vLLM-Omni's WanTransformer3DModel, so
the TPU patches for Wan apply unchanged. New here: the pose patch embedding, the
motion and face encoders (diffusers' modules) and the face adapter, a
cross-attention from every video token to the face tokens of its latent frame
after every fifth block.
"""

import math
from typing import Any, cast

import torch
import torch.nn as nn
from diffusers.models.modeling_outputs import Transformer2DModelOutput
from diffusers.models.transformers.transformer_wan_animate import (
    WanAnimateFaceBlockCrossAttention,
    WanAnimateFaceEncoder,
)
from diffusers.models.transformers.transformer_wan_animate import (
    WanAnimateMotionEncoder as DiffusersWanAnimateMotionEncoder,
)
from vllm_omni.diffusion.distributed.parallel_state import (
    get_pipeline_parallel_world_size,
    get_sequence_parallel_rank,
)
from vllm_omni.diffusion.forward_context import (
    build_local_sp_padding_mask,
    get_forward_context,
)
from vllm_omni.diffusion.models.wan2_2.wan2_2_transformer import (
    WanTransformer3DModel,
)


class WanAnimateMotionEncoder(DiffusersWanAnimateMotionEncoder):
    """Diffusers' motion encoder with the motion basis computed on the host.

    torch.linalg.qr is not available on TPU, and the signs of its columns decide
    the direction of each motion component, so the basis has to come from the
    same LAPACK routine as the reference.
    """

    def motion_basis(self) -> torch.Tensor:
        """Orthonormal motion directions, shape (out_dim, motion_dim), fp32."""
        weight = self.motion_synthesis_weight.detach().to("cpu", torch.float32)
        basis = torch.linalg.qr(weight + 1e-8)[0]
        return basis.to(self.motion_synthesis_weight.device)

    def encode(self, face_image: torch.Tensor, basis: torch.Tensor) -> torch.Tensor:
        """Motion vectors (N, out_dim) of face crops (N, 3, size, size)."""
        hidden = self.conv_in(face_image)
        for block in self.res_blocks:
            hidden = block(hidden)
        hidden = self.conv_out(hidden).flatten(1)
        for linear in self.motion_network:
            hidden = linear(hidden)
        return hidden.float() @ basis.T


class WanAnimateFaceAdapter(WanAnimateFaceBlockCrossAttention):
    """Cross-attention from video tokens to the face tokens of the same frame.

    Diffusers folds the latent frames into the batch, which needs the full token
    sequence. Under sequence parallelism a shard starts and ends inside a frame
    (720x1280 on 8 ranks: 2.625 frames per rank), so here each token attends to
    all face tokens under a mask that keeps those of its own frame. The result
    is the same, the shapes are equal on every rank, and no collective is needed.
    """

    def forward(  # type: ignore[override]
        self,
        hidden_states: torch.Tensor,
        face_hidden_states: torch.Tensor,
        frame_bias: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            hidden_states: Video tokens, (batch, local tokens, dim).
            face_hidden_states: Face tokens, (batch, latent frames, faces, dim).
            frame_bias: Attention bias from frame_alignment_bias().
        """
        heads = (self.heads, -1)
        face = self.pre_norm_kv(face_hidden_states).flatten(1, 2)
        query = self.norm_q(
            self.to_q(self.pre_norm_q(hidden_states)).unflatten(2, heads)
        )
        key = self.norm_k(self.to_k(face).unflatten(2, heads))
        value = self.to_v(face).unflatten(2, heads)

        # At most ~100 face tokens: plain fp32 attention costs far less than one
        # self-attention, and flash attention takes no mask.
        query, key, value = (x.transpose(1, 2).float() for x in (query, key, value))
        scores = query @ key.transpose(-1, -2) / math.sqrt(query.shape[-1])
        attended = (scores + frame_bias).softmax(dim=-1) @ value
        attended = attended.transpose(1, 2).flatten(2).type_as(hidden_states)
        return self.to_out(attended)


def frame_alignment_bias(
    local_len: int,
    rank: int,
    num_frames: int,
    tokens_per_frame: int,
    faces_per_frame: int,
) -> torch.Tensor:
    """Additive attention bias of shape (local_len, num_frames * faces_per_frame).

    0 where the face token belongs to the latent frame of the video token, a large
    negative number elsewhere. ``rank`` is the sequence-parallel rank: shards are
    contiguous and equally long, so local token i is token rank * local_len + i.
    Padding tokens at the end of the sequence count as part of the last frame;
    they are dropped after the output projection.
    """
    token = torch.arange(local_len) + rank * local_len
    token_frame = (token // tokens_per_frame).clamp(max=num_frames - 1)
    face_frame = torch.arange(num_frames).repeat_interleave(faces_per_frame)
    same_frame = token_frame[:, None] == face_frame[None, :]
    return torch.zeros(same_frame.shape).masked_fill(~same_frame, -1e9)


class WanAnimateTransformer3DModel(WanTransformer3DModel):
    """Wan2.2-Animate DiT: Wan2.1 I2V blocks plus pose and face conditioning."""

    def __init__(
        self,
        *,
        latent_channels: int = 16,
        motion_encoder_channel_sizes: dict[str, int] | None = None,
        motion_encoder_size: int = 512,
        motion_style_dim: int = 512,
        motion_dim: int = 20,
        motion_encoder_dim: int = 512,
        face_encoder_hidden_dim: int = 1024,
        face_encoder_num_heads: int = 4,
        inject_face_latents_blocks: int = 5,
        motion_encoder_batch_size: int = 8,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        if get_pipeline_parallel_world_size() > 1:
            raise ValueError("Wan-Animate does not support pipeline parallelism.")
        config = cast(Any, self.config)
        config.latent_channels = latent_channels
        config.motion_encoder_size = motion_encoder_size
        config.motion_encoder_batch_size = motion_encoder_batch_size
        config.inject_face_latents_blocks = inject_face_latents_blocks

        heads = config.num_attention_heads
        inner_dim = heads * config.attention_head_dim
        self.pose_patch_embedding = nn.Conv3d(
            latent_channels,
            inner_dim,
            kernel_size=config.patch_size,
            stride=config.patch_size,
        )
        # Both encoders run once per segment and are small; fp32 keeps the motion
        # vectors close to the reference.
        self.motion_encoder = WanAnimateMotionEncoder(
            size=motion_encoder_size,
            style_dim=motion_style_dim,
            motion_dim=motion_dim,
            out_dim=motion_encoder_dim,
            channels=motion_encoder_channel_sizes,
        ).float()
        self.face_encoder = WanAnimateFaceEncoder(
            in_dim=motion_encoder_dim,
            out_dim=inner_dim,
            hidden_dim=face_encoder_hidden_dim,
            num_heads=face_encoder_num_heads,
        ).float()
        self.face_adapter = nn.ModuleList(
            WanAnimateFaceAdapter(
                dim=inner_dim,
                heads=heads,
                dim_head=config.attention_head_dim,
                eps=config.eps,
                cross_attention_dim_head=config.attention_head_dim,
            )
            for _ in range(config.num_layers // inject_face_latents_blocks)
        )
        self._frame_bias: tuple[tuple[int, ...], torch.Tensor] | None = None

    def encode_motion(self, face_pixel_values: torch.Tensor) -> torch.Tensor:
        """Face tokens for one segment, computed once and used at every step.

        Args:
            face_pixel_values: Face video in [-1, 1], (batch, 3, frames, size, size).

        Returns:
            (batch, 1 + latent frames, faces per frame, dim). The first frame is
            all zeros: it belongs to the reference image.
        """
        size = cast(Any, self.config).motion_encoder_size
        if face_pixel_values.shape[-2:] != (size, size):
            raise ValueError(
                f"Face frames must be {size}x{size}, got "
                f"{tuple(face_pixel_values.shape[-2:])}."
            )
        batch_size, _, num_frames = face_pixel_values.shape[:3]
        frames = face_pixel_values.float().transpose(1, 2).flatten(0, 1)
        # Fill the last chunk with copies of the last frame, so that every chunk
        # runs the same compiled program.
        chunk = cast(Any, self.config).motion_encoder_batch_size
        padding = -frames.shape[0] % chunk
        if padding:
            frames = torch.cat([frames, frames[-1:].expand(padding, -1, -1, -1)])
        basis = self.motion_encoder.motion_basis()
        motion = torch.cat(
            [self.motion_encoder.encode(part, basis) for part in frames.split(chunk)]
        )
        motion = motion[: batch_size * num_frames].unflatten(0, (batch_size, -1))
        face = self.face_encoder(motion)
        face = torch.cat([torch.zeros_like(face[:, :1]), face], dim=1)
        return face.to(self.dtype)

    def _get_frame_bias(
        self, hidden_states: torch.Tensor, grid: tuple[int, int, int], faces: int
    ) -> torch.Tensor:
        num_frames, height, width = grid
        local_len = hidden_states.shape[1]
        sharded = local_len < num_frames * height * width
        rank = get_sequence_parallel_rank() if sharded else 0
        key = (local_len, rank, num_frames, height * width, faces)
        if self._frame_bias is None or self._frame_bias[0] != key:
            bias = frame_alignment_bias(*key).to(hidden_states.device)
            self._frame_bias = (key, bias)
        return self._frame_bias[1]

    def forward(  # type: ignore[override]
        self,
        hidden_states: torch.Tensor,
        timestep: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        encoder_hidden_states_image: torch.Tensor | None = None,
        pose_hidden_states: torch.Tensor | None = None,
        face_hidden_states: torch.Tensor | None = None,
        return_dict: bool = True,
        attention_kwargs: dict[str, Any] | None = None,
    ) -> tuple[torch.Tensor] | Transformer2DModelOutput:
        """Predict the noise of one segment.

        Args:
            hidden_states: Noise, mask and condition latents, concatenated over
                channels, (batch, 36, 1 + T, H, W). Frame 0 is the reference image.
            timestep: (batch,)
            encoder_hidden_states: UMT5 embeddings, 512 tokens.
            encoder_hidden_states_image: CLIP features of the reference image.
            pose_hidden_states: Pose video latents, (batch, 16, T, H, W).
            face_hidden_states: Output of encode_motion() for the segment.
        """
        if pose_hidden_states is None or face_hidden_states is None:
            raise ValueError("Wan-Animate needs pose and face conditioning.")
        batch_size, _, num_frames, height, width = hidden_states.shape
        if pose_hidden_states.shape[2] + 1 != num_frames:
            raise ValueError(
                f"Expected {num_frames - 1} pose latent frames, got "
                f"{pose_hidden_states.shape[2]}."
            )
        config = cast(Any, self.config)
        p_t, p_h, p_w = config.patch_size
        grid = (num_frames // p_t, height // p_h, width // p_w)

        freqs_cos, freqs_sin = self.rope(hidden_states)
        rotary_emb = (
            freqs_cos[..., 0::2].to(hidden_states.dtype),
            freqs_sin[..., 1::2].to(hidden_states.dtype),
        )

        hidden_states = self.patch_embedding(hidden_states)
        pose = self.pose_patch_embedding(pose_hidden_states)
        # The reference frame has no pose.
        pose = torch.cat([torch.zeros_like(pose[:, :, :1]), pose], dim=2)
        hidden_states = (hidden_states + pose).flatten(2).transpose(1, 2)
        hidden_states = self._sp_shard_point(hidden_states)

        temb, timestep_proj, encoder_hidden_states, image_hidden_states = (
            self.condition_embedder(
                timestep, encoder_hidden_states, encoder_hidden_states_image
            )
        )
        timestep_proj = self.timestep_proj_prepare(timestep_proj, None)
        if image_hidden_states is not None:
            encoder_hidden_states = torch.cat(
                [image_hidden_states, encoder_hidden_states], dim=1
            )

        hidden_states_mask = None
        parallel_config = get_forward_context().omni_diffusion_config.parallel_config
        if parallel_config is not None and parallel_config.mask_sp_padding:
            hidden_states_mask = build_local_sp_padding_mask(
                batch_size, hidden_states.shape[1], hidden_states.device
            )
            if hidden_states_mask is not None and hidden_states_mask.all():
                hidden_states_mask = None

        frame_bias = self._get_frame_bias(
            hidden_states, grid, face_hidden_states.shape[2]
        )
        for index, block in enumerate(self.blocks):
            hidden_states = block(
                hidden_states,
                encoder_hidden_states,
                timestep_proj,
                rotary_emb,
                hidden_states_mask,
                grid,
            )
            adapter, remainder = divmod(index, config.inject_face_latents_blocks)
            if remainder == 0:
                hidden_states = hidden_states + self.face_adapter[adapter](
                    hidden_states, face_hidden_states, frame_bias
                )

        shift, scale = self.output_scale_shift_prepare(temb)
        hidden_states = self.norm_out(
            hidden_states, scale.unsqueeze(1), shift.unsqueeze(1)
        ).type_as(hidden_states)
        hidden_states = self.proj_out(hidden_states)

        hidden_states = hidden_states.reshape(batch_size, *grid, p_t, p_h, p_w, -1)
        hidden_states = hidden_states.permute(0, 7, 1, 4, 2, 5, 3, 6)
        output = hidden_states.flatten(6, 7).flatten(4, 5).flatten(2, 3)
        if not return_dict:
            return (output,)
        return Transformer2DModelOutput(sample=output)
