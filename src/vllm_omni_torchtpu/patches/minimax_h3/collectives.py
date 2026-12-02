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
"""Multi-rank broadcast and object-collective TPU patches for MiniMax-H3."""

from __future__ import annotations

import pickle
from collections.abc import Callable, Sequence
from typing import Any

import torch
import torch.distributed
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

# Header lengths of the upstream shape tensors (ndim + up to N-1 dims).
DIT_META_LEN = 5  # pipeline_minimax_h3._broadcast_tensor: torch.zeros(5)
ENCODER_META_LEN = 8  # MiniMaxH3Pipeline._encoder_group_broadcast_tensor: zeros(8)

_INT32_MAX = 2**31 - 1
_CPU = torch.device("cpu")


# -----------------------------------------------------------------------------
# Whole-tensor metadata / payload broadcast helpers.
# -----------------------------------------------------------------------------


def broadcast_int_list(
    values: Sequence[int] | None,
    length: int,
    *,
    src: int,
    device_group: Any,
    cpu_group: Any,
    device: torch.device,
) -> list[int]:
    """Broadcast a fixed-length list of ints from global rank ``src``.

    ``values`` is ``None`` on non-source ranks. The list is built on the host
    and sent as one whole tensor: over the gloo ``cpu_group`` if there is
    one, otherwise as one int32 device tensor over ``device_group`` between
    device syncs (see ``broadcast_tensor``), read back with one ``tolist()``.
    """
    if values is not None and len(values) != length:
        raise ValueError(f"expected {length} values to broadcast, got {len(values)}")
    if cpu_group is not None:
        if values is None:
            data = torch.zeros(length, dtype=torch.int64, device=_CPU)
        else:
            data = torch.tensor(
                [int(v) for v in values], dtype=torch.int64, device=_CPU
            )
        torch.distributed.broadcast(data, src=src, group=cpu_group)
        return [int(v) for v in data.tolist()]
    if values is None:
        data = torch.zeros(length, dtype=torch.int32, device=device)
    else:
        host_values = [int(v) for v in values]
        if any(abs(v) > _INT32_MAX for v in host_values):
            raise ValueError(f"metadata value out of int32 range: {host_values}")
        data = torch.tensor(host_values, dtype=torch.int32, device=device)
    _synchronize(device)
    torch.distributed.broadcast(data, src=src, group=device_group)
    _synchronize(device)
    return [int(v) for v in data.cpu().tolist()]


def broadcast_shape(
    shape: Sequence[int] | None,
    meta_len: int,
    *,
    src: int,
    device_group: Any,
    cpu_group: Any,
    device: torch.device,
) -> tuple[int, ...]:
    """Broadcast ``[ndim, *shape, 0...]`` (``meta_len`` ints) from ``src``."""
    values = None
    if shape is not None:
        ndim = len(shape)
        if ndim + 1 > meta_len:
            # Upstream also fails here, on the slice assignment, before the
            # collective.
            raise RuntimeError(
                f"cannot broadcast a {ndim}-D tensor: the shape header holds "
                f"at most {meta_len - 1} dimensions"
            )
        values = [ndim, *(int(d) for d in shape)] + [0] * (meta_len - 1 - ndim)
    received = broadcast_int_list(
        values,
        meta_len,
        src=src,
        device_group=device_group,
        cpu_group=cpu_group,
        device=device,
    )
    ndim = received[0]
    return tuple(received[1 : ndim + 1])


def broadcast_tensor(
    tensor: torch.Tensor | None,
    *,
    dtype: torch.dtype,
    device: torch.device,
    src: int,
    is_src: bool,
    device_group: Any,
    cpu_group: Any,
    meta_len: int,
) -> torch.Tensor:
    """Broadcast ``tensor`` from ``src``: shape header, then payload.

    Returns a ``dtype`` tensor on ``device`` on every rank, as the upstream
    helpers do.
    """
    # -------------------------------------------------------------------------
    # TODO: Revisit payload host staging once torch_tpu's tpu_dist backend
    # completes torch.distributed.broadcast on every rank without host staging
    # or sync fences.
    #
    # Upstream: _broadcast_tensor and the encoder-group broadcast send the
    # payload with dist.broadcast over the device group
    # (pipeline_minimax_h3.py:676 and :1649-1722 at vllm-omni 0.34.0).
    #
    # Problem on TPU: a broadcast of a device tensor over the tpu_dist group
    # does not complete on all 8 v7x ranks. Some ranks finish and wait in the
    # next gloo all_gather_object while the others stay blocked in
    # torch_tpu::TpuMemcpyDtoHDirect reading the result. This hung all 8
    # diffusion workers in the Qwen3-VL text encoder, at the first host read
    # after the input-id broadcast (_get_rope_index's .tolist()). An
    # all_reduce over the same group completes; the broadcast also hangs when
    # every rank holds the same tensor. It completes when every rank fences
    # it with torch.accelerator.synchronize() before and after.
    #
    # Fix: with a gloo cpu_group, the source stages the payload on the host,
    # every rank receives into a host tensor and then copies it to the
    # device, so all device queues see the same ops. Without a cpu_group, the
    # device broadcast is fenced by device syncs on every rank.
    # -------------------------------------------------------------------------
    shape = broadcast_shape(
        tuple(tensor.shape) if is_src else None,
        meta_len,
        src=src,
        device_group=device_group,
        cpu_group=cpu_group,
        device=device,
    )
    if cpu_group is not None:
        if is_src:
            payload = tensor.detach().to(device=_CPU, dtype=dtype).contiguous()
        else:
            payload = torch.empty(shape, dtype=dtype, device=_CPU)
        torch.distributed.broadcast(payload, src=src, group=cpu_group)
        return payload.to(device)
    if is_src:
        output = tensor.to(device=device, dtype=dtype).contiguous()
    else:
        output = torch.empty(shape, device=device, dtype=dtype)
    _synchronize(device)
    torch.distributed.broadcast(output, src=src, group=device_group)
    _synchronize(device)
    return output


def _synchronize(device: torch.device) -> None:
    if device.type != "cpu":
        torch.accelerator.synchronize()


# -----------------------------------------------------------------------------
# Object collectives: fallback for groups without a gloo cpu_group. Device
# collectives are fenced with _synchronize, as in broadcast_tensor.
# -----------------------------------------------------------------------------


def _pickle_to_words(obj: Any, device: torch.device) -> tuple[torch.Tensor, int]:
    data = pickle.dumps(obj)
    nbytes = len(data)
    padded = bytearray(data)
    padded.extend(b"\0" * (-nbytes % 4))
    words = torch.frombuffer(padded, dtype=torch.int32).clone()
    return words.to(device), nbytes


def _words_to_obj(words: torch.Tensor, nbytes: int) -> Any:
    return pickle.loads(words.cpu().numpy().tobytes()[:nbytes])


def fallback_broadcast_object_list(
    object_list: list[Any],
    *,
    src: int,
    group: Any,
    device: torch.device,
) -> None:
    """``broadcast_object_list`` with a host-built length header + int32 payload.

    Same contract as ``torch.distributed.broadcast_object_list``: ``src`` is a
    global rank and non-source ranks get ``object_list`` filled in place.
    """
    is_src = torch.distributed.get_rank() == src
    words = None
    header = None
    if is_src:
        words, nbytes = _pickle_to_words(list(object_list), device)
        header = [nbytes, words.numel()]
    nbytes, nwords = broadcast_int_list(
        header, 2, src=src, device_group=group, cpu_group=None, device=device
    )
    if not is_src:
        words = torch.empty(nwords, dtype=torch.int32, device=device)
    _synchronize(device)
    torch.distributed.broadcast(words, src=src, group=group)
    _synchronize(device)
    if not is_src:
        for index, value in enumerate(_words_to_obj(words, nbytes)):
            object_list[index] = value


def fallback_all_gather_object(
    object_list: list[Any],
    obj: Any,
    *,
    group: Any,
    device: torch.device,
) -> None:
    """``all_gather_object`` with host-built length headers + int32 payloads."""
    world_size = torch.distributed.get_world_size(group)
    words, nbytes = _pickle_to_words(obj, device)
    local_header = torch.tensor(
        [nbytes, words.numel()], dtype=torch.int32, device=device
    )
    headers = [
        torch.zeros(2, dtype=torch.int32, device=device) for _ in range(world_size)
    ]
    _synchronize(device)
    torch.distributed.all_gather(headers, local_header, group=group)
    _synchronize(device)
    sizes = [[int(v) for v in header.cpu().tolist()] for header in headers]
    max_words = max(nwords for _, nwords in sizes)
    padding = torch.zeros(max_words - words.numel(), dtype=torch.int32, device=device)
    padded = torch.cat([words, padding])
    gathered = [
        torch.empty(max_words, dtype=torch.int32, device=device)
        for _ in range(world_size)
    ]
    _synchronize(device)
    torch.distributed.all_gather(gathered, padded, group=group)
    _synchronize(device)
    for index, (payload, (rank_nbytes, _)) in enumerate(zip(gathered, sizes)):
        object_list[index] = _words_to_obj(payload, rank_nbytes)


def _is_gloo_group(group: Any) -> bool:
    try:
        return str(torch.distributed.get_backend(group)) == "gloo"
    except Exception:
        return False


def _accelerator_device() -> torch.device:
    accelerator = torch.accelerator.current_accelerator()
    return torch.device(accelerator.type) if accelerator is not None else _CPU


class PipelineDist:
    """Module-local stand-in for ``torch.distributed`` in the H3 pipeline.

    Every attribute forwards to ``torch.distributed`` except the two object
    collectives, which route a device group to its gloo ``cpu_group`` (as
    vLLM and vLLM-Omni's own ``_all_gather_rank_values`` do). The process-wide
    ``torch.distributed`` functions are never replaced.
    """

    def __init__(self, cpu_group_for: Callable[[Any], Any]) -> None:
        self._cpu_group_for = cpu_group_for

    def __getattr__(self, name: str) -> Any:
        return getattr(torch.distributed, name)

    def cpu_group_for(self, group: Any) -> Any:
        return self._cpu_group_for(group)

    def broadcast_object_list(
        self,
        object_list: list[Any],
        src: int | None = None,
        group: Any = None,
        device: torch.device | None = None,
        **kwargs: Any,
    ) -> None:
        cpu_group = self._cpu_group_for(group)
        if cpu_group is not None:
            return torch.distributed.broadcast_object_list(
                object_list, src=src, group=cpu_group, **kwargs
            )
        if kwargs or _is_gloo_group(group):
            return torch.distributed.broadcast_object_list(
                object_list, src=src, group=group, device=device, **kwargs
            )
        return fallback_broadcast_object_list(
            object_list, src=src, group=group, device=_accelerator_device()
        )

    def all_gather_object(
        self, object_list: list[Any], obj: Any, group: Any = None
    ) -> None:
        cpu_group = self._cpu_group_for(group)
        if cpu_group is not None:
            return torch.distributed.all_gather_object(
                object_list, obj, group=cpu_group
            )
        if _is_gloo_group(group):
            return torch.distributed.all_gather_object(object_list, obj, group=group)
        return fallback_all_gather_object(
            object_list, obj, group=group, device=_accelerator_device()
        )


def world_cpu_group(pipeline: Any, group: Any) -> Any:
    """Gloo group of the DiT world coordinator if ``group`` belongs to it."""
    try:
        coordinator = pipeline.get_world_group()
    except Exception:
        return None
    cpu_group = getattr(coordinator, "cpu_group", None)
    if group is getattr(coordinator, "device_group", None) or group is cpu_group:
        return cpu_group
    return None


def patch_pipeline_tensor_broadcasts(pipeline: Any) -> bool:
    # -------------------------------------------------------------------------
    # TODO: vllm-project/vllm-omni#12589
    # replaces the host-built shape/mask header part of this patch once merged
    # (then override
    # OmniTpuPlatform.supports_device_int_header_broadcast() -> False).
    # The payload host staging in broadcast_tensor stays until torch_tpu's
    # tpu_dist completes device dist.broadcast.
    #
    # Upstream: _broadcast_tensor, MiniMaxH3Pipeline._encoder_group_broadcast_tensor
    # and _distribute_encode_inputs (pipeline_minimax_h3.py:648-677,
    # :1649-1722 at vllm-omni 0.34.0) build their shape and mask headers
    # with in-place slice writes into an int64 device tensor (shape[0] =
    # ndim; shape[1:ndim+1] = torch.tensor(...); mask[index] = ...) and read
    # them back with 0-d .item() on as_strided views.
    #
    # Problem on TPU: on 8x v7x the non-source encoder ranks received
    # ndim=0 ("input_ids must be 1-D, got []") and rank 0 halted the
    # SparseCore sequencer in
    # tt_jit_local_scalar_dense_to_copy_copy__as_strided.
    #
    # Fix: headers are built on the host and broadcast as one whole tensor
    # over the coordinator's gloo cpu_group, or as one int32 device tensor
    # if there is none. Payloads go through broadcast_tensor (whose TPU-only
    # host staging stays until tpu_dist fixes device dist.broadcast).
    # -------------------------------------------------------------------------
    cls = getattr(pipeline, "MiniMaxH3Pipeline", None)
    if getattr(pipeline, "_tpu_orig_broadcast_tensor", None) is not None:
        return False
    if (
        cls is None
        or not callable(getattr(pipeline, "_broadcast_tensor", None))
        or not callable(getattr(cls, "_encoder_group_broadcast_tensor", None))
        or not callable(getattr(cls, "_distribute_encode_inputs", None))
    ):
        logger.warning(
            "minimax_h3 patch skipped: patch_pipeline_tensor_broadcasts: "
            "expected broadcast methods not found on pipeline"
        )
        return False

    def _broadcast_tensor(
        tensor: torch.Tensor | None,
        *,
        dtype: torch.dtype,
        device: torch.device,
    ) -> torch.Tensor:
        group, rank, world_size = pipeline._dit_rank_world()
        if world_size == 1:
            if tensor is None:
                raise ValueError("source tensor is required for single-rank execution")
            return tensor.to(device=device, dtype=dtype)
        if rank == 0 and tensor is None:
            raise ValueError("rank 0 must provide a tensor to broadcast")
        return broadcast_tensor(
            tensor,
            dtype=dtype,
            device=device,
            src=0,
            is_src=rank == 0,
            device_group=group,
            cpu_group=world_cpu_group(pipeline, group),
            meta_len=DIT_META_LEN,
        )

    def _encoder_group_broadcast_tensor(
        self: Any,
        tensor: torch.Tensor | None,
        *,
        dtype: torch.dtype,
        device: torch.device,
    ) -> torch.Tensor:
        """Broadcast a tensor from encoder rank 0 over the encoder TP group."""
        group = self.text_encoder_group
        if group.world_size == 1:
            if tensor is None:
                raise ValueError("source tensor is required for single-rank execution")
            return tensor.to(device=device, dtype=dtype)
        if group.rank_in_group == 0 and tensor is None:
            raise ValueError("encoder rank 0 must provide a tensor to broadcast")
        return broadcast_tensor(
            tensor,
            dtype=dtype,
            device=device,
            src=group.ranks[0],
            is_src=group.rank_in_group == 0,
            device_group=group.device_group,
            cpu_group=getattr(group, "cpu_group", None),
            meta_len=ENCODER_META_LEN,
        )

    def _distribute_encode_inputs(
        self: Any,
        ids: torch.Tensor | None,
        vision_kwargs: dict[str, torch.Tensor],
    ) -> torch.Tensor:
        """Fan out encode inputs from encoder rank 0 to the encoder TP ranks."""
        keys = (
            "pixel_values",
            "image_grid_thw",
            "pixel_values_videos",
            "video_grid_thw",
        )
        key_dtypes = {
            "pixel_values": torch.bfloat16,
            "pixel_values_videos": torch.bfloat16,
            "image_grid_thw": torch.long,
            "video_grid_thw": torch.long,
        }
        group = self.text_encoder_group
        device = self.device
        if group.world_size == 1:
            if ids is None:
                raise ValueError("encoder rank 0 must produce input ids")
            return ids.to(device=device, dtype=torch.long)

        is_src = group.rank_in_group == 0
        mask = broadcast_int_list(
            [1 if key in vision_kwargs else 0 for key in keys] if is_src else None,
            len(keys),
            src=group.ranks[0],
            device_group=group.device_group,
            cpu_group=getattr(group, "cpu_group", None),
            device=device,
        )
        ids = self._encoder_group_broadcast_tensor(
            ids if is_src else None, dtype=torch.long, device=device
        )
        for index, key in enumerate(keys):
            if mask[index] == 0:
                continue
            source = vision_kwargs.get(key) if is_src else None
            vision_kwargs[key] = self._encoder_group_broadcast_tensor(
                source,
                dtype=key_dtypes[key],
                device=device,
            )
        return ids

    pipeline._tpu_orig_broadcast_tensor = pipeline._broadcast_tensor
    pipeline._broadcast_tensor = _broadcast_tensor
    cls._tpu_orig_encoder_group_broadcast_tensor = cls._encoder_group_broadcast_tensor
    cls._encoder_group_broadcast_tensor = _encoder_group_broadcast_tensor
    cls._tpu_orig_distribute_encode_inputs = cls._distribute_encode_inputs
    cls._distribute_encode_inputs = _distribute_encode_inputs
    logger.info("minimax_h3 patch installed: patch_pipeline_tensor_broadcasts")
    return True


def patch_pipeline_object_collectives(pipeline: Any) -> bool:
    # -------------------------------------------------------------------------
    # TODO: Remove this patch once the vllm-omni pin includes
    # vllm-project/vllm-omni#10896.
    #
    # Upstream: pipeline_minimax_h3 calls dist.broadcast_object_list (:626,
    # :2876, :2919, :3084) and dist.all_gather_object (:2952 at vllm-omni
    # 0.34.0) on the DiT world device group.
    #
    # Problem on TPU: for a backend that is neither NCCL nor gloo, torch
    # serializes the objects into accelerator tensors and slices them per
    # object with in-place copies and 0-d .item() size reads, the same
    # as_strided / .item() pattern that halts torch_tpu (see
    # patch_pipeline_tensor_broadcasts).
    #
    # Fix: the module's ``dist`` global becomes a PipelineDist shim that
    # sends these two collectives over the world coordinator's gloo
    # cpu_group, as vLLM-Omni already does in
    # diffusion_worker._all_gather_rank_values, with a host-built length
    # header protocol as fallback. torch.distributed itself is not modified.
    # -------------------------------------------------------------------------
    current_dist = getattr(pipeline, "dist", None)
    if isinstance(current_dist, PipelineDist):
        return False
    if current_dist is None:
        logger.warning(
            "minimax_h3 patch skipped: patch_pipeline_object_collectives: "
            "pipeline.dist not found"
        )
        return False
    pipeline._tpu_orig_dist = current_dist
    pipeline.dist = PipelineDist(lambda group: world_cpu_group(pipeline, group))
    logger.info("minimax_h3 patch installed: patch_pipeline_object_collectives")
    return True
