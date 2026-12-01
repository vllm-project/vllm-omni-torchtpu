"""Atlas Cloud MiniMax-H3 reference workloads on TPU (v7x).

Runs one of the three workloads from the Atlas "MiniMax-H3 Reference
Workloads and H200 Benchmarks" note in a single engine process: one cold
request followed by ``--warm-runs`` identical warm requests. Every request
writes a JSON record with a synchronized per-stage timing breakdown and an
MP4 (H.264 High yuv420p 24 fps + AAC 32 kHz stereo, encoded outside the timed
region); a summary JSON aggregates the warm requests.

Workloads (defaults reproduce the Atlas requests):

- ``ref2va``  Section 1. One 14.375 s reference video (its soundtrack is used
  as the reference audio) plus five reference images, 1792x768, 345 frames,
  seed 0, flow_shift 12, audio_flow_shift 3, Turbo
  ``minimax_h3_ref2v_turbo_4step_v0.1_bf16`` fused at load time.
- ``i2v``     Section 2. 1920x1080 dragon image, 1344x768 output, 345 frames,
  seed 0, flow_shift 12, audio_flow_shift 3, Turbo
  ``minimax_h3_fl2v_turbo_4step_v1.2_768p_bf16`` fused at load time. By
  default the image is resized to 1344x768 content inside a 1376x768
  generation canvas and the output is cropped back to 1344x768
  (``--i2v-canvas 1376crop``); ``--i2v-canvas direct`` generates 1344x768.
- ``t2va``    Section 3. 1344x768, 124 frames, 50 forwards, no LoRA.

Turbo adapters are fused into the DiT weights in FP32 while the checkpoint
loads (``lora_backend="distill"``), before online FP8 quantization when
``--precision fp8``. ``--forwards`` is the number of denoiser evaluations
(vLLM-Omni counts sigma intervals; SGLang's ``num_inference_steps=4`` runs 3).

Timing fields per request (seconds, measured by vLLM-Omni's pipeline profiler,
which synchronizes the TPU before and after every stage):

- ``text_encode_s``, ``cond_vae_encode_s``, ``denoise_s`` (+ ``s_per_forward``),
  ``video_vae_decode_s``, ``audio_decode_s``.
- ``net_inference_s`` = sum of the five stages above. Excludes CPU media
  preprocessing, IPC, output encoding and model load.
- ``cpu_media_preprocess_s``: the engine's own media preparation stage when it
  reports one, plus ``harness_media_load_s`` (image decode/resize done here
  before the request) and, with ``--measure-preprocess``, a standalone run of
  vLLM-Omni's ``prepare_encoder_inputs`` (decode, resize, reference video and
  audio extraction) timed outside the request.
- ``e2e_generate_s``: wall time of the request in the engine, which includes
  the engine-side preprocessing and IPC; MP4 encoding is excluded.

Usage, from the repository root inside the venv:

    python examples/minimax_h3/atlas/run_atlas.py --workload i2v \\
        --forwards 4 --precision fp8 --warm-runs 3
"""

from __future__ import annotations

import argparse
import asyncio
import copy
import hashlib
import json
import math
import os
import statistics
import subprocess
import tempfile
import time
import traceback
import wave
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

# A cold Ref2VA request (first-time compiles of the Qwen3-VL and VAE encoders
# over six reference inputs) can outlast vLLM-Omni's 600 s worker RPC wave
# timeout. Set before vLLM-Omni's executor module reads it at import.
os.environ.setdefault("VLLM_OMNI_DLO_DP_WAVE_TIMEOUT", "3600")


def configure_vllm_logging() -> None:
    """Show vLLM / vllm-torchtpu INFO logs, such as the Turbo fusion summary.

    vLLM configures its ``vllm`` logger only from its CLI entry points, so an
    offline script otherwise prints warnings and above only. This runs at
    import, so the spawned diffusion workers, which re-import this module as
    ``__mp_main__``, configure their loggers too. ``VLLM_CONFIGURE_LOGGING=0``
    opts out; ``VLLM_LOGGING_LEVEL`` sets the level.
    """
    try:
        from vllm.logger import _configure_vllm_root_logger

        _configure_vllm_root_logger()
    except Exception as exc:  # noqa: BLE001 - logging setup is best effort
        print(f"[atlas] vLLM logging not configured: {exc!r}", flush=True)


configure_vllm_logging()

DEFAULT_INPUTS_DIR = "/mnt/workspace/h3_tpu/pass66_atlas/inputs"
MODEL_REPO = "MiniMaxAI/MiniMax-H3"
MODEL_REVISION = "42ed227ee7df40d41602854ae760620d6eb651fe"
TURBO_REPO = "lightx2v/Minimax-h3-Turbo"
TURBO_REVISION = "1a4a150fc6707329409eb52e5d75a0e987ac1928"
TURBO_REF2V = "minimax_h3_ref2v_turbo_4step_v0.1_bf16.safetensors"
TURBO_FL2V = "minimax_h3_fl2v_turbo_4step_v1.2_768p_bf16.safetensors"

# Verbatim Atlas prompts (note the double space after "Viking," in Section 1).
REF2VA_PROMPT = (
    "Using Image One the video make sound clip music in English translation , "
    "testosterone Viking,  use images attached to make the image identify of male"
)
I2V_PROMPT = "The camera slowly pushes in with epic bgm. Keep the subject identity."
T2VA_PROMPT = (
    "At night, while their owner sleeps in a bedroom, three cats march in loudly "
    "playing tiny brass instruments, then abruptly file out."
)

REF_VIDEO = "h3_r2v_compare_ref_14s.mp4"
REF_IMAGES = (
    "h3_r2v_compare_img_01.jpg",
    "h3_r2v_compare_img_02.png",
    "h3_r2v_compare_img_03.jpg",
    "h3_r2v_compare_img_04.jpg",
    "h3_r2v_compare_img_05.png",
)
I2V_IMAGE = "gpt_dragon_1080p.jpg"

# Online FP8 on DiT blocks 2..46; the first two and last three blocks, plus
# modulation / conditioning / refiner / patch / final / text-encoder layers
# (TpuOmniFp8Config defaults), stay BF16.
FP8_IGNORED_LAYERS = (
    "blocks.0.*",
    "blocks.1.*",
    "blocks.47.*",
    "blocks.48.*",
    "blocks.49.*",
)

PARALLEL_PRESETS = {
    "tp2xu4": (2, 4),
    "u8": (1, 8),
    "tp4xu2": (4, 2),
    "tp8": (8, 1),
}
NUM_DEVICES = 8
FPS = 24
AUDIO_SAMPLE_RATE = 32000
NOISE_ENV = "VLLM_OMNI_H3_INITIAL_NOISE_FILE"
# Packed-segment token counts and sigma ladders at INFO in the workers.
os.environ.setdefault("VLLM_OMNI_H3_LOG_PACKING", "1")
I2V_CANVAS_WIDTH = 1376

WORKLOADS: dict[str, dict[str, Any]] = {
    "ref2va": {
        "task": "ref2va",
        "partition": "ref2va",
        "width": 1792,
        "height": 768,
        "frames": 345,
        "forwards": 4,
        "flow_shift": 12.0,
        "lora": TURBO_REF2V,
        "aspect_ratio": "21:9",
        "prompt": REF2VA_PROMPT,
    },
    "i2v": {
        "task": "fl2va",
        "partition": "fl2va",
        "width": 1344,
        "height": 768,
        "frames": 345,
        "forwards": 4,
        # SGLang's default for every H3 task; the request does not set it.
        # The v1.2 768p adapter was distilled at 6.0 (pass --flow-shift 6).
        "flow_shift": 12.0,
        "lora": TURBO_FL2V,
        "aspect_ratio": None,
        "prompt": I2V_PROMPT,
    },
    "t2va": {
        "task": "t2va",
        "partition": "fl2va",
        "width": 1344,
        "height": 768,
        "frames": 124,
        "forwards": 50,
        "flow_shift": 12.0,
        "lora": None,
        "aspect_ratio": "16:9",
        "prompt": T2VA_PROMPT,
    },
}

STAGES = {
    "text_encode_s": "encode_prompt",
    "cond_vae_encode_s": "_encode_local_media",
    "denoise_s": "diffuse",
    "video_vae_decode_s": "video_vae.decode_latent",
    "audio_decode_s": "audio_vae.decode_latent",
}
NET_STAGES = tuple(STAGES)


# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--workload", choices=sorted(WORKLOADS), required=True)
    p.add_argument("--inputs-dir", default=DEFAULT_INPUTS_DIR)
    p.add_argument("--out-dir", default="atlas_outputs")
    p.add_argument(
        "--run-name", default=None, help="output file prefix (default: derived)"
    )
    p.add_argument("--forwards", type=int, default=None, help="denoiser forwards")
    p.add_argument("--precision", choices=["bf16", "fp8"], default="bf16")
    p.add_argument(
        "--fp8-ignored-layers",
        nargs="*",
        default=list(FP8_IGNORED_LAYERS),
        help="DiT layer globs kept BF16 under --precision fp8",
    )
    p.add_argument(
        "--lora-file",
        default="auto",
        help=(
            "Turbo .safetensors path, 'auto' (workload default from the HF "
            "cache) or 'none'"
        ),
    )
    p.add_argument("--lora-scale", type=float, default=1.0)
    p.add_argument("--expected-lora-alpha", type=float, default=8.0)
    p.add_argument("--warm-runs", type=int, default=3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--parallel", choices=sorted(PARALLEL_PRESETS), default="tp2xu4")
    p.add_argument("--tp", type=int, default=None, help="override DiT TP of --parallel")
    p.add_argument(
        "--ulysses", type=int, default=None, help="override Ulysses of --parallel"
    )
    p.add_argument("--flow-shift", type=float, default=None)
    p.add_argument("--audio-flow-shift", type=float, default=3.0)
    p.add_argument("--prompt", default=None, help="override the workload prompt")
    p.add_argument("--size", default=None, help="WIDTHxHEIGHT override, e.g. 1344x768")
    p.add_argument(
        "--frames", type=int, default=None, help="frame count (17n+5) override"
    )
    p.add_argument(
        "--i2v-canvas",
        choices=["1376crop", "direct"],
        default="1376crop",
        help="i2v: 1344x768 content in a 1376x768 canvas cropped back (default), "
        "or generate 1344x768 directly",
    )
    p.add_argument(
        "--noise-file", default=None, help=".pt with initial video/audio noise"
    )
    p.add_argument(
        "--save-noise", default=None, help="write the seed's initial noise to .pt"
    )
    p.add_argument(
        "--model", default=MODEL_REPO, help="repo id or local checkpoint path"
    )
    p.add_argument("--model-revision", default=MODEL_REVISION)
    p.add_argument(
        "--enforce-eager", action=argparse.BooleanOptionalAction, default=True
    )
    p.add_argument(
        "--measure-preprocess",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="time vLLM-Omni prepare_encoder_inputs standalone before each request",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="resolve inputs/config (and --save-noise) without starting the engine",
    )
    return p.parse_args(argv)


def resolve_config(args: argparse.Namespace) -> dict[str, Any]:
    wl = dict(WORKLOADS[args.workload])
    width, height = wl["width"], wl["height"]
    if args.size:
        w, _, h = args.size.lower().partition("x")
        width, height = int(w), int(h)
    frames = int(args.frames or wl["frames"])
    if (frames - 5) % 17 != 0 or frames < 5:
        raise SystemExit(f"--frames must be on the 17n+5 grid, got {frames}")
    forwards = int(args.forwards or wl["forwards"])
    tp, ulysses = PARALLEL_PRESETS[args.parallel]
    tp = int(args.tp or tp)
    ulysses = int(args.ulysses or ulysses)
    if tp * ulysses != NUM_DEVICES:
        raise SystemExit(f"tp ({tp}) x ulysses ({ulysses}) must equal {NUM_DEVICES}")
    gen_width, crop_x = width, 0
    if args.workload == "i2v" and args.i2v_canvas == "1376crop":
        if width >= I2V_CANVAS_WIDTH:
            raise SystemExit("--i2v-canvas 1376crop needs an output narrower than 1376")
        gen_width = I2V_CANVAS_WIDTH
        crop_x = (gen_width - width) // 2
    lora = args.lora_file
    if lora == "auto":
        lora = wl["lora"]
    elif lora.lower() == "none":
        lora = None
    cfg = {
        "workload": args.workload,
        "task": wl["task"],
        "partition": wl["partition"],
        "prompt": args.prompt if args.prompt is not None else wl["prompt"],
        "width": width,
        "height": height,
        "gen_width": gen_width,
        "gen_height": height,
        "crop_x": crop_x,
        "frames": frames,
        "forwards": forwards,
        "seed": int(args.seed),
        "flow_shift": float(
            args.flow_shift if args.flow_shift is not None else wl["flow_shift"]
        ),
        "audio_flow_shift": float(args.audio_flow_shift),
        "aspect_ratio": wl["aspect_ratio"],
        "precision": args.precision,
        "tp": tp,
        "ulysses": ulysses,
        "lora": lora,
        "i2v_canvas": args.i2v_canvas if args.workload == "i2v" else None,
    }
    cfg["latent"] = latent_geometry(cfg["gen_width"], cfg["gen_height"], frames)
    parallel = f"tp{tp}xu{ulysses}" if tp > 1 else f"u{ulysses}"
    canvas = f"_{args.i2v_canvas}" if args.workload == "i2v" else ""
    cfg["run_name"] = args.run_name or (
        f"{args.workload}_{width}x{height}{canvas}_{frames}f_{args.precision}_"
        f"{forwards}fwd_fs{cfg['flow_shift']:g}_{parallel}_"
        f"{'lora' if lora else 'nolora'}{'_noisefile' if args.noise_file else ''}"
    )
    return cfg


def latent_geometry(width: int, height: int, frames: int) -> dict[str, int]:
    """Latent shapes of vLLM-Omni's MiniMax-H3 shape planner (17n+5 frames)."""
    return {
        "latent_t": ((frames - 5) // 17) * 5 + 2,
        "latent_h": height // 16,
        "latent_w": width // 16,
        "audio_t": int(round(frames / FPS * 40.0)),
    }


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_tensor(t: Any) -> str:
    return hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def resolve_model_path(model: str, revision: str | None) -> str:
    if Path(model).exists():
        return os.path.abspath(model)
    try:
        import huggingface_hub

        return huggingface_hub.snapshot_download(
            repo_id=model, revision=revision, local_files_only=True
        )
    except Exception as exc:  # noqa: BLE001 - fall back to the engine's resolver
        print(f"[atlas] using repo id {model!r} (local snapshot not found: {exc})")
        return model


def resolve_lora(
    name_or_path: str | None, expected_alpha: float | None
) -> dict[str, Any] | None:
    if name_or_path is None:
        return None
    path = Path(name_or_path)
    if not path.is_file():
        import huggingface_hub

        path = Path(
            huggingface_hub.hf_hub_download(
                repo_id=TURBO_REPO,
                filename=name_or_path,
                revision=TURBO_REVISION,
                local_files_only=True,
            )
        )
    # Keep the symlink name: the Turbo filename carries the adapter contract.
    path = Path(os.path.abspath(path))
    from safetensors import safe_open
    from vllm_omni.diffusion.models.minimax_h3 import lora as h3_lora

    spec = h3_lora.parse_turbo_filename(path.name)
    if spec is None:
        raise SystemExit(f"{path.name} is not a MiniMax-H3 Turbo adapter filename")
    with safe_open(str(path), framework="pt", device="cpu") as ckpt:
        meta = ckpt.metadata() or {}
        num_tensors = len(list(ckpt.keys()))
    alpha = float(meta.get("alpha", spec.alpha))
    if expected_alpha is not None and not math.isclose(alpha, expected_alpha):
        raise SystemExit(f"{path.name}: alpha={alpha} != expected {expected_alpha}")
    return {
        "path": str(path),
        "filename": path.name,
        "sha256": sha256_file(path),
        "task_family": spec.task_family,
        "spec_denoise_steps": spec.denoise_steps,
        "spec_video_shift": spec.video_shift,
        "rank": spec.rank,
        "alpha": alpha,
        "num_tensors": num_tensors,
        "metadata": meta,
    }


# --------------------------------------------------------------------------
# Inputs and noise
# --------------------------------------------------------------------------


def load_rgb(path: Path) -> Image.Image:
    from PIL import ImageOps

    with Image.open(path) as im:
        return ImageOps.exif_transpose(im).convert("RGB")


def i2v_canvas_image(src: Image.Image, cfg: dict[str, Any]) -> Image.Image:
    """Resize to the output size; for 1376crop, edge-pad into the wider canvas."""
    content = src.resize((cfg["width"], cfg["height"]), Image.Resampling.LANCZOS)
    if cfg["gen_width"] == cfg["width"]:
        return content
    pad_l = cfg["crop_x"]
    pad_r = cfg["gen_width"] - cfg["width"] - pad_l
    arr = np.pad(np.asarray(content), ((0, 0), (pad_l, pad_r), (0, 0)), mode="edge")
    return Image.fromarray(arr)


def build_mm_data(
    cfg: dict[str, Any], inputs_dir: Path
) -> tuple[dict[str, Any], float]:
    """Load the workload's media; returns (multi_modal_data, seconds spent)."""
    t0 = time.perf_counter()
    mm: dict[str, Any] = {}
    if cfg["workload"] == "ref2va":
        video = inputs_dir / REF_VIDEO
        if not video.is_file():
            raise SystemExit(f"missing reference video {video}")
        # vLLM-Omni orders reference conditions as images, then videos (with
        # their soundtrack as the reference audio).
        mm["image"] = [load_rgb(inputs_dir / name) for name in REF_IMAGES]
        mm["video"] = [str(video.resolve())]
    elif cfg["workload"] == "i2v":
        mm["image"] = i2v_canvas_image(load_rgb(inputs_dir / I2V_IMAGE), cfg)
    return mm, time.perf_counter() - t0


def make_initial_noise(cfg: dict[str, Any]) -> tuple[Any, Any]:
    """The pipeline's own CPU-generator initial noise for ``cfg['seed']``."""
    from vllm_omni.diffusion.models.minimax_h3.pipeline_minimax_h3 import (
        MiniMaxH3Pipeline,
    )

    g = cfg["latent"]
    return MiniMaxH3Pipeline._initial_noise(
        None,
        seed=cfg["seed"],
        latent_t=g["latent_t"],
        latent_h=g["latent_h"],
        latent_w=g["latent_w"],
        audio_t=g["audio_t"],
    )


def save_noise(path: str, cfg: dict[str, Any]) -> dict[str, Any]:
    import torch

    video, audio = make_initial_noise(cfg)
    meta = {
        "seed": cfg["seed"],
        "width": cfg["gen_width"],
        "height": cfg["gen_height"],
        "num_frames": cfg["frames"],
        **cfg["latent"],
        "video_shape": list(video.shape),
        "audio_shape": list(audio.shape),
        "video_sha256": sha256_tensor(video),
        "audio_sha256": sha256_tensor(audio),
    }
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"video_rows": video, "audio_rows": audio, "meta": meta}, path)
    return {"path": os.path.abspath(path), **meta}


def check_noise_file(path: str, cfg: dict[str, Any]) -> dict[str, Any]:
    import torch

    payload = torch.load(path, map_location="cpu", weights_only=True)
    g = cfg["latent"]
    want_v = (g["latent_t"] * (g["latent_h"] // 2) * (g["latent_w"] // 2), 96)
    want_a = (g["audio_t"] * 2, 32)
    video, audio = payload["video_rows"], payload["audio_rows"]
    if tuple(video.shape) != want_v or tuple(audio.shape) != want_a:
        raise SystemExit(
            f"{path}: noise shapes video={tuple(video.shape)} "
            f"audio={tuple(audio.shape)} "
            f"do not match this request ({want_v}, {want_a})"
        )
    return {
        "path": os.path.abspath(path),
        "video_sha256": sha256_tensor(video),
        "audio_sha256": sha256_tensor(audio),
    }


# --------------------------------------------------------------------------
# Engine
# --------------------------------------------------------------------------


def engine_kwargs(
    cfg: dict[str, Any], args: argparse.Namespace, model_path: str
) -> dict[str, Any]:
    kw: dict[str, Any] = {
        "model": model_path,
        "task_type": cfg["partition"],
        "trust_remote_code": True,
        "tensor_parallel_size": cfg["tp"],
        "ulysses_degree": cfg["ulysses"],
        "text_encoder_tp_size": NUM_DEVICES,
        "vae_patch_parallel_size": NUM_DEVICES,
        "data_parallel_size": 1,
        "num_gpus": NUM_DEVICES,
        "enforce_eager": bool(args.enforce_eager),
        "vae_parallel_mode": "tile",
        "vae_use_tiling": True,
        "enable_diffusion_pipeline_profiler": True,
        "stage_init_timeout": 3600,
        "init_timeout": 3600,
    }
    if cfg["precision"] == "fp8":
        kw["quantization_config"] = {
            "transformer": {
                "method": "fp8",
                "ignored_layers": list(args.fp8_ignored_layers),
            },
            "default": None,
        }
    if cfg["lora_info"] is not None:
        kw["lora_backend"] = "distill"
        kw["lora_path"] = cfg["lora_info"]["path"]
        kw["lora_scale"] = float(args.lora_scale)
    return kw


def sampling_params(engine: Any, cfg: dict[str, Any]) -> list[Any]:
    params = copy.deepcopy(engine.default_sampling_params_list)
    diff = params[0]
    diff.width = cfg["gen_width"]
    diff.height = cfg["gen_height"]
    diff.num_frames = cfg["frames"]
    diff.fps = FPS
    diff.num_inference_steps = cfg["forwards"]
    diff.seed = cfg["seed"]
    extra: dict[str, Any] = {
        "task": cfg["task"],
        "flow_shift": cfg["flow_shift"],
        "audio_flow_shift": cfg["audio_flow_shift"],
    }
    if cfg["aspect_ratio"]:
        extra["aspect_ratio"] = cfg["aspect_ratio"]
    if cfg["task"] == "fl2va":
        extra["frame_indices"] = [0]
    diff.extra_args = extra
    return params


def standalone_preprocess_s(prompt: dict[str, Any], params: list[Any]) -> float | None:
    try:
        from vllm_omni.model_executor.models.minimax_h3.encoder_processing import (
            prepare_encoder_inputs,
        )

        t0 = time.perf_counter()
        prepare_encoder_inputs(copy.deepcopy(prompt), copy.deepcopy(params[0]))
        return time.perf_counter() - t0
    except Exception as exc:  # noqa: BLE001 - optional measurement
        print(f"[atlas] standalone prepare_encoder_inputs failed: {exc!r}")
        return None


def stage_breakdown(raw: dict[str, float], forwards: int) -> dict[str, Any]:
    def pick(suffix: str) -> float | None:
        for key, value in raw.items():
            if key == suffix or key.endswith("." + suffix):
                return float(value)
        return None

    out: dict[str, Any] = {name: pick(target) for name, target in STAGES.items()}
    out["engine_media_preprocess_s"] = pick("prepare_encode")
    out["pipeline_forward_s"] = pick("forward")
    known = [out[name] for name in NET_STAGES]
    # A stage the request does not run (e.g. cond_vae_encode for t2va) counts
    # as 0 s; missing_stages lists them so a profiler key change cannot hide.
    out["missing_stages"] = [name for name in NET_STAGES if out[name] is None]
    out["net_inference_s"] = (
        sum(v for v in known if v is not None)
        if any(v is not None for v in known)
        else None
    )
    out["s_per_forward"] = (
        out["denoise_s"] / forwards if out["denoise_s"] is not None else None
    )
    return out


# --------------------------------------------------------------------------
# Output
# --------------------------------------------------------------------------


def save_mp4(frames: np.ndarray, audio: np.ndarray | None, path: Path) -> None:
    """(T, H, W, 3) uint8 + (2, N) float audio -> H.264 High yuv420p / AAC 32 kHz."""
    import imageio_ffmpeg

    _, h, w, _ = frames.shape
    wav_path = None
    cmd = [
        imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error",
        "-f", "rawvideo", "-vcodec", "rawvideo", "-s", f"{w}x{h}",
        "-pix_fmt", "rgb24", "-r", str(FPS), "-i", "-",
    ]  # fmt: skip
    try:
        if audio is not None:
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
                wav_path = f.name
            with wave.open(wav_path, "wb") as wf:
                wf.setnchannels(2)
                wf.setsampwidth(2)
                wf.setframerate(AUDIO_SAMPLE_RATE)
                wf.writeframes(audio_to_int16(audio).tobytes())
            cmd += ["-i", wav_path]
        cmd += [
            "-c:v",
            "libx264",
            "-profile:v",
            "high",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            "18",
        ]
        if wav_path is not None:
            cmd += [
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                "-ar",
                str(AUDIO_SAMPLE_RATE),
                "-ac",
                "2",
            ]
        cmd += ["-shortest", str(path)] if wav_path is not None else [str(path)]
        proc = subprocess.run(cmd, input=frames.tobytes(), capture_output=True)
        if proc.returncode != 0:
            raise RuntimeError(f"ffmpeg failed: {proc.stderr.decode(errors='replace')}")
    finally:
        if wav_path is not None and os.path.exists(wav_path):
            os.remove(wav_path)


def audio_to_int16(audio: np.ndarray) -> np.ndarray:
    a = np.asarray(audio)
    if a.ndim == 3:
        a = a[0]
    if a.ndim == 2 and a.shape[0] == 2:
        a = a.T  # (N, 2) interleaved
    if a.dtype.kind == "f":
        a = (np.clip(a, -1.0, 1.0) * 32767.0).astype(np.int16)
    return np.ascontiguousarray(a)


def media_stats(frames: np.ndarray, audio: np.ndarray | None) -> dict[str, Any]:
    f = frames.astype(np.float32)
    stats: dict[str, Any] = {
        "video_shape": list(frames.shape),
        "video_mean": float(f.mean()),
        "video_std": float(f.std()),
        "video_min_frame_mean": float(f.reshape(f.shape[0], -1).mean(axis=1).min()),
        "video_temporal_diff_mean": float(
            np.abs(np.diff(f[:, ::4, ::4], axis=0)).mean()
        )
        if frames.shape[0] > 1
        else 0.0,
    }
    if audio is not None:
        a = np.asarray(audio, dtype=np.float32)
        stats.update(
            audio_shape=list(a.shape),
            audio_seconds=float(a.shape[-1] / AUDIO_SAMPLE_RATE),
            audio_rms=float(np.sqrt(np.mean(np.square(a)))),
            audio_peak=float(np.max(np.abs(a))),
            audio_finite=bool(np.isfinite(a).all()),
        )
    return stats


def summarize(records: list[dict[str, Any]]) -> dict[str, Any]:
    keys = [
        "net_inference_s", "e2e_generate_s", "text_encode_s", "cond_vae_encode_s",
        "denoise_s", "s_per_forward", "video_vae_decode_s", "audio_decode_s",
        "engine_media_preprocess_s", "harness_media_load_s",
        "standalone_preprocess_s", "cpu_media_preprocess_s", "pipeline_forward_s",
    ]  # fmt: skip
    out: dict[str, Any] = {}
    for key in keys:
        vals = [r[key] for r in records if r.get(key) is not None]
        if vals:
            out[key] = {
                "mean": statistics.mean(vals),
                "median": statistics.median(vals),
                "min": min(vals),
                "max": max(vals),
                "n": len(vals),
            }
    return out


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------


async def run(
    args: argparse.Namespace, cfg: dict[str, Any], out_dir: Path
) -> dict[str, Any]:
    from vllm_omni.entrypoints.async_omni import AsyncOmni

    model_path = resolve_model_path(args.model, args.model_revision)
    kw = engine_kwargs(cfg, args, model_path)
    print(f"[atlas] engine kwargs: {json.dumps(kw, default=str)}", flush=True)
    t0 = time.perf_counter()
    engine = AsyncOmni(**kw)
    engine_init_s = time.perf_counter() - t0
    print(f"[atlas] engine ready in {engine_init_s:.1f}s", flush=True)

    records: list[dict[str, Any]] = []
    try:
        for idx in range(1 + args.warm_runs):
            phase = "cold" if idx == 0 else "warm"
            mm, harness_load_s = build_mm_data(cfg, Path(args.inputs_dir))
            prompt = {"prompt": cfg["prompt"], "multi_modal_data": mm}
            params = sampling_params(engine, cfg)
            pre_s = (
                standalone_preprocess_s(prompt, params)
                if args.measure_preprocess
                else None
            )

            t_gen = time.perf_counter()
            final = None
            async for output in engine.generate(
                prompt=prompt,
                request_id=f"{cfg['run_name']}-{idx}",
                sampling_params_list=params,
            ):
                if output.finished:
                    final = output
            e2e_s = time.perf_counter() - t_gen
            if final is None:
                raise RuntimeError(f"request {idx} returned no finished output")

            # ---- outside the timed region ----
            frames = np.asarray(final.images[0])
            if cfg["crop_x"]:
                frames = frames[:, :, cfg["crop_x"] : cfg["crop_x"] + cfg["width"]]
            frames = np.ascontiguousarray(frames)
            mm_out = getattr(final, "multimodal_output", None) or {}
            audio = mm_out.get("audio")
            audio = np.asarray(audio) if audio is not None else None
            raw = {
                k: float(v)
                for k, v in (getattr(final, "stage_durations", None) or {}).items()
            }
            rec: dict[str, Any] = {
                "run_name": cfg["run_name"],
                "request_index": idx,
                "phase": phase,
                "e2e_generate_s": e2e_s,
                "harness_media_load_s": harness_load_s,
                "standalone_preprocess_s": pre_s,
                **stage_breakdown(raw, cfg["forwards"]),
                "forwards": cfg["forwards"],
                "peak_memory_mb": getattr(final, "peak_memory_mb", None),
                "raw_stage_durations": raw,
            }
            engine_pre = rec["engine_media_preprocess_s"]
            rec["cpu_media_preprocess_s"] = harness_load_s + (
                engine_pre if engine_pre is not None else (pre_s or 0.0)
            )
            rec["cpu_media_preprocess_source"] = (
                "harness_media_load + engine prepare_encode stage"
                if engine_pre is not None
                else "harness_media_load + standalone prepare_encoder_inputs"
                if pre_s is not None
                else "harness_media_load only"
            )
            rec.update(media_stats(frames, audio))
            mp4 = out_dir / f"{cfg['run_name']}_req{idx}_{phase}.mp4"
            t_mux = time.perf_counter()
            save_mp4(frames, audio, mp4)
            rec["mp4_encode_s"] = time.perf_counter() - t_mux
            rec["mp4"] = str(mp4)
            rec["mp4_sha256"] = sha256_file(mp4)
            (out_dir / f"{cfg['run_name']}_req{idx}_{phase}.json").write_text(
                json.dumps(rec, indent=2) + "\n"
            )
            records.append(rec)
            fmt = lambda v: "n/a" if v is None else f"{v:.3f}"  # noqa: E731
            print(
                f"[atlas] {cfg['run_name']} req{idx} ({phase}): "
                f"net={fmt(rec['net_inference_s'])}s e2e={e2e_s:.3f}s "
                f"text={fmt(rec['text_encode_s'])} "
                f"cond={fmt(rec['cond_vae_encode_s'])} "
                f"denoise={fmt(rec['denoise_s'])} ({fmt(rec['s_per_forward'])}/fwd) "
                f"vdec={fmt(rec['video_vae_decode_s'])} "
                f"adec={fmt(rec['audio_decode_s'])} "
                f"cpu_pre={fmt(rec['cpu_media_preprocess_s'])} -> {mp4.name}",
                flush=True,
            )
    finally:
        engine.close()
    return {
        "engine_init_s": engine_init_s,
        "model_path": model_path,
        "records": records,
    }


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = resolve_config(args)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg["lora_info"] = resolve_lora(cfg["lora"], args.expected_lora_alpha)
    if (
        cfg["lora_info"]
        and args.forwards
        and cfg["lora_info"]["spec_denoise_steps"] != cfg["forwards"]
    ):
        print(
            f"[atlas] note: {cfg['lora_info']['filename']} is a "
            f"{cfg['lora_info']['spec_denoise_steps']}-step adapter, "
            f"running {cfg['forwards']} forwards"
        )
    noise_info = {}
    if args.save_noise:
        noise_info["saved"] = save_noise(args.save_noise, cfg)
        print(
            f"[atlas] saved initial noise: {json.dumps(noise_info['saved'])}",
            flush=True,
        )
    if args.noise_file:
        noise_info["override"] = check_noise_file(args.noise_file, cfg)
        os.environ[NOISE_ENV] = noise_info["override"]["path"]
    if args.dry_run:
        mm, load_s = build_mm_data(cfg, Path(args.inputs_dir))
        print(
            json.dumps(
                {
                    "dry_run": True,
                    "config": cfg,
                    "media": {
                        k: (
                            [getattr(x, "size", x) for x in v]
                            if isinstance(v, list)
                            else getattr(v, "size", v)
                        )
                        for k, v in mm.items()
                    },
                    "harness_media_load_s": load_s,
                    "noise": noise_info,
                },
                indent=2,
                default=str,
            )
        )
        return 0

    started = time.time()
    try:
        result = asyncio.run(run(args, cfg, out_dir))
        error = None
    except Exception as exc:  # noqa: BLE001 - recorded in the summary
        traceback.print_exc()
        result, error = {"records": []}, repr(exc)
    warm = [r for r in result["records"] if r["phase"] == "warm"]
    summary = {
        "run_name": cfg["run_name"],
        "started_unix": started,
        "error": error,
        "config": cfg,
        "args": vars(args),
        "noise": noise_info,
        "engine_init_s": result.get("engine_init_s"),
        "model_path": result.get("model_path"),
        "model_revision": args.model_revision,
        "cold": next((r for r in result["records"] if r["phase"] == "cold"), None),
        "warm_summary": summarize(warm),
        "requests": [
            {
                k: r[k]
                for k in (
                    "request_index",
                    "phase",
                    "net_inference_s",
                    "e2e_generate_s",
                    "mp4",
                )
            }
            for r in result["records"]
        ],
    }
    path = out_dir / f"{cfg['run_name']}_summary.json"
    path.write_text(json.dumps(summary, indent=2, default=str) + "\n")
    print(f"[atlas] wrote {path}", flush=True)
    return 1 if error else 0


if __name__ == "__main__":
    raise SystemExit(main())
