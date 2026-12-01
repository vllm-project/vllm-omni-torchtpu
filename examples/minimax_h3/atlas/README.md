# Atlas Cloud MiniMax-H3 workloads on TPU v7x

`run_atlas.py` runs the three workloads of the Atlas Cloud note "MiniMax-H3
Reference Workloads and H200 Benchmarks" on one TPU v7x host (8 TensorCores)
with vLLM-Omni and vllm-torchtpu. One process loads the model once, sends one
cold request and then `--warm-runs` identical warm requests, and writes for
each request a JSON record and an MP4, plus a `<run_name>_summary.json`.

| `--workload` | Atlas section | Request | Defaults |
| --- | --- | --- | --- |
| `ref2va` | 1 | Reference video `h3_r2v_compare_ref_14s.mp4` (its soundtrack is the reference audio) + 5 reference images, verbatim prompt | 1792x768, 345 frames, 4 forwards, seed 0, `flow_shift` 12, `audio_flow_shift` 3, Turbo `minimax_h3_ref2v_turbo_4step_v0.1_bf16` |
| `i2v` | 2 | `gpt_dragon_1080p.jpg`, verbatim prompt | 1344x768 output (1344x768 content in a 1376x768 canvas, cropped back), 345 frames, 4 forwards, seed 0, `flow_shift` 12, `audio_flow_shift` 3, Turbo `minimax_h3_fl2v_turbo_4step_v1.2_768p_bf16` |
| `t2va` | 3 | Text only | 1344x768, 124 frames, 50 forwards, seed 0, `flow_shift` 12, `audio_flow_shift` 3, no LoRA |

Inputs are read from `--inputs-dir` (default
`/mnt/workspace/h3_tpu/pass66_atlas/inputs`) and must hold the seven Atlas
files under their original names. Checkpoint and adapters come from the local
Hugging Face cache (`MiniMaxAI/MiniMax-H3` revision
`42ed227ee7df40d41602854ae760620d6eb651fe`, `lightx2v/Minimax-h3-Turbo`
revision `1a4a150fc6707329409eb52e5d75a0e987ac1928`); set `HF_HOME` and
`HF_HUB_OFFLINE=1`.

## Options

- `--forwards N`: denoiser forwards. vLLM-Omni counts sigma intervals, so
  `--forwards 4` runs 4 DiT forwards; SGLang's `num_inference_steps=4` runs 3.
- `--precision {bf16,fp8}`: `fp8` quantizes DiT blocks 2..46 online
  (`TpuOmniFp8Config`); blocks 0, 1 and 47..49, modulation, conditioning,
  token refiner, patch, final and text-encoder layers stay BF16/FP32
  (`--fp8-ignored-layers` changes the block list).
- `--lora-file {auto,none,PATH}`: the Turbo adapter is fused into the DiT
  weights in FP32 while the checkpoint loads (`lora_backend="distill"`,
  `(alpha / rank) * --lora-scale * B @ A`, alpha 8, rank 128), before FP8
  quantization. The worker log line `Prepared TPU load-time Turbo LoRA fusion`
  reports `params=208` (50 DiT + 2 refiner blocks x QKV, out, fc1, fc2).
- `--parallel {tp2xu4,u8,tp4xu2,tp8}` (default `tp2xu4`), or `--tp` /
  `--ulysses`; their product must be 8.
- `--flow-shift`, `--audio-flow-shift`: the v1.2 768p FL2VA adapter was
  distilled at `flow_shift` 6; the default 12 is SGLang's default, which the
  Atlas request does not override.
- `--i2v-canvas {1376crop,direct}`: `direct` generates 1344x768 with the image
  resized to 1344x768, as SGLang `861d40f` and vLLM-Omni do.
- `--prompt`, `--size WxH`, `--frames N` (17n+5): overrides, e.g. for `t2va`.
- `--save-noise PATH`: write the seed's initial video and audio noise (the
  pipeline's own CPU-generator draw, with SHA-256 digests) to a `.pt` file.
  `--noise-file PATH` makes every request start from such a file instead
  (`VLLM_OMNI_H3_INITIAL_NOISE_FILE`).
- `--dry-run`: resolve inputs, adapter and noise without starting the engine.

## Timing fields

Stage times come from vLLM-Omni's pipeline profiler, which synchronizes the
TPU before and after each stage:

| Field | Stage |
| --- | --- |
| `text_encode_s` | `encode_prompt` (Qwen3-VL) |
| `cond_vae_encode_s` | `_encode_local_media` (VAE encode of the image / reference media) |
| `denoise_s`, `s_per_forward` | `diffuse` (denoise loop) and `denoise_s / forwards` |
| `video_vae_decode_s` | `video_vae.decode_latent` |
| `audio_decode_s` | `audio_vae.decode_latent` |
| `net_inference_s` | sum of the five stages above; a stage the request does not run (for example `cond_vae_encode_s` for `t2va`) counts as 0 and is listed in `missing_stages` |
| `cpu_media_preprocess_s` | input decode and resize: the harness image load plus the engine's `prepare_encode` stage, or a standalone `prepare_encoder_inputs` run (`cpu_media_preprocess_source` says which); not part of `net_inference_s` |
| `e2e_generate_s` | request wall time in the engine, including its preprocessing and IPC; excludes MP4 encoding |

MP4s are H.264 High `yuv420p` at 24 fps with AAC 32 kHz stereo audio and are
encoded after the timed request. Each record also carries frame and audio
statistics (`video_mean`, `video_min_frame_mean`, `audio_rms`, ...) to catch
black frames or silent audio.

## Example

```bash
export HF_HOME=/mnt/workspace/hf_cache HF_HUB_OFFLINE=1
python examples/minimax_h3/atlas/run_atlas.py --workload i2v \
    --forwards 4 --precision fp8 --warm-runs 3 --out-dir atlas_outputs
```
