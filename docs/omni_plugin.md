# Omni (vLLM-Omni on TPU)

This package is the TPU platform plugin for
[vLLM-Omni](https://github.com/vllm-project/vllm-omni). vLLM-Omni loads it
through the `vllm_omni.platform_plugins` entry point `torchtpu_omni`
(`vllm_omni_torchtpu:register_omni_tpu_platform`), which returns
`vllm_omni_torchtpu.platform.OmniTpuPlatform` when TPU chips are present.
It also registers the `vllm_omni.general_plugins` entry point `torchtpu_omni`
(`vllm_omni_torchtpu:register_omni_general_plugins`), which vLLM-Omni runs in
every process. On TPU, that hook applies the patches that must be in place
before a diffusion engine starts.
vLLM's own platform (`TpuPlatform`) comes from `vllm-torchtpu-core`'s
`torchtpu` entry point in `vllm.platform_plugins`; this package registers no
vLLM platform plugin, so a `VLLM_PLUGINS` allowlist must name both `torchtpu`
and `torchtpu_omni` (see [installation.md](installation.md#vllm_plugins-setting)).
Model code comes from vLLM-Omni; TPU fixes are applied as runtime patches.

## Environment variables

| Variable | Default | Description |
| :--- | :--- | :--- |
| `VLLM_OMNI_COMPILE` | `"0"` | Selects the opt-in DiT `torch.compile` mode for the `torch_tpu` `"tpu"` backend (`dynamic=False`). `"0"` keeps the DiT eager. `"regional"` compiles each repeated transformer block (and wraps blocks of allow-listed DiTs — FLUX, FLUX.2, Qwen-Image, Wan — as `torch_tpu` SPMD-safe regions so sequence-parallel collectives stay inside the compiled program), and `"full"` compiles the whole DiT (case-insensitive). In `"regional"` mode the plugin copies each compiled block's tensor inputs to storage offset 0 with canonical strides so every sequence-parallel rank runs the same block program; `"full"` mode installs no block-level stride shim. Requires Omni `enforce_eager=False`. Pipelines that define their own `setup_compile()` stay eager. Diffusion workers scope their compiled executables through `torch.compiler.config.cache_key_tag`. |
| `VLLM_OMNI_COMPILE_RECOMPILE_LIMIT` | `64` | When `VLLM_OMNI_COMPILE` is not `"0"`, raises `torch._dynamo.config.recompile_limit` (and `accumulated_recompile_limit` if it is lower) to at least this value. Each new prompt length is one more static-shape compile of a DiT block; a rank that runs out of recompiles falls back to eager while its sequence-parallel peers stay compiled. Values below `8` (Dynamo's default) are raised to `8` with a warning. A non-integer value raises `ValueError` when the model loads. With `VLLM_OMNI_COMPILE=0` the Dynamo config is left untouched. |

## Roadmap

See [ROADMAP.md](ROADMAP.md).

## Contributing

Before you work on a new feature, bug fix, or model in `vllm-omni-torchtpu`:

1. Open an issue in this repository first to propose the change.
2. Wait for a repository maintainer (see
   [`.github/CODEOWNERS`](../.github/CODEOWNERS)) to confirm the scope on the
   issue before starting work.
3. Link the issue in your pull request and run the local verification commands
   in [testing.md](testing.md).
