# vllm-omni-torchtpu

`vllm-omni-torchtpu` (`vllm_omni_torchtpu`) is the Google Cloud TPU platform
plugin for [vLLM-Omni](https://github.com/vllm-project/vllm-omni). Maintainers
extracted this repository from
[`vllm-project/vllm-torchtpu`](https://github.com/vllm-project/vllm-torchtpu)
and preserved the commit history with `Upstream-commit` trailers.

This package provides `OmniTpuPlatform`, TPU diffusion attention backends, RoPE
helpers, multimodal autoregressive workers, and runtime model patches. The
diffusion-attention Pallas kernels live in this package
(`vllm_omni_torchtpu.kernels.diffusion_attention`), while `TpuPlatform` and the
other core TPU kernels stay in `vllm-torchtpu-core`. See the
[plugin overview](https://github.com/vllm-project/vllm-omni-torchtpu/blob/main/docs/omni_plugin.md),
[installation guide](https://github.com/vllm-project/vllm-omni-torchtpu/blob/main/docs/installation.md),
[testing guide](https://github.com/vllm-project/vllm-omni-torchtpu/blob/main/docs/testing.md),
[v7x serving recipes](https://github.com/vllm-project/vllm-omni-torchtpu/blob/main/docs/v7x_recipes.md),
[supported models and features](https://github.com/vllm-project/vllm-omni-torchtpu/blob/main/docs/supported_models.md),
[parallelism guide](https://github.com/vllm-project/vllm-omni-torchtpu/blob/main/docs/parallelism.md),
and
[roadmap](https://github.com/vllm-project/vllm-omni-torchtpu/blob/main/docs/ROADMAP.md)
for details.

## Quickstart (Python 3.12)

Create a Python 3.12 virtual environment with `uv` (`>= 0.7.14`), install the
matching `vllm-torchtpu==0.34.0` runtime and `vllm-omni-torchtpu==0.34.0` from
PyPI using the PyTorch CPU index, and set the `VLLM_PLUGINS` allowlist:

```bash
uv venv --python 3.12
source .venv/bin/activate
uv pip install --torch-backend cpu "vllm-torchtpu==0.34.0" "vllm-omni-torchtpu==0.34.0"
export VLLM_PLUGINS=torchtpu,torchtpu_omni,torchtpu_layers,vllm_omni_register_models
```

Or pull a pre-built container from
[Docker Hub (`vllm/vllm-omni-torchtpu`)](https://hub.docker.com/r/vllm/vllm-omni-torchtpu/tags)
(`:v0.34.0` for the release image, `:nightly` for the developer image):

```bash
docker pull vllm/vllm-omni-torchtpu:v0.34.0
```

See the
[installation guide](https://github.com/vllm-project/vllm-omni-torchtpu/blob/main/docs/installation.md)
for `pip`, editable source installs, the `test` group, and building `vllm` from
source.

## Required `VLLM_PLUGINS` Setting

`vllm-torchtpu-core>=0.34.0` registers `torchtpu` only in
`vllm.platform_plugins` (vLLM's `TpuPlatform`). `vllm-omni-torchtpu` registers
`torchtpu_omni` in `vllm_omni.platform_plugins` (`OmniTpuPlatform`) and in
`vllm_omni.general_plugins` (the pre-engine Omni patches), and no vLLM platform
plugin. Both vLLM and vLLM-Omni filter every plugin group by entry-point name
through `VLLM_PLUGINS`, so an allowlist must name both `torchtpu` and
`torchtpu_omni`:

```bash
export VLLM_PLUGINS=torchtpu,torchtpu_omni,torchtpu_layers,vllm_omni_register_models
```

Leaving `VLLM_PLUGINS` unset also works: every plugin loads. The Docker images
and CI set the allowlist above so the plugin set stays fixed. An allowlist
without `torchtpu`, such as the older
`torchtpu_omni,torchtpu_layers,vllm_omni_register_models`, is not supported.
vLLM then falls back to its builtin TPU platform, which needs `tpu_inference`
and fails to import without it.

## Running CPU Checks

`tests/conftest.py` sets the `VLLM_PLUGINS` default automatically before
`pytest` imports `vllm`. On a CPU host without TPU devices, install the
`vllm-torchtpu==0.34.0` runtime and the `test` group from a source checkout,
run the CPU packaging and release-tooling tests, and verify full test
collection:

```bash
uv pip install --torch-backend cpu "vllm-torchtpu==0.34.0"
uv pip install --torch-backend cpu -e . --group test
pytest tests/test_packaging.py tests/test_release_scripts.py
pytest tests --collect-only -q
```

Model and worker tests in `tests/` synchronize the TPU accelerator during
fixture setup and require a TPU host to execute.
