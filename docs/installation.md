# Installation

Maintainers adapted this guide from the omni installation sections of
[`vllm-project/vllm-torchtpu`](https://github.com/vllm-project/vllm-torchtpu).

`vllm-omni-torchtpu` requires Python 3.12 (`>=3.12,<3.13`) because the TPU
runtime wheels (`torch-tpu`, `libtpu`, `tpu-sync-torch`) target `cp312` only.
`vllm-omni==0.34.0` and the CPU `torchaudio==2.11.0` pin are base dependencies,
replacing the former `vllm-torchtpu[omni]` extra.

## Install from PyPI

Install the matching `vllm-torchtpu==0.34.0` runtime (which provides `vllm` and
`vllm-torchtpu-core==0.34.0`) together with `vllm-omni-torchtpu==0.34.0` using
the PyTorch CPU index so `torch`, `torchvision`, and `torchaudio` do not pull
CUDA wheels:

```bash
uv venv --python 3.12
source .venv/bin/activate

uv pip install --torch-backend cpu \
  "vllm-torchtpu==0.34.0" \
  "vllm-omni-torchtpu==0.34.0"

export VLLM_PLUGINS=torchtpu,torchtpu_omni,torchtpu_layers,vllm_omni_register_models
```

With plain `pip`:

```bash
pip install \
  --extra-index-url https://download.pytorch.org/whl/cpu \
  "vllm-torchtpu==0.34.0" \
  "vllm-omni-torchtpu==0.34.0"
```

`vllm-omni-torchtpu` depends on `vllm-torchtpu-core>=0.34.0` and not on `vllm`
or `vllm-torchtpu`: the `vllm-torchtpu` wheel already provides vLLM, and
installing `vllm` on top would overwrite it. Install vLLM yourself, either with
the prebuilt `vllm-torchtpu` wheel above or with a source build of `vllm`
below. `0.34.0` is the first core release with `TPUWorker.model_runner_cls`,
which `TPUARWorker` (the autoregressive worker for Qwen3-Omni stages) relies
on.

## Docker Images

Pre-built images are published to
[Docker Hub (`vllm/vllm-omni-torchtpu`)](https://hub.docker.com/r/vllm/vllm-omni-torchtpu/tags)
with `VLLM_PLUGINS` preconfigured:

```bash
# Release production image (layered on vllm/vllm-torchtpu:v0.34.0)
docker pull vllm/vllm-omni-torchtpu:v0.34.0

# Nightly developer image (includes test tooling and editable source)
docker pull vllm/vllm-omni-torchtpu:nightly
```

To build an image locally from a checkout, run `./docker/build_image.sh`
(`--target prod`, `dev`, or `omni`; see
[`docker/Dockerfile`](../docker/Dockerfile)).

## Install from Source (Python 3.12 Virtual Environment)

Clone the repository, create a virtual environment in the repository root with
`uv` (`>= 0.7.14`), install the prebuilt `vllm-torchtpu==0.34.0` wheel, and then
install this repository editable with the `test` group:

```bash
git clone https://github.com/vllm-project/vllm-omni-torchtpu.git
cd vllm-omni-torchtpu
uv venv --python 3.12
source .venv/bin/activate

uv pip install --torch-backend cpu "vllm-torchtpu==0.34.0"
uv pip install --torch-backend cpu -e . --group test

export VLLM_PLUGINS=torchtpu,torchtpu_omni,torchtpu_layers,vllm_omni_register_models
```

## Building `vllm` from Source

If you prefer to build `vllm` from source in one step instead of using the
prebuilt `vllm-torchtpu==0.34.0` wheel, pass `VLLM_TARGET_DEVICE=empty` and
`--group vllm`, which builds the `vllm` tag pinned in `pyproject.toml`:

```bash
VLLM_TARGET_DEVICE=empty \
  uv pip install --torch-backend cpu \
  -e . --group vllm --group test
```

## `VLLM_PLUGINS` Setting

`vllm-torchtpu-core>=0.34.0` registers only `torchtpu` (in
`vllm.platform_plugins`), and `vllm-omni-torchtpu` registers only
`torchtpu_omni` (in `vllm_omni.platform_plugins` and
`vllm_omni.general_plugins`). An allowlist must therefore name both:

```bash
export VLLM_PLUGINS=torchtpu,torchtpu_omni,torchtpu_layers,vllm_omni_register_models
```

Leaving `VLLM_PLUGINS` unset also works, because every plugin then loads. An
allowlist without `torchtpu` is not supported. vLLM then falls back to its
builtin TPU platform, which needs `tpu_inference` and fails to import without
it. See the [top-level README](../README.md#required-vllm_plugins-setting) for
details on how both plugin loaders filter entry points, and see
[testing.md](testing.md) to verify your installation.
