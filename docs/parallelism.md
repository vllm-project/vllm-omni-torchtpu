# Parallelism & Scaling

Diffusion models scale across the devices of a single host, up to 8 devices on
a TPU v7x `v7x-8` slice; multi-host serving is not supported yet (it is on the
[roadmap](ROADMAP.md#feature-support-scope)).

## Dimensions

| Dimension | Flag | What it splits |
| :--- | :--- | :--- |
| Tensor parallelism (TP) | `--tensor-parallel-size N` | Transformer weights and compute within each layer, with all-reduce between ranks. |
| CFG parallelism | `--cfg-parallel-size 2` | The conditional and unconditional classifier-free guidance branches, one per rank group. |
| Ulysses sequence parallelism | `--ulysses-degree N` (alias `--usp N`) | The token sequence, with all-to-all exchanges around attention so each rank attends over a subset of heads. |
| Ring attention | `--ring-degree N` | The token sequence, passing key/value blocks around a ring of ranks (Pallas ring flash-attention kernel). |

Each diffusion rank binds one logical TPU device, so a layout uses as many
devices as the product of its degrees (for example
`--cfg-parallel-size 2 --usp 4` uses 8). See
[v7x_recipes.md](v7x_recipes.md) for full `vllm serve --omni` commands.

CFG parallelism only helps when a request runs both guidance branches: for
FLUX.1 and Qwen-Image, set `true_cfg_scale` above 1 together with a
`negative_prompt`.

## Validated Layouts

| Model | Layout(s) | Devices | Evidence |
| :--- | :--- | :--- | :--- |
| `black-forest-labs/FLUX.1-dev` | `TP=8`; `CFG=2 × TP=4` | 8 | [`test_flux_multirank.py`](../tests/models/flux/test_flux_multirank.py) (Multichip), [recipe](v7x_recipes.md#black-forest-labsflux1-dev-1-device-tp8-cfg2-tp4) |
| `Wan-AI/Wan2.1-T2V-1.3B-Diffusers` | `CFG=2`; `Ulysses=2`; `TP=2`; `Ring=2` | 2 | [`test_wan_multirank.py`](../tests/models/wan/test_wan_multirank.py) (Multichip) |
| `Wan-AI/Wan2.1-T2V-14B-Diffusers` | `CFG=2 × Ulysses=4`; `CFG=2 × Ring=2 × Ulysses=2`; `Ulysses=8` | 8 | [`test_wan_multirank.py`](../tests/models/wan/test_wan_multirank.py) (Multichip) |
| `Lightricks/LTX-2` | `CFG=2 × Ulysses=4` | 8 | [`test_ltx2_nightly.py`](../tests/models/ltx2/test_ltx2_nightly.py) (Multichip), [recipe](v7x_recipes.md#lightricksltx-2-cfg2-ulysses4) |
| `Qwen/Qwen-Image-Edit-2511` | `CFG=2 × Ulysses=4` | 8 | [recipe](v7x_recipes.md#qwenqwen-image-edit-2511-cfg2-ulysses4) (PR benchmarks; CI tests one device) |
| `Wan-AI/Wan2.2-I2V-A14B-Diffusers` | `CFG=2 × Ulysses=4`; `Ulysses=8` | 8 | [recipe](v7x_recipes.md#wan-aiwan22-i2v-a14b-diffusers-cfg2-ulysses4) (PR benchmarks; CI tests one device) |

The Multichip lane runs on a TPU v7x `2x2x1` slice (4 chips, 8 TensorCores);
see [supported_models.md](supported_models.md#validation-levels).

> [!NOTE]
> The FLUX.1 transformer defines no Ulysses sequence-parallel plan, so scale
> FLUX.1 with `--tensor-parallel-size` (and `--cfg-parallel-size`) rather than
> `--usp`.

## See Also

- [supported_models.md](supported_models.md): validated models and features.
- [v7x_recipes.md](v7x_recipes.md): serving recipes for TPU v7x.
- [testing.md](testing.md): running the multichip lane.
