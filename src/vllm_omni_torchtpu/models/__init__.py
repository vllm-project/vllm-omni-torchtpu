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
"""Models that vLLM-Omni does not ship, registered by this plugin.

register_omni_models() runs from the vllm_omni.general_plugins entry point, so
every vLLM-Omni process that resolves or builds a diffusion pipeline sees the
models below.
"""

WAN_ANIMATE_ARCH = "WanAnimatePipeline"
_WAN_ANIMATE_MODULE = "vllm_omni_torchtpu.models.wan_animate.pipeline_wan_animate"


def register_omni_model_metadata() -> None:
    """Register serving metadata for the plugin's models. Idempotent.

    Safe to call from ``OmniTpuPlatform.__init__`` (before ``vllm_omni`` builds
    stage configs and checks ``final_output_type``) because it does not import
    ``vllm_omni.diffusion.registry`` or resolve ``current_omni_platform``.
    """
    from vllm_omni.diffusion import model_metadata
    from vllm_omni.model_extras import registry as extras_registry

    # register_diffusion_model() has no argument for the capability metadata or
    # the serving extras. Without them /v1/videos would treat the model as an
    # image model, refuse an image together with videos, and stretch the
    # reference image to the output size.
    model_metadata._DIFFUSION_MODEL_METADATA.setdefault(
        WAN_ANIMATE_ARCH,
        model_metadata.DiffusionModelMetadata(
            attention_mask_free=True,
            final_output_type="video",
            supports_mixed_reference_inputs=True,
        ),
    )
    extras_registry._EXTRA_SPECS.setdefault(
        WAN_ANIMATE_ARCH,
        {"reference_image_size_resolver": lambda **_: True},
    )


def register_omni_models() -> None:
    """Register the plugin's diffusion models with vLLM-Omni. Idempotent.

    An architecture that vLLM-Omni itself registers is left alone, so a later
    vLLM-Omni release with a native Wan-Animate takes precedence.
    """
    from vllm_omni.diffusion import registry

    register_omni_model_metadata()
    if WAN_ANIMATE_ARCH in registry._DIFFUSION_MODELS:
        return
    registry.register_diffusion_model(
        WAN_ANIMATE_ARCH,
        _WAN_ANIMATE_MODULE,
        "WanAnimatePipeline",
        pre_process_func_name="get_wan_animate_pre_process_func",
        post_process_func_name="get_wan_animate_post_process_func",
    )
