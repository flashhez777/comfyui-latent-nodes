"""ComfyUI node wrappers for the Flash Latent Nodes toolkit."""

from __future__ import annotations

if __package__:
    from .latent_ops import (
        add_latent_noise,
        blend_latents,
        latent_statistics,
        masked_blend_latents,
        normalize_latent,
        resize_latent,
        scale_latent,
        sharpen_latent,
    )
else:  # pragma: no cover - direct local test import
    from latent_ops import (
        add_latent_noise,
        blend_latents,
        latent_statistics,
        masked_blend_latents,
        normalize_latent,
        resize_latent,
        scale_latent,
        sharpen_latent,
    )


class FlashLatentScale:
    """Adjust the amplitude of every value in a latent tensor."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "samples": ("LATENT",),
                "multiplier": ("FLOAT", {"default": 1.0, "min": -10.0, "max": 10.0, "step": 0.01}),
            }
        }

    RETURN_TYPES = ("LATENT",)
    RETURN_NAMES = ("samples",)
    FUNCTION = "apply"
    CATEGORY = "Flash/Latent/Basic"
    DESCRIPTION = "Scale latent amplitude without changing its shape or metadata."

    def apply(self, samples, multiplier):
        return (scale_latent(samples, multiplier),)


class FlashLatentResize:
    """Resize image or video latents and keep attached noise masks aligned."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "samples": ("LATENT",),
                "width_scale": ("FLOAT", {"default": 1.0, "min": 0.0625, "max": 8.0, "step": 0.0625}),
                "height_scale": ("FLOAT", {"default": 1.0, "min": 0.0625, "max": 8.0, "step": 0.0625}),
                "temporal_scale": ("FLOAT", {"default": 1.0, "min": 0.0625, "max": 8.0, "step": 0.0625}),
                "mode": (["bilinear", "bicubic", "nearest", "area"],),
            }
        }

    RETURN_TYPES = ("LATENT",)
    RETURN_NAMES = ("samples",)
    FUNCTION = "resize"
    CATEGORY = "Flash/Latent/Transform"
    DESCRIPTION = "Resize latent width/height and, for video latents, frame count."

    def resize(self, samples, width_scale, height_scale, temporal_scale, mode):
        return (
            resize_latent(
                samples,
                height_scale=height_scale,
                width_scale=width_scale,
                temporal_scale=temporal_scale,
                mode=mode,
            ),
        )


class FlashLatentBlend:
    """Blend two latents after aligning the second to the first."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "latent_a": ("LATENT",),
                "latent_b": ("LATENT",),
                "second_weight": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.01}),
                "resize_mode": (["bilinear", "bicubic", "nearest", "area"],),
            }
        }

    RETURN_TYPES = ("LATENT",)
    RETURN_NAMES = ("samples",)
    FUNCTION = "blend"
    CATEGORY = "Flash/Latent/Blend"
    DESCRIPTION = "Linearly mix two latents. The output follows the shape and metadata of latent_a."

    def blend(self, latent_a, latent_b, second_weight, resize_mode):
        return (blend_latents(latent_a, latent_b, second_weight, mode=resize_mode),)


class FlashLatentMaskedBlend:
    """Blend a second latent over the first using a ComfyUI mask."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "latent_a": ("LATENT",),
                "latent_b": ("LATENT",),
                "mask": ("MASK",),
                "strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01}),
                "resize_mode": (["bilinear", "bicubic", "nearest", "area"],),
            }
        }

    RETURN_TYPES = ("LATENT",)
    RETURN_NAMES = ("samples",)
    FUNCTION = "blend"
    CATEGORY = "Flash/Latent/Blend"
    DESCRIPTION = "Blend latent_b into latent_a where the mask is white."

    def blend(self, latent_a, latent_b, mask, strength, resize_mode):
        return (
            masked_blend_latents(
                latent_a,
                latent_b,
                mask,
                strength=strength,
                mode=resize_mode,
            ),
        )


class FlashLatentNoise:
    """Inject seeded Gaussian or uniform noise into a latent."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "samples": ("LATENT",),
                "strength": ("FLOAT", {"default": 0.15, "min": 0.0, "max": 1.0, "step": 0.01}),
                "seed": ("INT", {"default": 0, "min": 0, "max": 9223372036854775807}),
                "distribution": (["gaussian", "uniform"],),
                "mode": (["add", "blend"],),
            }
        }

    RETURN_TYPES = ("LATENT",)
    RETURN_NAMES = ("samples",)
    FUNCTION = "apply"
    CATEGORY = "Flash/Latent/Noise"
    DESCRIPTION = "Generate repeatable latent noise from a local seed; no global RNG state is changed."

    def apply(self, samples, strength, seed, distribution, mode):
        return (
            add_latent_noise(
                samples,
                strength=strength,
                seed=seed,
                distribution=distribution,
                mode=mode,
            ),
        )


class FlashLatentNormalize:
    """Normalize latent RMS for a whole sample or each channel."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "samples": ("LATENT",),
                "target_rms": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 5.0, "step": 0.01}),
                "normalization": (["per_sample", "per_channel"],),
            }
        }

    RETURN_TYPES = ("LATENT",)
    RETURN_NAMES = ("samples",)
    FUNCTION = "normalize"
    CATEGORY = "Flash/Latent/Transform"
    DESCRIPTION = "Set latent root-mean-square amplitude while safely preserving zero tensors."

    def normalize(self, samples, target_rms, normalization):
        return (
            normalize_latent(
                samples,
                target_rms=target_rms,
                per_channel=(normalization == "per_channel"),
            ),
        )


class FlashLatentSharpen:
    """Apply latent-space unsharp masking."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "samples": ("LATENT",),
                "amount": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 3.0, "step": 0.05}),
                "kernel_size": ([3, 5, 7],),
            }
        }

    RETURN_TYPES = ("LATENT",)
    RETURN_NAMES = ("samples",)
    FUNCTION = "sharpen"
    CATEGORY = "Flash/Latent/Transform"
    DESCRIPTION = "Enhance local latent contrast with an unsharp-mask high-pass operation."

    def sharpen(self, samples, amount, kernel_size):
        return (sharpen_latent(samples, amount=amount, kernel_size=kernel_size),)


class FlashLatentStatistics:
    """Expose numeric diagnostics for the input latent."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"samples": ("LATENT",)}}

    RETURN_TYPES = ("FLOAT", "FLOAT", "FLOAT", "FLOAT", "FLOAT")
    RETURN_NAMES = ("minimum", "maximum", "mean", "std", "rms")
    FUNCTION = "measure"
    CATEGORY = "Flash/Latent/Diagnostics"
    DESCRIPTION = "Measure minimum, maximum, mean, population standard deviation, and RMS."

    def measure(self, samples):
        return latent_statistics(samples)


NODE_CLASS_MAPPINGS = {
    "FlashLatentScale": FlashLatentScale,
    "FlashLatentResize": FlashLatentResize,
    "FlashLatentBlend": FlashLatentBlend,
    "FlashLatentMaskedBlend": FlashLatentMaskedBlend,
    "FlashLatentNoise": FlashLatentNoise,
    "FlashLatentNormalize": FlashLatentNormalize,
    "FlashLatentSharpen": FlashLatentSharpen,
    "FlashLatentStatistics": FlashLatentStatistics,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "FlashLatentScale": "Flash Latent Scale",
    "FlashLatentResize": "Flash Latent Resize",
    "FlashLatentBlend": "Flash Latent Blend",
    "FlashLatentMaskedBlend": "Flash Latent Masked Blend",
    "FlashLatentNoise": "Flash Latent Noise",
    "FlashLatentNormalize": "Flash Latent Normalize",
    "FlashLatentSharpen": "Flash Latent Sharpen",
    "FlashLatentStatistics": "Flash Latent Statistics",
}


# Keep the original latent nodes and expose the model-agnostic neural-rendering suite.
if __package__:
    from .neural_render_nodes import (
        NODE_CLASS_MAPPINGS as NEURAL_RENDER_NODE_CLASS_MAPPINGS,
        NODE_DISPLAY_NAME_MAPPINGS as NEURAL_RENDER_DISPLAY_NAME_MAPPINGS,
    )
else:  # pragma: no cover - direct local test import
    from neural_render_nodes import (
        NODE_CLASS_MAPPINGS as NEURAL_RENDER_NODE_CLASS_MAPPINGS,
        NODE_DISPLAY_NAME_MAPPINGS as NEURAL_RENDER_DISPLAY_NAME_MAPPINGS,
    )

NODE_CLASS_MAPPINGS.update(NEURAL_RENDER_NODE_CLASS_MAPPINGS)
NODE_DISPLAY_NAME_MAPPINGS.update(NEURAL_RENDER_DISPLAY_NAME_MAPPINGS)


# Register hardware-aware model, NVIDIA DLSS-NR and temporal video nodes.
if __package__:
    from .advanced_nodes import (
        NODE_CLASS_MAPPINGS as ADVANCED_NODE_CLASS_MAPPINGS,
        NODE_DISPLAY_NAME_MAPPINGS as ADVANCED_NODE_DISPLAY_NAME_MAPPINGS,
    )
else:  # pragma: no cover - direct local test import
    from advanced_nodes import (
        NODE_CLASS_MAPPINGS as ADVANCED_NODE_CLASS_MAPPINGS,
        NODE_DISPLAY_NAME_MAPPINGS as ADVANCED_NODE_DISPLAY_NAME_MAPPINGS,
    )

NODE_CLASS_MAPPINGS.update(ADVANCED_NODE_CLASS_MAPPINGS)
NODE_DISPLAY_NAME_MAPPINGS.update(ADVANCED_NODE_DISPLAY_NAME_MAPPINGS)


# Cross-vendor hardware optimization and diagnostics nodes.
if __package__:
    from .optimizer_nodes import (
        NODE_CLASS_MAPPINGS as OPTIMIZER_NODE_CLASS_MAPPINGS,
        NODE_DISPLAY_NAME_MAPPINGS as OPTIMIZER_DISPLAY_NAME_MAPPINGS,
    )
else:  # pragma: no cover - direct local test import
    from optimizer_nodes import (
        NODE_CLASS_MAPPINGS as OPTIMIZER_NODE_CLASS_MAPPINGS,
        NODE_DISPLAY_NAME_MAPPINGS as OPTIMIZER_DISPLAY_NAME_MAPPINGS,
    )

NODE_CLASS_MAPPINGS.update(OPTIMIZER_NODE_CLASS_MAPPINGS)
NODE_DISPLAY_NAME_MAPPINGS.update(OPTIMIZER_DISPLAY_NAME_MAPPINGS)


# MIT-licensed RH-RunningHub DLSS5 NGX integration. Both the original RH node
# IDs and Flash aliases are registered so existing RH-style workflows can migrate.
if __package__:
    from .dlss5_nodes import (
        RH_DLSS5Enhance,
        RH_DLSS5FrameInterpolation,
        NODE_CLASS_MAPPINGS as DLSS5_NODE_CLASS_MAPPINGS,
        NODE_DISPLAY_NAME_MAPPINGS as DLSS5_DISPLAY_NAME_MAPPINGS,
    )
else:  # pragma: no cover - direct local test import
    from dlss5_nodes import (
        RH_DLSS5Enhance,
        RH_DLSS5FrameInterpolation,
        NODE_CLASS_MAPPINGS as DLSS5_NODE_CLASS_MAPPINGS,
        NODE_DISPLAY_NAME_MAPPINGS as DLSS5_DISPLAY_NAME_MAPPINGS,
    )

NODE_CLASS_MAPPINGS.update(DLSS5_NODE_CLASS_MAPPINGS)
NODE_DISPLAY_NAME_MAPPINGS.update(DLSS5_DISPLAY_NAME_MAPPINGS)
NODE_CLASS_MAPPINGS["FlashDLSS5Enhance"] = RH_DLSS5Enhance
NODE_DISPLAY_NAME_MAPPINGS["FlashDLSS5Enhance"] = "Flash DLSS5 Neural Rendering"
NODE_CLASS_MAPPINGS["FlashDLSS5FrameInterpolation"] = RH_DLSS5FrameInterpolation
NODE_DISPLAY_NAME_MAPPINGS["FlashDLSS5FrameInterpolation"] = "Flash DLSS5 Frame Interpolation"


# Classical motion-compensated fallback for non-NVIDIA and older devices.
if __package__:
    from .optical_flow_nodes import (
        NODE_CLASS_MAPPINGS as OPTICAL_FLOW_NODE_CLASS_MAPPINGS,
        NODE_DISPLAY_NAME_MAPPINGS as OPTICAL_FLOW_DISPLAY_NAME_MAPPINGS,
    )
else:  # pragma: no cover - direct local test import
    from optical_flow_nodes import (
        NODE_CLASS_MAPPINGS as OPTICAL_FLOW_NODE_CLASS_MAPPINGS,
        NODE_DISPLAY_NAME_MAPPINGS as OPTICAL_FLOW_DISPLAY_NAME_MAPPINGS,
    )

NODE_CLASS_MAPPINGS.update(OPTICAL_FLOW_NODE_CLASS_MAPPINGS)
NODE_DISPLAY_NAME_MAPPINGS.update(OPTICAL_FLOW_DISPLAY_NAME_MAPPINGS)


# Target-resolution latent rescaler and generic wildcard connector.
if __package__:
    from .latent_rescale_node import (
        NODE_CLASS_MAPPINGS as LATENT_RESCALE_NODE_CLASS_MAPPINGS,
        NODE_DISPLAY_NAME_MAPPINGS as LATENT_RESCALE_DISPLAY_NAME_MAPPINGS,
    )
    from .universal_connector import (
        NODE_CLASS_MAPPINGS as UNIVERSAL_NODE_CLASS_MAPPINGS,
        NODE_DISPLAY_NAME_MAPPINGS as UNIVERSAL_DISPLAY_NAME_MAPPINGS,
    )
else:  # pragma: no cover - direct local test import
    from latent_rescale_node import (
        NODE_CLASS_MAPPINGS as LATENT_RESCALE_NODE_CLASS_MAPPINGS,
        NODE_DISPLAY_NAME_MAPPINGS as LATENT_RESCALE_DISPLAY_NAME_MAPPINGS,
    )
    from universal_connector import (
        NODE_CLASS_MAPPINGS as UNIVERSAL_NODE_CLASS_MAPPINGS,
        NODE_DISPLAY_NAME_MAPPINGS as UNIVERSAL_DISPLAY_NAME_MAPPINGS,
    )

NODE_CLASS_MAPPINGS.update(LATENT_RESCALE_NODE_CLASS_MAPPINGS)
NODE_DISPLAY_NAME_MAPPINGS.update(LATENT_RESCALE_DISPLAY_NAME_MAPPINGS)
NODE_CLASS_MAPPINGS.update(UNIVERSAL_NODE_CLASS_MAPPINGS)
NODE_DISPLAY_NAME_MAPPINGS.update(UNIVERSAL_DISPLAY_NAME_MAPPINGS)


# Deterministic spatial token merging for diffusion self-attention.
if __package__:
    from .token_merging import (
        NODE_CLASS_MAPPINGS as TOKEN_MERGING_NODE_CLASS_MAPPINGS,
        NODE_DISPLAY_NAME_MAPPINGS as TOKEN_MERGING_DISPLAY_NAME_MAPPINGS,
    )
else:  # pragma: no cover - direct local test import
    from token_merging import (
        NODE_CLASS_MAPPINGS as TOKEN_MERGING_NODE_CLASS_MAPPINGS,
        NODE_DISPLAY_NAME_MAPPINGS as TOKEN_MERGING_DISPLAY_NAME_MAPPINGS,
    )

NODE_CLASS_MAPPINGS.update(TOKEN_MERGING_NODE_CLASS_MAPPINGS)
NODE_DISPLAY_NAME_MAPPINGS.update(TOKEN_MERGING_DISPLAY_NAME_MAPPINGS)

# Resolution-aware MiniMax H3 token and activation-memory coordination.
if __package__:
    from .h3_token_coordinator import (
        NODE_CLASS_MAPPINGS as H3_TOKEN_NODE_CLASS_MAPPINGS,
        NODE_DISPLAY_NAME_MAPPINGS as H3_TOKEN_DISPLAY_NAME_MAPPINGS,
    )
else:  # pragma: no cover - direct local test import
    from h3_token_coordinator import (
        NODE_CLASS_MAPPINGS as H3_TOKEN_NODE_CLASS_MAPPINGS,
        NODE_DISPLAY_NAME_MAPPINGS as H3_TOKEN_DISPLAY_NAME_MAPPINGS,
    )

NODE_CLASS_MAPPINGS.update(H3_TOKEN_NODE_CLASS_MAPPINGS)
NODE_DISPLAY_NAME_MAPPINGS.update(H3_TOKEN_DISPLAY_NAME_MAPPINGS)

# 200 architecture-specific nodes for major ComfyUI model families.
if __package__:
    from .model_nodes import (
        NODE_CLASS_MAPPINGS as MODEL_NODE_CLASS_MAPPINGS,
        NODE_DISPLAY_NAME_MAPPINGS as MODEL_NODE_DISPLAY_NAME_MAPPINGS,
    )
else:  # pragma: no cover - direct local test import
    from model_nodes import (
        NODE_CLASS_MAPPINGS as MODEL_NODE_CLASS_MAPPINGS,
        NODE_DISPLAY_NAME_MAPPINGS as MODEL_NODE_DISPLAY_NAME_MAPPINGS,
    )

NODE_CLASS_MAPPINGS.update(MODEL_NODE_CLASS_MAPPINGS)
NODE_DISPLAY_NAME_MAPPINGS.update(MODEL_NODE_DISPLAY_NAME_MAPPINGS)

# Dedicated model-family optimizers.
if __package__:
    from .model_optimizers import (
        NODE_CLASS_MAPPINGS as MODEL_OPTIMIZER_NODE_CLASS_MAPPINGS,
        NODE_DISPLAY_NAME_MAPPINGS as MODEL_OPTIMIZER_DISPLAY_NAME_MAPPINGS,
    )
    from .universal_io import apply_universal_io
else:  # pragma: no cover - direct local test import
    from model_optimizers import (
        NODE_CLASS_MAPPINGS as MODEL_OPTIMIZER_NODE_CLASS_MAPPINGS,
        NODE_DISPLAY_NAME_MAPPINGS as MODEL_OPTIMIZER_DISPLAY_NAME_MAPPINGS,
    )
    from universal_io import apply_universal_io

NODE_CLASS_MAPPINGS.update(MODEL_OPTIMIZER_NODE_CLASS_MAPPINGS)
NODE_DISPLAY_NAME_MAPPINGS.update(MODEL_OPTIMIZER_DISPLAY_NAME_MAPPINGS)

# Native adapters added by recent upstream ComfyUI model releases.
if __package__:
    from .native_model_updates import (
        NODE_CLASS_MAPPINGS as NATIVE_UPDATE_NODE_CLASS_MAPPINGS,
        NODE_DISPLAY_NAME_MAPPINGS as NATIVE_UPDATE_NODE_DISPLAY_NAME_MAPPINGS,
    )
else:  # pragma: no cover - direct local test import
    from native_model_updates import (
        NODE_CLASS_MAPPINGS as NATIVE_UPDATE_NODE_CLASS_MAPPINGS,
        NODE_DISPLAY_NAME_MAPPINGS as NATIVE_UPDATE_NODE_DISPLAY_NAME_MAPPINGS,
    )

NODE_CLASS_MAPPINGS.update(NATIVE_UPDATE_NODE_CLASS_MAPPINGS)
NODE_DISPLAY_NAME_MAPPINGS.update(NATIVE_UPDATE_NODE_DISPLAY_NAME_MAPPINGS)

if __package__:
    from .native_latent_nodes import (
        NODE_CLASS_MAPPINGS as NATIVE_LATENT_NODE_CLASS_MAPPINGS,
        NODE_DISPLAY_NAME_MAPPINGS as NATIVE_LATENT_NODE_DISPLAY_NAME_MAPPINGS,
    )
else:  # pragma: no cover - direct local test import
    from native_latent_nodes import (
        NODE_CLASS_MAPPINGS as NATIVE_LATENT_NODE_CLASS_MAPPINGS,
        NODE_DISPLAY_NAME_MAPPINGS as NATIVE_LATENT_NODE_DISPLAY_NAME_MAPPINGS,
    )

NODE_CLASS_MAPPINGS.update(NATIVE_LATENT_NODE_CLASS_MAPPINGS)
NODE_DISPLAY_NAME_MAPPINGS.update(NATIVE_LATENT_NODE_DISPLAY_NAME_MAPPINGS)

# Give every registered node a universal passthrough input and output while
# retaining the original typed ComfyUI ports. LATENT sockets are promoted first
# and legacy UI labels named "samples" are presented as "latent".
apply_universal_io(NODE_CLASS_MAPPINGS)

