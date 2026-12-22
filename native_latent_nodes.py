"""Native empty-latent creator for ComfyUI model formats not tied to one family."""
from __future__ import annotations

import math

import torch

if __package__:
    from .model_specific_ops import _class_names, _intermediate_device, _native_latent_metadata
else:  # pragma: no cover - direct local test import
    from model_specific_ops import _class_names, _intermediate_device, _native_latent_metadata


_UNSUPPORTED_MODEL_MARKERS = (
    "minimaxh3",
    "acestep",
    "acemusicflash",
    "yue2",
    "minimaxmusic3",
    "stableaudio",
    "mingimage",
    "trellis2",
    "direct3d",
    "triposplat",
    "hunyuan3d",
)
_UNSUPPORTED_FORMAT_MARKERS = (
    "minimaxh3",
    "aceaudio",
    "acemusicflash",
    "yue2",
    "minimaxmusic3",
    "stableaudio",
    "mingimage",
    "trellis",
    "direct3d",
    "triposplat",
    "hunyuan3d",
)


def _intermediate_dtype():
    try:
        import comfy.model_management
        return comfy.model_management.intermediate_dtype()
    except (ImportError, AttributeError):
        return torch.float32


class FlashNativeModelEmptyLatent:
    """Create an empty image/video LATENT from a loaded model's native format."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "width": ("INT", {"default": 1024, "min": 16, "max": 32768, "step": 8}),
                "height": ("INT", {"default": 1024, "min": 16, "max": 32768, "step": 8}),
                "frames": ("INT", {"default": 1, "min": 1, "max": 100000}),
                "batch_size": ("INT", {"default": 1, "min": 1, "max": 128}),
            }
        }

    RETURN_TYPES = ("LATENT", "INT", "INT", "INT", "INT", "STRING")
    RETURN_NAMES = (
        "latent",
        "latent_channels",
        "latent_dimensions",
        "spatial_compression",
        "temporal_compression",
        "report",
    )
    FUNCTION = "create"
    CATEGORY = "Flash/Models/Native"

    def create(self, model, width, height, frames=1, batch_size=1):
        width, height = int(width), int(height)
        frames, batch_size = int(frames), int(batch_size)
        if not 16 <= width <= 32768 or not 16 <= height <= 32768:
            raise ValueError("width and height must each be between 16 and 32768.")
        if not 1 <= frames <= 100000:
            raise ValueError("frames must be between 1 and 100000.")
        if not 1 <= batch_size <= 128:
            raise ValueError("batch_size must be between 1 and 128.")

        names = _class_names(model)
        bad_model = sorted(
            marker for marker in _UNSUPPORTED_MODEL_MARKERS
            if any(marker in name for name in names)
        )
        metadata = _native_latent_metadata(model)
        if metadata is None:
            raise ValueError(
                "The connected MODEL does not expose a readable ComfyUI latent_format "
                "with latent_channels, latent_dimensions and compression metadata."
            )
        format_name = str(metadata["format_name"])
        bad_format = any(
            marker in format_name.lower() for marker in _UNSUPPORTED_FORMAT_MARKERS
        )
        if bad_model or bad_format:
            label = ", ".join(bad_model) if bad_model else format_name
            raise ValueError(
                f"{label} uses a specialized/non-dense latent payload. "
                "Use its native model-specific latent node instead."
            )

        channels = int(metadata["channels"])
        dimensions = int(metadata["dimensions"])
        spatial = int(metadata["spatial_compression"])
        temporal = int(metadata["temporal_factor"])
        if dimensions not in (2, 3):
            raise ValueError(
                f"{format_name} exposes a {dimensions}D latent; this node supports "
                "dense 2D image and 3D video latents. Use the model's native audio/other latent node."
            )
        if min(channels, spatial, temporal) < 1:
            raise ValueError("The connected model has invalid native latent metadata.")

        aligned_width = max(spatial, math.ceil(width / spatial) * spatial)
        aligned_height = max(spatial, math.ceil(height / spatial) * spatial)
        latent_width = aligned_width // spatial
        latent_height = aligned_height // spatial
        if dimensions == 2:
            samples = torch.zeros(
                (batch_size, channels, latent_height, latent_width),
                device=_intermediate_device(),
                dtype=_intermediate_dtype(),
            )
            latent = {
                "samples": samples,
                "type": "image",
                "downscale_ratio_spacial": spatial,
            }
            latent_frames = 1
            aligned_frames = 1
            frame_note = "frames is ignored for a 2D image latent"
        else:
            aligned_frames = 1 + math.ceil((frames - 1) / temporal) * temporal
            latent_frames = (aligned_frames - 1) // temporal + 1
            samples = torch.zeros(
                (batch_size, channels, latent_frames, latent_height, latent_width),
                device=_intermediate_device(),
                dtype=_intermediate_dtype(),
            )
            latent = {
                "samples": samples,
                "type": "video",
                "downscale_ratio_spacial": spatial,
                "downscale_ratio_temporal": temporal,
            }
            frame_note = (
                f"{frames} requested frames -> {aligned_frames} aligned frames "
                f"-> {latent_frames} temporal latent slices"
            )

        report = (
            f"Native ComfyUI latent format: {format_name}; "
            f"shape={tuple(samples.shape)}; channels={channels}; dimensions={dimensions}; "
            f"requested canvas={width}x{height}, aligned canvas={aligned_width}x{aligned_height}; "
            f"spatial compression={spatial}; temporal compression={temporal}; {frame_note}. "
            "Shape and compression values are read from the connected MODEL's latent_format."
        )
        return latent, channels, dimensions, spatial, temporal, report


NODE_CLASS_MAPPINGS = {
    "FlashNativeModelEmptyLatent": FlashNativeModelEmptyLatent,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "FlashNativeModelEmptyLatent": "Native Model Empty Latent",
}
