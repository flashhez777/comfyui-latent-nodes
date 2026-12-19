"""Target-resolution rescale node for ComfyUI image and video latents."""
from __future__ import annotations

if __package__:
    from .latent_ops import rescale_latent, resolve_vae_spatial_scale
else:  # pragma: no cover - direct local test import
    from latent_ops import rescale_latent, resolve_vae_spatial_scale
class FlashLatentRescale:
    """Rescale LATENT to target pixel dimensions while preserving aspect ratio."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "samples": ("LATENT",),
                "target_width": ("INT", {"default": 1024, "min": 8, "max": 32768, "step": 8}),
                "target_height": ("INT", {"default": 1024, "min": 8, "max": 32768, "step": 8}),
                "vae_scale": ("INT", {"default": 8, "min": 1, "max": 128}),
                "fit_mode": (["stretch", "contain", "cover"],),
                "interpolation": (["bicubic", "bilinear", "nearest", "nearest-exact", "area"],),
                "padding_mode": (["replicate", "reflect", "zeros"],),
            },
            "optional": {
                "vae": ("VAE",),
            },
        }

    RETURN_TYPES = ("LATENT", "INT", "INT", "STRING")
    RETURN_NAMES = ("samples", "actual_width", "actual_height", "rescale_report")
    FUNCTION = "rescale"
    CATEGORY = "Flash/Latent/Transform"
    DESCRIPTION = (
        "Rescale ComfyUI image or video latents to a target pixel resolution. Uses a connected "
        "VAE downscale ratio when available, otherwise vae_scale. Supports stretch/contain/cover, "
        "preserves video frame count, latent metadata and aligned noise masks."
    )

    def rescale(
        self, samples, target_width, target_height, vae_scale,
        fit_mode, interpolation, padding_mode, vae=None,
    ):
        result = rescale_latent(
            samples,
            target_width=target_width,
            target_height=target_height,
            vae_scale=vae_scale,
            vae=vae,
            fit_mode=fit_mode,
            interpolation=interpolation,
            padding_mode=padding_mode,
        )
        resolved_scale = resolve_vae_spatial_scale(vae, vae_scale)
        actual_width = int(result["samples"].shape[-1]) * resolved_scale
        actual_height = int(result["samples"].shape[-2]) * resolved_scale
        source_shape = tuple(samples["samples"].shape)
        target_shape = tuple(result["samples"].shape)
        report = (
            f"Latent rescale: {source_shape} -> {target_shape}; output={actual_width}x{actual_height}px; "
            f"VAE scale={resolved_scale}; fit={fit_mode}; interpolation={interpolation}; "
            f"padding={padding_mode}. Temporal frame count and non-sample metadata are preserved."
        )
        return result, actual_width, actual_height, report


NODE_CLASS_MAPPINGS = {"FlashLatentRescale": FlashLatentRescale}
NODE_DISPLAY_NAME_MAPPINGS = {"FlashLatentRescale": "Flash Latent Rescale (Target Resolution)"}
