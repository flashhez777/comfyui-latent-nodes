"""Adapters for recently added native ComfyUI model contracts.

These nodes mirror the documented public node schemas and latent metadata from
current ComfyUI core. They do not load models or patch ComfyUI internals.
"""
from __future__ import annotations

import math

import torch


class FlashACEMusicFlashAudioLatent:
    """Create the native ACE Music Flash audio latent shape."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "seconds": ("FLOAT", {"default": 30.0, "min": 0.04, "max": 600.0, "step": 0.04}),
                "batch_size": ("INT", {"default": 1, "min": 1, "max": 4096}),
            }
        }

    RETURN_TYPES = ("LATENT", "FLOAT", "STRING")
    RETURN_NAMES = ("latent", "duration_seconds", "report")
    FUNCTION = "create"
    CATEGORY = "Flash/Models/Audio"

    def create(self, seconds: float, batch_size: int):
        seconds = float(seconds)
        batch_size = int(batch_size)
        if not math.isfinite(seconds) or not 0.04 <= seconds <= 600.0:
            raise ValueError("ACE Music Flash duration must be finite and between 0.04 and 600 seconds.")
        if not 1 <= batch_size <= 4096:
            raise ValueError("ACE Music Flash batch_size must be between 1 and 4096.")

        # Read the same public frame-rate constant used by ComfyUI's native
        # EmptyAceMusicFlashLatentAudio node. The exact 25 FPS fallback keeps
        # import-only unit tests usable when ComfyUI is not installed.
        try:
            from comfy.text_encoders.ace_music_flash import FRAMES_PER_SECOND
            frames_per_second = float(FRAMES_PER_SECOND)
        except ImportError:
            frames_per_second = 25.0

        try:
            import comfy.model_management as model_management
            device = model_management.intermediate_device()
            dtype = model_management.intermediate_dtype()
        except (ImportError, AttributeError):
            device = torch.device("cpu")
            dtype = torch.float32

        latent_frames = max(1, round(seconds * frames_per_second))
        latent = torch.zeros(
            (batch_size, 128, latent_frames),
            device=device,
            dtype=dtype,
        )
        actual_duration = latent_frames / frames_per_second
        report = (
            "ACE Music Flash audio latent: "
            f"[B,128,{latent_frames}] at {frames_per_second:g} frames per second; "
            f"native temporal downscale ratio=1920; "
            f"requested duration={seconds:.3f}s, aligned duration={actual_duration:.3f}s."
        )
        return (
            {
                "samples": latent,
                "type": "audio",
                "downscale_ratio_temporal": 1920,
            },
            actual_duration,
            report,
        )


NODE_CLASS_MAPPINGS = {
    "FlashACEMusicFlashAudioLatent": FlashACEMusicFlashAudioLatent,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "FlashACEMusicFlashAudioLatent": "ACE Music Flash Audio Latent",
}
