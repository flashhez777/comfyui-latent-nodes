"""Adapters for recently added native ComfyUI model contracts.

These nodes mirror the public ComfyUI latent layouts for local audio models.
They do not load models, invoke remote partner APIs, or patch ComfyUI internals.
"""
from __future__ import annotations

import math
import torch


def _device_dtype():
    try:
        import comfy.model_management as model_management
        return model_management.intermediate_device(), model_management.intermediate_dtype()
    except (ImportError, AttributeError):
        return torch.device("cpu"), torch.float32


def _validated(seconds: float, batch_size: int, minimum: float, maximum: float):
    seconds = float(seconds)
    batch_size = int(batch_size)
    if not math.isfinite(seconds) or not minimum <= seconds <= maximum:
        raise ValueError(f"Duration must be finite and between {minimum:g} and {maximum:g} seconds.")
    if not 1 <= batch_size <= 4096:
        raise ValueError("batch_size must be between 1 and 4096.")
    return seconds, batch_size


class _NativeAudioLatent:
    RETURN_TYPES = ("LATENT", "FLOAT", "STRING")
    RETURN_NAMES = ("latent", "duration_seconds", "report")
    FUNCTION = "create"
    CATEGORY = "Flash/Models/Audio"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "seconds": ("FLOAT", {"default": 120.0, "min": 0.04, "max": 1000.0, "step": 0.04}),
                "batch_size": ("INT", {"default": 1, "min": 1, "max": 4096}),
            }
        }

    @classmethod
    def _render(cls, seconds: float, batch_size: int):
        raise NotImplementedError

    def create(self, seconds: float, batch_size: int):
        seconds, batch_size = _validated(seconds, batch_size, self.MIN_SECONDS, self.MAX_SECONDS)
        latent, actual_seconds, details = self._render(seconds, batch_size)
        return (
            latent,
            float(actual_seconds),
            details,
        )


class FlashACEMusicFlashAudioLatent(_NativeAudioLatent):
    """Native ACE Music Flash audio latent: [B,128,T], 25 frames/s."""

    MIN_SECONDS = 0.04
    MAX_SECONDS = 600.0

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "seconds": ("FLOAT", {"default": 30.0, "min": 0.04, "max": 600.0, "step": 0.04}),
            "batch_size": ("INT", {"default": 1, "min": 1, "max": 4096}),
        }}

    @classmethod
    def _render(cls, seconds, batch_size):
        try:
            from comfy.text_encoders.ace_music_flash import FRAMES_PER_SECOND
            fps = float(FRAMES_PER_SECOND)
        except ImportError:
            fps = 25.0
        frames = max(1, round(seconds * fps))
        device, dtype = _device_dtype()
        samples = torch.zeros((batch_size, 128, frames), device=device, dtype=dtype)
        actual_seconds = frames / fps
        latent = {"samples": samples, "type": "audio", "downscale_ratio_temporal": 1920}
        report = f"ACE Music Flash latent [B,128,{frames}] at {fps:g} frames per second; temporal downscale ratio 1920."
        return latent, actual_seconds, report


class FlashACEStep10AudioLatent(_NativeAudioLatent):
    """Native ACE Step 1.0 audio latent: [B,8,16,T]."""

    MIN_SECONDS = 1.0
    MAX_SECONDS = 1000.0

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "seconds": ("FLOAT", {"default": 120.0, "min": 1.0, "max": 1000.0, "step": 0.1}),
            "batch_size": ("INT", {"default": 1, "min": 1, "max": 4096}),
        }}

    @classmethod
    def _render(cls, seconds, batch_size):
        frames = max(1, int(seconds * 44100 / 512 / 8))
        device, dtype = _device_dtype()
        samples = torch.zeros((batch_size, 8, 16, frames), device=device, dtype=dtype)
        actual_seconds = frames * 512 * 8 / 44100
        latent = {"samples": samples, "type": "audio"}
        report = f"ACE Step 1.0 latent [B,8,16,{frames}] using the native 44.1 kHz / (512×8) frame formula."
        return latent, actual_seconds, report


class FlashACEStep15AudioLatent(_NativeAudioLatent):
    """Native ACE Step 1.5 audio latent: [B,64,T]."""

    MIN_SECONDS = 1.0
    MAX_SECONDS = 1000.0

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "seconds": ("FLOAT", {"default": 120.0, "min": 1.0, "max": 1000.0, "step": 0.01}),
            "batch_size": ("INT", {"default": 1, "min": 1, "max": 4096}),
        }}

    @classmethod
    def _render(cls, seconds, batch_size):
        frames = max(1, round(seconds * 48000 / 1920))
        device, dtype = _device_dtype()
        samples = torch.zeros((batch_size, 64, frames), device=device, dtype=dtype)
        actual_seconds = frames * 1920 / 48000
        latent = {"samples": samples, "type": "audio", "downscale_ratio_temporal": 1764}
        report = f"ACE Step 1.5 latent [B,64,{frames}] at 25 frames per second; native temporal downscale ratio 1764."
        return latent, actual_seconds, report


class FlashYuE2AudioLatent(_NativeAudioLatent):
    """Native YuE2 audio latent: [B,64,T], 25 frames/s."""

    MIN_SECONDS = 0.04
    MAX_SECONDS = 1000.0

    @classmethod
    def _render(cls, seconds, batch_size):
        try:
            from comfy.text_encoders.yue2 import FRAMES_PER_SECOND
            fps = float(FRAMES_PER_SECOND)
        except ImportError:
            fps = 25.0
        frames = max(1, round(seconds * fps))
        device, dtype = _device_dtype()
        samples = torch.zeros((batch_size, 64, frames), device=device, dtype=dtype)
        actual_seconds = frames / fps
        latent = {"samples": samples, "type": "audio", "downscale_ratio_temporal": 1920}
        report = f"YuE2 audio latent [B,64,{frames}] at {fps:g} frames per second; temporal downscale ratio 1920."
        return latent, actual_seconds, report


class FlashMiniMaxMusic3AudioLatent(_NativeAudioLatent):
    """Native MiniMax Music 3 audio latent: [B,128,latent_length(T)]."""

    MIN_SECONDS = 0.04
    MAX_SECONDS = 360.0

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "seconds": ("FLOAT", {"default": 120.0, "min": 0.04, "max": 360.0, "step": 0.04}),
            "batch_size": ("INT", {"default": 1, "min": 1, "max": 4096}),
        }}

    @classmethod
    def _render(cls, seconds, batch_size):
        try:
            from comfy.ldm.minimax_music.ar import AUDIO_FRAMES_PER_SECOND, MAX_AUDIO_FRAMES
            from comfy.ldm.minimax_music.dit import latent_length
            fps = float(AUDIO_FRAMES_PER_SECOND)
            max_frames = int(MAX_AUDIO_FRAMES)
            audio_frames = min(max_frames, max(1, round(seconds * fps)))
            latent_frames = int(latent_length(audio_frames))
        except ImportError:
            fps, max_frames = 25.0, 9000
            audio_frames = min(max_frames, max(1, round(seconds * fps)))
            latent_frames = max(1, int(audio_frames * 44100 / 24000 * 960 / 512))
        device, dtype = _device_dtype()
        samples = torch.zeros((batch_size, 128, latent_frames), device=device, dtype=dtype)
        actual_seconds = audio_frames / fps
        latent = {"samples": samples, "type": "audio", "downscale_ratio_temporal": 512}
        report = (
            f"MiniMax Music 3 latent [B,128,{latent_frames}] from {audio_frames} audio frames "
            f"at {fps:g} frames per second; native temporal downscale ratio 512."
        )
        return latent, actual_seconds, report


NODE_CLASS_MAPPINGS = {
    "FlashACEMusicFlashAudioLatent": FlashACEMusicFlashAudioLatent,
    "FlashACEStep10AudioLatent": FlashACEStep10AudioLatent,
    "FlashACEStep15AudioLatent": FlashACEStep15AudioLatent,
    "FlashYuE2AudioLatent": FlashYuE2AudioLatent,
    "FlashMiniMaxMusic3AudioLatent": FlashMiniMaxMusic3AudioLatent,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "FlashACEMusicFlashAudioLatent": "ACE Music Flash Audio Latent",
    "FlashACEStep10AudioLatent": "ACE Step 1.0 Audio Latent",
    "FlashACEStep15AudioLatent": "ACE Step 1.5 Audio Latent",
    "FlashYuE2AudioLatent": "YuE2 Audio Latent",
    "FlashMiniMaxMusic3AudioLatent": "MiniMax Music 3 Audio Latent",
}
