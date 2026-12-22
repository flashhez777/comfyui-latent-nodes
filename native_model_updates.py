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


# ComfyUI 0.50.0 additions: Kandinsky ImageSR and YuE2/ACE Music Flash bridge.
_IMAGESR_CREATIVITY = {
    1: (0.005, 0.015, 0.025, 0.035, 0.05, 0.07, 0.086, 0.1, 0.118),
    2: (0.07, 0.086, 0.118, 0.134, 0.15, 0.18, 0.21, 0.27, 0.3),
    4: (0.17, 0.1885, 0.207, 0.2255, 0.244, 0.278, 0.312, 0.346, 0.38),
}


def _kandinsky_imagesr_sigma(scale: float, creativity: float) -> float:
    scale = float(scale)
    creativity = float(creativity)
    if not math.isfinite(scale) or not math.isfinite(creativity):
        raise ValueError("Kandinsky ImageSR scale and creativity must be finite numbers.")
    scale = min(max(scale, 1.0), 4.0)
    creativity = min(max(creativity, 0.0), 8.0)
    low = 1 if scale < 2.0 else 2
    blend = math.log2(scale / low)
    levels = [
        a + (b - a) * blend
        for a, b in zip(_IMAGESR_CREATIVITY[low], _IMAGESR_CREATIVITY[low * 2])
    ]
    index = min(int(creativity), len(levels) - 2)
    return float(levels[index] + (levels[index + 1] - levels[index]) * (creativity - index))


class FlashKandinskyImageSRScheduler:
    """ComfyUI 0.50.0-compatible one-step sigma scheduler for Kandinsky ImageSR."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "scale": ("FLOAT", {"default": 2.0, "min": 1.0, "max": 4.0, "step": 0.01}),
            "creativity": ("FLOAT", {"default": 4.0, "min": 0.0, "max": 8.0, "step": 0.1}),
        }}

    RETURN_TYPES = ("SIGMAS",)
    RETURN_NAMES = ("sigmas",)
    FUNCTION = "generate"
    CATEGORY = "Flash/Models/Kandinsky"
    DESCRIPTION = (
        "Builds the native two-entry, one-step Kandinsky ImageSR sigma schedule. "
        "Scale and creativity follow ComfyUI's upstream reference interpolation."
    )

    def generate(self, scale, creativity):
        sigma = _kandinsky_imagesr_sigma(scale, creativity)
        return (torch.tensor([sigma, 0.0], dtype=torch.float32),)


class FlashYuE2EncodeAceMusicFlashAudioCodes:
    """Feed ACE Music Flash audio codes into ComfyUI's native YuE2 text encoder."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "clip": ("CLIP",),
            "conditioning": ("CONDITIONING",),
            "style": ("STRING", {"multiline": True, "dynamicPrompts": True}),
            "lyrics": ("STRING", {"multiline": True, "dynamicPrompts": True}),
        }}

    RETURN_TYPES = ("CONDITIONING", "FLOAT")
    RETURN_NAMES = ("conditioning", "seconds")
    FUNCTION = "encode"
    CATEGORY = "Flash/Models/Audio"
    DESCRIPTION = (
        "Encodes a single ACE Music Flash audio-code sequence with a YuE2 CLIP. "
        "Connect YuE2 CLIP and ACE Music Flash Generate Music conditioning."
    )

    def encode(self, clip, conditioning, style, lyrics):
        if not isinstance(conditioning, (list, tuple)) or not conditioning:
            raise ValueError("Connect conditioning from ACE Music Flash Generate Music.")
        first = conditioning[0]
        if not isinstance(first, (list, tuple)) or len(first) < 2 or not isinstance(first[1], dict):
            raise ValueError("ACE Music Flash conditioning does not contain audio-code metadata.")
        codes = first[1].get("audio_codes")
        if not torch.is_tensor(codes) or codes.ndim != 2 or codes.shape[0] != 1 or codes.shape[1] == 0:
            raise ValueError("Connect one non-empty ACE Music Flash audio-code sequence.")

        tokens = clip.tokenize(
            style,
            lyrics=lyrics,
            cot="off",
            audio_codes=codes[0].detach().cpu().tolist(),
        )
        if not isinstance(tokens, dict) or "semantic" not in tokens:
            raise ValueError("The connected CLIP must be loaded from a YuE2 checkpoint.")
        encoded = clip.encode_from_tokens_scheduled(tokens)
        if (
            not isinstance(encoded, (list, tuple))
            or not encoded
            or not isinstance(encoded[0], (list, tuple))
            or len(encoded[0]) < 2
            or not isinstance(encoded[0][1], dict)
            or "yue2_frames" not in encoded[0][1]
        ):
            raise ValueError("YuE2 encoding did not return the native yue2_frames metadata.")
        try:
            from comfy.text_encoders.yue2 import FRAMES_PER_SECOND
            fps = float(FRAMES_PER_SECOND)
        except ImportError:
            fps = 25.0
        if not math.isfinite(fps) or fps <= 0:
            raise RuntimeError("ComfyUI returned an invalid YuE2 frame rate.")
        seconds = float(encoded[0][1]["yue2_frames"]) / fps
        return encoded, seconds


NODE_CLASS_MAPPINGS = {
    "FlashACEMusicFlashAudioLatent": FlashACEMusicFlashAudioLatent,
    "FlashACEStep10AudioLatent": FlashACEStep10AudioLatent,
    "FlashACEStep15AudioLatent": FlashACEStep15AudioLatent,
    "FlashYuE2AudioLatent": FlashYuE2AudioLatent,
    "FlashMiniMaxMusic3AudioLatent": FlashMiniMaxMusic3AudioLatent,
    "FlashKandinskyImageSRScheduler": FlashKandinskyImageSRScheduler,
    "FlashYuE2EncodeAceMusicFlashCodes": FlashYuE2EncodeAceMusicFlashAudioCodes,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "FlashACEMusicFlashAudioLatent": "ACE Music Flash Audio Latent",
    "FlashACEStep10AudioLatent": "ACE Step 1.0 Audio Latent",
    "FlashACEStep15AudioLatent": "ACE Step 1.5 Audio Latent",
    "FlashYuE2AudioLatent": "YuE2 Audio Latent",
    "FlashMiniMaxMusic3AudioLatent": "MiniMax Music 3 Audio Latent",
    "FlashKandinskyImageSRScheduler": "Kandinsky ImageSR Scheduler",
    "FlashYuE2EncodeAceMusicFlashCodes": "YuE2 Encode ACE Music Flash Audio Codes",
}
