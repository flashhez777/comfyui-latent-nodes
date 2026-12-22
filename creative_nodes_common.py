"""A collection of 200 practical, model-agnostic ComfyUI utility nodes.

The node classes are generated from explicit, reviewable specifications.  The
implementations use PyTorch and ComfyUI's standard IMAGE, MASK, LATENT,
CONDITIONING and STRING socket conventions; they do not depend on custom models.
"""

from __future__ import annotations

import copy
import math
import re
from typing import Any

import torch
import torch.nn.functional as F


def _image_nchw(image: torch.Tensor) -> tuple[torch.Tensor, torch.dtype]:
    if not isinstance(image, torch.Tensor) or image.ndim != 4:
        raise ValueError("IMAGE input must be a tensor with shape [B,H,W,C].")
    if image.shape[-1] not in (1, 3, 4):
        raise ValueError("IMAGE input must have 1, 3, or 4 channels.")
    if any(int(size) < 1 for size in image.shape):
        raise ValueError("IMAGE dimensions must be non-empty.")
    dtype = image.dtype
    return image.movedim(-1, 1).to(dtype=torch.float32), dtype


def _image_out(x: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    return x.clamp(0.0, 1.0).movedim(1, -1).to(dtype=dtype)


def _mask_nchw(mask: torch.Tensor) -> tuple[torch.Tensor, int]:
    if not isinstance(mask, torch.Tensor):
        raise TypeError("MASK input must be a torch.Tensor.")
    rank = mask.ndim
    if rank == 2:
        mask = mask.unsqueeze(0).unsqueeze(0)
    elif rank == 3:
        mask = mask.unsqueeze(1)
    elif rank == 4 and mask.shape[1] == 1:
        pass
    elif rank == 4 and mask.shape[-1] == 1:
        mask = mask.movedim(-1, 1)
    else:
        raise ValueError("MASK must have shape [H,W], [B,H,W], or [B,1,H,W].")
    if any(int(size) < 1 for size in mask.shape):
        raise ValueError("MASK dimensions must be non-empty.")
    return mask.to(dtype=torch.float32), rank


def _mask_out(mask: torch.Tensor, original_rank: int = 3) -> torch.Tensor:
    mask = mask[:, 0].clamp(0.0, 1.0)
    if original_rank == 2:
        return mask[0]
    return mask


def _latent_tensor(latent: dict[str, Any]) -> torch.Tensor:
    if not isinstance(latent, dict) or not isinstance(latent.get("samples"), torch.Tensor):
        raise TypeError("LATENT input must be a dictionary containing tensor 'samples'.")
    samples = latent["samples"]
    if not samples.is_floating_point() or samples.ndim < 2 or any(int(v) < 1 for v in samples.shape):
        raise ValueError("LATENT samples must be a non-empty floating-point tensor.")
    if getattr(samples, "is_nested", False):
        raise ValueError("Nested model-specific latents must use their model-native nodes.")
    return samples


def _latent_copy(latent: dict[str, Any], samples: torch.Tensor) -> dict[str, Any]:
    result = dict(latent)
    result["samples"] = samples
    return result


def _align_image_pair(image_a: torch.Tensor, image_b: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.dtype]:
    a, dtype = _image_nchw(image_a)
    b, _ = _image_nchw(image_b)
    if a.shape[1] != b.shape[1]:
        raise ValueError("Image inputs must have the same number of channels.")
    if b.shape[0] == 1 and a.shape[0] > 1:
        b = b.expand(a.shape[0], -1, -1, -1)
    elif a.shape[0] != b.shape[0]:
        raise ValueError("Image batches must match or one input must contain one image.")
    if b.shape[-2:] != a.shape[-2:]:
        b = F.interpolate(b, size=a.shape[-2:], mode="bilinear", align_corners=False)
    return a, b, dtype


def _resize_nchw(x: torch.Tensor, width: int, height: int, mode: str = "bilinear") -> torch.Tensor:
    width, height = max(1, int(width)), max(1, int(height))
    if mode not in {"nearest", "bilinear", "bicubic", "area"}:
        raise ValueError("Resize mode must be nearest, bilinear, bicubic, or area.")
    kwargs = {"size": (height, width), "mode": mode}
    if mode in {"bilinear", "bicubic"}:
        kwargs["align_corners"] = False
    return F.interpolate(x, **kwargs)


def _box_blur(x: torch.Tensor, radius: int) -> torch.Tensor:
    radius = max(1, min(31, int(radius)))
    kernel = radius * 2 + 1
    return F.avg_pool2d(F.pad(x, (radius, radius, radius, radius), mode="replicate"), kernel, stride=1)


def _gaussian_blur(x: torch.Tensor, radius: int) -> torch.Tensor:
    radius = max(1, min(15, int(radius)))
    sigma = max(0.5, radius / 1.5)
    coords = torch.arange(-radius, radius + 1, device=x.device, dtype=x.dtype)
    kernel = torch.exp(-(coords * coords) / (2 * sigma * sigma))
    kernel = kernel / kernel.sum()
    channels = x.shape[1]
    horizontal = kernel.view(1, 1, 1, -1).expand(channels, 1, 1, -1)
    vertical = kernel.view(1, 1, -1, 1).expand(channels, 1, -1, 1)
    x = F.pad(x, (radius, radius, 0, 0), mode="replicate")
    x = F.conv2d(x, horizontal, groups=channels)
    x = F.pad(x, (0, 0, radius, radius), mode="replicate")
    return F.conv2d(x, vertical, groups=channels)


def _seeded_noise(shape: torch.Size | tuple[int, ...], device: torch.device, seed: int, kind: str) -> torch.Tensor:
    generator = torch.Generator(device=device)
    generator.manual_seed(int(seed) % (2**63 - 1))
    if kind == "uniform":
        return torch.rand(shape, device=device, generator=generator) * 2.0 - 1.0
    return torch.randn(shape, device=device, generator=generator)


def _conditioning_map(conditioning: Any, transform) -> list:
    if not isinstance(conditioning, (list, tuple)):
        raise TypeError("CONDITIONING input must be a list of [embedding, metadata] entries.")
    result = []
    for item in conditioning:
        if not isinstance(item, (list, tuple)) or len(item) < 1:
            raise ValueError("Each CONDITIONING entry must contain an embedding tensor.")
        embedding = item[0]
        if not isinstance(embedding, torch.Tensor):
            raise TypeError("Conditioning embeddings must be tensors.")
        metadata = dict(item[1]) if len(item) > 1 and isinstance(item[1], dict) else {}
        result.append([transform(embedding), metadata])
    return result


# INPUT_TYPES schemas and the corresponding stable socket signatures.
SCHEMAS: dict[str, tuple[dict[str, tuple], tuple[str, ...], tuple[str, ...]]] = {
    "IMAGE": ({"image": ("IMAGE",)}, ("IMAGE",), ("image",)),
    "IMAGE_VALUE": ({"image": ("IMAGE",), "value": ("FLOAT", {"default": 0.1, "min": -4.0, "max": 4.0, "step": 0.01})}, ("IMAGE",), ("image",)),
    "IMAGE_LEVEL": ({"image": ("IMAGE",), "level": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.01})}, ("IMAGE",), ("image",)),
    "IMAGE_LEVEL_MASK": ({"image": ("IMAGE",), "level": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.01})}, ("MASK",), ("mask",)),
    "IMAGE_LEVELS": ({"image": ("IMAGE",), "levels": ("INT", {"default": 6, "min": 2, "max": 256})}, ("IMAGE",), ("image",)),
    "IMAGE_GAMMA": ({"image": ("IMAGE",), "value": ("FLOAT", {"default": 2.2, "min": 0.1, "max": 5.0, "step": 0.05})}, ("IMAGE",), ("image",)),
    "IMAGE_AMOUNT": ({"image": ("IMAGE",), "amount": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 8.0, "step": 0.05})}, ("IMAGE",), ("image",)),
    "IMAGE_SEED": ({"image": ("IMAGE",), "amount": ("FLOAT", {"default": 0.05, "min": 0.0, "max": 1.0, "step": 0.01}), "seed": ("INT", {"default": 0, "min": 0, "max": 9223372036854775807})}, ("IMAGE",), ("image",)),
    "IMAGE_PAIR": ({"image_a": ("IMAGE",), "image_b": ("IMAGE",), "weight": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.01})}, ("IMAGE",), ("image",)),
    "IMAGE_MASK_BLEND": ({"image_a": ("IMAGE",), "image_b": ("IMAGE",), "mask": ("MASK",), "strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01})}, ("IMAGE",), ("image",)),
    "IMAGE_RESIZE": ({"image": ("IMAGE",), "width": ("INT", {"default": 1024, "min": 1, "max": 16384}), "height": ("INT", {"default": 1024, "min": 1, "max": 16384}), "mode": (["bilinear", "bicubic", "nearest", "area"],)}, ("IMAGE",), ("image",)),
    "IMAGE_PIXELATE": ({"image": ("IMAGE",), "block_size": ("INT", {"default": 8, "min": 1, "max": 256})}, ("IMAGE",), ("image",)),
    "IMAGE_ROTATE": ({"image": ("IMAGE",), "turns": ("INT", {"default": 1, "min": 1, "max": 3})}, ("IMAGE",), ("image",)),
    "IMAGE_CHANNEL": ({"image": ("IMAGE",), "channel": (["red", "green", "blue"],)}, ("MASK",), ("channel",)),
    "IMAGE_SPLIT": ({"image": ("IMAGE",)}, ("MASK", "MASK", "MASK"), ("red", "green", "blue")),
    "IMAGE_MERGE": ({"red": ("MASK",), "green": ("MASK",), "blue": ("MASK",)}, ("IMAGE",), ("image",)),
    "IMAGE_STATS": ({"image": ("IMAGE",)}, ("FLOAT", "FLOAT", "FLOAT", "FLOAT", "STRING"), ("mean", "minimum", "maximum", "std", "report")),
    "IMAGE_TO_MASK": ({"image": ("IMAGE",)}, ("MASK",), ("mask",)),
    "MASK": ({"mask": ("MASK",)}, ("MASK",), ("mask",)),
    "MASK_LEVEL": ({"mask": ("MASK",), "level": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.01})}, ("MASK",), ("mask",)),
    "MASK_AMOUNT": ({"mask": ("MASK",), "amount": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 16.0, "step": 0.1})}, ("MASK",), ("mask",)),
    "MASK_RADIUS": ({"mask": ("MASK",), "radius": ("INT", {"default": 2, "min": 1, "max": 31})}, ("MASK",), ("mask",)),
    "MASK_PAIR": ({"mask_a": ("MASK",), "mask_b": ("MASK",), "weight": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.01})}, ("MASK",), ("mask",)),
    "MASK_RESIZE": ({"mask": ("MASK",), "width": ("INT", {"default": 1024, "min": 1, "max": 16384}), "height": ("INT", {"default": 1024, "min": 1, "max": 16384})}, ("MASK",), ("mask",)),
    "MASK_GENERATOR": ({"width": ("INT", {"default": 1024, "min": 1, "max": 8192}), "height": ("INT", {"default": 1024, "min": 1, "max": 8192}), "scale": ("FLOAT", {"default": 8.0, "min": 1.0, "max": 512.0, "step": 1.0})}, ("MASK",), ("mask",)),
    "LATENT": ({"samples": ("LATENT",)}, ("LATENT",), ("samples",)),
    "LATENT_VALUE": ({"samples": ("LATENT",), "value": ("FLOAT", {"default": 0.1, "min": -10.0, "max": 10.0, "step": 0.01})}, ("LATENT",), ("samples",)),
    "LATENT_RANGE": ({"samples": ("LATENT",), "minimum": ("FLOAT", {"default": -1.0, "min": -100.0, "max": 100.0}), "maximum": ("FLOAT", {"default": 1.0, "min": -100.0, "max": 100.0})}, ("LATENT",), ("samples",)),
    "LATENT_PAIR": ({"latent_a": ("LATENT",), "latent_b": ("LATENT",), "weight": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.01})}, ("LATENT",), ("samples",)),
    "LATENT_NOISE": ({"samples": ("LATENT",), "amount": ("FLOAT", {"default": 0.1, "min": 0.0, "max": 2.0, "step": 0.01}), "seed": ("INT", {"default": 0, "min": 0, "max": 9223372036854775807})}, ("LATENT",), ("samples",)),
    "LATENT_CHANNEL": ({"samples": ("LATENT",), "channel": ("INT", {"default": 0, "min": 0, "max": 4095}), "value": ("FLOAT", {"default": 1.0, "min": -10.0, "max": 10.0, "step": 0.01})}, ("LATENT",), ("samples",)),
    "LATENT_ROTATE": ({"samples": ("LATENT",), "turns": ("INT", {"default": 1, "min": 1, "max": 3})}, ("LATENT",), ("samples",)),
    "LATENT_STATS": ({"samples": ("LATENT",)}, ("FLOAT", "FLOAT", "FLOAT", "FLOAT", "FLOAT"), ("minimum", "maximum", "mean", "std", "rms")),
    "CONDITIONING": ({"conditioning": ("CONDITIONING",)}, ("CONDITIONING",), ("conditioning",)),
    "CONDITIONING_VALUE": ({"conditioning": ("CONDITIONING",), "strength": ("FLOAT", {"default": 1.0, "min": -4.0, "max": 4.0, "step": 0.01})}, ("CONDITIONING",), ("conditioning",)),
    "CONDITIONING_PAIR": ({"conditioning_a": ("CONDITIONING",), "conditioning_b": ("CONDITIONING",)}, ("CONDITIONING",), ("conditioning",)),
    "CONDITIONING_MASK": ({"conditioning": ("CONDITIONING",), "mask": ("MASK",), "strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 4.0, "step": 0.01})}, ("CONDITIONING",), ("conditioning",)),
    "CONDITIONING_INFO": ({"conditioning": ("CONDITIONING",)}, ("INT", "INT", "STRING"), ("entries", "tokens", "report")),
    "IMAGE_INDEX": ({"image": ("IMAGE",), "index": ("INT", {"default": 0, "min": 0, "max": 1000000})}, ("IMAGE",), ("image",)),
    "IMAGE_REPEAT": ({"image": ("IMAGE",), "repeats": ("INT", {"default": 2, "min": 1, "max": 256})}, ("IMAGE",), ("image",)),
    "IMAGE_SEED_ONLY": ({"image": ("IMAGE",), "seed": ("INT", {"default": 0, "min": 0, "max": 9223372036854775807})}, ("IMAGE",), ("image",)),
    "IMAGE_BATCH_STATS": ({"image": ("IMAGE",)}, ("INT", "FLOAT", "FLOAT"), ("batch_size", "mean_frame_std", "mean_frame_delta")),
    "IMAGE_BATCH_SPLIT": ({"image": ("IMAGE",), "split_index": ("INT", {"default": 1, "min": 1, "max": 100000})}, ("IMAGE", "IMAGE"), ("first", "second")),
    "TEXT": ({"text": ("STRING", {"multiline": True})}, ("STRING",), ("text",)),
    "TEXT_PAIR": ({"text_a": ("STRING", {"multiline": True}), "text_b": ("STRING", {"multiline": True})}, ("STRING",), ("text",)),
    "TEXT_REPLACE": ({"text": ("STRING", {"multiline": True}), "find": ("STRING", {"default": ""}), "replace": ("STRING", {"default": ""})}, ("STRING",), ("text",)),
    "TEXT_TEMPLATE": ({"template": ("STRING", {"multiline": True}), "subject": ("STRING", {"default": ""}), "style": ("STRING", {"default": ""})}, ("STRING",), ("text",)),
    "TEXT_COUNT": ({"text": ("STRING", {"multiline": True})}, ("INT",), ("count",)),
    "TEXT_CONTAINS": ({"text": ("STRING", {"multiline": True}), "query": ("STRING", {"default": ""})}, ("BOOLEAN",), ("contains",)),
    "TEXT_VALUE": ({"text": ("STRING", {"multiline": True}), "value": ("INT", {"default": 80, "min": 1, "max": 10000})}, ("STRING",), ("text",)),
    "TEXT_TOKEN": ({"text": ("STRING", {"multiline": True}), "value": ("STRING", {"default": "Flash"})}, ("STRING",), ("text",)),
    "TEXT_WRAP": ({"text": ("STRING", {"multiline": True}), "value": ("INT", {"default": 80, "min": 1, "max": 10000})}, ("STRING",), ("text",)),
    "MATH_ONE": ({"value": ("FLOAT", {"default": 1.0, "min": -1000000.0, "max": 1000000.0})}, ("FLOAT",), ("result",)),
    "MATH_TWO": ({"a": ("FLOAT", {"default": 1.0, "min": -1000000.0, "max": 1000000.0}), "b": ("FLOAT", {"default": 2.0, "min": -1000000.0, "max": 1000000.0})}, ("FLOAT",), ("result",)),
    "MATH_RANGE": ({"value": ("FLOAT", {"default": 0.5}), "minimum": ("FLOAT", {"default": 0.0}), "maximum": ("FLOAT", {"default": 1.0})}, ("FLOAT",), ("result",)),
    "MATH_MAP": ({"value": ("FLOAT", {"default": 0.5}), "in_min": ("FLOAT", {"default": 0.0}), "in_max": ("FLOAT", {"default": 1.0}), "out_min": ("FLOAT", {"default": 0.0}), "out_max": ("FLOAT", {"default": 1.0})}, ("FLOAT",), ("result",)),
    "MATH_BOOL": ({"a": ("FLOAT", {"default": 1.0}), "b": ("FLOAT", {"default": 1.0})}, ("BOOLEAN",), ("result",)),
    "IMAGE_GENERATOR": ({"width": ("INT", {"default": 1024, "min": 1, "max": 8192}), "height": ("INT", {"default": 1024, "min": 1, "max": 8192}), "scale": ("FLOAT", {"default": 8.0, "min": 1.0, "max": 512.0, "step": 1.0})}, ("IMAGE",), ("image",)),
    "IMAGE_GENERATOR_SEED": ({"width": ("INT", {"default": 1024, "min": 1, "max": 8192}), "height": ("INT", {"default": 1024, "min": 1, "max": 8192}), "scale": ("FLOAT", {"default": 8.0, "min": 1.0, "max": 512.0, "step": 1.0}), "seed": ("INT", {"default": 0, "min": 0, "max": 9223372036854775807})}, ("IMAGE",), ("image",)),
}
