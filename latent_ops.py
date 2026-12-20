"""Tensor operations used by the Flash ComfyUI Latent Nodes package."""

from __future__ import annotations

import math
from collections.abc import Mapping
from numbers import Integral
from typing import Any

import torch
import torch.nn.functional as F


_SPATIAL_MODES_2D = {"nearest", "nearest-exact", "bilinear", "bicubic", "area"}
_SPATIAL_MODES_3D = {"nearest", "trilinear", "area"}


def _samples(
    latent: Mapping[str, Any],
    *,
    name: str = "latent",
    require_spatial: bool = False,
) -> torch.Tensor:
    if not isinstance(latent, Mapping):
        raise TypeError(f"{name} must be a LATENT dictionary.")
    value = latent.get("samples")
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"{name} must contain a torch.Tensor under 'samples'.")
    if getattr(value, "is_nested", False):
        raise TypeError(
            f"{name} contains a nested latent tensor. Nested or multi-component latents "
            "must be handled by their model-native ComfyUI nodes; generic tensor operations "
            "cannot safely flatten or transform their components."
        )
    latent_type = latent.get("type")
    if require_spatial and latent_type not in (None, "image", "video"):
        raise ValueError(
            f"The {latent_type!r} latent uses model-specific non-spatial axes; "
            "spatial transforms are supported only for image/video latents."
        )
    if require_spatial and value.ndim not in (4, 5):
        raise ValueError(
            f"{name} spatial samples must have shape [B,C,H,W] or [B,C,T,H,W]; "
            f"received rank {value.ndim}."
        )
    if value.ndim < 2:
        raise ValueError(
            f"{name} samples must include batch and feature dimensions; received rank {value.ndim}."
        )
    if any(size < 1 for size in value.shape):
        raise ValueError(f"{name} samples cannot contain empty dimensions.")
    if not value.is_floating_point():
        raise TypeError(f"{name} samples must use a floating-point dtype.")
    if "batch_index" in latent:
        batch_index = latent["batch_index"]
        if (
            not isinstance(batch_index, (list, tuple))
            or len(batch_index) != int(value.shape[0])
            or any(not isinstance(index, Integral) or isinstance(index, bool) for index in batch_index)
        ):
            raise ValueError(
                f"{name} batch_index must be a list of integers with exactly "
                f"{int(value.shape[0])} entries to match the samples batch."
            )
    return value


def _copy_with_samples(latent: Mapping[str, Any], samples: torch.Tensor) -> dict[str, Any]:
    result = dict(latent)
    result["samples"] = samples
    return result


def _fit_batch(tensor: torch.Tensor, batch_size: int, *, name: str) -> torch.Tensor:
    if tensor.shape[0] == batch_size:
        return tensor
    if tensor.shape[0] == 1:
        return tensor.expand(batch_size, *tensor.shape[1:])
    raise ValueError(
        f"{name} batch size must be 1 or match the primary latent batch size "
        f"({batch_size}); received {tensor.shape[0]}."
    )


def _interpolate(
    tensor: torch.Tensor,
    size: tuple[int, ...],
    *,
    mode: str,
) -> torch.Tensor:
    if tuple(tensor.shape[2:]) == tuple(size):
        return tensor
    if tensor.ndim == 4:
        valid_modes = _SPATIAL_MODES_2D
    elif tensor.ndim == 5:
        valid_modes = _SPATIAL_MODES_3D
        # A single spatial-mode selector is convenient for nodes that may receive
        # either image latents or video latents. Map 2D linear modes safely.
        if mode in {"bilinear", "bicubic"}:
            mode = "trilinear"
        elif mode == "nearest-exact":
            mode = "nearest"
    else:
        raise ValueError("Interpolation expects a 4D or 5D tensor.")
    if mode not in valid_modes:
        available = ", ".join(sorted(valid_modes))
        raise ValueError(
            f"Interpolation mode '{mode}' is invalid for {tensor.ndim}D latents. "
            f"Choose one of: {available}."
        )
    kwargs: dict[str, Any] = {"size": size, "mode": mode}
    if mode in {"bilinear", "bicubic", "trilinear"}:
        kwargs["align_corners"] = False
    return F.interpolate(tensor, **kwargs)


def _resize_noise_mask(
    mask: Any,
    target_shape: tuple[int, ...],
    *,
    device: torch.device,
) -> Any:
    """Resize common ComfyUI noise-mask layouts while preserving their rank."""
    if not isinstance(mask, torch.Tensor):
        return mask

    target_batch = target_shape[0]
    target_spatial = target_shape[2:]
    mask = mask.to(device=device)
    original_ndim = mask.ndim

    if len(target_shape) == 4:
        if original_ndim == 2:
            work = mask.unsqueeze(0).unsqueeze(0)
        elif original_ndim == 3:
            work = mask.unsqueeze(1)
        elif original_ndim == 4:
            work = mask
        else:
            raise ValueError("A 2D latent noise_mask must have 2, 3, or 4 dimensions.")
        if work.shape[1] != 1:
            raise ValueError("A latent noise_mask must have a single mask channel.")
        work = _fit_batch(work, target_batch, name="noise_mask")
        work = _interpolate(work.float(), tuple(target_spatial), mode="bilinear")
    else:
        if original_ndim == 2:
            work = mask.unsqueeze(0).unsqueeze(0).unsqueeze(2)
        elif original_ndim == 3:
            work = mask.unsqueeze(1).unsqueeze(2)
        elif original_ndim == 4:
            # ComfyUI's conventional [B,1,H,W] mask broadcasts across video frames.
            work = mask.unsqueeze(2)
        elif original_ndim == 5:
            work = mask
        else:
            raise ValueError("A video latent noise_mask must have 2 to 5 dimensions.")
        if work.shape[1] != 1:
            raise ValueError("A latent noise_mask must have a single mask channel.")
        work = _fit_batch(work, target_batch, name="noise_mask")
        if work.shape[2] not in (1, target_spatial[0]):
            work = _interpolate(
                work.float(),
                (target_spatial[0], work.shape[-2], work.shape[-1]),
                mode="trilinear",
            )
        if tuple(work.shape[-2:]) != tuple(target_spatial[-2:]):
            work = _interpolate(
                work.float(),
                (work.shape[2], target_spatial[-2], target_spatial[-1]),
                mode="trilinear",
            )

    work = work.to(dtype=mask.dtype)
    if original_ndim == 2:
        return work[0, 0, 0] if len(target_shape) == 5 else work[0, 0]
    if original_ndim == 3:
        return work[:, 0, 0] if len(target_shape) == 5 else work[:, 0]
    if original_ndim == 4 and len(target_shape) == 5:
        return work.squeeze(2)
    return work


def scale_latent(latent: Mapping[str, Any], multiplier: float) -> dict[str, Any]:
    """Multiply latent values without mutating the input dictionary or tensor."""
    samples = _samples(latent)
    multiplier = float(multiplier)
    if not math.isfinite(multiplier):
        raise ValueError("multiplier must be finite.")
    return _copy_with_samples(latent, samples * multiplier)


def resize_latent(
    latent: Mapping[str, Any],
    *,
    height_scale: float,
    width_scale: float,
    temporal_scale: float = 1.0,
    mode: str = "bilinear",
) -> dict[str, Any]:
    """Resize 2D image or 3D video latents and any attached noise mask."""
    samples = _samples(latent, require_spatial=True)
    scales = (float(height_scale), float(width_scale))
    if samples.ndim == 5:
        scales = (float(temporal_scale), *scales)
    elif not math.isfinite(float(temporal_scale)) or float(temporal_scale) <= 0:
        raise ValueError("temporal_scale must be positive and finite.")
    if not all(math.isfinite(value) and value > 0 for value in scales):
        raise ValueError("All latent resize scales must be positive and finite.")

    current = samples.shape[2:]
    new_size = tuple(max(1, int(round(size * scale))) for size, scale in zip(current, scales))
    resized = _interpolate(samples, new_size, mode=mode)
    result = _copy_with_samples(latent, resized)
    if "noise_mask" in result:
        result["noise_mask"] = _resize_noise_mask(
            result["noise_mask"], tuple(resized.shape), device=resized.device
        )
    return result


def _align_second(
    first: torch.Tensor,
    second: torch.Tensor,
    *,
    mode: str,
) -> torch.Tensor:
    if first.ndim != second.ndim:
        raise ValueError("Both latents must have the same dimensionality (2D or video).")
    if first.shape[1] != second.shape[1]:
        raise ValueError(
            f"Latent channel counts must match; received {first.shape[1]} and {second.shape[1]}."
        )
    second = _fit_batch(second, first.shape[0], name="second latent")
    second = second.to(device=first.device)
    return _interpolate(second, tuple(first.shape[2:]), mode=mode)


def blend_latents(
    latent_a: Mapping[str, Any],
    latent_b: Mapping[str, Any],
    second_weight: float,
    *,
    mode: str = "bilinear",
) -> dict[str, Any]:
    """Linearly blend two latents, aligning B to A's batch and spatial shape."""
    first = _samples(latent_a, name="latent_a")
    second = _samples(latent_b, name="latent_b")
    weight = float(second_weight)
    if not math.isfinite(weight) or not 0.0 <= weight <= 1.0:
        raise ValueError("second_weight must be between 0 and 1.")
    first_type = latent_a.get("type")
    second_type = latent_b.get("type")
    non_spatial = (
        first_type not in (None, "image", "video")
        or second_type not in (None, "image", "video")
    )
    if non_spatial:
        if first_type != second_type:
            raise ValueError(
                "Non-spatial latent types must match exactly before blending; "
                f"received {first_type!r} and {second_type!r}."
            )
        if tuple(first.shape[1:]) != tuple(second.shape[1:]):
            raise ValueError(
                "Non-spatial latent feature shapes must match exactly; "
                f"received {tuple(first.shape[1:])} and {tuple(second.shape[1:])}."
            )
        second = _fit_batch(second, first.shape[0], name="second latent").to(
            device=first.device, dtype=first.dtype
        )
    else:
        if first.ndim not in (4, 5) or second.ndim not in (4, 5):
            raise ValueError(
                "Spatial latent blending requires 4D image or 5D video tensors; "
                "mark model-specific non-spatial latents with their ComfyUI 'type'."
            )
        second = _align_second(first, second, mode=mode).to(dtype=first.dtype)
    return _copy_with_samples(latent_a, torch.lerp(first, second, weight))


def _prepare_mask(
    mask: torch.Tensor,
    target: torch.Tensor,
) -> torch.Tensor:
    if not isinstance(mask, torch.Tensor):
        raise TypeError("mask must be a torch.Tensor.")
    mask = mask.to(device=target.device, dtype=torch.float32)
    mask = torch.nan_to_num(mask, nan=0.0, posinf=1.0, neginf=0.0)
    if target.ndim == 4:
        if mask.ndim == 2:
            mask = mask.unsqueeze(0).unsqueeze(0)
        elif mask.ndim == 3:
            mask = mask.unsqueeze(1)
        elif mask.ndim != 4:
            raise ValueError("A 2D latent mask must have shape [H,W], [B,H,W], or [B,1,H,W].")
        if mask.shape[1] != 1:
            raise ValueError("A latent mask must have one channel.")
        mask = _fit_batch(mask, target.shape[0], name="mask")
        mask = _interpolate(mask, tuple(target.shape[2:]), mode="bilinear")
    else:
        if mask.ndim == 2:
            mask = mask.unsqueeze(0).unsqueeze(0).unsqueeze(2)
        elif mask.ndim == 3:
            mask = mask.unsqueeze(1).unsqueeze(2)
        elif mask.ndim == 4:
            # Standard ComfyUI [B,1,H,W] masks are broadcast over video frames.
            mask = mask.unsqueeze(2)
        elif mask.ndim != 5:
            raise ValueError(
                "A video latent mask must have shape [H,W], [B,H,W], [B,1,H,W], "
                "or [B,1,T,H,W]."
            )
        if mask.shape[1] != 1:
            raise ValueError("A latent mask must have one channel.")
        mask = _fit_batch(mask, target.shape[0], name="mask")
        if mask.shape[2] not in (1, target.shape[2]):
            mask = _interpolate(
                mask,
                (target.shape[2], mask.shape[-2], mask.shape[-1]),
                mode="trilinear",
            )
        if tuple(mask.shape[-2:]) != tuple(target.shape[-2:]):
            mask = _interpolate(
                mask,
                (mask.shape[2], target.shape[-2], target.shape[-1]),
                mode="trilinear",
            )
    return mask.clamp(0.0, 1.0).to(dtype=target.dtype)


def masked_blend_latents(
    latent_a: Mapping[str, Any],
    latent_b: Mapping[str, Any],
    mask: torch.Tensor,
    *,
    strength: float = 1.0,
    mode: str = "bilinear",
) -> dict[str, Any]:
    """Blend B over A where mask is white, with a global blend-strength control."""
    first = _samples(latent_a, name="latent_a", require_spatial=True)
    second = _samples(latent_b, name="latent_b", require_spatial=True)
    strength = float(strength)
    if not math.isfinite(strength) or not 0.0 <= strength <= 1.0:
        raise ValueError("strength must be between 0 and 1.")
    second = _align_second(first, second, mode=mode).to(dtype=first.dtype)
    mask_tensor = _prepare_mask(mask, first) * strength
    return _copy_with_samples(latent_a, torch.lerp(first, second, mask_tensor))


def add_latent_noise(
    latent: Mapping[str, Any],
    *,
    strength: float,
    seed: int,
    distribution: str = "gaussian",
    mode: str = "add",
) -> dict[str, Any]:
    """Add seeded noise or interpolate toward seeded noise, reproducibly."""
    samples = _samples(latent)
    strength = float(strength)
    if not math.isfinite(strength) or strength < 0:
        raise ValueError("strength must be a non-negative finite number.")
    if distribution not in {"gaussian", "uniform"}:
        raise ValueError("distribution must be 'gaussian' or 'uniform'.")
    if mode not in {"add", "blend"}:
        raise ValueError("mode must be 'add' or 'blend'.")
    if mode == "blend" and strength > 1.0:
        raise ValueError("blend strength must be between 0 and 1.")
    if strength == 0:
        return _copy_with_samples(latent, samples.clone())

    generator = torch.Generator(device=samples.device)
    generator.manual_seed(int(seed))
    if distribution == "gaussian":
        noise = torch.randn(
            samples.shape,
            generator=generator,
            device=samples.device,
            dtype=samples.dtype,
        )
    else:
        noise = torch.rand(
            samples.shape,
            generator=generator,
            device=samples.device,
            dtype=samples.dtype,
        ).mul_(2.0).sub_(1.0)

    output = samples + noise * strength if mode == "add" else torch.lerp(samples, noise, strength)
    return _copy_with_samples(latent, output)


def normalize_latent(
    latent: Mapping[str, Any],
    *,
    target_rms: float = 1.0,
    per_channel: bool = False,
    eps: float = 1e-8,
) -> dict[str, Any]:
    """Normalize RMS per sample, or independently per sample and channel."""
    samples = _samples(latent)
    target_rms = float(target_rms)
    eps = float(eps)
    if not math.isfinite(target_rms) or target_rms < 0:
        raise ValueError("target_rms must be a non-negative finite number.")
    if not math.isfinite(eps) or eps <= 0:
        raise ValueError("eps must be a positive finite number.")
    # Accumulate and apply the scale in FP32 (or FP64 for FP64 inputs).
    # Casting a large normalization factor to FP16 first can overflow even
    # when the final normalized tensor is perfectly representable.
    compute_dtype = torch.float64 if samples.dtype == torch.float64 else torch.float32
    work = samples.to(dtype=compute_dtype)
    dims = tuple(range(2 if per_channel else 1, samples.ndim))
    rms = work.square().mean(dim=dims, keepdim=True).sqrt()
    scale = target_rms / rms.clamp_min(eps)
    normalized = (work * scale).to(dtype=samples.dtype)
    return _copy_with_samples(latent, normalized)


def sharpen_latent(
    latent: Mapping[str, Any],
    *,
    amount: float = 1.0,
    kernel_size: int = 3,
) -> dict[str, Any]:
    """Apply an unsharp-mask style high-pass enhancement to a latent tensor."""
    samples = _samples(latent, require_spatial=True)
    amount = float(amount)
    kernel_size = int(kernel_size)
    if not math.isfinite(amount) or amount < 0:
        raise ValueError("amount must be a non-negative finite number.")
    if kernel_size < 3 or kernel_size % 2 == 0:
        raise ValueError("kernel_size must be an odd integer of at least 3.")
    if amount == 0:
        return _copy_with_samples(latent, samples.clone())

    padding = kernel_size // 2
    if samples.ndim == 4:
        blurred = F.avg_pool2d(
            samples, kernel_size=kernel_size, stride=1, padding=padding, count_include_pad=False
        )
    else:
        blurred = F.avg_pool3d(
            samples, kernel_size=kernel_size, stride=1, padding=padding, count_include_pad=False
        )
    return _copy_with_samples(latent, samples + (samples - blurred) * amount)


def latent_statistics(latent: Mapping[str, Any]) -> tuple[float, float, float, float, float]:
    """Return min, max, mean, population standard deviation, and RMS."""
    samples = _samples(latent).detach().float()
    return (
        float(samples.min().item()),
        float(samples.max().item()),
        float(samples.mean().item()),
        float(samples.std(unbiased=False).item()),
        float(samples.square().mean().sqrt().item()),
    )


def _coerce_vae_spatial_scale(value: Any) -> int | None:
    """Convert ComfyUI scalar or (temporal, height, width) scale metadata."""
    if isinstance(value, (tuple, list)):
        if not value:
            return None
        # 3D/video VAE ratios may include a temporal entry. The final two
        # entries describe spatial axes and must agree for this 2D rescaler.
        spatial = value[-2:] if len(value) >= 2 else value
        try:
            values = [int(round(float(item))) for item in spatial]
        except (TypeError, ValueError, OverflowError):
            return None
        if not values or min(values) < 1 or len(set(values)) != 1:
            return None
        return values[0]
    try:
        resolved = int(round(float(value)))
    except (TypeError, ValueError, OverflowError):
        return None
    return resolved if resolved >= 1 else None


def resolve_vae_spatial_scale(vae: Any = None, fallback: int = 8) -> int:
    """Resolve the connected VAE encode spatial compression across API variants.

    ComfyUI exposes downscale_ratio and the historical spacial_compression_encode()
    method. Some wrappers expose only the method (or its correctly-spelled alias),
    so both contracts are probed.
    """
    fallback = int(fallback)
    if fallback < 1:
        raise ValueError("vae_scale must be positive.")
    if vae is None:
        return fallback

    ratio = _coerce_vae_spatial_scale(getattr(vae, "downscale_ratio", None))
    if ratio is not None:
        return ratio

    for method_name in ("spacial_compression_encode", "spatial_compression_encode"):
        method = getattr(vae, method_name, None)
        if callable(method):
            try:
                ratio = _coerce_vae_spatial_scale(method())
            except Exception:
                ratio = None
            if ratio is not None:
                return ratio
    return fallback


def _fit_rescale_canvas(
    tensor: torch.Tensor,
    target_height: int,
    target_width: int,
    *,
    fit_mode: str,
    interpolation: str,
    padding_mode: str,
) -> torch.Tensor:
    """Rescale a 4D [B,C,H,W] tensor into a target canvas."""
    source_height, source_width = int(tensor.shape[-2]), int(tensor.shape[-1])
    target_height, target_width = int(target_height), int(target_width)
    if fit_mode == "stretch":
        return _interpolate(tensor, (target_height, target_width), mode=interpolation)

    width_ratio = target_width / source_width
    height_ratio = target_height / source_height
    scale = min(width_ratio, height_ratio) if fit_mode == "contain" else max(width_ratio, height_ratio)
    resized_width = max(1, int(round(source_width * scale)))
    resized_height = max(1, int(round(source_height * scale)))
    resized = _interpolate(tensor, (resized_height, resized_width), mode=interpolation)

    if fit_mode == "contain":
        pad_width = target_width - resized_width
        pad_height = target_height - resized_height
        left = pad_width // 2
        right = pad_width - left
        top = pad_height // 2
        bottom = pad_height - top
        if not any((left, right, top, bottom)):
            return resized
        if padding_mode == "zeros":
            return F.pad(resized, (left, right, top, bottom), mode="constant", value=0.0)
        if padding_mode == "reflect" and (
            left < resized_width and right < resized_width
            and top < resized_height and bottom < resized_height
            and resized_width > 1 and resized_height > 1
        ):
            return F.pad(resized, (left, right, top, bottom), mode="reflect")
        # Replicate is defined even for very small latent canvases, unlike reflect.
        return F.pad(resized, (left, right, top, bottom), mode="replicate")

    # cover: scale until the requested canvas is fully covered, then center crop.
    crop_top = max(0, (resized_height - target_height) // 2)
    crop_left = max(0, (resized_width - target_width) // 2)
    return resized[..., crop_top:crop_top + target_height, crop_left:crop_left + target_width]


def _prepare_rescale_noise_mask(
    mask: Any,
    target_samples: torch.Tensor,
    *,
    fit_mode: str,
    interpolation: str,
    padding_mode: str,
) -> Any:
    """Apply the exact spatial rescale policy to common ComfyUI noise-mask layouts."""
    if not isinstance(mask, torch.Tensor):
        return mask
    original_ndim = mask.ndim
    target_batch = int(target_samples.shape[0])
    target_height, target_width = map(int, target_samples.shape[-2:])
    device = target_samples.device

    mask = mask.to(device=device)
    if target_samples.ndim == 4:
        if original_ndim == 2:
            work = mask[None, None]
        elif original_ndim == 3:
            work = mask[:, None]
        elif original_ndim == 4:
            work = mask
        else:
            raise ValueError("An image latent noise_mask must have 2, 3 or 4 dimensions.")
        if work.shape[1] != 1:
            raise ValueError("A latent noise_mask must have one channel.")
        work = _fit_batch(work, target_batch, name="noise_mask")
        work = _fit_rescale_canvas(
            work.float(), target_height, target_width, fit_mode=fit_mode,
            interpolation=interpolation, padding_mode=padding_mode,
        ).to(dtype=mask.dtype)
        if original_ndim == 2:
            return work[0, 0]
        if original_ndim == 3:
            return work[:, 0]
        return work

    target_frames = int(target_samples.shape[2])
    if original_ndim == 2:
        work = mask[None, None, None]
    elif original_ndim == 3:
        work = mask[:, None, None]
    elif original_ndim == 4:
        # ComfyUI's conventional [B,1,H,W] mask broadcasts across video frames.
        work = mask[:, :, None]
    elif original_ndim == 5:
        work = mask
    else:
        raise ValueError("A video latent noise_mask must have 2 to 5 dimensions.")
    if work.shape[1] != 1:
        raise ValueError("A latent noise_mask must have one channel.")
    work = _fit_batch(work, target_batch, name="noise_mask")
    if work.shape[2] not in (1, target_frames):
        work = _interpolate(
            work.float(), (target_frames, work.shape[-2], work.shape[-1]), mode="trilinear"
        )
    if work.shape[2] == 1 and target_frames > 1:
        work = work.expand(-1, -1, target_frames, -1, -1)
    b, c, t, h, w = work.shape
    flat = work.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w).float()
    flat = _fit_rescale_canvas(
        flat, target_height, target_width, fit_mode=fit_mode,
        interpolation=interpolation, padding_mode=padding_mode,
    )
    work = flat.reshape(b, t, c, target_height, target_width).permute(0, 2, 1, 3, 4)
    work = work.to(dtype=mask.dtype)
    if original_ndim == 2:
        return work[0, 0, 0]
    if original_ndim == 3:
        return work[:, 0, 0]
    if original_ndim == 4:
        return work[:, :, 0]
    return work


def rescale_latent(
    latent: Mapping[str, Any],
    *,
    target_width: int,
    target_height: int,
    vae_scale: int = 8,
    vae: Any = None,
    fit_mode: str = "contain",
    interpolation: str = "bicubic",
    padding_mode: str = "replicate",
) -> dict[str, Any]:
    """Rescale image/video latents to a target pixel canvas with VAE alignment.

    target_width/target_height are pixel dimensions. They are converted to
    latent dimensions using the connected VAE's downscale_ratio when available,
    otherwise the explicit vae_scale. The 5D video temporal axis is preserved.
    """
    samples = _samples(latent, require_spatial=True)
    target_width, target_height = int(target_width), int(target_height)
    if target_width < 1 or target_height < 1:
        raise ValueError("target_width and target_height must be positive.")
    scale = resolve_vae_spatial_scale(vae, vae_scale)
    latent_width = max(1, int(round(target_width / scale)))
    latent_height = max(1, int(round(target_height / scale)))
    if fit_mode not in {"stretch", "contain", "cover"}:
        raise ValueError("fit_mode must be stretch, contain or cover.")
    if interpolation not in {"nearest", "nearest-exact", "bilinear", "bicubic", "area"}:
        raise ValueError("Unsupported interpolation mode.")
    if padding_mode not in {"zeros", "replicate", "reflect"}:
        raise ValueError("padding_mode must be zeros, replicate or reflect.")

    if samples.ndim == 4:
        resized = _fit_rescale_canvas(
            samples, latent_height, latent_width, fit_mode=fit_mode,
            interpolation=interpolation, padding_mode=padding_mode,
        )
    else:
        batch, channels, frames, source_height, source_width = samples.shape
        flattened = samples.permute(0, 2, 1, 3, 4).reshape(
            batch * frames, channels, source_height, source_width
        )
        flattened = _fit_rescale_canvas(
            flattened, latent_height, latent_width, fit_mode=fit_mode,
            interpolation=interpolation, padding_mode=padding_mode,
        )
        resized = flattened.reshape(
            batch, frames, channels, latent_height, latent_width
        ).permute(0, 2, 1, 3, 4).contiguous()

    result = _copy_with_samples(latent, resized)
    if "noise_mask" in result:
        result["noise_mask"] = _prepare_rescale_noise_mask(
            result["noise_mask"], resized, fit_mode=fit_mode,
            interpolation=interpolation, padding_mode=padding_mode,
        )
    return result
