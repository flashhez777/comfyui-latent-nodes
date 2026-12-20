"""Depth-aware temporal reconstruction helpers for ComfyUI IMAGE batches."""
from __future__ import annotations

import math
import torch
import torch.nn.functional as F


def _image(value, name, channels=(3,)):
    if not isinstance(value, torch.Tensor) or value.ndim != 4:
        raise TypeError(f"{name} must be a ComfyUI IMAGE tensor [B,H,W,C].")
    if value.shape[-1] not in channels:
        raise ValueError(f"{name} has an unsupported channel count: {value.shape[-1]}.")
    compute_dtype = torch.float64 if value.dtype == torch.float64 else torch.float32
    return torch.nan_to_num(value.to(dtype=compute_dtype))


def _mask(mask, shape, device):
    batch, height, width = shape
    if mask is None:
        return torch.ones((batch, 1, height, width), device=device)
    if not isinstance(mask, torch.Tensor):
        raise TypeError("mask must be a ComfyUI MASK.")
    if mask.ndim == 2:
        mask = mask.unsqueeze(0)
    if mask.ndim != 3:
        raise ValueError("mask must have shape [H,W] or [B,H,W].")
    if mask.shape[0] == 1 and batch > 1:
        mask = mask.expand(batch, -1, -1)
    if mask.shape[0] != batch:
        raise ValueError("mask batch must match frames or be one.")
    mask = F.interpolate(mask[:, None].float().to(device), size=(height, width),
                          mode="bilinear", align_corners=False)
    return torch.nan_to_num(mask, nan=0.0, posinf=1.0, neginf=0.0).clamp(0, 1)


def _depth(depth, batch, height, width, device):
    if depth is None:
        return None
    depth = _image(depth, "depth", channels=(1, 3)).to(device)
    if depth.shape[0] == 1 and batch > 1:
        depth = depth.expand(batch, -1, -1, -1)
    if depth.shape[0] != batch:
        raise ValueError("depth batch must match frames or be one.")
    depth = F.interpolate(depth.permute(0, 3, 1, 2), size=(height, width),
                           mode="bilinear", align_corners=False)[:, :1]
    # Per-frame percentile normalization prevents absolute range differences
    # from dominating occlusion weighting.
    flat = depth.flatten(2)
    lo = torch.quantile(flat, 0.02, dim=2, keepdim=True).unsqueeze(-1)
    hi = torch.quantile(flat, 0.98, dim=2, keepdim=True).unsqueeze(-1)
    return ((depth - lo) / (hi - lo).clamp_min(1e-6)).clamp(0, 1)


def _flow(motion_vectors, batch, height, width, device, encoding):
    if motion_vectors is None:
        return None
    flow = _image(motion_vectors, "motion_vectors", channels=(2, 3)).to(device)
    source_height, source_width = int(flow.shape[1]), int(flow.shape[2])
    if flow.shape[0] == 1 and batch > 1:
        flow = flow.expand(batch, -1, -1, -1)
    if flow.shape[0] != batch:
        raise ValueError("motion_vectors batch must match frames or be one.")
    flow = F.interpolate(flow.permute(0, 3, 1, 2), size=(height, width),
                         mode="bilinear", align_corners=False)[:, :2]
    if encoding == "0.5-centered normalized":
        # Normalized vectors represent fractions of the frame dimensions;
        # convert only after resampling to the destination image grid.
        flow[:, 0] = (flow[:, 0] - 0.5) * (2 * width)
        flow[:, 1] = (flow[:, 1] - 0.5) * (2 * height)
    elif encoding == "pixel displacement":
        # Pixel-unit vectors must be scaled with the flow field's spatial
        # resolution, otherwise a half-resolution field moves only half as far.
        flow[:, 0] *= width / max(source_width, 1)
        flow[:, 1] *= height / max(source_height, 1)
    else:
        raise ValueError("Unsupported motion-vector encoding.")
    return torch.nan_to_num(flow, nan=0.0, posinf=0.0, neginf=0.0)


def temporal_reconstruct(
    frames: torch.Tensor,
    *,
    motion_vectors: torch.Tensor | None = None,
    depth: torch.Tensor | None = None,
    mask: torch.Tensor | None = None,
    strength: float = 0.35,
    scene_cut_threshold: float = 0.22,
    depth_sensitivity: float = 12.0,
    motion_encoding: str = "0.5-centered normalized",
) -> torch.Tensor:
    """Reproject prior output with backward flow, reject depth/scene-cut mismatches.

    Motion vectors are current-to-previous backward pixel displacements. The
    returned frame batch is aligned one-to-one with the source frames.
    """
    if not isinstance(frames, torch.Tensor):
        raise TypeError("frames must be a ComfyUI IMAGE tensor [B,H,W,C].")
    output_dtype = frames.dtype if frames.is_floating_point() else torch.float32
    frames = _image(frames, "frames", channels=(3,))
    strength = float(strength)
    scene_cut_threshold = float(scene_cut_threshold)
    depth_sensitivity = float(depth_sensitivity)
    if not math.isfinite(strength) or not 0 <= strength <= 0.95:
        raise ValueError("strength must be between 0 and 0.95.")
    if not math.isfinite(scene_cut_threshold) or not 0 < scene_cut_threshold <= 1:
        raise ValueError("scene_cut_threshold must be between 0 and 1.")
    if not math.isfinite(depth_sensitivity) or depth_sensitivity < 0:
        raise ValueError("depth_sensitivity must be non-negative.")
    batch, height, width, _ = frames.shape
    if batch < 2 or strength == 0:
        return frames.to(dtype=output_dtype).clone()

    device = frames.device
    source = frames.permute(0, 3, 1, 2).contiguous()
    flow = _flow(motion_vectors, batch, height, width, device, motion_encoding)
    depth_norm = _depth(depth, batch, height, width, device)
    masks = _mask(mask, (batch, height, width), device)

    yy, xx = torch.meshgrid(
        torch.linspace(-1, 1, height, device=device, dtype=source.dtype),
        torch.linspace(-1, 1, width, device=device, dtype=source.dtype),
        indexing="ij",
    )
    base_grid = torch.stack((xx, yy), dim=-1).unsqueeze(0)
    output = [source[0:1]]
    previous_depth = depth_norm[0:1] if depth_norm is not None else None

    for index in range(1, batch):
        current = source[index:index + 1]
        previous = output[-1]
        scene_delta = (current - source[index - 1:index]).abs().mean().item()
        if scene_delta >= scene_cut_threshold:
            output.append(current)
            previous_depth = depth_norm[index:index + 1] if depth_norm is not None else None
            continue

        if flow is None:
            warped = previous
        else:
            dx = flow[index, 0] * (2.0 / max(width - 1, 1))
            dy = flow[index, 1] * (2.0 / max(height - 1, 1))
            grid = base_grid + torch.stack((dx, dy), dim=-1).unsqueeze(0)
            warped = F.grid_sample(previous, grid, mode="bilinear",
                                   padding_mode="border", align_corners=True)

        temporal_confidence = torch.ones((1, 1, height, width), device=device)
        if depth_norm is not None and previous_depth is not None:
            warped_depth = (
                previous_depth if flow is None else
                F.grid_sample(previous_depth, grid, mode="bilinear",
                              padding_mode="border", align_corners=True)
            )
            disagreement = (depth_norm[index:index + 1] - warped_depth).abs()
            temporal_confidence = torch.exp(-depth_sensitivity * disagreement)

        weight = masks[index:index + 1] * temporal_confidence * strength
        output.append(torch.lerp(current, warped, weight))
        previous_depth = depth_norm[index:index + 1] if depth_norm is not None else None

    return (
        torch.cat(output, dim=0)
        .permute(0, 2, 3, 1)
        .contiguous()
        .clamp(0, 1)
        .to(dtype=output_dtype)
    )
