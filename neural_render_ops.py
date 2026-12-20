"""Model-agnostic neural-render preparation, compositing, temporal and tile utilities.

These operations are inspired by public 3D-guided neural-rendering concepts. They are
not NVIDIA DLSS software and do not load or emulate NVIDIA's proprietary DLSS models.
"""
from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import torch
import torch.nn.functional as F


def _image(value: Any, *, name: str = "image", channels: tuple[int, ...] = (3,)) -> torch.Tensor:
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor IMAGE.")
    if value.ndim != 4:
        raise ValueError(f"{name} must have shape [B,H,W,C]; received {tuple(value.shape)}.")
    if any(n < 1 for n in value.shape):
        raise ValueError(f"{name} cannot have an empty dimension.")
    if value.shape[-1] not in channels:
        raise ValueError(f"{name} must have {channels} channel(s); received {value.shape[-1]}.")
    if not value.is_floating_point():
        value = value.float()
    return torch.nan_to_num(value)


def _to_nchw(image: torch.Tensor) -> torch.Tensor:
    return image.permute(0, 3, 1, 2).contiguous()


def _to_nhwc(image: torch.Tensor) -> torch.Tensor:
    return image.permute(0, 2, 3, 1).contiguous()


def _fit_batch(image: torch.Tensor, batch: int, *, name: str) -> torch.Tensor:
    if image.shape[0] == batch:
        return image
    if image.shape[0] == 1:
        return image.expand(batch, *image.shape[1:])
    raise ValueError(f"{name} batch must be 1 or match frame batch ({batch}); got {image.shape[0]}.")


def _resize_nchw(image: torch.Tensor, height: int, width: int, mode: str = "bilinear") -> torch.Tensor:
    if tuple(image.shape[-2:]) == (height, width):
        return image
    if mode not in {"bilinear", "bicubic", "nearest", "area"}:
        raise ValueError("resize mode must be bilinear, bicubic, nearest, or area.")
    kwargs: dict[str, Any] = {"size": (height, width), "mode": mode}
    if mode in {"bilinear", "bicubic"}:
        kwargs["align_corners"] = False
    # CPU interpolation kernels are not equally available for all low-precision
    # dtypes across supported PyTorch builds. Use a safe accumulator and restore
    # the caller's dtype after the resize.
    if image.device.type == "cpu" and image.dtype in {torch.float16, torch.bfloat16}:
        return F.interpolate(image.float(), **kwargs).to(dtype=image.dtype)
    return F.interpolate(image, **kwargs)


def _mask_nchw(mask: Any, batch: int, height: int, width: int, device: torch.device) -> torch.Tensor:
    if mask is None:
        return torch.ones((batch, 1, height, width), device=device, dtype=torch.float32)
    if not isinstance(mask, torch.Tensor):
        raise TypeError("region_mask must be a ComfyUI MASK tensor.")
    if mask.ndim == 2:
        mask = mask.unsqueeze(0)
    if mask.ndim == 4 and mask.shape[1] == 1:
        pass
    elif mask.ndim == 3:
        mask = mask.unsqueeze(1)
    else:
        raise ValueError("region_mask must have shape [B,H,W], [B,1,H,W], or [H,W].")
    mask = mask.to(device=device, dtype=torch.float32)
    mask = _fit_batch(mask, batch, name="region_mask")
    mask = _resize_nchw(mask, height, width, "bilinear")
    return torch.nan_to_num(mask, nan=0.0, posinf=1.0, neginf=0.0).clamp_(0, 1)


def _guide(
    value: Any,
    *,
    name: str,
    batch: int,
    height: int,
    width: int,
    device: torch.device,
    channels: tuple[int, ...],
    default: torch.Tensor,
    mode: str = "bilinear",
) -> torch.Tensor:
    if value is None:
        return default
    value = _image(value, name=name, channels=channels).to(device=device, dtype=default.dtype)
    value = _fit_batch(value, batch, name=name)
    return _to_nhwc(_resize_nchw(_to_nchw(value), height, width, mode))


def prepare_neural_render(
    frame: torch.Tensor,
    *,
    depth: torch.Tensor | None = None,
    normals: torch.Tensor | None = None,
    albedo: torch.Tensor | None = None,
    motion_vectors: torch.Tensor | None = None,
    region_mask: torch.Tensor | None = None,
    render_scale: float = 1.0,
    alignment: int = 8,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]:
    """Prepare aligned frame/depth/normal/albedo/flow/mask guides and preserve the source."""
    frame = _image(frame, name="frame", channels=(3,))
    scale = float(render_scale)
    alignment = int(alignment)
    if not math.isfinite(scale) or not 0 < scale <= 1:
        raise ValueError("render_scale must be in the interval (0, 1].")
    if alignment not in (1, 2, 4, 8, 16, 32, 64):
        raise ValueError("alignment must be one of 1, 2, 4, 8, 16, 32, or 64.")

    batch, original_h, original_w, _ = frame.shape
    target_h = max(1, int(round(original_h * scale)))
    target_w = max(1, int(round(original_w * scale)))
    if alignment > 1:
        target_h = max(1, int(round(target_h / alignment)) * alignment)
        target_w = max(1, int(round(target_w / alignment)) * alignment)
        target_h = min(original_h, target_h)
        target_w = min(original_w, target_w)

    device, dtype = frame.device, frame.dtype
    source_nchw = _to_nchw(frame)
    work_frame = _to_nhwc(_resize_nchw(source_nchw, target_h, target_w))
    zero3 = torch.zeros((batch, target_h, target_w, 3), device=device, dtype=dtype)
    zero2 = torch.zeros((batch, target_h, target_w, 2), device=device, dtype=dtype)
    depth_guide = _guide(depth, name="depth", batch=batch, height=target_h, width=target_w,
                         device=device, channels=(1, 3), default=zero3)
    if depth_guide.shape[-1] == 1:
        depth_guide = depth_guide.expand(-1, -1, -1, 3)
    normal_guide = _guide(normals, name="normals", batch=batch, height=target_h, width=target_w,
                          device=device, channels=(3,), default=zero3)
    albedo_guide = _guide(albedo, name="albedo", batch=batch, height=target_h, width=target_w,
                          device=device, channels=(3,), default=work_frame.clone())
    flow_guide = _guide(motion_vectors, name="motion_vectors", batch=batch, height=target_h,
                        width=target_w, device=device, channels=(2,), default=zero2)
    if motion_vectors is not None:
        # The prep socket documents motion vectors as backward pixel displacement.
        # When the working image is reduced, scale vector magnitudes into the
        # destination pixel grid as well as resampling their spatial field.
        flow_guide = flow_guide.clone()
        flow_guide[..., 0] *= target_w / max(int(motion_vectors.shape[2]), 1)
        flow_guide[..., 1] *= target_h / max(int(motion_vectors.shape[1]), 1)
    flow_guide = torch.cat((flow_guide, torch.zeros_like(flow_guide[..., :1])), dim=-1)

    source_mask = _mask_nchw(region_mask, batch, original_h, original_w, device)
    work_mask = _resize_nchw(source_mask, target_h, target_w)[:, 0]
    context = {
        "version": 1,
        "source_frame": frame,
        "source_mask": source_mask,
        "source_depth": depth,
        "source_normals": normals,
        "source_albedo": albedo,
        "source_motion_vectors": motion_vectors,
        "source_size": (original_h, original_w),
        "working_size": (target_h, target_w),
        "render_scale": scale,
        "mask": source_mask,
    }
    return (work_frame, depth_guide, normal_guide, albedo_guide, flow_guide,
            work_mask, context)


def composite_neural_render(
    context: Mapping[str, Any],
    generated: torch.Tensor,
    *,
    tone_intensity: float = 0.8,
    structure_intensity: float = 0.25,
    mask: torch.Tensor | None = None,
    detail_radius: int = 3,
) -> torch.Tensor:
    """Restore generated output to source size, mask edits and reinsert source detail."""
    if not isinstance(context, Mapping) or not isinstance(context.get("source_frame"), torch.Tensor):
        raise TypeError("render_context must come from Flash Neural Render Prep.")
    source = _image(context["source_frame"], name="source_frame", channels=(3,))
    generated = _image(generated, name="generated", channels=(3,)).to(device=source.device, dtype=source.dtype)
    if generated.shape[0] == 1 and source.shape[0] > 1:
        generated = generated.expand(source.shape[0], -1, -1, -1)
    if generated.shape[0] != source.shape[0]:
        raise ValueError("generated image batch must be 1 or match source frame batch.")
    tone = float(tone_intensity)
    structure = float(structure_intensity)
    if not math.isfinite(tone) or not 0 <= tone <= 1:
        raise ValueError("tone_intensity must be between 0 and 1.")
    if not math.isfinite(structure) or not 0 <= structure <= 1:
        raise ValueError("structure_intensity must be between 0 and 1.")
    radius = int(detail_radius)
    if radius not in (1, 2, 3, 4, 5, 7):
        raise ValueError("detail_radius must be 1, 2, 3, 4, 5, or 7.")

    _, height, width, _ = source.shape
    generated_nchw = _resize_nchw(_to_nchw(generated), height, width)
    source_nchw = _to_nchw(source)
    mask_src = mask if mask is not None else context.get("mask")
    blend_mask = _mask_nchw(mask_src, source.shape[0], height, width, source.device)
    compute_dtype = torch.float64 if source.dtype == torch.float64 else torch.float32
    source_work = source_nchw.to(dtype=compute_dtype)
    generated_work = generated_nchw.to(dtype=compute_dtype)
    blend_work = blend_mask.to(dtype=compute_dtype)
    base = torch.lerp(source_work, generated_work, blend_work * tone)

    if structure > 0:
        kernel = radius * 2 + 1
        low_frequency = F.avg_pool2d(
            source_work, kernel, stride=1, padding=radius, count_include_pad=False
        )
        high_frequency = source_work - low_frequency
        base = base + high_frequency * (blend_work * structure)
    return _to_nhwc(base.clamp(0, 1).to(dtype=source.dtype))


def temporal_stabilize(
    frames: torch.Tensor,
    *,
    motion_vectors: torch.Tensor | None = None,
    mask: torch.Tensor | None = None,
    strength: float = 0.25,
) -> torch.Tensor:
    """Causally smooth an IMAGE frame batch; optional flow is backward pixel displacement."""
    if not isinstance(frames, torch.Tensor):
        raise TypeError("frames must be a ComfyUI IMAGE tensor.")
    output_dtype = frames.dtype if frames.is_floating_point() else torch.float32
    frames = _image(frames, name="frames", channels=(3,))
    # Keep grid_sample and interpolation portable on CPU for FP16/BF16 IMAGE
    # tensors; output is converted back to the original floating dtype.
    if frames.dtype in {torch.float16, torch.bfloat16}:
        frames = frames.float()
    strength = float(strength)
    if not math.isfinite(strength) or not 0 <= strength <= 1:
        raise ValueError("strength must be between 0 and 1.")
    if frames.shape[0] < 2 or strength == 0:
        return frames.to(dtype=output_dtype).clone()
    batch, height, width, _ = frames.shape
    flow = None
    if motion_vectors is not None:
        flow = _image(motion_vectors, name="motion_vectors", channels=(2,)).to(
            device=frames.device, dtype=frames.dtype
        )
        flow = _fit_batch(flow, batch, name="motion_vectors")
        flow = _to_nchw(flow)
        if flow.shape[-2:] != (height, width):
            flow = _resize_nchw(flow, height, width)
            flow = torch.stack((
                flow[:, 0] * (width / motion_vectors.shape[2]),
                flow[:, 1] * (height / motion_vectors.shape[1]),
            ), dim=1)

    mask_tensor = _mask_nchw(mask, batch, height, width, frames.device)
    source = _to_nchw(frames)
    output = [source[0:1]]
    ys, xs = torch.meshgrid(
        torch.linspace(-1, 1, height, device=frames.device, dtype=frames.dtype),
        torch.linspace(-1, 1, width, device=frames.device, dtype=frames.dtype),
        indexing="ij",
    )
    base_grid = torch.stack((xs, ys), dim=-1).unsqueeze(0)
    for index in range(1, batch):
        previous = output[-1]
        if flow is None:
            aligned = previous
        else:
            # flow[index] points from the current pixel to its source in the previous frame.
            dx = flow[index, 0] * (2.0 / max(width - 1, 1))
            dy = flow[index, 1] * (2.0 / max(height - 1, 1))
            grid = base_grid + torch.stack((dx, dy), dim=-1).unsqueeze(0)
            aligned = F.grid_sample(previous, grid, mode="bilinear", padding_mode="border", align_corners=True)
        weight = mask_tensor[index:index + 1] * strength
        current = source[index:index + 1]
        output.append(torch.lerp(current, aligned, weight))
    return _to_nhwc(torch.cat(output, dim=0).clamp(0, 1)).to(dtype=output_dtype)


def _tile_starts(length: int, tile: int, overlap: int) -> list[int]:
    if length <= tile:
        return [0]
    stride = tile - overlap
    starts = [0]
    while starts[-1] + tile < length:
        starts.append(starts[-1] + stride)
    return starts


def split_image_tiles(image: torch.Tensor, *, tile_size: int = 512, overlap: int = 64) -> tuple[torch.Tensor, dict[str, Any]]:
    """Split IMAGE batches into fixed-size edge-padded tiles and return merge metadata."""
    image = _image(image, name="image", channels=(3,))
    tile_size, overlap = int(tile_size), int(overlap)
    if tile_size < 64 or tile_size > 4096:
        raise ValueError("tile_size must be between 64 and 4096.")
    if overlap < 0 or overlap >= tile_size // 2:
        raise ValueError("overlap must be non-negative and smaller than half the tile size.")
    batch, height, width, channels = image.shape
    source = _to_nchw(image)
    y_starts = _tile_starts(height, tile_size, overlap)
    x_starts = _tile_starts(width, tile_size, overlap)
    tiles: list[torch.Tensor] = []
    positions: list[tuple[int, int, int, int, int]] = []
    for batch_index in range(batch):
        for y in y_starts:
            for x in x_starts:
                h = min(tile_size, height - y)
                w = min(tile_size, width - x)
                patch = source[batch_index:batch_index + 1, :, y:y + h, x:x + w]
                pad_h, pad_w = tile_size - h, tile_size - w
                if pad_h or pad_w:
                    patch = F.pad(patch, (0, pad_w, 0, pad_h), mode="replicate")
                tiles.append(patch)
                positions.append((batch_index, y, x, h, w))
    layout = {
        "version": 1, "batch": batch, "height": height, "width": width,
        "channels": channels, "tile_size": tile_size, "overlap": overlap,
        "positions": positions,
    }
    # Avoid allocating and copying a new batch for the common single-tile case.
    tile_batch = tiles[0] if len(tiles) == 1 else torch.cat(tiles, dim=0)
    return _to_nhwc(tile_batch), layout



def split_image_tiles_streaming(
    image: torch.Tensor,
    *,
    tile_size: int = 512,
    overlap: int = 64,
    storage_device: str = "cpu",
) -> tuple[list[torch.Tensor], dict[str, Any]]:
    """Emit one independent IMAGE tensor per tile without concatenating a tile batch.

    CPU storage is the low-VRAM default. If the source is on an accelerator,
    each crop is copied to CPU before the next tile is prepared, so the node
    never materializes the complete tile collection in accelerator memory.
    """
    image = _image(image, name="image", channels=(3,))
    tile_size, overlap = int(tile_size), int(overlap)
    if tile_size < 64 or tile_size > 4096:
        raise ValueError("tile_size must be between 64 and 4096.")
    if overlap < 0 or overlap >= tile_size // 2:
        raise ValueError("overlap must be non-negative and smaller than half the tile size.")
    if storage_device not in {"cpu", "source"}:
        raise ValueError("storage_device must be 'cpu' or 'source'.")

    batch, height, width, channels = image.shape
    # Keep a non-contiguous view of the existing source; do not clone the full image on-GPU.
    source = image.permute(0, 3, 1, 2)
    target_device = image.device if storage_device == "source" else torch.device("cpu")
    y_starts = _tile_starts(height, tile_size, overlap)
    x_starts = _tile_starts(width, tile_size, overlap)
    tiles: list[torch.Tensor] = []
    positions: list[tuple[int, int, int, int, int]] = []
    for batch_index in range(batch):
        for y in y_starts:
            for x in x_starts:
                h = min(tile_size, height - y)
                w = min(tile_size, width - x)
                patch = source[batch_index:batch_index + 1, :, y:y + h, x:x + w]
                pad_h, pad_w = tile_size - h, tile_size - w
                if pad_h or pad_w:
                    patch = F.pad(patch, (0, pad_w, 0, pad_h), mode="replicate")
                # Copy/transfer a single tile before moving to the next crop.
                patch = patch.contiguous().to(device=target_device)
                tiles.append(_to_nhwc(patch))
                positions.append((batch_index, y, x, h, w))

    layout = {
        "version": 1,
        "batch": batch,
        "height": height,
        "width": width,
        "channels": channels,
        "tile_size": tile_size,
        "overlap": overlap,
        "positions": positions,
        "streamed": True,
        "source_device": str(image.device),
        "storage_device": str(target_device),
    }
    return tiles, layout


def merge_image_tiles_streaming(
    tiles: Any,
    layout: Mapping[str, Any],
    *,
    output_device: str = "cpu",
) -> torch.Tensor:
    """Feather a list of tile outputs using a CPU accumulator.

    Tile tensors are consumed one at a time; the complete processed tile batch
    is never stacked on the accelerator. The output is CPU-resident by default.
    """
    if output_device not in {"cpu", "source"}:
        raise ValueError("output_device must be 'cpu' or 'source'.")
    if isinstance(tiles, torch.Tensor):
        if tiles.ndim != 4:
            raise ValueError("tiles tensor must have shape [N,H,W,C].")
        tile_values = [tiles[index:index + 1] for index in range(tiles.shape[0])]
    else:
        try:
            tile_values = list(tiles)
        except TypeError as exc:
            raise TypeError("tiles must be a sequence of IMAGE tensors.") from exc
    if not tile_values:
        raise ValueError("tiles cannot be empty.")
    if not isinstance(layout, Mapping) or layout.get("version") != 1:
        raise TypeError("layout must come from Flash Render Tile Shatter.")
    positions = layout.get("positions")
    if not isinstance(positions, list) or len(positions) != len(tile_values):
        raise ValueError("tile count does not match the supplied tile layout.")

    first = _image(tile_values[0], name="tiles[0]", channels=(3,))
    if first.shape[0] != 1:
        raise ValueError("each streamed tile must contain exactly one image.")
    tile_size = int(layout["tile_size"])
    if first.shape[1] != first.shape[2]:
        raise ValueError("processed tiles must be square and have consistent dimensions.")
    scale_y, scale_x = first.shape[1] / tile_size, first.shape[2] / tile_size
    if not math.isclose(scale_y, scale_x, rel_tol=1e-4, abs_tol=1e-4):
        raise ValueError("processed tiles must use the same horizontal and vertical scale.")

    out_h = max(1, int(round(int(layout["height"]) * scale_y)))
    out_w = max(1, int(round(int(layout["width"]) * scale_x)))
    batch = int(layout["batch"])
    acc = torch.zeros((batch, 3, out_h, out_w), device="cpu", dtype=torch.float32)
    weights = torch.zeros((batch, 1, out_h, out_w), device="cpu", dtype=torch.float32)
    overlap_px = max(1, int(round(int(layout["overlap"]) * scale_y))) if layout["overlap"] else 0

    for tile_index, (tile_value, position) in enumerate(zip(tile_values, positions)):
        tile = _image(tile_value, name=f"tiles[{tile_index}]", channels=(3,))
        if tile.shape[0] != 1 or tile.shape[1] != first.shape[1] or tile.shape[2] != first.shape[2]:
            raise ValueError("all streamed tiles must be one-image batches with identical dimensions.")
        tile_nchw = _to_nchw(tile).to(device="cpu", dtype=torch.float32)
        batch_index, y, x, valid_h, valid_w = map(int, position)
        y0, x0 = int(round(y * scale_y)), int(round(x * scale_x))
        h = min(out_h - y0, int(round(valid_h * scale_y)))
        w = min(out_w - x0, int(round(valid_w * scale_x)))
        if h <= 0 or w <= 0:
            continue
        patch = tile_nchw[0, :, :h, :w]
        wy = torch.ones(h, device="cpu", dtype=torch.float32)
        wx = torch.ones(w, device="cpu", dtype=torch.float32)
        if overlap_px:
            if y > 0:
                n = min(overlap_px, h)
                wy[:n] = torch.linspace(1.0 / n, 1.0, n, device="cpu")
            if y + valid_h < int(layout["height"]):
                n = min(overlap_px, h)
                wy[-n:] = torch.minimum(wy[-n:], torch.linspace(1.0, 1.0 / n, n, device="cpu"))
            if x > 0:
                n = min(overlap_px, w)
                wx[:n] = torch.linspace(1.0 / n, 1.0, n, device="cpu")
            if x + valid_w < int(layout["width"]):
                n = min(overlap_px, w)
                wx[-n:] = torch.minimum(wx[-n:], torch.linspace(1.0, 1.0 / n, n, device="cpu"))
        weight = (wy[:, None] * wx[None, :]).unsqueeze(0)
        acc[batch_index, :, y0:y0 + h, x0:x0 + w] += patch * weight
        weights[batch_index, :, y0:y0 + h, x0:x0 + w] += weight
        del tile_nchw, patch

    if bool(torch.any(weights == 0)):
        raise RuntimeError("tile layout left uncovered output pixels; increase overlap or use a larger tile.")
    merged = _to_nhwc((acc / weights.clamp_min(1e-8)).to(dtype=first.dtype)).clamp(0, 1)
    target_device = torch.device("cpu")
    if output_device == "source":
        target_device = torch.device(str(layout.get("source_device", "cpu")))
    return merged.to(device=target_device)


def merge_image_tiles(tiles: torch.Tensor, layout: Mapping[str, Any]) -> torch.Tensor:
    """Feather and merge processed tiles; supports uniform integer or fractional upscales."""
    tiles = _image(tiles, name="tiles", channels=(3,))
    if not isinstance(layout, Mapping) or layout.get("version") != 1:
        raise TypeError("layout must come from Flash Render Tile Split.")
    positions = layout.get("positions")
    if not isinstance(positions, list) or len(positions) != tiles.shape[0]:
        raise ValueError("tile count does not match the supplied tile layout.")
    tile_size = int(layout["tile_size"])
    if tiles.shape[1] != tiles.shape[2]:
        raise ValueError("processed tiles must be square and have consistent dimensions.")
    scale_y, scale_x = tiles.shape[1] / tile_size, tiles.shape[2] / tile_size
    if not math.isclose(scale_y, scale_x, rel_tol=1e-4, abs_tol=1e-4):
        raise ValueError("processed tiles must use the same horizontal and vertical scale.")
    out_h = max(1, int(round(int(layout["height"]) * scale_y)))
    out_w = max(1, int(round(int(layout["width"]) * scale_x)))
    batch = int(layout["batch"])
    device, dtype = tiles.device, tiles.dtype
    acc = torch.zeros((batch, 3, out_h, out_w), device=device, dtype=torch.float32)
    weights = torch.zeros((batch, 1, out_h, out_w), device=device, dtype=torch.float32)
    tile_nchw = _to_nchw(tiles).float()
    overlap_px = max(1, int(round(int(layout["overlap"]) * scale_y))) if layout["overlap"] else 0

    for tile, position in zip(tile_nchw, positions):
        batch_index, y, x, valid_h, valid_w = map(int, position)
        y0, x0 = int(round(y * scale_y)), int(round(x * scale_x))
        h = min(out_h - y0, int(round(valid_h * scale_y)))
        w = min(out_w - x0, int(round(valid_w * scale_x)))
        if h <= 0 or w <= 0:
            continue
        patch = tile[:, :h, :w]
        wy = torch.ones(h, device=device, dtype=torch.float32)
        wx = torch.ones(w, device=device, dtype=torch.float32)
        if overlap_px:
            if y > 0:
                n = min(overlap_px, h)
                wy[:n] = torch.linspace(1.0 / n, 1.0, n, device=device)
            if y + valid_h < int(layout["height"]):
                n = min(overlap_px, h)
                wy[-n:] = torch.minimum(wy[-n:], torch.linspace(1.0, 1.0 / n, n, device=device))
            if x > 0:
                n = min(overlap_px, w)
                wx[:n] = torch.linspace(1.0 / n, 1.0, n, device=device)
            if x + valid_w < int(layout["width"]):
                n = min(overlap_px, w)
                wx[-n:] = torch.minimum(wx[-n:], torch.linspace(1.0, 1.0 / n, n, device=device))
        weight = (wy[:, None] * wx[None, :]).unsqueeze(0)
        acc[batch_index, :, y0:y0 + h, x0:x0 + w] += patch * weight
        weights[batch_index, :, y0:y0 + h, x0:x0 + w] += weight

    if torch.any(weights == 0):
        raise RuntimeError("tile layout left uncovered output pixels; increase overlap or use a larger tile.")
    merged = acc / weights.clamp_min(1e-8)
    return _to_nhwc(merged.to(dtype=dtype)).clamp(0, 1)
