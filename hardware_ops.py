"""Hardware discovery and conservative inference-budget planning for ComfyUI."""

from __future__ import annotations

import math
import os
import platform
from typing import Any

import torch

if __package__:
    from .comfy_compat import query_comfy_memory, runtime_versions
else:  # pragma: no cover - direct local test import
    from comfy_compat import query_comfy_memory, runtime_versions


def _first_memory_value(value: Any) -> int | None:
    if isinstance(value, (tuple, list)):
        value = value[0] if value else None
    return None if value is None else int(value)


def _system_memory_info() -> tuple[int | None, int | None, str]:
    """Return host RAM available/total bytes when a supported probe exists."""
    try:
        import psutil

        memory = psutil.virtual_memory()
        available = max(0, int(memory.available))
        total = max(0, int(memory.total))
        if total < 1:
            return None, None, "psutil returned no RAM capacity"
        return min(available, total), total, "psutil"
    except Exception:
        return None, None, "system RAM API unavailable"


def _memory_cap_headroom(
    available_bytes: int | None,
    total_bytes: int | None,
    limit_percent: float,
) -> tuple[int | None, int | None]:
    """Return the absolute occupancy ceiling and bytes left before reaching it."""
    if available_bytes is None or total_bytes is None or total_bytes < 1:
        return None, None
    total = int(total_bytes)
    available = min(total, max(0, int(available_bytes)))
    cap = int(total * float(limit_percent) / 100.0)
    used = total - available
    return cap, max(0, cap - used)


def _memory_from_comfy() -> tuple[str, str, int | None, int | None, str]:
    try:
        import comfy.model_management as mm
        get_device = getattr(mm, "get_torch_device", None)
        if not callable(get_device):
            return _memory_from_torch()
        device = get_device()
        get_name = getattr(mm, "get_torch_device_name", None)
        name = get_name(device) if callable(get_name) else str(device)
        memory = query_comfy_memory(device)
        if memory is None:
            fallback = _memory_from_torch()
            if fallback[2] is not None or fallback[3] is not None:
                return fallback
            return str(device), str(name), None, None, "ComfyUI device; memory API unavailable"
        free_result, total_result = memory
        free = _first_memory_value(free_result)
        total = _first_memory_value(total_result)
        return str(device), str(name), free, total, "ComfyUI model_management"
    except Exception:
        return _memory_from_torch()


def _memory_from_torch() -> tuple[str, str, int | None, int | None, str]:
    cuda_api = getattr(torch, "cuda", None)
    is_cuda_available = getattr(cuda_api, "is_available", None)
    try:
        if callable(is_cuda_available) and is_cuda_available():
            index = cuda_api.current_device()
            free, total = cuda_api.mem_get_info(index)
            return f"cuda:{index}", cuda_api.get_device_name(index), int(free), int(total), "torch.cuda"
    except Exception:
        # A partial or mismatched vendor Torch build must not prevent CPU/MPS
        # and other backend probes from being considered.
        pass
    for backend_name in ("musa", "mlu", "npu"):
        backend = getattr(torch, backend_name, None)
        try:
            if backend is not None and backend.is_available():
                index = backend.current_device()
                free, total = backend.mem_get_info(index)
                name = backend.get_device_name(index)
                return (
                    f"{backend_name}:{index}", str(name), int(free), int(total),
                    f"torch.{backend_name}",
                )
        except Exception:
            continue
    try:
        backends = getattr(torch, "backends", None)
        mps = getattr(backends, "mps", None)
        is_available = getattr(mps, "is_available", None)
        if callable(is_available) and is_available():
            import psutil
            mem = psutil.virtual_memory()
            return "mps", "Apple Metal (MPS)", int(mem.available), int(mem.total), "psutil unified memory"
    except Exception:
        pass
    try:
        import psutil
        mem = psutil.virtual_memory()
        return "cpu", platform.processor() or "CPU", int(mem.available), int(mem.total), "psutil system RAM"
    except Exception:
        return "cpu", platform.processor() or "CPU", None, None, "memory query unavailable"


def hardware_info() -> dict[str, Any]:
    """Return a best-effort view of the primary ComfyUI device and memory."""
    device, name, free, total, source = _memory_from_comfy()
    backend = device.split(":", 1)[0].lower()
    name_upper = name.upper()
    if "NVIDIA" in name_upper or "GEFORCE" in name_upper or "QUADRO" in name_upper:
        vendor = "NVIDIA"
    elif "AMD" in name_upper or "RADEON" in name_upper:
        vendor = "AMD"
    elif backend in {"mps"}:
        vendor = "Apple"
    elif backend == "cpu":
        vendor = "CPU"
    else:
        vendor = "Other / not identified"
    is_rtx50 = vendor == "NVIDIA" and ("RTX 50" in name_upper or "RTX 5090" in name_upper
                                      or "RTX 5080" in name_upper or "RTX 5070" in name_upper
                                      or "RTX 5060" in name_upper)
    ram_available, ram_total, ram_source = _system_memory_info()
    versions = runtime_versions()
    return {
        "device": device,
        "name": name,
        "backend": backend,
        "vendor": vendor,
        "free_bytes": free,
        "total_bytes": total,
        "memory_source": source,
        "ram_available_bytes": ram_available,
        "ram_total_bytes": ram_total,
        "ram_source": ram_source,
        "is_nvidia_rtx50": bool(is_rtx50),
        "system": platform.system(),
        "python_bits": 64 if sys_maxsize_bits() == 64 else 32,
        **versions,
    }


def _fit_visual_token_grid(grid_width: int, grid_height: int, token_budget: int) -> tuple[int, int]:
    """Fit a spatial token grid into a positive budget while retaining its aspect ratio."""
    if token_budget < 1:
        raise ValueError("A spatial token budget must allow at least one token.")
    if grid_width * grid_height <= token_budget:
        return grid_width, grid_height

    aspect = grid_width / grid_height
    fitted_width = max(1, min(grid_width, int(math.floor(math.sqrt(token_budget * aspect)))))
    fitted_height = max(1, min(grid_height, token_budget // fitted_width))

    # Integer rounding can leave one or more tokens over budget. Remove cells
    # from the axis with the larger remaining scale ratio to minimize distortion.
    while fitted_width * fitted_height > token_budget:
        width_scale = fitted_width / grid_width
        height_scale = fitted_height / grid_height
        if fitted_width > 1 and (fitted_height == 1 or width_scale >= height_scale):
            fitted_width -= 1
        elif fitted_height > 1:
            fitted_height -= 1
        elif fitted_width > 1:
            fitted_width -= 1
        else:  # pragma: no cover - token_budget >= 1 guarantees this is unreachable
            break
    return fitted_width, fitted_height


def plan_visual_token_budget(
    *,
    width: int,
    height: int,
    frames: int = 1,
    max_visual_tokens: int = 262144,
    vae_scale: int = 8,
    latent_patch_size: int = 1,
    policy: str = "Preserve resolution",
) -> dict[str, Any]:
    """Estimate latent visual tokens and recommend a resolution/frame cap.

    Token estimate = ceil(width / (VAE scale * latent patch size)) *
    ceil(height / (VAE scale * latent patch size)) * frames. This is a
    model-agnostic latent-grid estimate, not a tokenizer query or an exact
    transformer sequence length. Set max_visual_tokens=0 to disable the cap.
    """
    width, height, frames = int(width), int(height), int(frames)
    max_visual_tokens = int(max_visual_tokens)
    vae_scale, latent_patch_size = int(vae_scale), int(latent_patch_size)
    if width < 1 or height < 1 or frames < 1:
        raise ValueError("width, height and frames must be positive.")
    if max_visual_tokens < 0:
        raise ValueError("max_visual_tokens must be non-negative (0 disables limiting).")
    if vae_scale < 1 or latent_patch_size < 1:
        raise ValueError("vae_scale and latent_patch_size must be positive.")
    if policy not in {"Preserve resolution", "Preserve frames"}:
        raise ValueError("policy must be Preserve resolution or Preserve frames.")

    token_unit = vae_scale * latent_patch_size
    grid_width = (width + token_unit - 1) // token_unit
    grid_height = (height + token_unit - 1) // token_unit
    tokens_per_frame = grid_width * grid_height
    estimated_tokens = tokens_per_frame * frames

    recommended_grid_width = grid_width
    recommended_grid_height = grid_height
    recommended_frames = frames
    limit_applied = False
    action = "limiting disabled"

    if max_visual_tokens > 0 and estimated_tokens > max_visual_tokens:
        limit_applied = True
        if policy == "Preserve resolution":
            # Keep source spatial detail and reduce temporal length first.
            if tokens_per_frame <= max_visual_tokens:
                recommended_frames = max(1, min(frames, max_visual_tokens // tokens_per_frame))
                action = "reduced frame count first; source resolution preserved"
            else:
                # A single frame is already over budget, so spatial reduction is unavoidable.
                recommended_frames = 1
                recommended_grid_width, recommended_grid_height = _fit_visual_token_grid(
                    grid_width, grid_height, max_visual_tokens
                )
                action = "reduced spatial resolution; retained one frame"
        else:
            # Keep all requested frames where possible and share the budget across them.
            if max_visual_tokens >= frames:
                per_frame_budget = max(1, max_visual_tokens // frames)
                recommended_frames = frames
            else:
                # It is mathematically impossible to retain every frame with at
                # least one token each when the total budget is smaller than frames.
                recommended_frames = max_visual_tokens
                per_frame_budget = 1
            recommended_grid_width, recommended_grid_height = _fit_visual_token_grid(
                grid_width, grid_height, per_frame_budget
            )
            action = "preserved frame count and reduced spatial resolution"
            if recommended_frames < frames:
                action += "; reduced frame count because the budget was below the frame count"

    recommended_width = min(width, recommended_grid_width * token_unit)
    recommended_height = min(height, recommended_grid_height * token_unit)
    recommended_tokens = (
        recommended_grid_width * recommended_grid_height * recommended_frames
    )
    report = (
        f"Visual tokens: requested={estimated_tokens:,}; "
        f"limit={'disabled' if max_visual_tokens == 0 else f'{max_visual_tokens:,}'}; "
        f"recommended={recommended_tokens:,}. "
        f"Grid={grid_width}x{grid_height}x{frames} -> "
        f"{recommended_grid_width}x{recommended_grid_height}x{recommended_frames}; "
        f"token unit={token_unit}px (VAE scale={vae_scale}, latent patch={latent_patch_size}); "
        f"policy={policy}; {action}. "
        "Estimate only: the exact sequence length depends on the connected model architecture."
    )
    return {
        "estimated_tokens": estimated_tokens,
        "recommended_tokens": recommended_tokens,
        "max_visual_tokens": max_visual_tokens,
        "recommended_width": recommended_width,
        "recommended_height": recommended_height,
        "recommended_frames": recommended_frames,
        "grid_width": grid_width,
        "grid_height": grid_height,
        "recommended_grid_width": recommended_grid_width,
        "recommended_grid_height": recommended_grid_height,
        "token_unit": token_unit,
        "limit_applied": limit_applied,
        "policy": policy,
        "report": report,
    }


def sys_maxsize_bits() -> int:
    import sys
    return sys.maxsize.bit_length() + 1


def plan_vram_budget(
    *,
    width: int,
    height: int,
    frames: int = 1,
    reserve_mb: int = 1024,
    safety_margin: float = 0.2,
    workload: str = "balanced",
    apply_memory_caps: bool = True,
    ram_limit_percent: float = 50.0,
    vram_limit_percent: float = 50.0,
) -> dict[str, Any]:
    """Return conservative tile/window recommendations inside RAM/VRAM ceilings.

    Percentages are maximum total occupancy of each memory pool. Headroom is
    calculated as the ceiling minus memory already in use. The normal free-memory,
    reserve and safety-margin calculation is also applied, then the most
    restrictive known budget is used. This is planning only: it does not allocate
    or lock physical memory, nor override ComfyUI's allocator/offload.
    """
    width, height, frames = int(width), int(height), int(frames)
    reserve_mb = int(reserve_mb)
    safety_margin = float(safety_margin)
    ram_limit_percent = float(ram_limit_percent)
    vram_limit_percent = float(vram_limit_percent)
    if width < 1 or height < 1 or frames < 1:
        raise ValueError("width, height and frames must be positive.")
    if reserve_mb < 0:
        raise ValueError("reserve_mb must be non-negative.")
    if not math.isfinite(safety_margin) or not 0 <= safety_margin <= 0.8:
        raise ValueError("safety_margin must be between 0 and 0.8.")
    if workload not in {"low", "balanced", "heavy"}:
        raise ValueError("workload must be low, balanced, or heavy.")
    for label, value in (
        ("ram_limit_percent", ram_limit_percent),
        ("vram_limit_percent", vram_limit_percent),
    ):
        if not math.isfinite(value) or not 0 <= value <= 100:
            raise ValueError(f"{label} must be between 0 and 100.")

    info = hardware_info()
    free = info.get("free_bytes")
    total = info.get("total_bytes")
    if free is None:
        base_usable = 0
    else:
        safety_bytes = (
            int(total * safety_margin) if total else int(free * safety_margin)
        )
        base_usable = max(
            0, int(free) - safety_bytes - reserve_mb * 1024 * 1024
        )

    ram_cap_bytes = ram_headroom_bytes = None
    vram_cap_bytes = vram_headroom_bytes = None
    if apply_memory_caps:
        ram_cap_bytes, ram_headroom_bytes = _memory_cap_headroom(
            info.get("ram_available_bytes"), info.get("ram_total_bytes"),
            ram_limit_percent,
        )
        # CPU has no separate VRAM pool. MPS is unified memory and is treated
        # as a device pool as well as host RAM; min() prevents double counting.
        if info.get("backend") != "cpu":
            vram_cap_bytes, vram_headroom_bytes = _memory_cap_headroom(
                free, total, vram_limit_percent,
            )

    budgets = [base_usable]
    if ram_headroom_bytes is not None:
        budgets.append(ram_headroom_bytes)
    if vram_headroom_bytes is not None:
        budgets.append(vram_headroom_bytes)
    usable = max(0, min(budgets))

    multipliers = {"low": 1.35, "balanced": 1.0, "heavy": 0.55}
    score = usable / (1024 * 1024) * multipliers[workload]
    if info["backend"] == "cpu":
        tile_size, tile_batch, window_frames = 256, 1, 1
        precision = "model default / CPU"
    elif free is None:
        tile_size, tile_batch, window_frames = 256, 1, 1
        precision = "model default"
    elif score < 1024:
        tile_size, tile_batch, window_frames = 128, 1, 1
        precision = "FP32 or model default"
    elif score < 2048:
        tile_size, tile_batch, window_frames = 192, 1, 2
        precision = "model default"
    elif score < 4096:
        tile_size, tile_batch, window_frames = 256, 1, 2
        precision = "model default"
    elif score < 6144:
        tile_size, tile_batch, window_frames = 320, 1, 4
        precision = "model default"
    elif score < 10240:
        tile_size, tile_batch, window_frames = 384, 1, 4
        precision = "model default"
    elif score < 16384:
        tile_size, tile_batch, window_frames = 512, 2, 8
        precision = "model default"
    elif score < 24576:
        tile_size, tile_batch, window_frames = 768, 2, 8
        precision = "model default"
    elif score < 32768:
        tile_size, tile_batch, window_frames = 1024, 4, 12
        precision = "model default"
    else:
        tile_size, tile_batch, window_frames = 1280, 4, 16
        precision = "model default"

    pixels = width * height
    if pixels >= 3840 * 2160:
        window_frames = min(window_frames, 2)
    elif pixels >= 2560 * 1440:
        window_frames = min(window_frames, 4)
    if frames == 1:
        window_frames = 1
    overlap = max(8, min(64, tile_size // 8))
    if info["backend"] == "cpu":
        overlap = max(8, min(32, tile_size // 8))

    available_mb = None if free is None else round(free / (1024 * 1024), 1)
    usable_mb = round(usable / (1024 * 1024), 1)
    total_mb = None if total is None else round(total / (1024 * 1024), 1)
    ram_available = info.get("ram_available_bytes")
    ram_total = info.get("ram_total_bytes")
    ram_used = (
        None if ram_available is None or ram_total is None
        else max(0, int(ram_total) - int(ram_available))
    )
    vram_used = (
        None if free is None or total is None
        else max(0, int(total) - int(free))
    )

    if apply_memory_caps:
        ram_status = (
            "unavailable" if ram_cap_bytes is None
            else f"cap={ram_limit_percent:g}% ({ram_used / 1024**3:.2f} GiB used; "
                 f"{ram_headroom_bytes / 1024**3:.2f} GiB remaining)"
        )
        vram_status = (
            "not applicable/unavailable" if vram_cap_bytes is None
            else f"cap={vram_limit_percent:g}% ({vram_used / 1024**3:.2f} GiB used; "
                 f"{vram_headroom_bytes / 1024**3:.2f} GiB remaining)"
        )
        cap_summary = f"RAM {ram_status}; VRAM {vram_status}"
    else:
        cap_summary = "percentage caps disabled"

    report = (
        f"Device: {info['name']} ({info['device']}); vendor={info['vendor']}; "
        f"backend={info['backend']}\n"
        f"Memory source: {info['memory_source']}; free={available_mb} MiB; "
        f"total={total_mb} MiB; base usable estimate="
        f"{round(base_usable / (1024 * 1024), 1)} MiB\n"
        f"Memory ceilings: {cap_summary}; effective additional budget={usable_mb} MiB\n"
        f"Source: {width}x{height}, {frames} frame(s); workload={workload}; "
        f"reserve={reserve_mb} MiB; safety={safety_margin:.0%}\n"
        f"Recommendation: tile={tile_size}, overlap={overlap}, "
        f"tile_batch={tile_batch}, temporal_window={window_frames}, precision={precision}\n"
        "Advisory only: this is a planning ceiling, not a physical memory lock. "
        "Model weights, activations, custom nodes and allocator fragmentation can "
        "change actual memory use. ComfyUI remains responsible for model placement/offload."
    )
    return {
        **info,
        "tile_size": tile_size,
        "tile_overlap": overlap,
        "tile_batch": tile_batch,
        "video_window_frames": window_frames,
        "precision_hint": precision,
        "base_usable_bytes": base_usable,
        "usable_bytes": usable,
        "ram_limit_percent": ram_limit_percent if apply_memory_caps else None,
        "vram_limit_percent": vram_limit_percent if apply_memory_caps else None,
        "ram_cap_bytes": ram_cap_bytes,
        "ram_headroom_bytes": ram_headroom_bytes,
        "vram_cap_bytes": vram_cap_bytes,
        "vram_headroom_bytes": vram_headroom_bytes,
        "report": report,
    }


def plan_chunk_size(
    *,
    width: int,
    height: int,
    frames: int,
    workload: str = "balanced",
    reserve_mb: int = 1536,
    safety_margin: float = 0.2,
    apply_memory_caps: bool = True,
    ram_limit_percent: float = 50.0,
    vram_limit_percent: float = 50.0,
    estimated_mb_per_frame: int = 512,
    preferred_chunk_size: int = 16,
    maximum_chunk_size: int = 32,
    overlap_percent: float = 10.0,
) -> dict[str, Any]:
    """Choose a conservative frame-chunk size from memory and image dimensions.

    The recommendation is bounded by the Auto VRAM planner's temporal window,
    measured capped memory headroom and an adjustable per-frame working-set
    estimate. It is an output hint for downstream chunking nodes; it does not
    split a video or reserve memory itself.
    """
    width, height, frames = int(width), int(height), int(frames)
    reserve_mb = int(reserve_mb)
    estimated_mb_per_frame = int(estimated_mb_per_frame)
    preferred_chunk_size = int(preferred_chunk_size)
    maximum_chunk_size = int(maximum_chunk_size)
    overlap_percent = float(overlap_percent)
    if width < 1 or height < 1 or frames < 1:
        raise ValueError("width, height and frames must be positive.")
    if estimated_mb_per_frame < 1:
        raise ValueError("estimated_mb_per_frame must be at least 1 MiB.")
    if preferred_chunk_size < 1 or maximum_chunk_size < 1:
        raise ValueError("preferred_chunk_size and maximum_chunk_size must be positive.")
    if maximum_chunk_size < preferred_chunk_size:
        raise ValueError("maximum_chunk_size must be greater than or equal to preferred_chunk_size.")
    if not math.isfinite(overlap_percent) or not 0 <= overlap_percent <= 50:
        raise ValueError("overlap_percent must be between 0 and 50.")

    memory_plan = plan_vram_budget(
        width=width, height=height, frames=frames, workload=workload,
        reserve_mb=reserve_mb, safety_margin=safety_margin,
        apply_memory_caps=apply_memory_caps,
        ram_limit_percent=ram_limit_percent,
        vram_limit_percent=vram_limit_percent,
    )
    usable_bytes = int(memory_plan["usable_bytes"])
    usable_mb = usable_bytes // (1024 * 1024)
    memory_frames = usable_mb // estimated_mb_per_frame
    planner_frames = max(1, int(memory_plan["video_window_frames"]))
    safe_budget_available = (
        usable_bytes >= estimated_mb_per_frame * 1024 * 1024
    )
    effective_max = min(preferred_chunk_size, maximum_chunk_size, frames, planner_frames)
    if safe_budget_available:
        # Memory headroom is a hard ceiling; the preferred target can never
        # push the result above the estimated safe frame count.
        chunk_size = min(effective_max, max(1, memory_frames))
    else:
        chunk_size = 1
    chunk_overlap = min(
        chunk_size - 1,
        int(math.floor(chunk_size * overlap_percent / 100.0)),
    )
    stride = max(1, chunk_size - chunk_overlap)
    chunk_count = (
        1 if frames <= chunk_size
        else 1 + int(math.ceil((frames - chunk_size) / stride))
    )
    estimated_chunk_memory_mb = chunk_size * estimated_mb_per_frame
    report = (
        f"Chunk tuner: {width}x{height}, {frames} frame(s); workload={workload}. "
        f"RAM/VRAM ceilings: {'enabled' if apply_memory_caps else 'disabled'} "
        f"(RAM={ram_limit_percent:g}%, VRAM={vram_limit_percent:g}%); "
        f"usable additional memory={usable_mb} MiB. "
        f"Estimated working set={estimated_mb_per_frame} MiB/frame; "
        f"selected chunk={chunk_size}, overlap={chunk_overlap}, stride={stride}, "
        f"chunks={chunk_count}, estimated chunk memory={estimated_chunk_memory_mb} MiB. "
        + (
            "The budget covers the per-frame estimate."
            if safe_budget_available
            else "No safe budget was measured for even one estimated frame; "
                 "one-frame output is a minimum fallback, not an OOM guarantee."
        )
    )
    return {
        **memory_plan,
        "chunk_size": chunk_size,
        "chunk_overlap": chunk_overlap,
        "chunk_count": chunk_count,
        "usable_memory_mb": int(usable_mb),
        "estimated_chunk_memory_mb": int(estimated_chunk_memory_mb),
        "recommended_frames": int(planner_frames),
        "safe_budget_available": bool(safe_budget_available),
        "report": report + "\n" + memory_plan["report"],
    }
