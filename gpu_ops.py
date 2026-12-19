"""Cross-vendor, capability-gated ComfyUI/PyTorch optimization helpers.

This module reports and recommends supported execution paths. It deliberately
does not monkey-patch ComfyUI, force attention kernels, alter global precision
flags, or assume that a package being installed means its kernels are usable.
"""
from __future__ import annotations

import gc
import importlib.util
import platform
from typing import Any

import torch

if __package__:
    from .hardware_ops import hardware_info
else:  # pragma: no cover - direct local test import
    from hardware_ops import hardware_info


def _safe_bool(callable_obj, default: bool = False) -> bool:
    try:
        return bool(callable_obj()) if callable(callable_obj) else default
    except Exception:
        return default


def _optional_package_status() -> dict[str, bool]:
    """Check optional acceleration package presence without importing it."""
    packages = ("flash_attn", "sageattention", "xformers", "triton")
    result: dict[str, bool] = {}
    for package in packages:
        try:
            result[package] = importlib.util.find_spec(package) is not None
        except (ImportError, ValueError, ModuleNotFoundError):
            result[package] = False
    return result


def _bf16_support(backend: str) -> bool:
    if backend == "cuda":
        return _safe_bool(getattr(getattr(torch, "cuda", None), "is_bf16_supported", None))
    if backend == "musa":
        return _safe_bool(getattr(getattr(torch, "musa", None), "is_bf16_supported", None))
    if backend == "mlu":
        return _safe_bool(getattr(getattr(torch, "mlu", None), "is_bf16_supported", None))
    if backend == "npu":
        return _safe_bool(getattr(getattr(torch, "npu", None), "is_bf16_supported", None))
    if backend == "cpu":
        return _safe_bool(getattr(getattr(torch, "cpu", None), "is_bf16_supported", None))
    return False


def device_snapshot() -> dict[str, Any]:
    """Combine ComfyUI's selected device with safe PyTorch runtime diagnostics."""
    info = dict(hardware_info())
    backend = str(info.get("backend", "unknown")).lower()
    runtime = "CPU" if backend == "cpu" else "Other / not identified"
    runtime_version = None
    device_count = 0
    compute_capability = None

    hip_version = getattr(getattr(torch, "version", None), "hip", None)
    cuda_version = getattr(getattr(torch, "version", None), "cuda", None)

    if backend == "cuda":
        runtime = "ROCm" if hip_version else "CUDA"
        runtime_version = hip_version or cuda_version
        try:
            device_count = int(torch.cuda.device_count())
            index = int(torch.cuda.current_device())
            major, minor = torch.cuda.get_device_capability(index)
            compute_capability = (int(major), int(minor))
        except Exception:
            pass
    elif backend in {"musa", "mlu", "npu"}:
        runtime = {"musa": "MUSA", "mlu": "MLU", "npu": "Ascend NPU"}[backend]
        api = getattr(torch, backend, None)
        try:
            device_count = int(api.device_count()) if api and hasattr(api, "device_count") else 1
        except Exception:
            device_count = 0
        runtime_version = getattr(getattr(torch, "version", None), backend, None)
    elif backend == "mps":
        runtime = "Apple Metal (MPS)"
        backends = getattr(torch, "backends", None)
        mps_api = getattr(backends, "mps", None)
        device_count = 1 if _safe_bool(getattr(mps_api, "is_available", None)) else 0
    else:
        device_count = 0

    info.update({
        "runtime": runtime,
        "runtime_version": runtime_version,
        "device_count": device_count,
        "compute_capability": compute_capability,
        "bf16_supported": _bf16_support(backend),
        "torch_version": str(getattr(torch, "__version__", "unknown")),
        "python_version": platform.python_version(),
        "system": platform.system(),
    })
    return info


def precision_recommendation(info: dict[str, Any] | None = None) -> dict[str, Any]:
    """Return a conservative per-device dtype hint; never changes global flags."""
    info = device_snapshot() if info is None else info
    backend = str(info.get("backend", "unknown")).lower()
    vendor = str(info.get("vendor", "unknown")).lower()
    bf16 = bool(info.get("bf16_supported", False))
    capability = info.get("compute_capability")
    if backend == "cpu":
        dtype = "bfloat16" if bf16 else "float32"
    elif backend in {"cuda", "musa", "mlu", "npu"}:
        dtype = "bfloat16" if bf16 else "float16"
    elif backend == "mps":
        dtype = "float16"
    else:
        dtype = "float32"

    tf32 = (
        backend == "cuda"
        and vendor == "nvidia"
        and not info.get("runtime") == "ROCm"
        and (
            bool(bf16)
            or (isinstance(capability, (tuple, list)) and len(capability) >= 1
                and int(capability[0]) >= 8)
        )
    )
    reason = (
        "Runtime reports native bfloat16 support."
        if bf16 else
        "Use float16 on the accelerator; keep float32 for CPU/unknown backends."
        if backend == "cpu" or backend not in {"cuda", "musa", "mlu", "npu", "mps"} else
        "Bfloat16 capability was not confirmed; use float16 as the accelerator hint."
    )
    if backend == "mps":
        reason = "Use float16 as a conservative MPS hint; model/operator support still applies."
    return {
        "dtype": dtype,
        "tf32_recommended": tf32,
        "bf16_supported": bf16,
        "reason": reason,
        "report": (
            f"Precision hint: {dtype}; TF32 recommendation={'on' if tf32 else 'off'}; "
            f"backend={backend}; vendor={info.get('vendor', 'unknown')}. {reason} "
            "Advisory only: ComfyUI/model loaders own actual precision and operator selection."
        ),
    }


def attention_capabilities(backend: str | None = None) -> dict[str, Any]:
    """Describe available PyTorch SDPA toggles and optional package installation."""
    backend = str(backend or hardware_info().get("backend", "unknown")).lower()
    functional = getattr(torch.nn, "functional", None)
    sdpa = callable(getattr(functional, "scaled_dot_product_attention", None))
    cuda_backend = getattr(getattr(torch, "backends", None), "cuda", None)

    def toggle(name: str) -> bool | None:
        fn = getattr(cuda_backend, name, None)
        return _safe_bool(fn) if callable(fn) else None

    packages = _optional_package_status()
    installed = [name for name, present in packages.items() if present]
    report = (
        f"PyTorch SDPA API={'available' if sdpa else 'unavailable'}; "
        f"backend={backend}; optional packages installed={', '.join(installed) if installed else 'none'}. "
        "Package presence does not prove a kernel matches this GPU, dtype or model, and these "
        "packages are not automatically enabled. ComfyUI/PyTorch selects the actual attention path."
    )
    if backend == "cuda":
        report += (
            f" PyTorch CUDA SDPA flags: flash={toggle('flash_sdp_enabled')}, "
            f"memory_efficient={toggle('mem_efficient_sdp_enabled')}, "
            f"math={toggle('math_sdp_enabled')}."
        )
    return {
        "sdpa": sdpa,
        "optional_packages": packages,
        "flash_sdp_enabled": toggle("flash_sdp_enabled") if backend == "cuda" else None,
        "memory_efficient_sdp_enabled": toggle("mem_efficient_sdp_enabled") if backend == "cuda" else None,
        "report": report,
    }


def performance_profile(
    info: dict[str, Any] | None = None,
    *,
    width: int = 1920,
    height: int = 1080,
    frames: int = 1,
    workload: str = "balanced",
) -> dict[str, Any]:
    """Estimate conservative batching/window defaults across backends."""
    info = device_snapshot() if info is None else info
    width, height, frames = int(width), int(height), int(frames)
    if width < 1 or height < 1 or frames < 1:
        raise ValueError("width, height and frames must be positive.")
    if workload not in {"low", "balanced", "heavy"}:
        raise ValueError("workload must be low, balanced or heavy.")

    backend = str(info.get("backend", "unknown")).lower()
    free = info.get("free_bytes")
    free_mb = None if free is None else max(0.0, float(free) / (1024 * 1024))
    pixels = width * height
    batch_size, video_window = 1, 1
    if backend not in {"cpu", "unknown"} and free_mb is not None:
        if free_mb >= 16 * 1024 and pixels < 2560 * 1440 and workload == "low":
            batch_size, video_window = 2, min(frames, 4)
        elif free_mb >= 24 * 1024 and pixels < 3840 * 2160 and workload == "balanced":
            batch_size, video_window = 2, min(frames, 4)
        elif free_mb >= 32 * 1024 and pixels < 2560 * 1440 and workload == "heavy":
            batch_size, video_window = 2, min(frames, 2)
    if pixels >= 3840 * 2160 or workload == "heavy" and free_mb is not None and free_mb < 8 * 1024:
        batch_size, video_window = 1, min(frames, 1)
    if backend == "cpu":
        batch_size, video_window = 1, 1

    report = (
        f"Performance profile: batch={batch_size}; temporal window={video_window}; "
        f"resolution={width}x{height}; frames={frames}; workload={workload}; "
        f"backend={backend}; free memory={free_mb} MiB. "
        "This is a conservative starting point, not a speed guarantee. Actual workload "
        "memory depends on model architecture, dtype, attention kernels, offload and adapters."
    )
    return {
        "batch_size": batch_size,
        "video_window": video_window,
        "free_mb": free_mb,
        "report": report,
    }


def reclaim_runtime_memory(*, clear_backend_cache: bool = False) -> dict[str, Any]:
    """Collect unreachable Python objects and optionally release allocator cache.

    Cache release is opt-in because it may evict useful reusable blocks and hurt
    subsequent execution latency. It does not unload models managed by ComfyUI.
    """
    collected = int(gc.collect())
    info = hardware_info()
    backend = str(info.get("backend", "unknown")).lower()
    cleared = False
    action = "not requested"
    if clear_backend_cache:
        api = getattr(torch, backend, None) if backend in {"musa", "mlu", "npu"} else None
        if backend == "cuda":
            api = getattr(torch, "cuda", None)
        elif backend == "mps":
            api = getattr(getattr(torch, "mps", None), "empty_cache", None)
        fn = getattr(api, "empty_cache", None) if api is not None else None
        if backend == "mps" and callable(api):
            fn = api
        if callable(fn):
            try:
                fn()
                cleared = True
                action = f"{backend} allocator cache released"
            except Exception as exc:
                action = f"{backend} cache release failed: {type(exc).__name__}: {exc}"
        else:
            action = f"no safe empty_cache API exposed for {backend}"
    return {
        "collected_objects": collected,
        "cache_cleared": cleared,
        "action": action,
        "report": (
            f"Python GC collected {collected} object(s). Allocator cache: {action}. "
            "ComfyUI-managed model weights were not unloaded."
        ),
    }
