"""ComfyUI nodes for safe, cross-vendor GPU optimization advice and cleanup."""
from __future__ import annotations

import json

try:
    from .gpu_ops import (
        attention_capabilities,
        device_snapshot,
        performance_profile,
        precision_recommendation,
        reclaim_runtime_memory,
    )
    from .attention_patch import apply_attention_patch
except ImportError:  # pragma: no cover
    from gpu_ops import (
        attention_capabilities,
        device_snapshot,
        performance_profile,
        precision_recommendation,
        reclaim_runtime_memory,
    )
    from attention_patch import apply_attention_patch


class FlashGPUOptimizationAdvisor:
    """Inspect the active backend and provide model-safe optimization guidance."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "width": ("INT", {"default": 1920, "min": 1, "max": 32768}),
            "height": ("INT", {"default": 1080, "min": 1, "max": 32768}),
            "frames": ("INT", {"default": 1, "min": 1, "max": 100000}),
            "workload": (["low", "balanced", "heavy"],),
        }}

    RETURN_TYPES = ("STRING", "STRING", "STRING", "INT", "INT", "STRING")
    RETURN_NAMES = (
        "device_report", "precision_hint", "attention_report",
        "recommended_batch", "recommended_video_window", "optimization_report",
    )
    FUNCTION = "inspect"
    CATEGORY = "Flash/Neural Rendering/Hardware"
    DESCRIPTION = (
        "Inspect NVIDIA CUDA, AMD ROCm, Intel XPU, Apple MPS and other registered "
        "PyTorch backends. Recommend conservative precision, attention and batch settings "
        "without monkey-patching ComfyUI or forcing unsupported kernels."
    )

    def inspect(self, width, height, frames, workload):
        info = device_snapshot()
        precision = precision_recommendation(info)
        attention = attention_capabilities(info["backend"])
        profile = performance_profile(
            info, width=width, height=height, frames=frames, workload=workload
        )
        device_report = (
            f"Device: {info.get('name')} ({info.get('device')})\n"
            f"Vendor: {info.get('vendor')}; backend: {info.get('backend')}\n"
            f"Runtime: {info.get('runtime')} {info.get('runtime_version') or ''}\n"
            f"Device count: {info.get('device_count')}; compute capability: "
            f"{info.get('compute_capability')}\n"
            f"Memory: free={info.get('free_bytes')} bytes; total={info.get('total_bytes')} bytes "
            f"(source: {info.get('memory_source')})\n"
            f"PyTorch: {info.get('torch_version')}; Python: {info.get('python_version')}"
        )
        report = "\n".join((
            "Flash GPU Optimization Advisor",
            precision["report"],
            attention["report"],
            profile["report"],
            "No global attention/precision flags were changed. The ComfyUI runtime and model "
            "loader remain authoritative for kernel availability, device placement and offload.",
        ))
        return (
            device_report, precision["report"], attention["report"],
            profile["batch_size"], profile["video_window"], report,
        )


class FlashAttentionDiagnostics:
    """Report attention APIs and installed optional accelerators without enabling them."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {}}

    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("attention_report", "installed_packages")
    FUNCTION = "inspect"
    CATEGORY = "Flash/Neural Rendering/Hardware"
    DESCRIPTION = (
        "Inspect PyTorch SDPA flags and optional FlashAttention, SageAttention, xFormers "
        "and Triton package presence. Does not install packages or force global kernels."
    )

    def inspect(self):
        info = device_snapshot()
        result = attention_capabilities(info["backend"])
        installed = ", ".join(
            name for name, present in result["optional_packages"].items() if present
        ) or "none"
        return (result["report"], installed)


class FlashMemoryReclaimer:
    """Collect unused Python objects and optionally release the active allocator cache."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "clear_backend_cache": ("BOOLEAN", {"default": False}),
        }}

    RETURN_TYPES = ("STRING", "INT", "BOOLEAN")
    RETURN_NAMES = ("cleanup_report", "collected_objects", "cache_cleared")
    FUNCTION = "cleanup"
    CATEGORY = "Flash/Neural Rendering/Hardware"
    DESCRIPTION = (
        "Run Python garbage collection and optionally release the active PyTorch allocator "
        "cache. Cache release is opt-in because it can reduce subsequent reuse performance; "
        "ComfyUI-managed model weights are not unloaded."
    )

    def cleanup(self, clear_backend_cache=False):
        result = reclaim_runtime_memory(clear_backend_cache=bool(clear_backend_cache))
        return (
            result["report"], result["collected_objects"], result["cache_cleared"],
        )


NODE_CLASS_MAPPINGS = {
    "FlashGPUOptimizationAdvisor": FlashGPUOptimizationAdvisor,
    "FlashAttentionDiagnostics": FlashAttentionDiagnostics,
    "FlashMemoryReclaimer": FlashMemoryReclaimer,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "FlashGPUOptimizationAdvisor": "Flash GPU Optimization Advisor",
    "FlashAttentionDiagnostics": "Flash Attention Diagnostics",
    "FlashMemoryReclaimer": "Flash Memory Reclaimer",
}



class FlashAttentionOptimizerPatch:
    """Attach an opt-in SageAttention/Triton override to a cloned ModelPatcher."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL",),
            "enable_patch": ("BOOLEAN", {"default": True}),
            "enable_triton": ("BOOLEAN", {"default": False}),
            "enable_sageattention": ("BOOLEAN", {"default": False}),
            "enable_width_range": ("BOOLEAN", {"default": True}),
            "minimum_head_width": ("INT", {"default": 64, "min": 8, "max": 256, "step": 8}),
            "maximum_head_width": ("INT", {"default": 128, "min": 8, "max": 256, "step": 8}),
        }}

    RETURN_TYPES = ("MODEL", "STRING")
    RETURN_NAMES = ("optimized_model", "attention_report")
    FUNCTION = "patch"
    CATEGORY = "Flash/Neural Rendering/Hardware"
    DESCRIPTION = (
        "Clone a ComfyUI MODEL and attach a per-model attention override. Boolean switches "
        "control Triton and SageAttention; an optional inclusive head-width range limits the "
        "fast-kernel dispatch. Unsupported kernels automatically fall back to original ComfyUI attention."
    )

    def patch(
        self, model, enable_patch, enable_triton, enable_sageattention,
        enable_width_range, minimum_head_width, maximum_head_width,
    ):
        result, report = apply_attention_patch(
            model,
            enable_patch=bool(enable_patch),
            enable_triton=bool(enable_triton),
            enable_sageattention=bool(enable_sageattention),
            enable_width_range=bool(enable_width_range),
            minimum_head_width=int(minimum_head_width),
            maximum_head_width=int(maximum_head_width),
        )
        return result, report


NODE_CLASS_MAPPINGS["FlashAttentionOptimizerPatch"] = FlashAttentionOptimizerPatch
NODE_DISPLAY_NAME_MAPPINGS["FlashAttentionOptimizerPatch"] = "Flash Attention Optimizer Patch"
