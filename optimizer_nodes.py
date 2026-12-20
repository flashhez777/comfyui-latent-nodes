"""ComfyUI nodes for safe, cross-vendor GPU optimization advice and cleanup."""
from __future__ import annotations


if __package__:
    from .gpu_ops import (
        attention_capabilities,
        device_snapshot,
        performance_profile,
        precision_recommendation,
        reclaim_runtime_memory,
    )
    from .attention_patch import apply_attention_patch
else:  # pragma: no cover - direct local test import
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
        "Inspect NVIDIA CUDA, AMD ROCm, Apple MPS and other registered "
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



class FlashComfyMemoryDiagnostics:
    """Read ComfyUI's live memory-management state without changing it."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {}}

    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("memory_report", "memory_policy_report")
    FUNCTION = "inspect"
    CATEGORY = "Flash/Neural Rendering/Hardware"
    DESCRIPTION = (
        "Read ComfyUI model_management free/total memory, PyTorch allocator "
        "accounting, VRAM state and async stream count. This is diagnostic only: "
        "it does not unload models, clear caches, or change ComfyUI memory policy."
    )

    @staticmethod
    def _pair(value):
        if isinstance(value, (tuple, list)):
            first = value[0] if value else None
            second = value[1] if len(value) > 1 else None
            return first, second
        return value, None

    @staticmethod
    def _mib(value):
        if value is None:
            return "unavailable"
        try:
            return f"{int(value) / (1024 * 1024):,.0f} MiB"
        except (TypeError, ValueError, OverflowError):
            return "unavailable"

    def inspect(self):
        info = device_snapshot()
        free_total = info.get("free_bytes")
        total = info.get("total_bytes")
        allocator_free = None
        allocator_reserved = None
        manager = None
        device = info.get("device", "unknown")
        api_error = None

        try:
            import comfy.model_management as mm

            manager = mm
            get_device = getattr(mm, "get_torch_device", None)
            device = get_device() if callable(get_device) else device
            get_free = getattr(mm, "get_free_memory", None)
            get_total = getattr(mm, "get_total_memory", None)
            if callable(get_free):
                free_total, allocator_free = self._pair(
                    get_free(device, torch_free_too=True)
                )
            if callable(get_total):
                total, allocator_reserved = self._pair(
                    get_total(device, torch_total_too=True)
                )
            if not callable(get_free) or not callable(get_total):
                api_error = "ComfyUI get_free_memory/get_total_memory APIs are incomplete"
        except Exception as exc:
            api_error = f"{type(exc).__name__}: {exc}"

        memory_lines = [
            "Flash ComfyUI Memory Diagnostics (read-only)",
            f"Device: {info.get('name', 'unknown')} ({device})",
            f"Backend/vendor: {info.get('backend', 'unknown')} / {info.get('vendor', 'unknown')}",
            f"Memory source: {info.get('memory_source', 'unknown')}",
            f"ComfyUI free memory: {self._mib(free_total)}",
            f"ComfyUI total memory: {self._mib(total)}",
            f"PyTorch allocator free-in-cache: {self._mib(allocator_free)}",
            f"PyTorch allocator reserved: {self._mib(allocator_reserved)}",
            f"PyTorch: {info.get('torch_version', 'unknown')}; Python: {info.get('python_version', 'unknown')}",
        ]
        if api_error:
            memory_lines.append(f"ComfyUI memory API detail: {api_error}")
        memory_lines.append(
            "No model unloading, cache clearing, allocator flushing or global policy changes were performed."
        )

        if manager is None:
            policy = "ComfyUI model_management state: not available in this Python process."
        else:
            vram_state = getattr(manager, "vram_state", None)
            vram_state = getattr(vram_state, "name", str(vram_state or "unavailable"))
            streams = getattr(manager, "NUM_STREAMS", None)
            smart_memory = getattr(manager, "DISABLE_SMART_MEMORY", None)
            policy_lines = [
                "ComfyUI model-management policy (read-only)",
                f"VRAM state: {vram_state}",
                f"NUM_STREAMS={streams if streams is not None else 'unavailable'}",
                f"DISABLE_SMART_MEMORY={smart_memory if smart_memory is not None else 'unavailable'}",
                f"Selected device: {device}",
                "ComfyUI remains responsible for model placement, asynchronous weight offload and model eviction.",
                "Flash nodes do not call free_memory(), unload_all_models() or load_models_gpu() from this diagnostic.",
            ]
            if api_error:
                policy_lines.append(f"ComfyUI memory API detail: {api_error}")
                if "incomplete" in api_error.lower():
                    policy_lines.append("ComfyUI memory APIs are not fully available in this runtime.")
            policy = "\n".join(policy_lines)
        return "\n".join(memory_lines), policy




NODE_CLASS_MAPPINGS = {
    "FlashGPUOptimizationAdvisor": FlashGPUOptimizationAdvisor,
    "FlashAttentionDiagnostics": FlashAttentionDiagnostics,
    "FlashMemoryReclaimer": FlashMemoryReclaimer,
    "FlashComfyMemoryDiagnostics": FlashComfyMemoryDiagnostics,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "FlashGPUOptimizationAdvisor": "Flash GPU Optimization Advisor",
    "FlashAttentionDiagnostics": "Flash Attention Diagnostics",
    "FlashMemoryReclaimer": "Flash Memory Reclaimer",
    "FlashComfyMemoryDiagnostics": "Flash ComfyUI Memory Diagnostics",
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
