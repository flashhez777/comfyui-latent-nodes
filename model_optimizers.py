"""Model-family-scoped optimization nodes for MiniMax H3 and Wan/FLUX."""

from __future__ import annotations

import copy

if __package__:
    from .attention_patch import apply_attention_patch
    from .h3_token_coordinator import FlashH3TokenCoordinator
    from .model_specific_ops import model_matches_family
    from .universal_connector import ANY_TYPE
else:  # pragma: no cover - direct local test import
    from attention_patch import apply_attention_patch
    from h3_token_coordinator import FlashH3TokenCoordinator
    from model_specific_ops import model_matches_family
    from universal_connector import ANY_TYPE


class FlashMiniMaxH3Optimizer(FlashH3TokenCoordinator):
    """High-level MiniMax H3 attention-budget and activation-memory optimizer."""

    RETURN_TYPES = ("MODEL", "STRING", ANY_TYPE)
    RETURN_NAMES = ("optimized_model", "optimization_report", "universal_output")
    CATEGORY = "Flash/Models/MiniMax H3/Optimization"
    FLASH_UNIVERSAL_IO = True
    DESCRIPTION = (
        "Model-scoped MiniMax H3 optimization. Uses the H3-Optimizations plan API "
        "for native 17k+5 video attention budgeting and streamed activation memory. "
        "The original model is not modified."
    )

    @classmethod
    def INPUT_TYPES(cls):
        inputs = copy.deepcopy(super().INPUT_TYPES())
        optional = inputs.setdefault("optional", {})
        optional["universal_input"] = (ANY_TYPE,)
        return inputs

    def patch(self, universal_input=None, **kwargs):
        optimized_model, report = super().patch(**kwargs)
        return optimized_model, report, universal_input


class FlashWanFluxOptimizer:
    """Apply the supported per-model attention patch to Wan or FLUX models."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "enable_patch": ("BOOLEAN", {"default": True}),
                "enable_triton": ("BOOLEAN", {"default": False}),
                "enable_sageattention": ("BOOLEAN", {"default": False}),
                "enable_width_range": ("BOOLEAN", {"default": True}),
                "minimum_head_width": ("INT", {"default": 64, "min": 1, "max": 256}),
                "maximum_head_width": ("INT", {"default": 128, "min": 1, "max": 256}),
            },
            "optional": {
                "universal_input": (ANY_TYPE,),
            },
        }

    RETURN_TYPES = ("MODEL", "STRING", ANY_TYPE)
    RETURN_NAMES = ("optimized_model", "optimization_report", "universal_output")
    FUNCTION = "patch"
    CATEGORY = "Flash/Models/Wan + FLUX/Optimization"
    FLASH_UNIVERSAL_IO = True
    DESCRIPTION = (
        "Architecture-checked Wan 2.1/2.2 and FLUX attention optimization. "
        "Attaches SageAttention/Triton dispatch only to a cloned ModelPatcher; "
        "unsupported devices, masks, dtypes and kernel failures retain the native "
        "ComfyUI/PyTorch fallback. No process-global patching is performed."
    )

    def patch(
        self,
        model,
        enable_patch=True,
        enable_triton=False,
        enable_sageattention=False,
        enable_width_range=True,
        minimum_head_width=64,
        maximum_head_width=128,
        universal_input=None,
    ):
        is_wan = model_matches_family(model, "wan")
        is_flux = model_matches_family(model, "flux")
        if not (is_wan or is_flux):
            raise TypeError("Flash Wan + FLUX Optimizer requires a Wan 2.1/2.2 or FLUX MODEL.")

        optimized_model, report = apply_attention_patch(
            model,
            enable_patch=bool(enable_patch),
            enable_triton=bool(enable_triton),
            enable_sageattention=bool(enable_sageattention),
            enable_width_range=bool(enable_width_range),
            minimum_head_width=int(minimum_head_width),
            maximum_head_width=int(maximum_head_width),
        )
        family = "Wan" if is_wan else "FLUX"
        return optimized_model, f"{family} optimization: {report}", universal_input


NODE_CLASS_MAPPINGS = {
    "FlashMiniMaxH3Optimizer": FlashMiniMaxH3Optimizer,
    "FlashWanFluxOptimizer": FlashWanFluxOptimizer,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "FlashMiniMaxH3Optimizer": "Flash MiniMax H3 Optimizer (Native H3 Plan)",
    "FlashWanFluxOptimizer": "Flash Wan + FLUX Optimizer (SageAttention / Triton)",
}
