"""Resolution-aware MiniMax H3 attention and activation-memory coordinator.

This node uses the public H3-Optimizations plan API when it is installed. It
never edits packed token tensors or removes audio/reference conditioning rows.
"""
from __future__ import annotations

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class H3TokenSettings:
    manual_video_attention_budget: float
    auto_resolution_budget: bool
    target_width: int
    target_height: int
    target_frames: int
    max_video_attention_tokens: int
    early_dense_ramp: bool
    activation_chunk_rows: int
    lower_attention_vram: bool


def _bounded_int(name: str, value, minimum: int, maximum: int) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be an integer")
    try:
        parsed = int(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be an integer") from exc
    if parsed != value or not minimum <= parsed <= maximum:
        raise ValueError(f"{name} must be from {minimum} to {maximum}")
    return parsed


def normalize_settings(
    manual_video_attention_budget: float = 1.0,
    auto_resolution_budget: bool = True,
    target_width: int = 1280,
    target_height: int = 720,
    target_frames: int = 125,
    max_video_attention_tokens: int = 16384,
    early_dense_ramp: bool = True,
    activation_chunk_rows: int = 2048,
    lower_attention_vram: bool = False,
) -> H3TokenSettings:
    try:
        budget = float(manual_video_attention_budget)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("manual_video_attention_budget must be numeric") from exc
    if not math.isfinite(budget) or not 0.05 <= budget <= 1.0:
        raise ValueError("manual_video_attention_budget must be finite and between 0.05 and 1.0")
    if not isinstance(auto_resolution_budget, bool):
        raise ValueError("auto_resolution_budget must be boolean")
    if not isinstance(early_dense_ramp, bool):
        raise ValueError("early_dense_ramp must be boolean")
    if not isinstance(lower_attention_vram, bool):
        raise ValueError("lower_attention_vram must be boolean")
    return H3TokenSettings(
        manual_video_attention_budget=budget,
        auto_resolution_budget=auto_resolution_budget,
        target_width=_bounded_int("target_width", target_width, 32, 8192),
        target_height=_bounded_int("target_height", target_height, 32, 8192),
        target_frames=_bounded_int("target_frames", target_frames, 5, 1024),
        max_video_attention_tokens=_bounded_int(
            "max_video_attention_tokens", max_video_attention_tokens, 512, 1_000_000
        ),
        early_dense_ramp=early_dense_ramp,
        activation_chunk_rows=_bounded_int("activation_chunk_rows", activation_chunk_rows, 128, 16384),
        lower_attention_vram=lower_attention_vram,
    )


def estimate_h3_video_tokens(width: int, height: int, frames: int) -> int:
    """Estimate target-video tokens from H3's published VAE and patch factors.

    H3 uses 16x spatial VAE compression followed by 2x2 transformer patching,
    and 4x temporal VAE compression. This is an estimate; boundary/causal-VAE
    packing and exact sampler layout can change the final sequence length.
    """
    width = _bounded_int("width", width, 1, 32768)
    height = _bounded_int("height", height, 1, 32768)
    frames = _bounded_int("frames", frames, 1, 100000)
    spatial_tokens_w = math.ceil(width / 32)
    spatial_tokens_h = math.ceil(height / 32)
    temporal_tokens = math.ceil(frames / 4)
    return spatial_tokens_w * spatial_tokens_h * temporal_tokens


def resolve_video_attention_budget(settings: H3TokenSettings) -> tuple[int, float]:
    estimated = estimate_h3_video_tokens(
        settings.target_width, settings.target_height, settings.target_frames
    )
    budget = settings.manual_video_attention_budget
    if settings.auto_resolution_budget and estimated > settings.max_video_attention_tokens:
        # Attention work scales approximately with N^2. Keep the estimated
        # target-video attention-link count near the configured token-cap^2.
        ratio = settings.max_video_attention_tokens / estimated
        budget = min(budget, max(0.01, ratio * ratio))
    return estimated, budget


def format_report(settings: H3TokenSettings, estimated_tokens: int, effective_budget: float) -> str:
    mode = "resolution-aware" if settings.auto_resolution_budget else "manual"
    return "\n".join(
        (
            "Flash H3 Token & VRAM Coordinator",
            f"Target: {settings.target_width}x{settings.target_height}, {settings.target_frames} frames",
            f"Estimated target-video tokens: {estimated_tokens:,} (VAE/patch estimate)",
            f"Attention policy: {mode}; effective target-video attention budget={effective_budget:.2%}",
            f"Configured attention-token budget: {settings.max_video_attention_tokens:,}",
            f"Activation chunk rows: {settings.activation_chunk_rows}",
            f"Early dense ramp: {'enabled' if settings.early_dense_ramp else 'disabled'}",
            f"Lower-retention attention-VRAM path: {'enabled' if settings.lower_attention_vram else 'disabled'}",
            "This limits target-video attention links; it does not delete latent rows or guarantee an OOM-free render.",
            "Text, audio, image/video references, and mixed boundary context remain dense in the H3 sparse backend.",
        )
    )


class FlashH3TokenCoordinator:
    """Patch a MiniMax H3 MODEL with resolution-aware sparse attention and memory policy."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "manual_video_attention_budget": (
                    "FLOAT", {"default": 1.0, "min": 0.05, "max": 1.0, "step": 0.01}
                ),
                "auto_resolution_budget": ("BOOLEAN", {"default": True}),
                "target_width": ("INT", {"default": 1280, "min": 32, "max": 8192, "step": 32}),
                "target_height": ("INT", {"default": 720, "min": 32, "max": 8192, "step": 32}),
                "target_frames": ("INT", {"default": 125, "min": 5, "max": 1024}),
                "max_video_attention_tokens": (
                    "INT", {"default": 16384, "min": 512, "max": 1000000, "step": 256}
                ),
                "early_dense_ramp": ("BOOLEAN", {"default": True}),
                "activation_chunk_rows": (
                    "INT", {"default": 2048, "min": 128, "max": 16384, "step": 128}
                ),
                "lower_attention_vram": ("BOOLEAN", {"default": False}),
            }
        }

    RETURN_TYPES = ("MODEL", "STRING")
    RETURN_NAMES = ("model", "token_report")
    FUNCTION = "patch"
    CATEGORY = "Flash/Performance/Token Reduction"
    DESCRIPTION = (
        "Resolution-aware MiniMax H3 video-attention budgeting plus streamed QKV/MLP memory controls. "
        "Keeps text, audio and reference context dense; reduces target-video attention links, not token rows."
    )

    def patch(
        self,
        model,
        manual_video_attention_budget=1.0,
        auto_resolution_budget=True,
        target_width=1280,
        target_height=720,
        target_frames=125,
        max_video_attention_tokens=16384,
        early_dense_ramp=True,
        activation_chunk_rows=2048,
        lower_attention_vram=False,
    ):
        settings = normalize_settings(
            manual_video_attention_budget=manual_video_attention_budget,
            auto_resolution_budget=auto_resolution_budget,
            target_width=target_width,
            target_height=target_height,
            target_frames=target_frames,
            max_video_attention_tokens=max_video_attention_tokens,
            early_dense_ramp=early_dense_ramp,
            activation_chunk_rows=activation_chunk_rows,
            lower_attention_vram=lower_attention_vram,
        )
        try:
            from h3_optimizations.apply_policy import apply_plan
            from h3_optimizations.model import is_minimax_h3
            from h3_optimizations.plan import (
                ATTENTION_EXISTING,
                DEFAULT_VIDEO_TOKEN_ORDER,
                FUSED_QKV_AUTO,
                MLP_MEMORY_AUTO,
                QKV_STREAMING_AUTO,
                SPARSE_BACKEND_AUTO,
                V_MEMORY_CHUNK_SCALED,
                V_MEMORY_RETAIN,
                MemoryRequest,
                SparseRequest,
                read_plan,
            )
        except Exception as exc:
            raise RuntimeError(
                "Flash H3 Token Coordinator requires the H3-Optimizations custom-node pack "
                "(ComfyUI 0.40.0+). Install https://github.com/Zironic/H3-Optimizations, "
                "restart ComfyUI, and try again. Import error: {}".format(exc)
            ) from exc

        if not is_minimax_h3(model):
            raise TypeError("Connect a MiniMax H3 MODEL; this coordinator does not patch generic image models.")

        estimated_tokens, effective_budget = resolve_video_attention_budget(settings)
        plan = read_plan(model).with_memory(
            MemoryRequest(
                attention=ATTENTION_EXISTING,
                fused_qkv=FUSED_QKV_AUTO,
                mlp_memory=MLP_MEMORY_AUTO,
                chunk_rows=settings.activation_chunk_rows,
                qkv_streaming=QKV_STREAMING_AUTO,
                attention_v_memory=(
                    V_MEMORY_CHUNK_SCALED if settings.lower_attention_vram else V_MEMORY_RETAIN
                ),
            )
        )
        if effective_budget < 1.0:
            plan = plan.with_sparse(
                SparseRequest(
                    video_budget=effective_budget,
                    denser_early_late_steps=settings.early_dense_ramp,
                    backend=SPARSE_BACKEND_AUTO,
                    video_token_order=DEFAULT_VIDEO_TOKEN_ORDER,
                )
            )

        patched_model = apply_plan(model, plan)
        return patched_model, format_report(settings, estimated_tokens, effective_budget)


NODE_CLASS_MAPPINGS = {"FlashH3TokenCoordinator": FlashH3TokenCoordinator}
NODE_DISPLAY_NAME_MAPPINGS = {"FlashH3TokenCoordinator": "Flash H3 Token & VRAM Coordinator"}
