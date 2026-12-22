"""MiniMax H3 token, activation-memory, SageAttention and AIMDO controls.

The coordinator delegates actual H3 execution changes to the public H3-Optimizations
plan API. It budgets only target-video attention links; text, audio, references and
conditioning remain part of the model's packed sequence.
"""
from __future__ import annotations

from dataclasses import dataclass
import math


MIB = 1024 * 1024
GIB = 1024 * MIB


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
    automatic_vram_chunking: bool
    memory_reserve_mb: int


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


def align_h3_frames(frames: int) -> int:
    """Round a requested video length up to MiniMax H3's 17k+5 frame grid."""
    frames = _bounded_int("frames", frames, 1, 100000)
    frames = max(5, frames)
    return frames + ((5 - frames) % 17)


def h3_video_latent_frames(frames: int) -> int:
    """Return H3's causal temporal-VAE latent count (5k+2) for requested frames."""
    aligned = align_h3_frames(frames)
    if aligned <= 5:
        return 2
    return ((aligned - 5) // 17) * 5 + 2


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
    automatic_vram_chunking: bool = True,
    memory_reserve_mb: int = 1024,
) -> H3TokenSettings:
    try:
        budget = float(manual_video_attention_budget)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("manual_video_attention_budget must be numeric") from exc
    if not math.isfinite(budget) or not 0.05 <= budget <= 1.0:
        raise ValueError("manual_video_attention_budget must be finite and between 0.05 and 1.0")
    for name, value in (
        ("auto_resolution_budget", auto_resolution_budget),
        ("early_dense_ramp", early_dense_ramp),
        ("lower_attention_vram", lower_attention_vram),
        ("automatic_vram_chunking", automatic_vram_chunking),
    ):
        if not isinstance(value, bool):
            raise ValueError(f"{name} must be boolean")
    rows = _bounded_int("activation_chunk_rows", activation_chunk_rows, 256, 16384)
    if rows % 256:
        raise ValueError("activation_chunk_rows must be aligned to 256 rows")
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
        activation_chunk_rows=rows,
        lower_attention_vram=lower_attention_vram,
        automatic_vram_chunking=automatic_vram_chunking,
        memory_reserve_mb=_bounded_int("memory_reserve_mb", memory_reserve_mb, 0, 262144),
    )


def estimate_h3_video_tokens(width: int, height: int, frames: int) -> int:
    """Estimate only target-video rows in H3's packed sequence.

    H3 uses a 16x spatial VAE followed by 2x2 latent patching (32 source
    pixels per transformer token). Its causal video VAE maps frame counts on
    the 17k+5 grid to 5k+2 temporal latents. Comfy pads latent dimensions to
    the DiT patch size, so spatial dimensions use ceil division.

    Text, audio, image/video references, keyframe conditioning and padding
    rows are not included. They remain in the packed attention sequence.
    """
    width = _bounded_int("width", width, 1, 32768)
    height = _bounded_int("height", height, 1, 32768)
    frames = _bounded_int("frames", frames, 1, 100000)
    spatial_tokens_w = math.ceil(width / 32)
    spatial_tokens_h = math.ceil(height / 32)
    temporal_tokens = h3_video_latent_frames(frames)
    return spatial_tokens_w * spatial_tokens_h * temporal_tokens


def resolve_video_attention_budget(settings: H3TokenSettings) -> tuple[int, float]:
    estimated = estimate_h3_video_tokens(
        settings.target_width, settings.target_height, settings.target_frames
    )
    budget = settings.manual_video_attention_budget
    if settings.auto_resolution_budget and estimated > settings.max_video_attention_tokens:
        # H3's video_budget is a retained video-KV fraction. Attention-link
        # work is approximately quadratic in sequence length, so square the
        # effective sequence-length ratio to target the requested compute cap.
        ratio = settings.max_video_attention_tokens / estimated
        budget = min(budget, max(0.01, ratio * ratio))
    return estimated, budget


def recommend_activation_chunk_rows(
    free_bytes: int | None,
    *,
    reserve_mb: int = 1024,
    preferred_rows: int = 2048,
) -> int:
    """Choose a conservative H3 QKV projection chunk from ComfyUI free memory.

    This is an activation-chunk recommendation only. It never evicts models,
    changes ComfyUI's VRAM state, or forces a device/offload policy.
    """
    reserve_mb = _bounded_int("reserve_mb", reserve_mb, 0, 262144)
    preferred_rows = _bounded_int("preferred_rows", preferred_rows, 256, 65536)
    if preferred_rows % 256:
        raise ValueError("preferred_rows must be aligned to 256 rows")
    if free_bytes is None:
        return min(preferred_rows, 16384)
    if isinstance(free_bytes, bool):
        raise ValueError("free_bytes must be a non-negative integer or None")
    free = _bounded_int("free_bytes", free_bytes, 0, 2**63 - 1)
    usable_mib = max(0, free - reserve_mb * MIB) / MIB
    if usable_mib < 2048:
        return 256
    if usable_mib < 4096:
        return 512
    if usable_mib < 8192:
        return 1024
    if usable_mib < 12288:
        return 2048
    if usable_mib < 20480:
        return 4096
    if usable_mib < 32768:
        return 8192
    return 16384


def _available_free_memory_bytes() -> int | None:
    """Read ComfyUI's current free-memory estimate without taking ownership."""
    try:
        if __package__:
            from .hardware_ops import hardware_info
        else:  # pragma: no cover - direct local test import
            from hardware_ops import hardware_info
        value = hardware_info().get("free_bytes")
        return None if value is None else int(value)
    except Exception:
        return None


def format_report(
    settings: H3TokenSettings,
    estimated_tokens: int,
    effective_budget: float,
    *,
    effective_chunk_rows: int | None = None,
    free_bytes: int | None = None,
) -> str:
    mode = "resolution-aware" if settings.auto_resolution_budget else "manual"
    aligned_frames = align_h3_frames(settings.target_frames)
    temporal_latents = h3_video_latent_frames(settings.target_frames)
    grid_width = math.ceil(settings.target_width / 32)
    grid_height = math.ceil(settings.target_height / 32)
    chunk_rows = (
        settings.activation_chunk_rows
        if effective_chunk_rows is None
        else int(effective_chunk_rows)
    )
    memory_mode = (
        "automatic VRAM-aware chunking"
        if settings.automatic_vram_chunking
        else "manual QKV activation chunking"
    )
    free_text = "unavailable" if free_bytes is None else f"{free_bytes / MIB:.0f} MiB"
    return "\n".join(
        (
            "Flash H3 Token & VRAM Coordinator",
            f"Target: {settings.target_width}x{settings.target_height}, {settings.target_frames} requested frames",
            f"H3 frame grid: {aligned_frames} frames (17k+5); temporal latents={temporal_latents} (5k+2)",
            f"Target-video token grid: {grid_width}x{grid_height}x{temporal_latents} = {estimated_tokens:,} estimated rows",
            f"Attention policy: {mode}; effective target-video attention KV budget={effective_budget:.2%}",
            f"Configured effective sequence-length cap: {settings.max_video_attention_tokens:,} tokens",
            f"QKV activation chunk rows: {chunk_rows}; memory policy={memory_mode}; free-memory estimate={free_text}; reserve={settings.memory_reserve_mb} MiB",
            f"Early dense ramp: {'enabled' if settings.early_dense_ramp else 'disabled'}",
            f"Lower-retention attention-VRAM path: {'enabled' if settings.lower_attention_vram else 'disabled'}",
            "The token estimate covers target video only. Exact packed sequence length also includes text, audio, references and conditioning.",
            "Sparse attention reduces target-video KV links; it does not delete latent rows or remove audio/reference conditioning.",
            "Text, audio, reference and mixed boundary context remain dense in the H3 sparse-attention path.",
            "Chunking and sparse budgets are advisory model policies, not a guarantee that every render will fit in VRAM.",
        )
    )


def _is_minimax_h3_model(model) -> bool:
    try:
        from comfy.ldm.minimax.model import MiniMaxH3Model
        diffusion = model.get_model_object("diffusion_model")
    except (ImportError, AttributeError, RuntimeError, TypeError):
        return False
    return isinstance(diffusion, MiniMaxH3Model)


def _override_wraps_backend(override, backend) -> bool:
    if override is None or backend is None:
        return False
    if override is backend:
        return True
    backend_container = getattr(backend, "container_function", None)
    if backend_container is not None and getattr(override, "container_function", None) is backend_container:
        return True
    for cell in getattr(override, "__closure__", None) or ():
        try:
            if cell.cell_contents is backend:
                return True
        except ValueError:
            continue
    return False


class FlashH3SageAttentionPatch:
    """Select ComfyUI's registered Sage backend through ModelPatcher's public API."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL",),
            "enable_patch": ("BOOLEAN", {"default": True}),
        }}

    RETURN_TYPES = ("MODEL", "STRING")
    RETURN_NAMES = ("optimized_model", "attention_report")
    FUNCTION = "patch"
    CATEGORY = "Flash/Performance/MiniMax H3"
    DESCRIPTION = (
        "Select ComfyUI's registered SageAttention backend for MiniMax H3 using "
        "ModelPatcher.set_model_optimized_attention. This preserves the backend "
        "identity that H3-Optimizations uses for architecture-specific streamed QKV. "
        "Existing external attention overrides are left untouched."
    )

    def patch(self, model, enable_patch=True):
        if model is None or not callable(getattr(model, "clone", None)):
            raise TypeError("Connect a ComfyUI MODEL / ModelPatcher with a clone() method.")
        if not _is_minimax_h3_model(model):
            raise TypeError("Connect a MiniMax H3 or H3-Image MODEL.")
        patched = model.clone()
        if not enable_patch:
            return patched, "SageAttention selection disabled; returned an independent model clone."

        try:
            import comfy.model_management as model_management
            from comfy.ldm.modules import attention as attention_module
        except Exception as exc:
            return patched, f"ComfyUI attention API unavailable; native attention remains active: {type(exc).__name__}: {exc}"

        sage = attention_module.get_attention_function("sage", None)
        if not bool(getattr(attention_module, "SAGE_ATTENTION_IS_AVAILABLE", False)) or not callable(sage):
            return patched, (
                "ComfyUI has no registered SageAttention backend. Install a compatible "
                "SageAttention build and restart ComfyUI; native attention remains active."
            )

        try:
            device = model_management.get_torch_device()
        except Exception:
            device = None
        if getattr(device, "type", None) != "cuda":
            return patched, (
                f"SageAttention requires a supported CUDA device; active device is {device!s}. "
                "Native attention remains active."
            )
        is_nvidia = getattr(model_management, "is_nvidia", None)
        if callable(is_nvidia) and not bool(is_nvidia()):
            return patched, "SageAttention H3 patch is NVIDIA-only in this node; native attention remains active."

        options = getattr(patched, "model_options", None)
        if not isinstance(options, dict):
            raise TypeError("The cloned MODEL does not expose a model_options dictionary.")
        transformer_options = options.setdefault("transformer_options", {})
        if not isinstance(transformer_options, dict):
            raise TypeError("MODEL transformer_options must be a dictionary.")
        existing = transformer_options.get("optimized_attention_override")
        if existing is not None:
            if (
                getattr(existing, "_flash_h3_sage_attention", False)
                or _override_wraps_backend(existing, sage)
            ):
                return patched, "The cloned H3 model already selects ComfyUI's registered SageAttention backend."
            return patched, (
                "An existing external optimized-attention override was preserved. "
                "Remove or change that patch explicitly before selecting native H3 SageAttention."
            )

        setter = getattr(patched, "set_model_optimized_attention", None)
        if not callable(setter):
            return patched, (
                "This ComfyUI ModelPatcher does not expose set_model_optimized_attention; "
                "native attention remains active."
            )
        setter(sage)
        override = transformer_options.get("optimized_attention_override")
        if callable(override):
            setattr(override, "_flash_h3_sage_attention", True)

        capability = None
        try:
            import torch
            capability = torch.cuda.get_device_capability(device)
        except Exception:
            pass
        return patched, (
            "Selected ComfyUI's registered SageAttention backend on a cloned H3 ModelPatcher "
            f"(device={device}, compute capability={capability}). H3-Optimizations can identify "
            "the registered Sage backend for its architecture-specific streamed-QKV path. "
            "INT8 ConvRot checkpoints can show SageAttention quality artifacts; compare against "
            "native attention at a fixed seed. No global ComfyUI attention function was modified."
        )


class FlashH3AIMDOResidencyLimiter:
    """Expose the upstream H3-Optimizations DynamicVRAM VBAR residency limiter."""

    RESIDENCY_OPTIONS = ("0 blocks", "1 block", "2 blocks", "4 blocks", "stock")

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL",),
            "residency": (list(cls.RESIDENCY_OPTIONS), {"default": "0 blocks"}),
        }}

    RETURN_TYPES = ("MODEL", "STRING")
    RETURN_NAMES = ("model", "residency_report")
    FUNCTION = "patch"
    CATEGORY = "Flash/Performance/MiniMax H3"
    DESCRIPTION = (
        "Wrap H3-Optimizations' AIMDO VBAR residency limiter. Zero blocks is "
        "model-agnostic; 1/2/4 block-equivalent settings are H3-specific. This "
        "limits persistent DynamicVRAM residency, not total GPU memory."
    )

    def patch(self, model, residency="0 blocks"):
        if residency not in self.RESIDENCY_OPTIONS:
            raise ValueError(f"Unknown AIMDO residency budget: {residency!r}")
        if model is None or not callable(getattr(model, "clone", None)):
            raise TypeError("Connect a ComfyUI MODEL / ModelPatcher with a clone() method.")

        try:
            if __package__:
                from h3_optimizations.aimdo_limiter import (
                    CALLBACK_KEY,
                    RESIDENCY_BLOCKS,
                    install_aimdo_limiter,
                )
                from h3_optimizations.model import is_minimax_h3
            else:  # pragma: no cover - direct local test import
                from h3_optimizations.aimdo_limiter import (
                    CALLBACK_KEY,
                    RESIDENCY_BLOCKS,
                    install_aimdo_limiter,
                )
                from h3_optimizations.model import is_minimax_h3
        except Exception as exc:
            raise RuntimeError(
                "Flash H3 AIMDO Residency Limiter requires the H3-Optimizations "
                "custom-node pack. Install https://github.com/Zironic/H3-Optimizations "
                "and restart ComfyUI. Import error: {}: {}".format(type(exc).__name__, exc)
            ) from exc

        if residency not in ("0 blocks", "stock") and not is_minimax_h3(model):
            return model, (
                f"{residency} is H3-specific; the connected model is not MiniMax H3. "
                "The original model was left unchanged."
            )

        patched = model.clone()
        remove_callback = getattr(patched, "remove_callbacks_with_key", None)
        if not callable(remove_callback):
            raise RuntimeError("The ModelPatcher does not expose remove_callbacks_with_key.")
        remove_callback(__import__("comfy.patcher_extension", fromlist=["CallbacksMP"]).CallbacksMP.ON_LOAD, CALLBACK_KEY)

        if residency == "stock":
            return patched, "Stock ComfyUI AIMDO residency policy restored on the cloned ModelPatcher."

        is_dynamic = getattr(patched, "is_dynamic", None)
        if not callable(is_dynamic) or not is_dynamic():
            return patched, (
                "AIMDO residency limiter inactive: DynamicVRAM is not enabled for this ModelPatcher."
            )

        try:
            import comfy.model_management as model_management
        except Exception as exc:
            raise RuntimeError("ComfyUI model_management API is unavailable.") from exc
        if int(getattr(model_management, "NUM_STREAMS", 0)) <= 0:
            raise RuntimeError(
                "AIMDO residency limiting requires ComfyUI async weight offloading "
                "(model_management.NUM_STREAMS > 0). No callback was installed."
            )

        block_equivalents = RESIDENCY_BLOCKS.get(residency)
        if block_equivalents is None:
            raise ValueError(f"Unsupported AIMDO residency budget: {residency!r}")
        install_aimdo_limiter(patched, block_equivalents)
        note = (
            "AIMDO residency limiter armed for zero persistent VBAR pages"
            if block_equivalents == 0
            else f"AIMDO residency limiter armed for {block_equivalents} H3 block-equivalent(s)"
        )
        return patched, (
            f"{note}. The upstream ON_LOAD callback verifies the VBAR watermark and "
            "residency after model load. This is not a cap on total GPU memory use."
        )


class FlashH3TokenCoordinator:
    """Patch MiniMax H3 with exact-grid video attention and VRAM-aware memory policy."""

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
                    "INT", {"default": 2048, "min": 256, "max": 16384, "step": 256}
                ),
                "automatic_vram_chunking": ("BOOLEAN", {"default": True}),
                "memory_reserve_mb": ("INT", {"default": 1024, "min": 0, "max": 262144, "step": 256}),
                "lower_attention_vram": ("BOOLEAN", {"default": False}),
            }
        }

    RETURN_TYPES = ("MODEL", "STRING")
    RETURN_NAMES = ("model", "token_report")
    FUNCTION = "patch"
    CATEGORY = "Flash/Performance/Token Management"
    DESCRIPTION = (
        "Resolution-aware MiniMax H3 target-video attention budgeting plus streamed QKV/MLP "
        "activation-memory controls. Uses H3's native 17k+5 frame and 32-pixel spatial token grid. "
        "Text, audio and reference context remain packed and dense."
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
        automatic_vram_chunking=True,
        memory_reserve_mb=1024,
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
            automatic_vram_chunking=automatic_vram_chunking,
            memory_reserve_mb=memory_reserve_mb,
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
        free_bytes = _available_free_memory_bytes() if settings.automatic_vram_chunking else None
        chunk_rows = (
            recommend_activation_chunk_rows(
                free_bytes,
                reserve_mb=settings.memory_reserve_mb,
                preferred_rows=settings.activation_chunk_rows,
            )
            if settings.automatic_vram_chunking
            else settings.activation_chunk_rows
        )
        if __package__:
            from .optimization_budget import clamp_h3_chunk_rows, WORKSPACE_BUDGET_MIB
        else:  # pragma: no cover - direct local test import
            from optimization_budget import clamp_h3_chunk_rows, WORKSPACE_BUDGET_MIB
        requested_chunk_rows = chunk_rows
        chunk_rows, max_budget_rows = clamp_h3_chunk_rows(chunk_rows)

        plan = read_plan(model).with_memory(
            MemoryRequest(
                attention=ATTENTION_EXISTING,
                fused_qkv=FUSED_QKV_AUTO,
                mlp_memory=MLP_MEMORY_AUTO,
                chunk_rows=chunk_rows,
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
        report = format_report(
            settings,
            estimated_tokens,
            effective_budget,
            effective_chunk_rows=chunk_rows,
            free_bytes=free_bytes,
        )
        report += (
            f"\\nFlash node-owned workspace policy: {WORKSPACE_BUDGET_MIB} MiB. "
            f"Requested H3 chunk={requested_chunk_rows} rows; capped to {chunk_rows} "
            f"rows (estimated limit={max_budget_rows}). The estimate uses four FP16 "
            "transient buffers at a 4096-wide activation row. This is a conservative "
            "node chunk target, not a cap on model weights, VAE memory or total GPU/RAM usage."
        )
        return patched_model, report


NODE_CLASS_MAPPINGS = {
    "FlashH3TokenCoordinator": FlashH3TokenCoordinator,
    "FlashH3SageAttentionPatch": FlashH3SageAttentionPatch,
    "FlashH3AIMDOResidencyLimiter": FlashH3AIMDOResidencyLimiter,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "FlashH3TokenCoordinator": "Flash H3 Token & VRAM Coordinator",
    "FlashH3SageAttentionPatch": "Flash H3 SageAttention Patch (Native ComfyUI)",
    "FlashH3AIMDOResidencyLimiter": "Flash H3 AIMDO Residency Limiter",
}
