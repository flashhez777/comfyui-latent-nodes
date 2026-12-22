"""Opt-in ComfyUI attention patch with SageAttention/Triton capability dispatch.

The patch is attached to a cloned ComfyUI ModelPatcher through the supported
transformer_options['optimized_attention_override'] hook. It does not replace
process-global functions or alter files in ComfyUI itself.
"""
from __future__ import annotations

import importlib
import importlib.util
import inspect
from typing import Any

import torch

if __package__:
    from .optimization_budget import WORKSPACE_BUDGET_MIB, attention_tile_shape
else:  # pragma: no cover - direct local test import
    from optimization_budget import WORKSPACE_BUDGET_MIB, attention_tile_shape


def validate_width_range(minimum: int, maximum: int) -> tuple[int, int]:
    minimum, maximum = int(minimum), int(maximum)
    if minimum < 1 or maximum < minimum:
        raise ValueError("Head-width range requires 1 <= minimum <= maximum.")
    return minimum, maximum


def width_in_range(
    head_dim: int,
    *,
    enabled: bool,
    minimum: int,
    maximum: int,
) -> bool:
    minimum, maximum = validate_width_range(minimum, maximum)
    return not bool(enabled) or minimum <= int(head_dim) <= maximum


def triton_runtime_available() -> bool:
    """Check that the optional Triton compiler is installed for CUDA/HIP."""
    try:
        if importlib.util.find_spec("triton") is None:
            return False
    except (ImportError, ValueError, ModuleNotFoundError):
        return False
    try:
        return bool(torch.cuda.is_available())
    except Exception:
        return False


def comfy_attention_override_supported() -> bool:
    """Check that the installed ComfyUI core actually consumes the model override key."""
    try:
        module = importlib.import_module("comfy.ldm.modules.attention")
    except Exception:
        return False

    explicit = getattr(module, "OPTIMIZED_ATTENTION_OVERRIDE_SUPPORTED", None)
    if explicit is not None:
        return bool(explicit)
    try:
        source = inspect.getsource(module)
    except (OSError, TypeError, ValueError):
        return False
    return "optimized_attention_override" in source


def _dtype_supported(dtype: torch.dtype) -> bool:
    return dtype in (torch.float16, torch.bfloat16)


def select_attention_backend(
    info: dict[str, Any],
    *,
    head_dim: int,
    dtype: torch.dtype,
    mask_present: bool,
    enable_sageattention: bool,
    enable_triton: bool,
    enable_width_range: bool = False,
    minimum_head_width: int = 64,
    maximum_head_width: int = 128,
) -> dict[str, Any]:
    """Pick only kernels whose documented device/runtime constraints match."""
    minimum, maximum = validate_width_range(minimum_head_width, maximum_head_width)
    backend = str(info.get("backend", "unknown")).lower()
    vendor = str(info.get("vendor", "unknown")).lower()
    runtime = str(info.get("runtime", "")).lower()
    capability = info.get("compute_capability")
    width_ok = width_in_range(
        head_dim, enabled=enable_width_range, minimum=minimum, maximum=maximum
    )
    reason = "ComfyUI/PyTorch SDPA fallback."
    selected = "pytorch"

    if mask_present:
        reason = "Mask supplied; using ComfyUI/PyTorch to preserve exact mask semantics."
    elif not _dtype_supported(dtype):
        reason = f"{dtype} is not a supported fast-kernel dtype; using ComfyUI/PyTorch."
    elif not width_ok:
        reason = (
            f"Head width {head_dim} is outside the enabled range {minimum}-{maximum}; "
            "using ComfyUI/PyTorch."
        )
    else:
        major = int(capability[0]) if isinstance(capability, (tuple, list)) and capability else 0
        if (
            enable_sageattention
            and backend == "cuda"
            and vendor == "nvidia"
            and runtime != "rocm"
            and major >= 8
            and 1 <= int(head_dim) <= 128
        ):
            selected = "sageattention"
            reason = (
                f"NVIDIA CUDA compute capability {capability} meets SageAttention's "
                "Ampere-or-newer CUDA kernel target."
            )
        elif (
            enable_triton
            and backend == "cuda"
            and (runtime in {"cuda", "rocm"})
            and (runtime == "rocm" or major >= 7)
            and 16 <= int(head_dim) <= 256
            and triton_runtime_available()
        ):
            selected = "triton"
            reason = (
                f"Triton JIT attention is available for the {runtime.upper()} PyTorch "
                "GPU runtime and this head width."
            )
        elif enable_sageattention and backend == "cuda" and vendor == "nvidia" and major < 8:
            reason = "SageAttention kernels target NVIDIA Ampere (SM80) or newer; using fallback."
        elif enable_triton:
            reason = (
                "Triton runtime/device/head-width capability was not confirmed; "
                "using ComfyUI/PyTorch."
            )
        elif enable_sageattention:
            reason = "SageAttention is not compatible with this backend/device; using fallback."

    return {
        "backend": selected,
        "head_dim": int(head_dim),
        "width_in_range": width_ok,
        "reason": reason,
        "report": (
            f"Attention dispatch: {selected}; backend={backend}; vendor={vendor}; "
            f"head width={head_dim}; width range={'enabled' if enable_width_range else 'disabled'} "
            f"({minimum}-{maximum}). {reason}"
        ),
    }


try:
    import triton
    import triton.language as tl
except Exception:  # Triton remains optional for CPU and unsupported accelerator backends.
    triton = None
    tl = None


if triton is not None:

    @triton.jit
    def _flash_attention_kernel(
        Q, K, V, O,
        stride_qb, stride_qh, stride_qm, stride_qd,
        stride_kb, stride_kh, stride_kn, stride_kd,
        stride_vb, stride_vh, stride_vn, stride_vd,
        stride_ob, stride_oh, stride_om, stride_od,
        NQ: tl.constexpr, NK: tl.constexpr, D: tl.constexpr,
        SCALE_LOG2: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
        BLOCK_D: tl.constexpr, HEADS: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_bh = tl.program_id(1)
        # Flattened [batch, head] grid; HEADS is a compile-time constant. 
        batch_id = pid_bh // HEADS
        head_id = pid_bh - batch_id * HEADS

        rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        cols = tl.arange(0, BLOCK_D)
        q_ptrs = Q + batch_id * stride_qb + head_id * stride_qh + rows[:, None] * stride_qm + cols[None, :] * stride_qd
        q = tl.load(q_ptrs, mask=(rows[:, None] < NQ) & (cols[None, :] < D), other=0.0)

        m_i = tl.full((BLOCK_M,), float("-inf"), tl.float32)
        l_i = tl.zeros((BLOCK_M,), tl.float32)
        acc = tl.zeros((BLOCK_M, BLOCK_D), tl.float32)
        for start_n in range(0, NK, BLOCK_N):
            n = start_n + tl.arange(0, BLOCK_N)
            k_ptrs = K + batch_id * stride_kb + head_id * stride_kh + n[None, :] * stride_kn + cols[:, None] * stride_kd
            v_ptrs = V + batch_id * stride_vb + head_id * stride_vh + n[:, None] * stride_vn + cols[None, :] * stride_vd
            k = tl.load(k_ptrs, mask=(n[None, :] < NK) & (cols[:, None] < D), other=0.0)
            v = tl.load(v_ptrs, mask=(n[:, None] < NK) & (cols[None, :] < D), other=0.0)
            scores = tl.dot(q, k) * SCALE_LOG2
            scores = tl.where(n[None, :] < NK, scores, float("-inf"))
            m_ij = tl.maximum(m_i, tl.max(scores, axis=1))
            p = tl.exp2(scores - m_ij[:, None])
            alpha = tl.exp2(m_i - m_ij)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
            m_i = m_ij

        out = acc / l_i[:, None]
        out_ptrs = O + batch_id * stride_ob + head_id * stride_oh + rows[:, None] * stride_om + cols[None, :] * stride_od
        tl.store(out_ptrs, out, mask=(rows[:, None] < NQ) & (cols[None, :] < D))


def triton_runtime_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    scale: float | None = None,
) -> torch.Tensor:
    """Online-softmax flash attention for [B,H,N,D] Q/K/V on Triton CUDA/HIP."""
    if triton is None or tl is None:
        raise RuntimeError("Triton is not installed.")
    if not (q.is_cuda and k.is_cuda and v.is_cuda):
        raise RuntimeError("Triton attention requires a CUDA/HIP PyTorch device.")
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError("Triton attention requires Q/K/V in [B,H,N,D] layout.")
    if q.shape[0] != k.shape[0] or q.shape[0] != v.shape[0]:
        raise ValueError("Q/K/V batch sizes must match.")
    if q.shape[1] != k.shape[1] or q.shape[1] != v.shape[1]:
        raise ValueError("Triton attention requires matching Q/K/V head counts.")
    if k.shape[2] != v.shape[2] or q.shape[3] != k.shape[3] or q.shape[3] != v.shape[3]:
        raise ValueError("Q/K/V sequence and head dimensions are incompatible.")
    if q.dtype != k.dtype or q.dtype != v.dtype or not _dtype_supported(q.dtype):
        raise ValueError("Triton attention requires matching FP16/BF16 Q/K/V tensors.")
    if q.device != k.device or q.device != v.device:
        raise ValueError("Q/K/V tensors must be on the same device.")
    batch, heads, nq, head_dim = q.shape
    nk = k.shape[2]
    if head_dim > 256 or head_dim < 16:
        raise ValueError("Triton attention supports head widths from 16 through 256.")
    if nq < 1 or nk < 1:
        return torch.empty_like(q)
    # Keep the caller's Q/K/V storage and strides. Full contiguous copies can
    # cost hundreds of MiB for large Wan/FLUX sequences, so the kernel reads
    # strided tensors directly and allocates only the required output tensor.
    out = torch.empty_like(q)
    block_m, block_n, tile_workspace_bytes = attention_tile_shape(head_dim)
    block_d = triton.next_power_of_2(head_dim)
    scale_value = float(scale) if scale is not None else head_dim ** -0.5
    scale_log2 = scale_value * 1.4426950408889634
    num_warps = 8 if head_dim > 128 else 4
    _flash_attention_kernel[(triton.cdiv(nq, block_m), batch * heads)](
        q, k, v, out,
        *q.stride(), *k.stride(), *v.stride(), *out.stride(),
        nq, nk, head_dim, scale_log2, block_m, block_n, block_d,
        HEADS=heads,
        num_warps=num_warps,
        num_stages=3,
    )
    return out


def _head_dim(q: torch.Tensor, heads: int, skip_reshape: bool) -> int:
    if skip_reshape:
        if q.ndim != 4:
            raise ValueError("skip_reshape=True requires Q in [B,H,N,D] layout.")
        return int(q.shape[-1])
    if q.ndim != 3 or int(heads) < 1 or q.shape[-1] % int(heads):
        raise ValueError("Q inner dimension must be divisible by the number of heads.")
    return int(q.shape[-1] // int(heads))


def _to_heads(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
    heads: int, skip_reshape: bool, enable_gqa: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, int]:
    batch = int(q.shape[0])
    head_dim = _head_dim(q, heads, skip_reshape)
    if skip_reshape:
        qh = q
        kh = k
        vh = v
    else:
        if k.shape[-1] % head_dim or v.shape[-1] % head_dim:
            raise ValueError("K/V inner dimensions are not divisible by the head width.")
        qh = q.reshape(batch, q.shape[1], heads, head_dim).transpose(1, 2)
        kh = k.reshape(batch, k.shape[1], -1, head_dim).transpose(1, 2)
        vh = v.reshape(batch, v.shape[1], -1, head_dim).transpose(1, 2)
    if enable_gqa and kh.shape[1] != heads:
        if heads % int(kh.shape[1]) != 0 or kh.shape[1] != vh.shape[1]:
            raise ValueError("Grouped-query attention head counts are not evenly divisible.")
        repeat = heads // int(kh.shape[1])
        kh = kh.repeat_interleave(repeat, dim=1)
        vh = vh.repeat_interleave(repeat, dim=1)
    if kh.shape[1] != heads or vh.shape[1] != heads:
        raise ValueError("Triton attention requires K/V head counts to match Q after GQA expansion.")
    return qh, kh, vh, batch, head_dim


def build_attention_override(
    *,
    enable_triton: bool,
    enable_sageattention: bool,
    enable_width_range: bool,
    minimum_head_width: int,
    maximum_head_width: int,
    info: dict[str, Any] | None = None,
    previous_override=None,
):
    minimum, maximum = validate_width_range(minimum_head_width, maximum_head_width)
    if info is None:
        if __package__:
            from .gpu_ops import device_snapshot
        else:  # pragma: no cover - direct local test import
            from gpu_ops import device_snapshot
        info = device_snapshot()

    def override(base_attention, q, k, v, heads, mask=None, attn_precision=None,
                 skip_reshape=False, skip_output_reshape=False, **kwargs):
        def fallback():
            if callable(previous_override):
                return previous_override(
                    base_attention, q, k, v, heads, mask=mask,
                    attn_precision=attn_precision, skip_reshape=skip_reshape,
                    skip_output_reshape=skip_output_reshape, **kwargs
                )
            return base_attention(
                q, k, v, heads, mask=mask, attn_precision=attn_precision,
                skip_reshape=skip_reshape, skip_output_reshape=skip_output_reshape,
                **kwargs
            )

        try:
            head_dim = _head_dim(q, int(heads), bool(skip_reshape))
            safe_for_custom_kernel = (
                mask is None
                and kwargs.get("low_precision_attention", True) is not False
                and attn_precision is None
                and not bool(kwargs.get("is_causal", False))
                and float(kwargs.get("dropout_p", 0.0) or 0.0) == 0.0
                and bool(q.is_cuda)
            )
            if not safe_for_custom_kernel:
                return fallback()
            choice = select_attention_backend(
                info, head_dim=head_dim, dtype=q.dtype, mask_present=mask is not None,
                enable_sageattention=enable_sageattention, enable_triton=enable_triton,
                enable_width_range=enable_width_range,
                minimum_head_width=minimum, maximum_head_width=maximum,
            )
            if choice["backend"] == "sageattention":
                try:
                    comfy_attention = importlib.import_module("comfy.ldm.modules.attention")
                    sage = getattr(comfy_attention, "attention_sage", None)
                    if callable(sage) and getattr(comfy_attention, "SAGE_ATTENTION_IS_AVAILABLE", False):
                        return sage(
                            q, k, v, heads, mask=mask, attn_precision=attn_precision,
                            skip_reshape=skip_reshape, skip_output_reshape=skip_output_reshape,
                            **kwargs
                        )
                except Exception:
                    # If SageAttention is absent or incompatible, allow the
                    # independently enabled Triton path to attempt this call.
                    pass
                if not enable_triton:
                    return fallback()
                if not triton_runtime_available():
                    return fallback()

            if choice["backend"] == "triton" or (
                choice["backend"] == "sageattention" and enable_triton
            ):
                if kwargs.get("enable_gqa", False) and (
                    k.shape[1] != q.shape[1] if skip_reshape else
                    k.shape[-1] != q.shape[-1]
                ):
                    qh, kh, vh, _, _ = _to_heads(
                        q, k, v, int(heads), bool(skip_reshape), True
                    )
                else:
                    qh, kh, vh, _, _ = _to_heads(
                        q, k, v, int(heads), bool(skip_reshape), False
                    )
                out = triton_runtime_attention(qh, kh, vh, scale=kwargs.get("scale"))
                if skip_output_reshape:
                    return out
                sequence_length = q.shape[2] if skip_reshape else q.shape[1]
                return out.transpose(1, 2).reshape(q.shape[0], sequence_length, int(heads) * head_dim)
        except Exception:
            # Kernel installation, compilation, mask, layout and compiler errors
            # never abort a ComfyUI render; fall through to its original kernel.
            return fallback()
        return fallback()

    override.flash_attention_config = {
        "enable_triton": bool(enable_triton),
        "enable_sageattention": bool(enable_sageattention),
        "enable_width_range": bool(enable_width_range),
        "minimum_head_width": minimum,
        "maximum_head_width": maximum,
    }
    return override


def apply_attention_patch(
    model,
    *,
    enable_patch: bool,
    enable_triton: bool,
    enable_sageattention: bool,
    enable_width_range: bool,
    minimum_head_width: int,
    maximum_head_width: int,
) -> tuple[Any, str]:
    """Clone a ComfyUI MODEL and attach a per-model attention override."""
    if model is None or not callable(getattr(model, "clone", None)):
        raise TypeError("Connect a ComfyUI MODEL / ModelPatcher with a clone() method.")
    minimum, maximum = validate_width_range(minimum_head_width, maximum_head_width)
    clone = model.clone()
    if not enable_patch:
        return clone, "Flash attention patch disabled; returned an independent model clone."
    if not comfy_attention_override_supported():
        return (
            clone,
            "The installed ComfyUI core does not expose the per-model "
            "optimized_attention_override hook; returned an unmodified model clone. "
            "Native ComfyUI/PyTorch attention remains active.",
        )
    model_options = getattr(clone, "model_options", None)
    if not isinstance(model_options, dict):
        return (
            clone,
            "Flash attention patch not applied: this MODEL clone does not expose "
            "the ComfyUI model_options dictionary required by the model-scoped hook. "
            "Native ComfyUI attention remains unchanged.",
        )
    transformer_options = model_options.setdefault("transformer_options", {})
    if not isinstance(transformer_options, dict):
        return (
            clone,
            "Flash attention patch not applied: this MODEL exposes an incompatible "
            "transformer_options container. Native ComfyUI attention remains unchanged.",
        )
    previous = transformer_options.get("optimized_attention_override")
    info = None
    if __package__:
        from .gpu_ops import device_snapshot
    else:  # pragma: no cover - direct local test import
        from gpu_ops import device_snapshot
    info = device_snapshot()
    override = build_attention_override(
        enable_triton=bool(enable_triton),
        enable_sageattention=bool(enable_sageattention),
        enable_width_range=bool(enable_width_range),
        minimum_head_width=minimum,
        maximum_head_width=maximum,
        info=info,
        previous_override=previous,
    )
    transformer_options["optimized_attention_override"] = override
    requested = []
    if enable_sageattention:
        requested.append("SageAttention")
    if enable_triton:
        requested.append("Triton")
    if not requested:
        requested.append("ComfyUI/PyTorch fallback only")
    width_note = (
        f"head width {minimum}-{maximum}" if enable_width_range else "all head widths"
    )
    report = (
        f"Attached per-model attention patch to a cloned ModelPatcher. "
        f"Enabled: {', '.join(requested)}; width filter: {width_note}. "
        "SageAttention is NVIDIA CUDA SM80+ only; Triton is capability-gated for CUDA/HIP. "
        "Unsupported devices, masks, dtypes, dimensions or kernel failures fall back to the "
        "original ComfyUI attention function. No global ComfyUI functions were modified. "
        f"The Flash Triton path avoids full Q/K/V copies and uses <= {WORKSPACE_BUDGET_MIB} MiB "
        "of estimated per-program tile staging; model weights, required output tensors and "
        "third-party SageAttention internals are outside this node-owned workspace budget."
    )
    return clone, report
