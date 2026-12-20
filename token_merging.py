"""Deterministic, model-local ToMe-style spatial token merging for ComfyUI."""

from __future__ import annotations

import contextvars
import math
from typing import Callable, Optional

if __package__:
    from .execution_seed import fresh_execution_seed
else:  # pragma: no cover - direct local test import
    from execution_seed import fresh_execution_seed

import torch


MergeFunction = Callable[[torch.Tensor], torch.Tensor]


def do_nothing(x: torch.Tensor, mode: Optional[str] = None) -> torch.Tensor:
    """Identity merge/unmerge function used for ineligible transformer blocks."""
    return x


def _gather(input_tensor: torch.Tensor, dim: int, index: torch.Tensor) -> torch.Tensor:
    """Gather with the singleton-index workaround required by some MPS versions."""
    if input_tensor.device.type == "mps" and input_tensor.shape[-1] == 1:
        gather_dim = dim - 1 if dim < 0 else dim
        return torch.gather(
            input_tensor.unsqueeze(-1), gather_dim, index.unsqueeze(-1)
        ).squeeze(-1)
    return torch.gather(input_tensor, dim, index)


def _randint_with_local_seed(
    high: int,
    shape: tuple[int, ...],
    device: torch.device,
    seed: int,
) -> torch.Tensor:
    """Generate an independent random partition without changing PyTorch global RNG state."""
    try:
        generator = torch.Generator(device=device)
        generator.manual_seed(seed)
        return torch.randint(high, size=shape, device=device, generator=generator)
    except (RuntimeError, TypeError, NotImplementedError):
        # Keep unsupported accelerator generators working via a small CPU index buffer.
        generator = torch.Generator(device="cpu")
        generator.manual_seed(seed)
        return torch.randint(high, size=shape, device="cpu", generator=generator).to(device)




def _best_matches(
    source_metric: torch.Tensor,
    destination_metric: torch.Tensor,
    *,
    max_score_elements: int = 4_000_000,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Find each source's best destination without allocating a full similarity matrix.

    The element budget includes the batch dimension. Chunking preserves the exact
    per-source argmax while bounding the temporary score tensor for large latents.
    """
    if (
        source_metric.ndim != 3 or destination_metric.ndim != 3
        or source_metric.shape[0] != destination_metric.shape[0]
        or source_metric.shape[-1] != destination_metric.shape[-1]
        or source_metric.shape[1] < 1 or destination_metric.shape[1] < 1
    ):
        raise ValueError("Source and destination metrics must have compatible [B,N,C] shapes.")
    max_score_elements = int(max_score_elements)
    if max_score_elements < 1:
        raise ValueError("max_score_elements must be at least 1.")

    batch, source_count, _ = source_metric.shape
    destination_count = int(destination_metric.shape[1])
    chunk_size = max(
        1,
        min(
            source_count,
            max_score_elements // max(1, batch * destination_count),
        ),
    )
    best_values = []
    best_indices = []
    destination_transposed = destination_metric.transpose(-1, -2)
    for start in range(0, source_count, chunk_size):
        scores = source_metric[:, start:start + chunk_size] @ destination_transposed
        values, indices = scores.max(dim=-1)
        best_values.append(values)
        best_indices.append(indices)

    return torch.cat(best_values, dim=1), torch.cat(best_indices, dim=1)


def bipartite_soft_matching_random2d(
    metric: torch.Tensor,
    width: int,
    height: int,
    stride_x: int,
    stride_y: int,
    tokens_to_merge: int,
    *,
    seed: int = 0,
) -> tuple[MergeFunction, MergeFunction]:
    """Build 2D bipartite soft-merging functions for [batch, tokens, channels].

    One destination token is selected in each stride-sized spatial cell. Source
    tokens are matched to their most similar destination; the requested number
    of sources are merged by mean. The paired unmerge restores the original
    sequence length before the transformer residual/MLP path continues.
    """
    if metric.ndim != 3:
        raise ValueError("Token merging expects a [batch, tokens, channels] tensor.")

    batch, token_count, _ = metric.shape
    width, height = int(width), int(height)
    stride_x, stride_y = int(stride_x), int(stride_y)
    merge_count = int(tokens_to_merge)

    if width < 2 or height < 2 or stride_x < 1 or stride_y < 1:
        return do_nothing, do_nothing
    if width * height != token_count:
        return do_nothing, do_nothing

    height_regions = height // stride_y
    width_regions = width // stride_x
    if height_regions < 1 or width_regions < 1:
        return do_nothing, do_nothing

    destination_count = height_regions * width_regions
    source_count = token_count - destination_count
    merge_count = min(max(0, merge_count), source_count)
    if merge_count == 0:
        return do_nothing, do_nothing

    with torch.no_grad():
        random_indices = _randint_with_local_seed(
            stride_x * stride_y,
            (height_regions, width_regions, 1),
            metric.device,
            int(seed),
        )

        # Assign one destination per spatial cell and mark all other positions
        # as sources. Pad right/bottom edges when dimensions are not divisible.
        index_view = torch.zeros(
            height_regions, width_regions, stride_y * stride_x,
            device=metric.device, dtype=torch.int64,
        )
        index_view.scatter_(
            dim=2,
            index=random_indices,
            src=-torch.ones_like(random_indices),
        )
        index_view = (
            index_view.view(height_regions, width_regions, stride_y, stride_x)
            .transpose(1, 2)
            .reshape(height_regions * stride_y, width_regions * stride_x)
        )

        if index_view.shape[0] < height or index_view.shape[1] < width:
            index_buffer = torch.zeros(height, width, device=metric.device, dtype=torch.int64)
            index_buffer[:index_view.shape[0], :index_view.shape[1]] = index_view
        else:
            index_buffer = index_view

        ordered_indices = index_buffer.reshape(1, -1, 1).argsort(dim=1)
        destination_indices = ordered_indices[:, :destination_count, :]
        source_indices = ordered_indices[:, destination_count:, :]

        def split(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            current_batch, _, current_channels = x.shape
            source = _gather(
                x, dim=1,
                index=source_indices.expand(current_batch, source_count, current_channels),
            )
            destination = _gather(
                x, dim=1,
                index=destination_indices.expand(
                    current_batch, destination_count, current_channels
                ),
            )
            return source, destination

        normalized_metric = torch.nn.functional.normalize(
            metric, p=2.0, dim=-1, eps=1e-6,
        )
        source_metric, destination_metric = split(normalized_metric)
        best_similarity, best_destination = _best_matches(
            source_metric, destination_metric,
        )
        edge_order = best_similarity.argsort(dim=-1, descending=True).unsqueeze(-1)
        unmerged_indices = edge_order[..., merge_count:, :]
        merged_source_indices = edge_order[..., :merge_count, :]
        merged_destination_indices = _gather(
            best_destination.unsqueeze(-1), dim=-2, index=merged_source_indices,
        )

    def merge(x: torch.Tensor, mode: str = "mean") -> torch.Tensor:
        if x.ndim != 3 or x.shape[1] != token_count or x.shape[0] != batch:
            raise ValueError("The token-merge function received an incompatible tensor shape.")
        source, destination = split(x)
        current_batch, _, current_channels = source.shape
        unmerged = _gather(
            source, dim=-2,
            index=unmerged_indices.expand(
                current_batch, source_count - merge_count, current_channels
            ),
        )
        merged_sources = _gather(
            source, dim=-2,
            index=merged_source_indices.expand(
                current_batch, merge_count, current_channels
            ),
        )
        merged_destinations = merged_destination_indices.expand(
            current_batch, merge_count, current_channels
        )
        destination = destination.scatter_reduce(
            -2, merged_destinations, merged_sources, reduce=mode,
        )
        return torch.cat((unmerged, destination), dim=1)

    def unmerge(x: torch.Tensor) -> torch.Tensor:
        expected_tokens = token_count - merge_count
        if x.ndim != 3 or x.shape[1] != expected_tokens or x.shape[0] != batch:
            raise ValueError("The token-unmerge function received an incompatible tensor shape.")
        unmerged_length = unmerged_indices.shape[1]
        unmerged, destination = x[..., :unmerged_length, :], x[..., unmerged_length:, :]
        current_channels = unmerged.shape[-1]

        restored_sources = _gather(
            destination, dim=-2,
            index=merged_destination_indices.expand(batch, merge_count, current_channels),
        )
        output = torch.zeros(
            batch, token_count, current_channels,
            device=x.device, dtype=x.dtype,
        )
        output.scatter_(
            dim=-2,
            index=destination_indices.expand(batch, destination_count, current_channels),
            src=destination,
        )
        original_source_indices = source_indices.expand(batch, source_count, 1)
        output.scatter_(
            dim=-2,
            index=_gather(original_source_indices, dim=1, index=unmerged_indices).expand(
                batch, unmerged_length, current_channels
            ),
            src=unmerged,
        )
        output.scatter_(
            dim=-2,
            index=_gather(original_source_indices, dim=1, index=merged_source_indices).expand(
                batch, merge_count, current_channels
            ),
            src=restored_sources,
        )
        return output

    return merge, unmerge


def get_token_merge_functions(
    metric: torch.Tensor,
    ratio: float,
    original_shape,
    *,
    minimum_tokens: int = 1024,
    seed: int = 0,
) -> tuple[MergeFunction, MergeFunction]:
    """Return ToMe merge/unmerge functions only for eligible 2D image features."""
    if metric.ndim != 3 or not math.isfinite(float(ratio)) or ratio <= 0.0:
        return do_nothing, do_nothing
    if original_shape is None:
        return do_nothing, do_nothing
    try:
        if len(original_shape) != 4:
            return do_nothing, do_nothing
        height, width = int(original_shape[-2]), int(original_shape[-1])
    except (TypeError, ValueError, IndexError):
        return do_nothing, do_nothing

    token_count = int(metric.shape[1])
    if (
        height < 2 or width < 2 or height * width != token_count
        or token_count < int(minimum_tokens)
    ):
        return do_nothing, do_nothing

    merge_count = int(token_count * float(ratio))
    if merge_count < 1:
        return do_nothing, do_nothing
    return bipartite_soft_matching_random2d(
        metric, width, height, 2, 2, merge_count, seed=int(seed),
    )


def apply_token_merging(
    model,
    *,
    ratio: float = 0.3,
    minimum_tokens: int = 1024,
    seed: int = 0,
) -> tuple[object, str]:
    """Clone a ComfyUI MODEL and attach opt-in ToMe patches to self-attention."""
    try:
        ratio = float(ratio)
        minimum_tokens = int(minimum_tokens)
        seed = int(seed)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("ratio, minimum_tokens and seed must be numeric values.") from exc

    if not math.isfinite(ratio) or not 0.0 <= ratio <= 0.75:
        raise ValueError("ratio must be finite and between 0.0 and 0.75.")
    if minimum_tokens < 1:
        raise ValueError("minimum_tokens must be at least 1.")
    if seed < 0 or seed > 9223372036854775807:
        raise ValueError("seed must be between 0 and 9223372036854775807.")
    if model is None or not callable(getattr(model, "clone", None)):
        raise TypeError("Connect a ComfyUI MODEL / ModelPatcher with a clone() method.")

    patched_model = model.clone()
    if ratio == 0.0:
        return patched_model, "Flash Token Merging disabled (ratio=0); returned an independent model clone."

    set_attn_patch = getattr(patched_model, "set_model_attn1_patch", None)
    set_output_patch = getattr(patched_model, "set_model_attn1_output_patch", None)
    if not callable(set_attn_patch) or not callable(set_output_patch):
        return (
            patched_model,
            "Flash Token Merging not applied: this model patcher does not expose the "
            "required self-attention patch hooks. The cloned model retains native model "
            "behavior and ComfyUI attention unchanged.",
        )

    unmerge_context: contextvars.ContextVar[MergeFunction] = contextvars.ContextVar(
        f"flash_token_merge_unmerge_{id(patched_model)}", default=do_nothing,
    )

    def attn1_patch(q, k, v, extra_options):
        original_shape = (
            extra_options.get("original_shape")
            if isinstance(extra_options, dict) else None
        )
        merge, unmerge = get_token_merge_functions(
            q, ratio, original_shape,
            minimum_tokens=minimum_tokens, seed=seed,
        )
        unmerge_context.set(unmerge)
        return merge(q), k, v

    def attn1_output_patch(output, extra_options):
        return unmerge_context.get()(output)

    set_attn_patch(attn1_patch)
    set_output_patch(attn1_output_patch)

    report = (
        "Flash Token Merging enabled: deterministic 2D bipartite soft matching on self-attention "
        f"queries; ratio={ratio:.0%}; minimum_tokens={minimum_tokens}; seed={seed}. "
        "Eligible query sequences are shortened before attention and restored to their original "
        "spatial length afterward. Non-2D, packed, video, mismatched and below-threshold blocks "
        "are passed through unchanged. Higher ratios can reduce detail or prompt fidelity."
    )
    return patched_model, report


class FlashTokenMergingModel:
    """Attach deterministic ToMe-style token merging to a cloned ComfyUI MODEL."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "ratio": ("FLOAT", {
                    "default": 0.3, "min": 0.0, "max": 0.75, "step": 0.01,
                    "tooltip": "Fraction of spatial self-attention query tokens to merge. Higher values trade image fidelity for speed.",
                }),
                "minimum_tokens": ("INT", {
                    "default": 1024, "min": 64, "max": 262144, "step": 64,
                    "tooltip": "Only merge eligible 2D feature maps at or above this token count.",
                }),
            }
        }

    RETURN_TYPES = ("MODEL", "STRING")
    RETURN_NAMES = ("model", "token_merge_report")
    FUNCTION = "patch"
    CATEGORY = "Flash/Performance/Token Reduction"
    DESCRIPTION = (
        "Clone a ComfyUI model and reduce eligible 2D self-attention query tokens using "
        "per-execution randomized ToMe-style merging. Its partition seed is generated "
        "internally for API compatibility. Connect the MODEL output to the sampler. "
        "Video and non-spatial sequence layouts are left unchanged."
    )

    def patch(self, model, ratio=0.3, minimum_tokens=1024):
        # The ComfyUI API input schema no longer exposes a model seed widget.
        # Keep the merge partition deterministic within this execution using an
        # automatically generated, signed-64-bit-compatible seed.
        seed = fresh_execution_seed(maximum=0x7FFFFFFFFFFFFFFF)
        patched, report = apply_token_merging(
            model, ratio=ratio, minimum_tokens=minimum_tokens, seed=seed,
        )
        return patched, report


NODE_CLASS_MAPPINGS = {
    "FlashTokenMergingModel": FlashTokenMergingModel,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "FlashTokenMergingModel": "Flash Token Merging (ToMeSD)",
}
