# Flash Token Merging (ToMeSD) Design

## Goal

Add a workflow node that reduces redundant visual tokens in eligible diffusion-model self-attention during ComfyUI sampling, reducing attention work while retaining ComfyUI's normal sampler and model-management path.

## User-facing behavior

The `Flash Token Merging (ToMeSD)` node accepts a ComfyUI `MODEL` and returns a patched `MODEL` plus a report string. Its controls are:

- `ratio`: fraction of eligible spatial query tokens to merge, default 0.30, allowed range 0.00–0.75.
- `minimum_tokens`: only patch 2D feature maps at or above the configured sequence length, default 1024.
- `seed`: independent seed for the spatial matching partition, default 0.

A ratio of zero returns an independent clone without installing token-merging patches.

## Architecture

Use ComfyUI's public per-model ModelPatcher methods `set_model_attn1_patch` and `set_model_attn1_output_patch`. The first hook applies deterministic 2D bipartite soft matching to the self-attention query tensor; keys and values remain unchanged. The output hook restores the original spatial sequence length before the residual/MLP path continues. The patch is attached only to a cloned model.

The partition uses a local `torch.Generator`; it must not consume or reseed PyTorch's global RNG used by the sampler. A 2D feature map is eligible only when `extra_options["original_shape"]` is a four-dimensional shape and its height × width exactly matches the query sequence length. Video/5D layouts, packed sequences, mismatched shapes, and blocks below the threshold pass through unchanged.

## Compatibility and safety

- No new Python package dependency.
- No process-global monkey patches, global Torch flags, or sampler changes.
- Require the two public ComfyUI attention-patch methods; fail with an actionable error if absent.
- Keep existing node IDs and mappings unchanged; add exactly one node ID.
- Use PyTorch operations already available in the repository's tested CPU matrix.

## Quality and performance expectations

This is a training-free approximation. It reduces the number of query tokens for eligible self-attention calls, not every operation in the transformer. Keys/values and later residual/MLP paths retain their original sequence length. Actual render-time benefit depends on model architecture, resolution, device and attention kernel overhead; quality can decline as the merge ratio rises. The implementation must not promise a fixed speedup and must document the unsupported layouts.
