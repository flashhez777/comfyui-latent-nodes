# Flash Token Merging Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a deterministic ToMe-style ComfyUI model-patch node that shortens eligible spatial self-attention query sequences during rendering.

**Architecture:** Implement the bipartite matching and inverse-unmerge helpers in `token_merging.py`; attach them through ComfyUI's cloned ModelPatcher attention patch hooks. Register one legacy node-mapping entry and document its supported shapes and quality tradeoff.

**Tech Stack:** Python 3.10+, PyTorch, ComfyUI ModelPatcher hooks, pytest.

**Spec:** `docs/superpowers/specs/2026-12-19-flash-token-merging.md`

## Global Constraints

- No new runtime package dependencies.
- No process-global attention or RNG mutation.
- Patch only cloned ComfyUI MODEL objects.
- Only apply to 4D spatial metadata with exact query-token/grid agreement.
- Leave video, packed, mismatched and below-threshold sequences unchanged.
- Preserve all existing node IDs; add exactly `FlashTokenMergingModel`.

## Review Focus

- Non-divisible spatial dimensions and stride-grid edges — test in the matching/unmerge task.
- Zero vectors in similarity metrics — test that restored tensors remain finite.
- Unsupported 5D or packed sequence metadata — test identity pass-through.
- ModelPatcher clones and missing public patch hooks — test clone isolation and clear failure.
- RNG reproducibility and interaction with sampler RNG — test same-seed equality and unchanged global RNG state.

---

### Task 1: Matching and reversible unmerge helpers

**Files:**
- Create: `token_merging.py`
- Test: `tests/test_token_merging.py`

**Steps:**
- [x] Add failing tests for exact sequence reduction, restoration, deterministic partitioning, unsupported shapes, and patcher behavior.
- [ ] Implement seeded 2D bipartite matching and inverse unmerge.
- [ ] Run focused tests and refine until green.

### Task 2: ComfyUI model-patch node and registration

**Files:**
- Modify: `token_merging.py`
- Modify: `nodes.py`
- Modify: `tests/test_nodes.py`

**Steps:**
- [ ] Add `FlashTokenMergingModel` with ratio, minimum-token and seed controls.
- [ ] Attach the attention and output hooks to a cloned model only.
- [ ] Register the single new node and run node-contract tests.

### Task 3: Documentation and full verification

**Files:**
- Modify: `README.md`
- Verify: `.github/workflows/tests.yml`

**Steps:**
- [ ] Document node placement, settings, supported shape constraints and quality tradeoff.
- [ ] Run the complete pytest suite across all six configured Python/PyTorch combinations.
- [ ] Review the final diff and report GPU/ComfyUI runtime validation limits.
