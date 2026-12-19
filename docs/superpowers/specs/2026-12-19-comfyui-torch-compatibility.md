# ComfyUI and PyTorch Compatibility Overhaul

**Date:** 2026-12-19  
**Status:** Approved implementation direction  
**Branch:** `feat/comfyui-torch-compat-overhaul-20261219`

## Objective

Harden every existing Flash node family against ComfyUI API drift and PyTorch backend/version differences, while improving throughput and memory behavior where the code can do so without changing output semantics or overriding ComfyUI's model-placement policy.

## Scope

- Preserve all current node IDs, display names, categories, input/output contracts, and default values.
- Centralize runtime feature detection and signature-aware adapters for:
  - `nodes.common_ksampler`
  - `ControlNetApplyAdvanced.apply_controlnet`
  - VAE `encode_tiled` / `decode_tiled` with optional temporal arguments
  - sampler/scheduler registries
  - ComfyUI `ProgressBar`
  - ComfyUI model-management memory/device helpers
- Use package-aware imports instead of broad `ImportError` fallbacks that can mask errors inside a dependency.
- Keep optional accelerator packages optional. Use only a kernel that passes device, dtype, shape, mask, and runtime checks; fall back to the original ComfyUI/PyTorch path on incompatibility or execution failure.
- Improve video-window accumulation and tiled image processing only where behavior-preserving and covered by regression tests.
- Expand tests and CI across a declared Python/PyTorch compatibility matrix.
- Document support boundaries and troubleshooting.

## Compatibility policy

The code must not pin or install PyTorch into a user's ComfyUI environment. ComfyUI owns its Torch build, CUDA/ROCm runtime, model placement, and precision policy.

The package will support Python 3.10+ at the project layer. Current ComfyUI installations have their own narrower requirements; integration support is determined by feature detection rather than a claimed universal version guarantee. The CI matrix will cover the oldest selected Torch baseline and current stable Torch (2.16.0 as verified on 2026-12-19). Untested historical versions and vendor-specific Torch forks remain best-effort.

No arbitrary global changes to TF32, autocast, thread counts, SDPA switches, allocator settings, or model offload are permitted.

## Design

### Compatibility module

Add `comfy_compat.py` with small pure/runtime helpers:
- import the active ComfyUI root `nodes` module safely;
- inspect callable signatures and pass only supported keyword arguments;
- expose sampler/scheduler choices with safe defaults;
- invoke the native common sampler without changing seed, step, CFG, conditioning, latent, or denoise semantics;
- apply ControlNet through the available node mapping and preserve optional VAE arguments when supported;
- invoke tiled VAE methods only when the required tile parameters are supported, otherwise use ordinary VAE encode/decode;
- provide a no-op progress bar when ComfyUI's progress helper is absent;
- query ComfyUI memory-management APIs with optional-parameter adaptation and safe PyTorch fallback;
- expose Torch version/backend capability information without importing optional kernels eagerly.

### Node integration

- `advanced_nodes.py`: route sampler, ControlNet, and tiled VAE through the compatibility module; use it for image and video paths; avoid direct global `nodes` import assumptions.
- `hardware_ops.py` and `gpu_ops.py`: harden backend probes against absent/raising backend APIs and report exact runtime capability state.
- `dlss5_nodes.py`: use the optional progress-bar adapter; maintain the existing stream/frame processing path.
- `attention_patch.py`: preserve per-model-only override behavior; gate the override to the ComfyUI extension point when it is present and retain original attention as the fallback.
- `nodes.py` and `__init__.py`: choose package-relative or direct imports based on `__package__`, rather than treating every ImportError as a reason to retry another import path.
- Other node families: preserve public node contracts and test tensor edge cases across the selected Torch matrix.

### Performance safety

- Keep FP32 overlap accumulators where numerical stability is required.
- Do not use global `torch.inference_mode()` or `torch.compile()` around ComfyUI model calls.
- Do not clear allocator caches automatically.
- Optimize only package-owned tensor operations; use fast paths only when input shape, device, and dtype prove them safe.
- Retain the native ComfyUI sampler and VAE as primary execution paths.

## Acceptance criteria

1. Every existing registered node ID remains present and maps to the same node class behavior.
2. Current and legacy-style mocked ComfyUI signatures are covered by adapter tests.
3. Missing optional ComfyUI APIs produce explicit, actionable errors or safe fallbacks—never silent partial behavior.
4. Optional accelerator import/dispatch failures fall back to original ComfyUI attention.
5. Device probing works when CUDA, MPS, or vendor-specific backends are missing or raise exceptions.
6. Full test suite passes on each declared CI matrix combination, with no tests silently skipped.
7. Ruff (if installed/configured in CI) reports no import/order or syntax regressions.
8. README documents tested matrix, fallback behavior, and the fact that "all versions" cannot be guaranteed for unknown forks or untested releases.

## Out of scope

- Reimplementing ComfyUI's sampler, model loader, VAE, device manager, or UI.
- Modifying bundled native DLL/EXE binaries or vendor runtime files.
- Installing/upgrading Torch, CUDA, ROCm, Triton, SageAttention, or xFormers automatically.
- Claiming performance gains without benchmark evidence.
