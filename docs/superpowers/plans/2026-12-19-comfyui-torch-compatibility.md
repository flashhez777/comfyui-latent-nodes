# Implementation Plan: ComfyUI and PyTorch Compatibility Overhaul

This plan is based on the approved design in `docs/superpowers/specs/2026-12-19-comfyui-torch-compatibility.md`.

## Repository map

- `comfy_compat.py` — new runtime adapter boundary for ComfyUI APIs and optional Torch features.
- `nodes.py`, `__init__.py` — package-safe module imports and stable registration.
- `advanced_nodes.py` — image/video inference entry points using native sampler, ControlNet, and tiled VAE adapters.
- `hardware_ops.py`, `gpu_ops.py` — defensive backend detection, Comfy memory calls, and Torch capability reports.
- `dlss5_nodes.py` — progress reporting without a hard dependency on ComfyUI progress APIs.
- `attention_patch.py` — capability-gated per-model extension-point patch and safe fallback.
- `tests/test_comfy_compat.py`, relevant existing test files — signature variants and regression coverage.
- `.github/workflows/tests.yml` — Python/Torch CPU test matrix while retaining FFmpeg/FFprobe checks.
- `README.md` — tested support range, compatibility design, and performance safety notes.

## Tasks

### 1. Add compatibility adapter tests (RED)
- Test missing `nodes` module and missing sampler node.
- Test current and legacy `common_ksampler` signatures, including optional sampler arguments.
- Test ControlNet with and without optional `vae` and `extra_concat`.
- Test 2D VAE tiled signatures and signatures without temporal tile parameters.
- Test fallback to ordinary encode/decode when tiled methods or required args are unavailable.
- Test missing ComfyUI ProgressBar.
- Run the focused new tests and capture the expected failures.

### 2. Implement `comfy_compat.py` (GREEN)
- Add safe Comfy module resolution.
- Add inspect-based keyword filtering with safe handling for callables without inspectable signatures.
- Add sampler/scheduler discovery.
- Add KSampler and ControlNet invocation wrappers.
- Add VAE tiled-call wrappers with regular VAE fallback.
- Add a no-op progress bar and adaptive memory-management calls.
- Run focused tests and the existing sampler-related tests.

### 3. Integrate every Comfy-facing node family
- Update image and video sampler paths in `advanced_nodes.py`.
- Update Comfy memory probing in `hardware_ops.py`.
- Update progress reporting in `dlss5_nodes.py`.
- Verify attention extension-point support and retain original Comfy attention fallback.
- Replace broad import retry blocks in registration modules with explicit package-context branches.
- Add regressions for missing backend APIs and unusual torch builds.

### 4. Harden package-owned tensor paths
- Audit latent resizing/noise-mask handling, optical flow, temporal reconstruction, tile split/merge, DLSS bridge conversion, and video-window blending.
- Change only demonstrated compatibility or performance defects.
- Preserve dtype, device, metadata, mask shape, and numerical behavior.
- Add regression tests before each behavioral change.

### 5. Expand continuous integration
- Keep the CPU-only matrix deterministic and independent of CUDA hardware.
- Test Python 3.10 with the selected minimum Torch baseline.
- Test Python 3.11/3.12 with the minimum/current Torch builds.
- Test Python 3.13/3.14 with current stable Torch where wheels are published.
- Preserve FFmpeg and FFprobe installation and all existing tests.

### 6. Documentation and final verification
- Document adapters, fallback behavior, actual CI matrix, and unsupported/unverified cases.
- Run the full suite and lint in each available environment.
- Inspect the final diff and confirm node IDs/input/output contracts are unchanged.
- Create a PR with CI evidence; do not merge without the user's integration choice.

## Verification command

```bash
python -m pytest -q
```

CI is the source of truth for the declared Python/Torch matrix because the local execution container cannot directly clone the GitHub repository.
