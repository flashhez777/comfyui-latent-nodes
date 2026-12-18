# Flash ComfyUI Latent & Neural Rendering Nodes

A ComfyUI custom-node suite for latent manipulation, model-guided neural-render workflows, NVIDIA DLSS Neural Rendering bridge support, device-aware memory planning, and video reconstruction. It uses ComfyUI's own model-management and sampling APIs for the portable model path.

## Important: NVIDIA DLSS 5 is not a universal GPU feature

NVIDIA lists DLSS 5 3D-Guided Neural Rendering for GeForce RTX 50 Series GPUs (and supported GeForce NOW rigs). It is not supported on AMD, Intel, older RTX generations, or arbitrary GPUs. NVIDIA describes DLSS 5 as a final neural-rendering stage that uses scene/frame data such as depth and motion, with developer-controlled structure/tone and masking. A ComfyUI image graph cannot recreate the engine-authored geometry, materials, exposure and other game integration data from a rendered RGB frame alone.

This project therefore exposes two separate inference paths:

- **NVIDIA DLSS-NR bridge:** calls a locally installed, x64 Windows VapourSynth wrapper that exposes `vs.core.dlssnr.Enhance` and loads the user's own `nvngx_dlssnr.dll`. The bridge is optional, requires compatible RTX 50 hardware, a supported driver/runtime, and matching wrapper dependencies. The runtime is not downloaded, patched or redistributed by this repository.
- **ComfyUI model backend:** runs a real connected ComfyUI `MODEL` through ComfyUI's own VAE and `common_ksampler` APIs. It relies on whichever accelerator backend and model are supported by the installed ComfyUI/PyTorch build (for example NVIDIA CUDA, AMD ROCm, Intel XPU, other registered backends, or CPU). This is a separate neural-image/video workflow, not NVIDIA DLSS 5.

The auto node selects the NVIDIA path only after its hardware, OS, file, hash (when configured), and VapourSynth plugin checks pass. Otherwise it uses the connected ComfyUI model. It does not silently pretend the fallback is DLSS.

## Node groups

### Latent processing

| Node | Purpose |
| --- | --- |
| **Flash Latent Scale** | Adjust latent amplitude while preserving metadata. |
| **Flash Latent Resize** | Resize 4D image or 5D video latents and attached noise masks. |
| **Flash Latent Blend** | Blend two latents after compatible shape and batch alignment. |
| **Flash Latent Masked Blend** | Blend latents with an image or video mask. |
| **Flash Latent Noise** | Add seeded Gaussian or uniform noise without changing global RNG state. |
| **Flash Latent Normalize** | Normalize RMS per sample or channel. |
| **Flash Latent Sharpen** | Apply latent-space unsharp masking. |
| **Flash Latent Statistics** | Return min, max, mean, population standard deviation and RMS. |

### Neural rendering and scene guidance

| Node | Purpose |
| --- | --- |
| **Flash Neural Render Prep (DLSS-style)** | Align a rendered frame with optional depth, normals, albedo, motion vectors and region mask; optionally reduce the model input dimensions. |
| **Flash Neural Render Composite** | Restore a generated image to source dimensions, apply a region mask, blend the model output and reintroduce original high-frequency detail. |
| **Flash Temporal Stabilize** | Causally reduce frame-to-frame flicker, optionally using backward motion vectors. |

### GPU-aware inference and NVIDIA bridge

| Node | Purpose |
| --- | --- |
| **Flash Auto VRAM Manager** | Inspect ComfyUI's selected device and available memory; recommend tile, overlap, micro-batch, video-window and visual latent-token budgets. |
| **Flash ComfyUI Model Neural Render** | Run a connected ComfyUI model through VAE encode, native KSampler and VAE decode, with batch limiting and optional tiled VAE. |
| **Flash Neural Render (Auto GPU Backend)** | Use the configured NVIDIA bridge only when preflight passes; otherwise use the connected ComfyUI model. |
| **Flash DLSS-NR Runtime Status** | Check the local NVIDIA bridge configuration, x64 binaries, optional runtime hash and plugin load. |
| **Flash NVIDIA DLSS Neural Rendering** | Strict NVIDIA-only entry point for the user's local `nvngx_dlssnr.dll` wrapper. |
| **Flash Video Diffusion Sampler** | Run a connected video-capable model on 5D latents in a full sequence or overlapping temporal windows. |
| **Flash Temporal Video Reconstruction** | Reproject previous-frame history with backward motion, reject depth mismatches and reset at scene cuts. |

### Tiled image processing

| Node | Purpose |
| --- | --- |
| **Flash Render Tile Split** | Divide images into overlapping, edge-padded tiles that can be sent through an image model in smaller batches. |
| **Flash Render Tile Merge** | Feather and merge processed tiles; supports uniform-resolution upscaling. |

There are 20 registered nodes in total. The original latent and first neural-render nodes remain available.

## Real NVIDIA DLSS-NR setup

The NVIDIA bridge is optional. This repository does not ship `nvngx_dlssnr.dll`, `vsdlssnr.dll`, VapourSynth, an NVIDIA SDK, or an installer that fetches proprietary runtime files.

A user-supplied runtime config must point to a compatible VapourSynth Python, wrapper and NVIDIA runtime:

~~~json
{
  "python": "C:/path/to/vapourkit/python.exe",
  "nr_plugin": "C:/path/to/runtime/vsdlssnr.dll",
  "nr_runtime": "C:/path/to/runtime/nvngx_dlssnr.dll",
  "nvidia_dlssnr_sha256": "YOUR_VERIFIED_SHA256",
  "temp_dir": "C:/path/to/fast-temp",
  "timeout_seconds": 1800
}
~~~

Set `FLASH_DLSSNR_CONFIG` to that file, or enter its path in the NVIDIA/Auto node's `runtime_config` input. The discovery code also checks common `ComfyUI-DLSS5/runtime/config.json` locations.

The configured wrapper must expose `vs.core.dlssnr.Enhance` and accept the supported style, depth, motion and structure arguments without an undocumented caller-check bypass. The preflight checks Windows x64, NVIDIA RTX 50 hardware, the local x64 PE files, an optional configured SHA-256, and the VapourSynth plugin load. A passing preflight is not proof of a successful GPU inference pass; actual inference is performed only when an image is queued.

Do not download a DLL from a file-sharing site, DLL archive, game-mod mirror or an unverified repository. Confirm your source, version and license rights before installing any proprietary runtime. The node does not alter DLL bytes, disable runtime checks, or redistribute NVIDIA binaries. If the third-party wrapper you have requires an undocumented compatibility bypass, this strict bridge intentionally does not enable it.

Useful external reference for one experimental bridge implementation and its runtime provenance: [HECer/ComfyUI-DLSS5](https://github.com/HECer/ComfyUI-DLSS5). It is an independent project, not a dependency, endorsement or NVIDIA SDK. Review its current source, runtime requirements and licenses separately.

## Portable ComfyUI model backend

For GPUs that cannot use DLSS 5, use **Flash ComfyUI Model Neural Render** or **Flash Neural Render (Auto GPU Backend)**:

1. Connect the input `IMAGE`.
2. Connect a compatible `MODEL`, `VAE`, positive `CONDITIONING` and negative `CONDITIONING`.
3. Connect a `CONTROL_NET` and its matching `control_image` (for example a depth map) when the selected ControlNet expects it.
4. Choose seed, steps, CFG, sampler, scheduler and denoise strength.
5. Set `vae_tiling` to Auto, Enabled or Disabled.

The node uses the installed ComfyUI `common_ksampler` and ComfyUI VAE APIs. ComfyUI remains responsible for model placement, supported precision, memory offload and the actual accelerator. The optional ControlNet path passes its control image into ComfyUI's ControlNet application API; merely connecting a depth IMAGE without a compatible ControlNet does not make the diffusion model depth-aware by itself.

The automatic backend does not create a model for you. It requires a real connected ComfyUI model and conditioning when the NVIDIA bridge is not selected. This is general ComfyUI model inference, not NVIDIA DLSS.

## Automatic VRAM management

**Flash Auto VRAM Manager** reports the active ComfyUI device, detected vendor, available/total memory (when queryable), estimated usable budget and conservative recommendations for tile size, overlap, batch size, video window and visual latent-token count.

The model-inference path uses the VRAM recommendations to:

- reduce image micro-batch size before invoking KSampler;
- use tiled VAE encode/decode when selected and supported by the connected VAE;
- keep memory planning advisory and let ComfyUI manage model offload;
- report the selected tile dimensions, overlap and detected device.

The manager separately computes the visual-token estimate and outputs recommended dimensions/frame count. The planner subtracts a configurable safety margin and memory reserve. Its estimate cannot know every model's activation size, allocator fragmentation, custom nodes, adapters, ControlNet weights or runtime copies. It is not a hard VRAM reservation or a guarantee against out-of-memory errors. When the connected VAE does not provide tiled methods, the node falls back to its standard encode/decode methods and reports that fact.

### Visual latent-token limiter

The manager adds a configurable `max_visual_tokens` budget (default 262,144; set to `0` to disable), plus `vae_scale` and `latent_patch_size` inputs. It estimates visual tokens as `ceil(width / (vae_scale * latent_patch_size)) * ceil(height / (vae_scale * latent_patch_size)) * frames`. The patch size is model-specific: use the value documented by the connected model, or `1` for a conservative unpatched latent-grid estimate.

`Preserve resolution` reduces the frame count first, and only reduces spatial resolution when a single frame exceeds the budget. `Preserve frames` keeps the requested frame count and scales spatial dimensions to fit; when the budget is smaller than the frame count, it also reduces frames because at least one token per frame is required. The node appends requested/recommended token counts and recommended width, height and frame count after the original five output sockets. Existing socket positions are preserved.

The limiter is an estimator and recommendation stage, not a model tokenizer, hard attention mask or automatic image/video resizer. Connect its recommended width/height/frame outputs to downstream resizing or frame-selection nodes to enforce the recommendation. Actual transformer tokenization, memory use and context limits depend on model architecture.

## Depth-guided processing

The first neural-render prep node accepts a source frame and optional depth, RGB normals, albedo, two-channel motion vectors and edit-region mask. It aligns guide shapes and batches and can reduce the input scale before a model pass. These are image guides, not learned ControlNet conditioning.

For a real model-conditioned pass, connect the appropriate ControlNet / adapter or other conditioning node and use its supported depth or normal input. A ControlNet model trained for a different map convention may interpret the guide incorrectly. Confirm expected channel order, depth polarity, normalization and image dimensions for the selected model.

The NVIDIA wrapper path converts depth/motion into the format expected by its VapourSynth bridge. It does not reconstruct missing game-engine geometry or material buffers from RGB.

## Temporal video reconstruction

1. Produce a frame batch using a video-capable ComfyUI model, or use **Flash Video Diffusion Sampler** with a compatible 5D video latent and video-aware conditioning.
2. Supply backward motion vectors (current pixel to its previous-frame sample location) to **Flash Temporal Video Reconstruction**. Supported encodings are pixel displacement and 0.5-centered normalized vectors.
3. Optionally connect a depth IMAGE and region MASK. Depth disagreement reduces history contribution at likely disocclusions. Large frame differences reset history at scene cuts.
4. Tune the temporal strength conservatively. Excessive history can create ghosting around fast motion, thin geometry, occlusions or inaccurate flow.

This node performs temporal reprojection and confidence gating; it does not estimate optical flow or guarantee temporal consistency. Use a dedicated optical-flow model/node to produce motion vectors.

**Flash Video Diffusion Sampler** supports 5D `[B,C,T,H,W]` latents. Full-sequence mode invokes the model once. Window modes invoke ComfyUI's native sampler on overlapping temporal slices and blend the results. The connected model must support video latents and accept the selected temporal window; overlap blending cannot make an image-only model temporally aware. Windows use deterministic per-window seeds.

## Tiled low-VRAM image workflow

1. Connect an `IMAGE` to **Flash Render Tile Split**.
2. Process the tile batch with an image model or upscaler, preferably in small batches.
3. Connect the processed tile batch and layout output to **Flash Render Tile Merge**.

Use the same tile order and tile count returned by the splitter. Each processed tile must have a consistent square size and the same horizontal and vertical scale. The merger supports uniform enlargement such as 2x or 4x. Overlap is feathered to reduce seams. Tiling reduces per-pass image activation memory, but it does not reduce the memory required by models whose weights remain resident.

## Technical behavior and boundaries

- ComfyUI IMAGE uses `[B,H,W,C]`; MASK uses `[B,H,W]`.
- Latent nodes support `[B,C,H,W]` image latents and `[B,C,T,H,W]` video latents.
- Batch-one guide maps may broadcast to the primary batch.
- Source pixels outside a composite edit mask remain protected.
- The portable path follows the selected device exposed by ComfyUI model management and PyTorch. A backend or model must still support the selected device; not every GPU can run every model.
- The NVIDIA bridge is Windows x64 and RTX 50 Series specific, and requires user-provided matching files.
- This repository does not ship proprietary weights, runtimes or model checkpoints.
- This repository does not activate NVIDIA Tensor Cores directly. PyTorch operations use the device and kernels selected by the installed runtime.

## Installation

Clone into `ComfyUI/custom_nodes`:

~~~bash
git clone https://github.com/flashhez777/comfyui-latent-nodes.git
~~~

Restart ComfyUI and search for `Flash Latent`, `Flash Neural Render`, `Flash DLSS-NR`, `Flash Auto VRAM` or `Flash Video`.

## Development and tests

The tensor operations and wrapper logic are testable without a live ComfyUI server:

~~~bash
python -m pip install pytest torch numpy
python -m pytest -q
~~~

GitHub Actions runs the CPU test suite. Live GPU inference requires your actual ComfyUI model, VAE, accelerator drivers, and (for the optional NVIDIA path) a compatible locally configured DLSS-NR bridge.

## NVIDIA references

- [NVIDIA DLSS 5 support and hardware FAQ](https://www.nvidia.com/en-us/geforce/forums/-/13/583738/dlss-5-faq-932026/)
- [NVIDIA DLSS 5 availability and RTX 50 Series hardware](https://www.nvidia.com/en-us/geforce/news/dlss-5-3d-guided-neural-rendering/)
- [NVIDIA developer overview: DLSS 5 and 3D-guided neural rendering](https://developer.nvidia.com/blog/whats-new-for-game-developers-dlss-5-with-3d-guided-neural-rendering-nvidia-ace-updates-and-new-rtx-kit-capabilities/)
- [NVIDIA DLSS technology](https://www.nvidia.com/en-us/geforce/technologies/dlss/)

## License

GPL-3.0-only. See [LICENSE](LICENSE).
