# Flash ComfyUI Latent & Neural Rendering Nodes

A ComfyUI custom-node suite for latent manipulation, NVIDIA NGX/DLSS5 image and video processing, cross-vendor GPU optimization, SageAttention/Triton attention dispatch, deterministic ToMe-style token merging, temporal reconstruction, and VRAM planning. Portable inference and fallback paths use ComfyUI's own model-management, ModelPatcher and sampling APIs.

## Hardware scope and DLSS5 distinction

The branded NVIDIA DLSS 5 feature announcement and the RH-RunningHub NGX Feature 18 integration in this repository are not interchangeable compatibility claims. The upstream RH integration documents a user-supplied 310.8 neural-rendering runtime with a universal RTX 20–50 build and optional RTX 30/40 lineage DLLs; it reports end-to-end testing on RTX 4090 and RTX 6000D, while RTX 30 support is marked untested. Stock SDK/runtime builds may be more restrictive. These claims apply only to compatible NVIDIA RTX hardware, drivers and legally obtained runtime files; they do not extend to other GPU vendors. Check the upstream GPU matrix and your exact runtime before use.

The cross-vendor optimization nodes are independent of DLSS5. They use capabilities exposed by the installed PyTorch/ComfyUI runtime and keep older NVIDIA, AMD and CPU devices on supported fallback paths. They do not attempt to load NVIDIA NGX or SageAttention on unsupported vendors. A rendered RGB frame also cannot recreate all engine-authored geometry/material buffers required by game-integrated rendering.

This project therefore exposes two separate inference paths:

- **RH DLSS5 NGX integration:** the MIT-licensed upstream Windows D3D12 bridge and Linux/Wine worker drive a user's own NVIDIA NGX runtime. It includes image/video enhancement and optional DLSS frame generation, plus motion-guide selection and bounded-memory video streaming. Runtime DLLs are never redistributed.
- **Flash experimental DLSS-NR bridge:** the earlier strict local VapourSynth wrapper path remains separately available and is still gated to its documented RTX 50 configuration.
- **Portable ComfyUI path:** connected ComfyUI `MODEL`/`VAE` and native sampling use the accelerator backends supported by the installed PyTorch/ComfyUI build. This is not DLSS.

The experimental auto node selects its VapourSynth bridge only after its strict hardware, OS, file, hash and plugin checks pass. RH DLSS5 nodes perform their own NGX runtime checks and expose Windows/Linux-Wine backends. Non-NVIDIA systems use the ComfyUI model backend or classical CPU optical-flow fallback. These paths are labeled separately.

## Node groups

### Latent processing

| Node | Purpose |
| --- | --- |
| **Flash Latent Scale** | Adjust latent amplitude while preserving metadata. |
| **Flash Latent Resize** | Resize 4D image or 5D video latents by scale factors and keep attached noise masks aligned. |
| **Flash Latent Rescale (Target Resolution)** | Rescale image/video latents to target pixel dimensions using VAE-aware alignment, stretch/contain/cover, padding/cropping and noise-mask alignment. |
| **Flash Latent Blend** | Blend two latents after compatible shape and batch alignment. |
| **Flash Latent Masked Blend** | Blend latents with an image or video mask. |
| **Flash Latent Noise** | Add seeded Gaussian or uniform noise without changing global RNG state. |
| **Flash Latent Normalize** | Normalize RMS per sample or channel. |
| **Flash Latent Sharpen** | Apply latent-space unsharp masking. |
| **Flash Latent Statistics** | Return min, max, mean, population standard deviation and RMS. |

The latent blend sockets are named `latent_a` and `latent_b` and remain explicitly typed as `LATENT`, because their implementation performs tensor-space latent blending. The old `samples_a` / `samples_b` socket names have been removed; existing workflows using either blend node may need those two wires reconnected once after updating. No `samples_c` socket existed in the prior node definitions. For arbitrary non-LATENT data, use the three-port universal connector below instead of the latent blend nodes.

**Latent layout and metadata:** image latents use `[B,C,H,W]`, video latents use `[B,C,T,H,W]`, while ComfyUI's typed audio and Hunyuan 3D latents have model-specific axes. Amplitude scaling, seeded noise, RMS normalization and statistics operate on dense floating-point latent tensors without assuming spatial axes. Generic spatial resize, target-resolution rescale, sharpening and masked blend are limited to image/video layouts and reject typed non-spatial latents. Typed non-spatial blend requires matching type and exact feature shape (batch-one broadcasting is supported). The optional `batch_index` list is validated against the batch dimension and preserved. Nested/multi-component latents are deliberately left to their model-native ComfyUI nodes; generic transforms return a clear error instead of flattening or corrupting their components.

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
| **RH DLSS5 Enhance / Flash DLSS5 Neural Rendering** | NGX Feature 18 image/video enhancement, optional 1.5x–3x upscale and automatic 1K/2K/4K/8K target buckets. IMAGE batches expose IMAGE and VIDEO results; in-memory VIDEO inputs expose both, while file-backed streaming preserves bounded RAM. Windows D3D12 and Linux/Wine backends. |
| **RH DLSS5 Frame Interpolation / Flash DLSS5 Frame Interpolation** | NVIDIA DLSS frame generation (2x/3x/4x) with streamed video output and optional source-audio passthrough. |
| **Flash GPU Optimization Advisor** | Report CUDA/ROCm/MPS/CPU runtime, precision hints, SDPA/optional package availability and conservative batch/window settings. |
| **Flash ComfyUI Memory Diagnostics** | Read ComfyUI model_management free/total memory, allocator accounting, VRAM state and async stream count without unloading models or clearing caches. |
| **Flash Attention Diagnostics** | Inspect PyTorch SDPA and installed SageAttention, Triton, FlashAttention and xFormers packages without claiming they are active. |
| **Flash Attention Optimizer Patch** | Clone a ComfyUI MODEL and attach a per-model Boolean-controlled SageAttention/Triton attention override with a configurable head-width range and PyTorch fallback. |
| **Flash Token Merging (ToMeSD)** | Clone a ComfyUI MODEL and merge redundant 2D self-attention query tokens with deterministic bipartite matching; expose merge ratio, minimum sequence length and independent seed. |
| **Flash H3 Token & VRAM Coordinator** | H3-native 17k+5 / 5k+2 video token estimation, resolution-aware target-video KV budgeting, live-VRAM QKV chunk recommendations and streamed MLP/V-memory controls; text/audio/reference rows remain in the packed sequence. |
| **Flash H3 SageAttention Patch (Native ComfyUI)** | Select ComfyUI’s registered Sage backend through ModelPatcher.set_model_optimized_attention, preserving the backend identity H3-Optimizations uses for architecture-specific streamed QKV. INT8 ConvRot quality must be checked at a fixed seed. |
| **Flash H3 AIMDO Residency Limiter** | Wrap the upstream H3-Optimizations VBAR residency callback (0/1/2/4 block-equivalents or stock); controls persistent weight residency, not total VRAM. |
| **Flash Memory Reclaimer** | Collect unused Python objects and optionally clear the active PyTorch allocator cache. |
| **Flash Universal Connector (Any Type)** | Forward arbitrary ComfyUI socket payloads unchanged through a wildcard socket; it does not convert data types. |
| **Flash Universal Multi Connector (3 × Any Type)** | Independently route up to three arbitrary ComfyUI values through wildcard input/output sockets (`value_a`, `value_b`, `value_c`); payload objects are forwarded unchanged. |
| **Flash Optical Flow Frame Interpolator** | Device-independent CPU OpenCV DIS/Farneback motion interpolation, with native-precision linear blending when flow is unavailable or a scene cut occurs. |

### Tiled image processing

| Node | Purpose |
| --- | --- |
| **Flash Render Tile Split** | Divide images into overlapping, edge-padded tiles that can be sent through an image model in smaller batches. |
| **Flash Render Tile Merge** | Feather and merge the existing batched tile path; supports uniform-resolution upscaling. |
| **Flash Render Tile Shatter (Streaming)** | Emit CPU-backed individual tile items using ComfyUI list outputs so downstream single-image nodes process tiles one at a time. |
| **Flash Render Tile Reassemble (Streaming)** | Consume the tile list and blend with a CPU accumulator; can restore the source device on request. |

There are 240 registered node IDs: the original Flash node suite plus 200 architecture-specific nodes across eight model families. The original latent, neural-render, NVIDIA bridge and token-limiter nodes remain available.

## MiniMax H3 INT8, attention and low-VRAM rendering

The H3-specific nodes follow ComfyUI's native MiniMax execution path rather than treating H3 like a generic image diffusion model.

**Recommended model path**

1. Load a native MiniMax H3 checkpoint with ComfyUI's normal model loader.
2. Optionally connect **Flash H3 SageAttention Patch (Native ComfyUI)** after the model loader. It calls ComfyUI's registered Sage backend through ModelPatcher.set_model_optimized_attention; it does not replace process-global attention functions.
3. Connect **Flash H3 Token & VRAM Coordinator** to budget target-video KV attention and configure streamed QKV / MLP activation-memory settings. The automatic chunk policy reads the active ComfyUI free-memory API; it does not unload models or change global VRAM state.
4. Optionally add **Flash H3 AIMDO Residency Limiter** when DynamicVRAM/async weight offload is enabled. Its presets cap persistent VBAR residency in block-equivalents; they are not a cap on total device memory.

**H3 attention and quality notes**

H3 creates one packed multimodal transformer sequence containing text, keyframe conditioning, image/video/audio references, target audio and target video. The sparse H3 backend is allowed to prune target-video KV links only; text, audio, references and mixed boundary tiles stay dense. The token estimate reports the target-video portion, not the entire packed sequence. It uses H3's 17k+5 frame alignment, 5k+2 temporal latent geometry, 16x VAE spatial compression and 2x2 latent patching.

SageAttention is opt-in. The patch preserves ComfyUI backend identity so H3-Optimizations can resolve its architecture-specific streamed QKV route. INT8 ConvRot checkpoints can show Sage-related quality artifacts in late frames or fine text; compare a fixed seed against native attention before adopting the patch. BF16 checkpoints and INT8 checkpoints do not have identical backend compatibility.

**Low-VRAM render shattering**

For image-model render stages, connect IMAGE → **Flash Render Tile Shatter (Streaming)** → a single-image model / processing node → **Flash Render Tile Reassemble (Streaming)**. The shatter node emits one list item per overlapping tile through ComfyUI's OUTPUT_IS_LIST contract. Normal single-image nodes execute per item; reassembly uses INPUT_IS_LIST to collect results and feather them onto a CPU canvas. CPU tile storage and CPU reassembly are the low-VRAM defaults. The legacy batched Split/Merge nodes remain available.

Do not apply generic temporal shattering to H3's DiT packed sequence. Splitting audio, reference and target-video rows into independent denoise windows would change sequence context and positional relationships. H3's own video VAE already implements model-aware spatial tiling and temporal chunking; the H3 coordinator instead reduces activation pressure through the supported streamed QKV/MLP/value-memory path.

**ComfyUI memory-management ownership**

The new **Flash ComfyUI Memory Diagnostics** node calls only read APIs such as get_free_memory(..., torch_free_too=True) and get_total_memory(..., torch_total_too=True). It reports the VRAM state and stream count, but never calls free_memory, unload_all_models, load_models_gpu or soft_empty_cache. ComfyUI remains the only owner of model placement and offload.

For implementation details, see [MiniMax H3 runtime architecture](docs/MINIMAX_H3_RUNTIME_ARCHITECTURE.md).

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

## RH DLSS5 NGX setup

The RH DLSS5 integration is enabled by the node's own runtime discovery. The Enhance and Frame Interpolation nodes use standard ComfyUI `IMAGE`, `VIDEO`, `AUDIO`, `MASK` and `STRING` ports where applicable, so they can be used with core image/video loaders, audio inputs and saver nodes. The recommended runtime location is `<ComfyUI>/models/dlss5/`, outside the custom-node directory so custom-node updates do not overwrite user files. See [runtime/README.txt](runtime/README.txt) for the full file list and placement instructions.

At minimum, the user supplies a compatible `nvngx_dlssnr.dll`; upscaling above 1x also requires the ordinary `nvngx_dlss.dll` carrier. On Linux/Wine, the NGX loader core `_nvngx.dll` and the correctly configured Wine/DXVK-NVAPI/vkd3d-proton environment are also required. Frame interpolation requires a separate `models/dlss5/dlssg/` runtime containing `dlssg-worker.exe`, NVIDIA's `nvngx.dll`, `_nvngx.dll` and `nvngx_dlssg.dll`. The worker executable is from an MIT-licensed lineage; the NVIDIA runtime files remain proprietary and user-supplied.

The upstream project reports a 310.8 universal runtime for RTX 20–50 and optional RTX 30/40 lineage DLLs. Its published matrix marks RTX 40 and RTX 50/RTX 6000D as tested, while RTX 30 is not yet tested. Stock SDK builds may only cover RTX 50. Runtime compatibility depends on the exact DLL build, driver and platform; do not infer support merely from the GPU family. The upstream Windows backend is an in-process D3D12/NGX bridge; the Linux path runs a host worker under Wine. Non-NVIDIA GPUs do not run NVIDIA NGX/DLSS frame generation.

## Portable ComfyUI model backend

For GPUs that cannot use DLSS 5, use **Flash ComfyUI Model Neural Render** or **Flash Neural Render (Auto GPU Backend)**:

1. Connect the input `IMAGE`.
2. Connect a compatible `MODEL`, `VAE`, positive `CONDITIONING` and negative `CONDITIONING`.
3. Connect a `CONTROL_NET` and its matching `control_image` (for example a depth map) when the selected ControlNet expects it.
4. Choose seed, steps, CFG, sampler, scheduler and denoise strength.
5. Set `vae_tiling` to Auto, Enabled or Disabled.

Model-inference and model-patch nodes do not expose sampler/model seed widgets. They generate a fresh internal 64-bit execution seed (signed 64-bit for the token-merge partition) when invoked, avoiding seed-widget dependencies in API-format workflows; the effective seed is included in execution reports where applicable. The dedicated **Flash Latent Noise** node retains its explicit seed because reproducible latent-noise generation is its primary function.

The node prefers the installed ComfyUI `common_ksampler`, falls back to the registered core `KSampler.sample` node when needed, and uses the connected VAE APIs. When a connected VAE advertises ComfyUI's 3D video latent capability (`latent_dim == 3`) and tiled VAE execution is active, tiled encode passes the core temporal tile contract; tiled decode reads the VAE's temporal compression ratio and converts the default frame tile/overlap into latent-time units. A 5D video decode result `[B,T,H,W,C]` is flattened to the standard ComfyUI IMAGE batch `[B*T,H,W,C]`. Image VAEs do not receive video-only arguments. ComfyUI remains responsible for model placement, supported precision, memory offload and the actual accelerator. The optional ControlNet path passes its control image into ComfyUI's ControlNet application API; merely connecting a depth IMAGE without a compatible ControlNet does not make the diffusion model depth-aware by itself.

The automatic backend does not create a model for you. It requires a real connected ComfyUI model and conditioning when the NVIDIA bridge is not selected. This is general ComfyUI model inference, not NVIDIA DLSS.

## Automatic VRAM management

**Flash Auto VRAM Manager** reports the active ComfyUI device, detected vendor, available/total memory (when queryable), estimated usable budget and conservative recommendations for tile size, overlap, batch size, video window and visual latent-token count.

The model-inference path uses the VRAM recommendations to:

- preserve the complete input image batch, internally generated execution seed and conditioning objects for one native KSampler call;
- use tiled VAE encode/decode when selected and supported by the connected VAE;
- keep memory planning advisory and let ComfyUI manage model offload;
- report the selected tile dimensions, overlap and detected device.


**Memory ceilings:** the default planner limits recommended additional allocation so total occupancy stays at or below **50% of detected system RAM and 50% of detected VRAM**. It calculates each ceiling as a percentage of total capacity minus memory already in use, then also respects the normal free-memory estimate, reserve and safety margin. The controls can be overridden independently or disabled. Missing host-RAM telemetry is reported as unavailable; it is not guessed. These are planning limits, not OS-level hard locks, reservations, or allocator enforcement. ComfyUI remains responsible for actual placement/offload.

**Flash Chunk Size Tuner** outputs chunk_size, chunk_overlap, chunk_count, usable-memory MiB and estimated per-chunk memory. It combines the current RAM/VRAM-limited budget with the planner's temporal window and a configurable estimated working set per frame. Connect its integer outputs to the corresponding downstream chunk/window controls. The working-set estimate is adjustable because different models, precision, attention kernels, adapters and control branches have different memory costs. If the measured budget cannot cover even one estimated frame, it emits a one-frame minimum and marks that fallback in its report; it cannot guarantee that a run will avoid OOM.

The manager separately computes the visual-token estimate and outputs recommended dimensions/frame count. The planner subtracts a configurable safety margin and memory reserve. Its estimate cannot know every model's activation size, allocator fragmentation, custom nodes, adapters, ControlNet weights or runtime copies. It is not a hard VRAM reservation or a guarantee against out-of-memory errors. When the connected VAE does not provide tiled methods, the node falls back to its standard encode/decode methods and reports that fact.

### Visual latent-token limiter

The manager adds a configurable `max_visual_tokens` budget (default 262,144; set to `0` to disable), plus `vae_scale` and `latent_patch_size` inputs. It estimates visual tokens as `ceil(width / (vae_scale * latent_patch_size)) * ceil(height / (vae_scale * latent_patch_size)) * frames`. The patch size is model-specific: use the value documented by the connected model, or `1` for a conservative unpatched latent-grid estimate.

`Preserve resolution` reduces the frame count first, and only reduces spatial resolution when a single frame exceeds the budget. `Preserve frames` keeps the requested frame count and scales spatial dimensions to fit; when the budget is smaller than the frame count, it also reduces frames because at least one token per frame is required. The node appends requested/recommended token counts and recommended width, height and frame count after the original five output sockets. Existing socket positions are preserved.

The limiter is an estimator and recommendation stage, not a model tokenizer, hard attention mask or automatic image/video resizer. Connect its recommended width/height/frame outputs to downstream resizing or frame-selection nodes to enforce the recommendation. Actual transformer tokenization, memory use and context limits depend on model architecture.

### H3 resolution-aware token and VRAM coordination

**Flash H3 Token & VRAM Coordinator** is the H3-specific counterpart to the generic 2D **Flash Token Merging (ToMeSD)** node. It only accepts a MiniMax H3 MODEL and uses the public plan API from [Zironic/H3-Optimizations](https://github.com/Zironic/H3-Optimizations).

Controls:

- **Auto resolution budget** estimates target-video tokens from the requested width, height and frame count, then scales the target-video attention-link budget approximately with the square of the configured token ceiling.
- **Manual video attention budget** sets an upper bound on the selected target-video attention density; **1.0** retains dense attention.
- **Activation chunk rows** bounds streamed QKV/MLP activation processing.
- **Lower attention VRAM** selects the supported chunk-scaled value-memory path.
- **Denser early ramp** gives the early denoising steps a denser video-attention budget before ramping toward the selected budget.

The estimator uses H3's published 16x spatial VAE compression followed by 2x2 transformer patching (effective 32x spatial reduction), and 4x temporal VAE compression. The estimate is advisory: causal-VAE boundaries, conditioning layout and sampler details can change the exact packed sequence. The node uses a quadratic budget approximation because attention-link work is approximately proportional to the square of target-video token count; backend tile rounding means it is not a hard cap.

**This node does not delete latent rows or shorten the model's packed sequence.** It reduces target-video attention connections and bounds supported intermediate activations. Text, audio, reference conditioning, non-video queries and mixed boundary context remain dense in the H3 sparse backend. Sparse attention can change details, motion or prompt adherence; a lower budget is not lossless. Set Auto resolution budget off and the manual budget to **1.0** for dense, quality-first attention while retaining streamed activation-memory controls.

Install H3-Optimizations into **ComfyUI/custom_nodes/** and use ComfyUI 0.40.0 or newer. Without that companion pack, the node remains visible but returns an actionable installation error when executed. The companion pack's backend availability depends on the installed GPU, PyTorch, ComfyUI and native-kernel environment. This repository does not bundle third-party H3 kernels or model weights.

### Triton and SageAttention: Boolean model-scoped patch

**Flash Attention Optimizer Patch** takes a ComfyUI `MODEL` and returns a cloned model with a per-model override through ComfyUI's `transformer_options.optimized_attention_override` extension point. The original model and process-wide ComfyUI functions are left unchanged.

| Input | Default | Behavior |
| --- | --- | --- |
| `enable_patch` | `true` | Attach the override to the clone; false returns an unmodified clone. |
| `enable_triton` | `false` | Permit the custom online-softmax Triton attention kernel on supported CUDA/HIP devices. |
| `enable_sageattention` | `false` | Permit ComfyUI's SageAttention implementation on supported NVIDIA CUDA devices (Ampere/SM80 or newer). |
| `enable_width_range` | `true` | Apply an inclusive attention head-width filter. |
| `minimum_head_width` / `maximum_head_width` | `64` / `128` | Head dimension range in elements, not the image width. |

SageAttention's upstream standard path pads supported head widths up to 64/128 and rejects dimensions above 128; the patch follows that documented bound. SageAttention is NVIDIA CUDA-specific in this integration; it is not force-enabled on AMD ROCm, Apple MPS or legacy GPUs. Triton is separately gated for PyTorch CUDA/HIP devices where the Triton runtime is installed; its kernel path requires unmasked FP16/BF16 attention and compatible Q/K/V shapes. Masked, unsupported, out-of-range or failed calls use the model's original ComfyUI attention function.

The two acceleration booleans are independent. If both are enabled, compatible NVIDIA devices prefer SageAttention; other supported CUDA/HIP devices may use Triton. All other cases fall back. The patch does not install compilers, replace site-packages, set global PyTorch flags, or promise that package presence alone proves a kernel can compile. Test exact driver, PyTorch, CUDA/ROCm, Triton, SageAttention and GPU combinations before production use.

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

**Flash Video Diffusion Sampler** supports 5D `[B,C,T,H,W]` latents and always invokes ComfyUI's native sampler once on the complete sequence. The old `window_mode`, `window_frames` and `overlap_frames` widgets remain present so saved workflows continue to load, but Automatic/Manual window requests are reported and bypassed. There is no universal safe way to split an arbitrary video model: temporal attention, positional encodings, noise and conditioning can span the full clip. Use a model-native chunking/window API when the architecture explicitly provides one.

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
- The RH DLSS5 NGX bridge requires a compatible NVIDIA RTX runtime and user-supplied NVIDIA DLLs; Linux additionally requires the supported Wine/DXVK/vkd3d-proton stack. The separate experimental VapourSynth DLSS-NR node retains its stricter Windows x64 / RTX 50 gate.
- This repository does not ship proprietary weights, runtimes or model checkpoints.
- This repository does not activate NVIDIA Tensor Cores directly. PyTorch operations use the device and kernels selected by the installed runtime.

## ComfyUI and PyTorch compatibility

The node pack delegates model loading, sampling, VAE execution, accelerator selection and memory offload to the installed ComfyUI runtime. It does not install, upgrade or pin PyTorch inside an existing ComfyUI environment.

A runtime compatibility layer detects the APIs that are actually present and adapts supported signatures for the native sampler (preferring `nodes.common_ksampler` and falling back to the registered core `KSampler.sample` node), ControlNet application, tiled VAE, progress reporting and device-memory queries. Optional tiled execution uses the regular VAE path when a compatible tiled signature is not available. Image inference preserves the input batch, seed and conditioning rather than guessing how to split them. The attention patch is opt-in and model-scoped; unsupported device/dtype/layout cases and kernel failures return to ComfyUI's original attention implementation.

The CPU CI matrix is configured for these package-level test combinations:

| Python | PyTorch |
| --- | --- |
| 3.10 | 2.7.1 |
| 3.11 | 2.7.1 |
| 3.11 | 2.16.0 |
| 3.12 | 2.16.0 |
| 3.13 | 2.16.0 |
| 3.14 | 2.16.0 |

Python 3.10 coverage verifies the package layer; it does not imply that every ComfyUI release or third-party dependency supports Python 3.10. Likewise, these CI combinations do not certify every CUDA, ROCm, MPS, MUSA, MLU or NPU build, optional attention package, or third-party ComfyUI fork. Use the Python and Torch versions required by the ComfyUI release you install. Untested older versions and vendor-specific forks are best-effort.

Performance controls remain conservative: the package does not force global TF32/autocast/SDPA flags, change Torch thread counts, wrap ComfyUI model calls in `torch.compile` or global `inference_mode`, automatically clear allocator caches, or move models behind ComfyUI's back. It retains FP32 accumulation for overlapping image/video reconstruction where this protects numerical stability.

## Installation

Clone into `ComfyUI/custom_nodes`:

~~~bash
git clone https://github.com/flashhez777/comfyui-latent-nodes.git
~~~

Restart ComfyUI and search for `Flash Latent`, `Flash Neural Render`, `Flash DLSS5`, `Flash Attention`, `Flash Auto VRAM`, `Flash Universal Connector` or `Flash Video`. The repository does not include sample workflow JSON files.

## FFmpeg and FFprobe

The video utilities and the DLSS5 media tests use the external `ffmpeg` and `ffprobe` command-line tools. Install FFmpeg so both executables are available on `PATH`; FFprobe is included in the FFmpeg builds referenced below.

**Windows (PowerShell / winget):**

~~~powershell
winget install --id Gyan.FFmpeg --exact
~~~

**Debian / Ubuntu Linux:**

~~~bash
sudo apt-get update
sudo apt-get install -y ffmpeg
~~~

Open a new terminal after installation, then verify both commands:

~~~powershell
ffmpeg -version
ffprobe -version
~~~

The GitHub Actions workflow installs FFmpeg before running pytest, so the video decode/probe tests execute in CI instead of being skipped. Local test runs continue to skip only the FFmpeg-dependent cases when either executable is unavailable.

## Development and tests

The tensor operations and wrapper logic are testable without a live ComfyUI server:

~~~bash
python -m pip install pytest torch numpy
python -m pytest -q
~~~

GitHub Actions runs the CPU test suite across the Python/PyTorch combinations listed above. These jobs exercise the package logic and mocked ComfyUI API surfaces; they do not replace live smoke tests against each ComfyUI release, GPU driver, optional accelerator, or NVIDIA DLSS runtime. Live GPU inference requires your actual ComfyUI model, VAE, accelerator drivers, and (for the optional NVIDIA path) a compatible locally configured DLSS-NR bridge.

## Optimization research references

This implementation was informed by a focused audit of public ComfyUI and kernel repositories. It does not claim to have exhaustively reviewed every GitHub repository.

- [ComfyUI core attention](https://github.com/Comfy-Org/ComfyUI/blob/master/comfy/ldm/modules/attention.py) — the model-scoped `optimized_attention_override` hook used by the patch node.
- [SageAttention](https://github.com/thu-ml/SageAttention) — NVIDIA CUDA attention kernels; standard API supports FP16/BF16 and pads head dimensions to 64/128, rejecting dimensions above 128.
- [Triton](https://github.com/triton-lang/triton) — JIT tensor kernel compiler with CUDA and AMD HIP backends; Flash Attention tutorial informed the online-softmax kernel structure.
- [ComfyUI-GGUF](https://github.com/city96/ComfyUI-GGUF), [ComfyUI-TeaCache](https://github.com/welltop-cn/ComfyUI-TeaCache), [ComfyUI-KJNodes](https://github.com/kijai/ComfyUI-KJNodes), and [ComfyUI-MultiGPU](https://github.com/neuratech-ai/ComfyUI-MultiGPU) — reviewed as examples of quantized model loading, caching and performance workflow patterns. Their code is not copied into this repository.
- [ComfyUI-RH-DLSS5](https://github.com/RH-RunningHub/ComfyUI-RH-DLSS5) — MIT-licensed DLSS5 NGX nodes, Python bridge, Windows/Linux backends and source/native build implementation integrated here.

The Flash attention patch deliberately avoids global monkey-patching and keeps unsupported kernels on the original ComfyUI/PyTorch path. It does not automatically install optional packages, choose undocumented MSR/driver settings, or overwrite third-party package files.

## NVIDIA references

- [NVIDIA DLSS 5 support and hardware FAQ](https://www.nvidia.com/en-us/geforce/forums/-/13/583738/dlss-5-faq-932026/)
- [NVIDIA DLSS 5 availability and RTX 50 Series hardware](https://www.nvidia.com/en-us/geforce/news/dlss-5-3d-guided-neural-rendering/)
- [NVIDIA developer overview: DLSS 5 and 3D-guided neural rendering](https://developer.nvidia.com/blog/whats-new-for-game-developers-dlss-5-with-3d-guided-neural-rendering-nvidia-ace-updates-and-new-rtx-kit-capabilities/)
- [NVIDIA DLSS technology](https://www.nvidia.com/en-us/geforce/technologies/dlss/)

## License and credits

The Flash-authored package is GPL-3.0-only. The integrated RH DLSS5 files retain their upstream MIT license in [dlss5nr/LICENSE-MIT.txt](dlss5nr/LICENSE-MIT.txt) and their source SPDX notices. The NVIDIA NGX runtime DLLs are proprietary user-supplied files and are not included. Credit: RH-RunningHub and the ComfyUI-RH-DLSS5 contributors for the DLSS5 integration; the original SageAttention and Triton authors for their independently maintained kernels and compiler; ComfyUI contributors for the core attention extension point.

## Flash Model Nodes — 200 architecture-specific additions

The **Flash Model Nodes** pack adds 200 executable, model-oriented ComfyUI nodes—not generic utility duplicates. The nodes are grouped by architecture under Flash/Models/ and use the relevant model family's latent geometry, frame alignment, conditioning conventions, reference handling and sampler guidance.

| Model family | Nodes | Model-specific coverage |
| --- | ---: | --- |
| MiniMax H3 / H3 Image / Music 3 | 25 | H3 nested video+audio latent planning, 17k+5 frame alignment, keyframe timelines, audio guide injection, H3 activation chunks and Music 3 audio latents. H3 Image now receives its separate single-frame, 24-channel video-format latent rather than an AV NestedTensor. |
| Wan 2.1 / Wan 2.2 | 25 | 4k+1 temporal planning, image-to-video conditioning, variant-aware Fun Control, VACE control, high/low-noise model routing and camera-motion curves. Fun Control now mirrors the native Wan 2.1 split-channel conditioning and Wan 2.2 mask/index/reference-latent contract; VACE uses the native vace_frames/vace_mask/vace_strength metadata and trim_latent output. Wan 2.2 resolves its 48-channel /16 spatial latent geometry. |
| FLUX.1 / FLUX.2 / FLUX.3 / Kontext | 25 | Dual CLIP-L/T5 text encoding, guidance metadata, Kontext reference sizing, reference-latent method selection, FLUX.2 resolution-dependent sigmas and FLUX.3 layout prompts. |
| Qwen Image / Image Edit / 2.1 | 25 | Qwen instruction formatting, approximately 1 MP reference preprocessing, multi-reference VAE encoding, vision-token estimates and layered-image planning. Empty latents now distinguish Qwen Image 1.x (16 channels, /8) from Qwen Image 2.1 (64 channels, /16). |
| Hunyuan Video / Video 1.5 / Image 2.1 | 25 | Hunyuan video latent planning, image-to-video references, temporal token budgets, super-resolution tile planning, prompt encoding and base/refiner routing. Hunyuan Image 2.1 now uses its native 64-channel /32 image latent and is rejected by video-only conditioning nodes. |
| LTX-Video / LTX-AV | 25 | LTX 8k+1 temporal geometry, image-to-video conditioning, duration and audio synchronization planning, nested AV latent splitting, guide timelines and spatiotemporal budgets. |
| SDXL / SD 3.5 | 25 | SDXL size/crop conditioning, SD3 triple text encoding, area-conditioning planning, refiner routing and skip-layer guidance planning. |
| Cosmos Video / Cosmos Predict 2 / CogVideoX / Mochi | 25 | Model-checked temporal grids (Cosmos Video 8k+1, Cosmos Predict 2 and CogVideoX 4k+1, Mochi 6k+1), start/end frame latent conditioning and temporal-window plans. |
| **Total** | **200** | |

### How the model-specific nodes work

- **Model detection:** Each family has a Model Check and Model Profile node. If an optional MODEL input is connected to a family node, it is checked against the loaded diffusion architecture and a mismatched model is rejected.
- **Native tensor layouts:** MiniMax H3 video uses ComfyUI's nested video/audio latent representation (video [B,24,T,H/16,W/16], audio [B,32,2,T_audio]); MiniMax H3 Image uses a single-frame [B,24,1,H/16,W/16] video-format latent and is not accepted by H3 video-only nodes. MiniMax H3's native latent nodes currently enforce batch size 1. Wan 2.1 video uses 16 channels at /8; Wan 2.2 uses 48 channels at /16 and 4x temporal compression. LTX-V uses 8x temporal latents, 128 channels and /32 spatial compression. Hunyuan Video 1.0 uses 16 channels at /8, while Hunyuan Video 1.5 uses 32 channels at /16; Hunyuan Image 2.1 uses 64 channels at /32. FLUX.1 uses 16-channel /8 image latents; FLUX.2/3 use 128-channel /16 latents. Qwen Image 1.x uses 16 channels at /8, while Qwen Image 2.1 uses 64 channels at /16. SD3 uses 16-channel /8 latents. Cosmos Video, Cosmos Predict 2, CogVideoX and Mochi use their distinct temporal grids. Connected VAE/model objects are used to resolve variant-specific geometry where available.
- **Conditioning:** FLUX guidance and reference-latent method metadata, Qwen image reference latents, MiniMax H3 keyframe/audio guide metadata, Wan 2.1/2.2 Fun Control metadata, and current Wan VACE frame/mask/strength metadata are written using ComfyUI conditioning list conventions. VACE keeps the prior `mask` socket as a compatibility alias for `control_masks`.
- **Sampling and memory:** Per-family sampler presets and token/memory planners are recommendations to wire into downstream native sampler nodes; they do not silently replace the sampler, alter global model state or promise a VRAM fit.
- **No false model claims:** Nodes that only plan camera curves, token counts, tile sizes or frame interpolation report those as planning outputs; they do not claim to synthesize video frames or perform a neural super-resolution pass by themselves.
- **Existing generic pack removed:** The unrelated generic image/mask/math utility pack is no longer registered or shipped as the requested 200-node addition. The current registry contains 250 nodes: 42 existing nodes including the two model optimizers, 200 model-family nodes, five native audio-latent adapters (ACE Step 1.0, ACE Step 1.5, ACE Music Flash, YuE2 and MiniMax Music 3), one metadata-driven Native Model Empty Latent node, and two ComfyUI 0.50.0 integration nodes (Kandinsky ImageSR Scheduler and YuE2/ACE Music Flash audio-code bridge).

The focused model regression tests live in tests/test_model_specific_nodes.py. Run them with python -m pytest -q tests/test_model_specific_nodes.py; run the complete repository suite with python -m pytest -q.

### ComfyUI 0.50.0 native-model refresh

The model contracts were audited against ComfyUI's current upstream `master` snapshot, which reports version **0.50.0** at commit [`908b255d84823bcd8449ce149bdd1ef3706a6490`](https://github.com/Comfy-Org/ComfyUI/commit/908b255d84823bcd8449ce149bdd1ef3706a6490). The v0.49.3 native audio layouts remain aligned with upstream: **ACE Step 1.0**, **ACE Step 1.5**, **ACE Music Flash**, **YuE2** and **MiniMax Music 3**, including their channel counts, tensor ranks, duration-to-frame formulas and temporal metadata. This update adds the v0.50.0 **Kandinsky ImageSR Scheduler** with the upstream one-step sigma interpolation, accepts the new **KandinskyImageSR** dense 16-channel image latent format through the metadata-driven Native Model Empty Latent node, and adds **YuE2 Encode ACE Music Flash Audio Codes** using the current YuE2 tokenizer/conditioning path. The existing Music 3 planner continues to use the native frame-rate and `latent_length` APIs. It also corrects the H3 Image, Hunyuan Image 2.1, Qwen Image 1.x/2.1 and Wan 2.2 latent-geometry variants described above.

This is a native model-contract update, not a claim that every ComfyUI partner/API node is available locally. The new **Native Model Empty Latent** node reads the connected MODEL's real `latent_format` metadata and builds dense 2D image or 3D video latents from its channel count and spatial/temporal compression factors. This allows newly added local architectures to use their native empty-latent geometry without hardcoding each model name. Audio formats, MiniMax H3 nested AV, and sparse/structured 3D formats (Trellis 2, Direct3D, TripoSplat and Hunyuan 3D) are rejected and must use native model-specific latents. The v0.50.0 KandinskyImageSR image format is supported because its upstream latent metadata declares a dense 2D format. API-only partner models are not presented as local checkpoints. CI verifies pure-Python node interfaces and mocked operations; actual GPU inference against each checkpoint and optional accelerator is a separate runtime validation.


## Universal node I/O and 40 MiB optimization profile

Every registered node now exposes an optional **Universal Input** wildcard socket and a **Universal Output** wildcard socket. The passthrough preserves the exact Python object supplied; it does not convert an IMAGE into a LATENT, coerce a MODEL, or reinterpret CONDITIONING. The original typed ports remain available for normal ComfyUI validation. This lets workflows carry an additional arbitrary payload alongside the node's normal operation.

LATENT inputs are sorted to the top of each node's input list and use the UI label **latent** rather than the old **samples** label. The internal ComfyUI LATENT dictionary still uses its required `samples` tensor key; only the node socket name changed. Output ports named `samples` are similarly presented as `latent` when their type is LATENT. Model-specific node execution checks that the returned value count matches the declared typed outputs before appending the passthrough value.

### Model-specific optimization nodes

- **Flash MiniMax H3 Optimizer** builds on the H3-Optimizations public plan API. It retains H3's 17k+5 video frame alignment, target-video attention budget, streamed QKV/MLP options and model-scoped patching.
- **Flash Wan + FLUX Optimizer** applies the existing per-model ComfyUI attention override to a cloned ModelPatcher. The Triton path reads strided Q/K/V tensors directly instead of allocating full contiguous copies, and selects bounded attention tiles. Unsupported dtypes, masks, devices or failed kernels use ComfyUI's original attention path.

The Flash-owned optimization workspace policy is fixed at **40 MiB**. MiniMax H3 activation chunks are conservatively capped using an estimate of four FP16 transient buffers at a 4096-wide hidden row; the current alignment yields a maximum 1,280-row chunk. The Triton attention path keeps its estimated per-program tile staging below the same budget and avoids full Q/K/V copies. This is **not** a hard cap on model weights, required model outputs, VAE allocations, ComfyUI's allocator, external SageAttention internals, total GPU memory or system RAM. SageAttention is optional and its third-party internal workspace is outside Flash's memory accounting.

The repository payload also has a **40 MiB size ceiling**, enforced by `tests/test_universal_io.py`. This is a maximum, not a target to fill: source and runtime files are kept compact instead of padding the package with unused code or data. No model checkpoints or weights are bundled by this budget check.
