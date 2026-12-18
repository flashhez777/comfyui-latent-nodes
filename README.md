# Flash ComfyUI Latent & Neural Rendering Nodes

A ComfyUI custom-node suite for latent manipulation, model-guided neural-render workflows, temporal stabilization, and tiled image processing. Built on the PyTorch runtime already provided by ComfyUI; no extra runtime package is required.

> **DLSS 5 compatibility note:** These nodes are DLSS-inspired workflow tools, not NVIDIA DLSS 5. They do not load, reproduce, or claim to call NVIDIA's proprietary DLSS 5 model or SDK. NVIDIA describes DLSS 5 as a 3D-guided generative rendering stage grounded in game-engine color, motion and scene data. NVIDIA's developer forum stated on November 20, 2026 that the DLSS 5 SDK was not yet generally available. This repository therefore provides ComfyUI-side guide preparation, source-preserving composition and optimization that can be used with compatible ComfyUI models. It is not an official NVIDIA integration.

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
| **Flash Neural Render Prep (DLSS-style)** | Align a rendered frame with optional depth, normals, albedo, motion vectors and region mask. Can reduce inference dimensions before a connected image model. |
| **Flash Neural Render Composite** | Restore a generated image to source dimensions, apply a region mask, blend the model output and reintroduce original high-frequency detail. |
| **Flash Temporal Stabilize** | Causally reduce frame-to-frame flicker, optionally using backward motion vectors. |

### VRAM and image-size optimization

| Node | Purpose |
| --- | --- |
| **Flash Render Tile Split** | Divide images into overlapping, edge-padded tiles that can be sent through an image model in smaller batches. |
| **Flash Render Tile Merge** | Feather and merge processed tiles; supports uniform-resolution upscaling. |

## Recommended neural-render workflow

1. Connect the original IMAGE render to **Flash Neural Render Prep**.
2. Optionally connect depth, surface normals, albedo, backward motion vectors and an edit-region MASK. The guides are resized and batch-aligned to the working frame.
3. Set render_scale below 1.0 to reduce the input dimensions and peak model workload. The original source and mask are retained in render_context.
4. Send render_frame through your chosen ComfyUI image-to-image, ControlNet, adapter or other compatible model workflow. Use depth_guide, normal_guide, albedo_guide and motion_guide with model nodes that accept those kinds of image guidance. These are guide tensors, not a model or conditioning interface by themselves.
5. Connect the generated result and render_context to **Flash Neural Render Composite**. The output is restored to the original source dimensions. Black mask pixels protect the source; white pixels permit the generated result. tone_intensity controls the generated-image blend and structure_intensity controls original high-frequency detail reinsertion.

The prep node accepts a depth IMAGE with one or three channels, RGB normals/albedo, and a two-channel motion-vector IMAGE. The motion guide output is packed into a three-channel IMAGE (X, Y, zero) for compatibility with common image sockets; the original two-channel motion tensor remains in the context. Missing guide maps are emitted as neutral defaults.

render_scale is a model-workload tradeoff, not a quality upscaler. The composite node resizes the model output back to the original dimensions, but it cannot recreate detail the model did not produce.

## Temporal workflow

Connect a frame sequence as a ComfyUI IMAGE batch to **Flash Temporal Stabilize**. With motion vectors, each vector is interpreted as a backward pixel displacement from the current frame to the sample location in the previous frame. Without motion vectors, the node uses same-pixel temporal blending; this can ghost moving objects, so flow guidance is recommended for motion-heavy footage. A mask can limit stabilization to selected regions.

## Tiled low-VRAM workflow

1. Connect an IMAGE to **Flash Render Tile Split**.
2. Process the tile batch with an image model or upscaler.
3. Connect the processed tile batch and layout output to **Flash Render Tile Merge**.

Use the same tile order and tile count returned by the splitter. Each processed tile must have a consistent square size and the same horizontal and vertical scale. The merger supports uniform enlargement such as 2x or 4x. Overlap is feathered to reduce seams. Tiling reduces per-pass image size, but does not reduce the memory required by models that keep their full weights resident; process tiles in smaller batches when the model workflow allows it.

## Technical behavior and boundaries

- Image inputs use ComfyUI's standard [B,H,W,C] IMAGE layout; masks use [B,H,W].
- The latent nodes continue to support [B,C,H,W] image latents and [B,C,T,H,W] video latents.
- Scene guides and source frames are batch-broadcast only when their batch size is one or matches the primary input.
- Source pixels outside the edit mask remain unchanged by the composite stage.
- Temporal stabilization is causal and deterministic for identical inputs; it is not an optical-flow estimator.
- This package does not synthesize depth, normals or motion vectors. Supply those from a renderer, depth/normal estimator or optical-flow node.
- This package does not activate NVIDIA Tensor Cores directly. PyTorch operations execute on the device selected by ComfyUI; tiled processing can reduce spatial activation memory for compatible downstream workflows.

## Installation

Clone into ComfyUI/custom_nodes:

~~~bash
git clone https://github.com/flashhez777/comfyui-latent-nodes.git
~~~

Restart ComfyUI and search for Flash Latent, Flash Neural Render or Flash Render Tile.

## Development and tests

The tensor operations are isolated from the ComfyUI server, allowing CPU unit tests:

~~~bash
python -m pip install pytest torch
python -m pytest -q
~~~

The test suite covers latent operations, image/video guide preparation, masks, compositing, temporal stabilization, tile round-trips, scaled tile merges and node registration.

## NVIDIA technical references

- [NVIDIA DLSS 5: Generative Neural Rendering research overview](https://research.nvidia.com/labs/adlr/DLSS5/)
- [NVIDIA developer technical blog: DLSS 5 and 3D-guided neural rendering](https://developer.nvidia.com/blog/whats-new-for-game-developers-dlss-5-with-3d-guided-neural-rendering-nvidia-ace-updates-and-new-rtx-kit-capabilities/)
- [NVIDIA DLSS developer resources and Streamline integration](https://developer.nvidia.com/rtx/dlss)
- [NVIDIA developer forum: DLSS 5 SDK access discussion](https://forums.developer.nvidia.com/t/official-dlss-5-neural-rendering-plugin-access-for-unreal-engine-5-8-2/382731)

## License

GPL-3.0-only. See LICENSE.
