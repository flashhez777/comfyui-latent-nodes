# MiniMax H3 runtime and optimization architecture

Research snapshot: 2026-12-20. This document describes the public ComfyUI implementation and the integration points used by Flash's H3 nodes. Source links are pinned to repository file paths rather than inferred from model names.

## 1. Checkpoint detection and model construction

The native load path is:

1. comfy.sd.load_diffusion_model loads the checkpoint state dictionary and metadata.
2. comfy.model_detection.model_config_from_unet detects the checkpoint family from its tensor keys and constructs the supported-model configuration.
3. comfy.supported_models.MiniMaxH3 selects model_base.MiniMaxH3, MiniMaxH3Model, the H3 video/audio latent format, Qwen3-VL-32B text encoder target and default AV sampling shifts.
4. ComfyUI selects the inference dtype and custom weight operations, creates a CoreModelPatcher, then loads model weights through its own patcher/offload lifecycle.

Primary sources:

- [ComfyUI diffusion model loader](https://github.com/Comfy-Org/ComfyUI/blob/master/comfy/sd.py)
- [ComfyUI model detection](https://github.com/Comfy-Org/ComfyUI/blob/master/comfy/model_detection.py)
- [MiniMax H3 supported-model config](https://github.com/Comfy-Org/ComfyUI/blob/master/comfy/supported_models.py)
- [MiniMax H3 base model](https://github.com/Comfy-Org/ComfyUI/blob/master/comfy/model_base.py)

The H3 Image model is a distinct image-only variant and inherits parts of the shared H3 DiT implementation. MiniMax Music3 (comfy/ldm/minimax_music) is a separate audio generation stack and is not the H3 AV video denoiser.

## 2. Token geometry and packed multimodal sequence

H3 uses a causal video VAE geometry with the frame grid 17k+5 and temporal latent grid 5k+2. For a requested frame length, ComfyUI rounds up to the next valid 17k+5 count. The video DiT then uses a (1,2,2) latent patch size after 16x spatial VAE compression. Therefore the source-pixel spatial token unit is 32 pixels per axis, and spatial latent dimensions are padded to the patch grid.

For example, 1280x720 at 125 requested frames becomes:

- 141 frames on the 17k+5 grid.
- 42 temporal video latents on the 5k+2 grid.
- A 40x23 spatial transformer token grid.
- 38,640 target-video tokens (40 * 23 * 42).

This is a target-video row estimate, not the full H3 packed sequence size. PackedLayout places the model's text rows, keyframe conditioning, image/video/audio references, target audio and target video in one shared sequence. The exact length depends on text tokens, references, conditioning and audio duration. H3 is batch-size-one at the DiT forward boundary.

Sources:

- [H3 model and PackedLayout](https://github.com/Comfy-Org/ComfyUI/blob/master/comfy/ldm/minimax/model.py)
- [Native H3 node frame alignment and latent shape](https://github.com/Comfy-Org/ComfyUI/blob/master/comfy_extras/nodes_minimax_h3.py)
- [H3 causal video VAE and temporal chunks](https://github.com/Comfy-Org/ComfyUI/blob/master/comfy/ldm/minimax/vae.py)

## 3. What can and cannot be sharded

H3 denoising is not a sequence of independent video-frame jobs. It constructs one packed representation, computes 3D RoPE positions across time/height/width, runs all DiT blocks over that packed sequence and then extracts the audio/video target segments. Naively splitting the sequence into separate chunks would change cross-modal attention context, positions and conditioning relationships.

The H3 sparse-attention implementation is more precise: it identifies pure target-video query/KV tiles and only reduces target-video KV links. Text, audio, references and mixed boundary tiles stay dense. Lower video KV budgets can change output quality, so the percentage is an explicit speed/quality control rather than a lossless token deletion.

For image-only models and model-independent image processing, tiled execution is different. ComfyUI's execution.py supports list outputs (OUTPUT_IS_LIST) and list inputs (INPUT_IS_LIST). Flash Render Tile Shatter emits independent image tiles as list elements so a normal single-image node runs once per tile. Flash Render Tile Reassemble consumes the tile list and feathers it onto a CPU canvas. This does not alter H3's packed DiT sequence.

Sources:

- [ComfyUI list execution and result merging](https://github.com/Comfy-Org/ComfyUI/blob/master/execution.py)
- [H3 sparse tile router](https://github.com/Zironic/H3-Optimizations/blob/main/h3_optimizations/attention/sparse/router.py)
- [H3 sparse plan and memory API](https://github.com/Zironic/H3-Optimizations/blob/main/h3_optimizations/plan.py)

## 4. H3 activation-memory controls

Flash H3 Token & VRAM Coordinator calls H3-Optimizations' public plan API. It composes:

- MemoryRequest: streamed/blocked QKV projection, MLP memory handling, activation chunk rows, precision-preserving provider selection and attention V memory policy.
- SparseRequest: target-video KV retention budget, sparse backend auto-selection and an optional denser-early schedule.

The chunk-row recommendation uses the current free-memory snapshot and a user-defined reserve. It selects a smaller projection chunk as available memory falls, with 256-row alignment. It is not a complete inference memory model and does not guarantee that an arbitrary pipeline will fit; model weights, references, VAE decode and other nodes still consume memory.

H3 Optimizations has explicit fallback behavior when a checkpoint's quantized weight layout, attention backend or runtime cannot use a specialized provider. It should remain the authority for actual streamed QKV/MLP and sparse execution, rather than duplicating internal kernel code inside this custom-node repository.

Sources:

- [H3 plan API](https://github.com/Zironic/H3-Optimizations/blob/main/h3_optimizations/plan.py)
- [H3 plan application](https://github.com/Zironic/H3-Optimizations/blob/main/h3_optimizations/apply.py)
- [H3 memory application and backend preflight](https://github.com/Zironic/H3-Optimizations/blob/main/h3_optimizations/apply_policy.py)

## 5. SageAttention integration

ComfyUI exposes its registered attention backends through comfy.ldm.modules.attention.get_attention_function. The H3 Sage patch selects the already-registered sage callable and installs it on a cloned ModelPatcher via set_model_optimized_attention. That method creates a per-model wrapper which closes over the exact backend function and retains its container_function, where available.

Preserving backend identity matters: H3-Optimizations checks whether an external attention override wraps the registered Sage function before choosing its architecture-specific QKV/attention carrier. A generic unrelated closure override can be treated as unknown; the H3 policy may then preserve it and disable an incompatible streamed optimization rather than silently overwrite it.

SageAttention is opt-in and device/runtime-gated. INT8 ConvRot H3 checkpoints may show quality artifacts with SageAttention; compare fixed seeds with ComfyUI's native attention. The patch never mutates the process-global attention registry.

Sources:

- [ComfyUI attention registry and SageAttention implementation](https://github.com/Comfy-Org/ComfyUI/blob/master/comfy/ldm/modules/attention.py)
- [ModelPatcher attention override setter](https://github.com/Comfy-Org/ComfyUI/blob/master/comfy/model_patcher.py)
- [H3 dense attention resolver](https://github.com/Zironic/H3-Optimizations/blob/main/h3_optimizations/dense_resolver.py)
- [ComfyUI MiniMax H3 official workflow guidance](https://docs.comfy.org/tutorials/video/minimax/minimax-h3)

## 6. AIMDO / DynamicVRAM residency limiter

AIMDO residency is not total VRAM. H3-Optimizations' limiter uses the ModelPatcher ON_LOAD callback to set a VBAR watermark for persistent model weight pages after the dynamic model has loaded. It inspects H3 block-backed allocations and verifies the resulting residency state. The upstream implementation requires NUM_STREAMS > 0 when the dynamic VBAR cap is applied.

Presets:
- 0 blocks: zero persistent VBAR residency; supported by the upstream helper for generic DynamicVRAM models.
- 1 block, 2 blocks, 4 blocks: H3 block-equivalent residency budgets.
- stock: remove the Flash limiter callback and leave ComfyUI's normal AIMDO policy in effect.

This can increase weight streaming and reduce resident weight footprint, but it does not bound activations, VAE memory or total GPU allocation. The node wraps the upstream helper; it does not duplicate VBAR page accounting or issue driver-level commands.

Sources:

- [H3 AIMDO limiter](https://github.com/Zironic/H3-Optimizations/blob/main/h3_optimizations/aimdo_limiter.py)
- [ComfyUI model-management APIs](https://github.com/Comfy-Org/ComfyUI/blob/master/comfy/model_management.py)
- [ComfyUI ModelPatcher callbacks](https://github.com/Comfy-Org/ComfyUI/blob/master/comfy/patcher_extension.py)

## 7. Memory-management ownership

The Flash memory diagnostic reads ComfyUI's get_free_memory and get_total_memory APIs with the optional allocator-accounting return values. It may also report the active VRAM state and NUM_STREAMS. It deliberately does not call destructive or placement-changing methods such as free_memory, unload_all_models, load_models_gpu or soft_empty_cache.

ComfyUI's model loader, ModelPatcher, VAE wrapper and model-management module continue to own device selection, weight residency, asynchronous offload, eviction and cache policy.

Sources:

- [ComfyUI model management](https://github.com/Comfy-Org/ComfyUI/blob/master/comfy/model_management.py)
- [ComfyUI VAE encode/decode and tiled/chunked paths](https://github.com/Comfy-Org/ComfyUI/blob/master/comfy/sd.py)
