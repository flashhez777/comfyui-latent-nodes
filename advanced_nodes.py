"""Advanced ComfyUI nodes: model inference, DLSS routing, VRAM and video."""
from __future__ import annotations

import math
import torch

if __package__:
    from .execution_seed import fresh_execution_seed
else:  # pragma: no cover - direct local test import
    from execution_seed import fresh_execution_seed

if __package__:
    from .comfy_compat import (
        apply_controlnet as _apply_controlnet,
        decode_vae,
        encode_vae,
        run_common_ksampler,
        sampler_options,
        vae_spatial_compression,
        vae_temporal_compression_decode,
    )
    from .hardware_ops import (
        hardware_info, plan_vram_budget, plan_visual_token_budget, plan_chunk_size,
    )
    from .temporal_ops import temporal_reconstruct
    from .dlss_nr_backend import inspect_dlss_nr, run_dlss_nr
else:  # pragma: no cover - direct local test import
    from comfy_compat import (
        apply_controlnet as _apply_controlnet,
        decode_vae,
        encode_vae,
        run_common_ksampler,
        sampler_options,
        vae_spatial_compression,
        vae_temporal_compression_decode,
    )
    from hardware_ops import (
        hardware_info, plan_vram_budget, plan_visual_token_budget, plan_chunk_size,
    )
    from temporal_ops import temporal_reconstruct
    from dlss_nr_backend import inspect_dlss_nr, run_dlss_nr


def _sampler_options():
    return sampler_options()


def _unwrap_ksampler_result(value):
    """Normalize ComfyUI's tuple-wrapped common_ksampler return."""
    if isinstance(value, (tuple, list)):
        if not value:
            raise RuntimeError("ComfyUI KSampler returned an empty result.")
        value = value[0]
    if not isinstance(value, dict) or not isinstance(value.get("samples"), torch.Tensor):
        raise RuntimeError("ComfyUI KSampler returned an invalid LATENT.")
    return value


def _comfy_image_inference(
    image, model, vae, positive, negative, *, seed, steps, cfg,
    sampler_name, scheduler, denoise, control_net=None, control_image=None,
    control_strength=1.0, control_start=0.0, control_end=1.0,
    vae_tiling="Auto",
):
    """Run one native ComfyUI image batch without rewriting model semantics."""
    if model is None or vae is None or positive is None or negative is None:
        raise ValueError(
            "ComfyUI model fallback requires MODEL, VAE, positive CONDITIONING, "
            "and negative CONDITIONING inputs."
        )
    if not isinstance(image, torch.Tensor) or image.ndim != 4 or image.shape[-1] != 3:
        raise ValueError("image must be a ComfyUI RGB IMAGE [B,H,W,3].")
    if any(size < 1 for size in image.shape):
        raise ValueError("image batch, height, width and channel dimensions must be non-empty.")
    if vae_tiling not in {"Auto", "Enabled", "Disabled"}:
        raise ValueError("vae_tiling must be Auto, Enabled, or Disabled.")

    batch, height, width, _ = image.shape
    # Memory planning is advisory. Do not split model batches, alter seeds, or
    # slice conditioning: those are model/sampler semantics owned by ComfyUI.
    plan = plan_vram_budget(
        width=width, height=height, frames=batch,
        reserve_mb=1536, safety_margin=0.2, workload="heavy",
    )
    tile_size = max(64, (int(plan["tile_size"]) // 64) * 64)
    tile_overlap = min(64, tile_size // 4)
    decode_compression = vae_spatial_compression(vae, direction="decode", default=8)
    use_tiled_vae = (
        vae_tiling == "Enabled"
        or (
            vae_tiling == "Auto"
            and max(height, width) > max(768, int(plan["tile_size"]) * 2)
        )
    )

    # Only ComfyUI video VAEs advertise latent_dim == 3. Their temporal tile
    # arguments are in source-frame units; ordinary image VAEs receive no such args.
    is_video_vae = getattr(vae, "latent_dim", None) == 3
    temporal_encode_args = {"tile_t": 64, "overlap_t": 8} if is_video_vae else {}
    encoded, encode_tiled_used = encode_vae(
        vae,
        image,
        tiled=use_tiled_vae,
        tile_x=tile_size,
        tile_y=tile_size,
        overlap=tile_overlap,
        **temporal_encode_args,
    )
    if not isinstance(encoded, torch.Tensor):
        raise TypeError("VAE encoder must return a latent tensor.")
    latent = {"samples": encoded}

    positive_part, negative_part = positive, negative
    if control_net is not None:
        if control_image is None:
            raise ValueError("Connect control_image (for example depth_guide) with control_net.")
        if not isinstance(control_image, torch.Tensor) or control_image.ndim != 4:
            raise ValueError("control_image must be a ComfyUI IMAGE [B,H,W,C].")
        if control_image.shape[0] not in (1, batch):
            raise ValueError(
                "control_image batch must be 1 or match the image batch; "
                "automatic conditioning slicing is not performed."
            )
        positive_part, negative_part = _apply_controlnet(
            positive_part,
            negative_part,
            control_net,
            control_image,
            float(control_strength),
            float(control_start),
            float(control_end),
            vae=vae,
        )

    sampled = _unwrap_ksampler_result(run_common_ksampler(
        model, int(seed), int(steps), float(cfg), sampler_name, scheduler,
        positive_part, negative_part, latent, denoise=float(denoise),
    ))
    temporal_decode_args: dict[str, int | None] = {}
    if is_video_vae and sampled["samples"].ndim == 5:
        temporal_compression = vae_temporal_compression_decode(vae)
        if temporal_compression is not None:
            # Match ComfyUI's VAEDecodeTiled conversion from pixel-frame
            # settings (64/8) to the VAE's compressed latent-frame units.
            temporal_tile = max(2, 64 // temporal_compression)
            temporal_overlap = max(
                1, min(temporal_tile // 2, 8 // temporal_compression)
            )
            temporal_decode_args = {
                "tile_t": temporal_tile,
                "overlap_t": temporal_overlap,
            }
    decoded, decode_tiled_used = decode_vae(
        vae,
        sampled["samples"],
        tiled=use_tiled_vae,
        tile_x=max(1, tile_size // max(1, decode_compression)),
        tile_y=max(1, tile_size // max(1, decode_compression)),
        overlap=max(0, tile_overlap // max(1, decode_compression)),
        **temporal_decode_args,
    )
    if not isinstance(decoded, torch.Tensor):
        raise RuntimeError("VAE decoder did not return a tensor.")
    if decoded.ndim == 5 and decoded.shape[-1] == 3:
        # ComfyUI's core VAEDecodeTiled flattens [B,T,H,W,C] into IMAGE batch.
        decoded = decoded.reshape(-1, *decoded.shape[-3:])
    elif decoded.ndim != 4 or decoded.shape[-1] != 3:
        raise RuntimeError(
            "VAE decoder must return a ComfyUI RGB IMAGE [B,H,W,3] or "
            "video IMAGE batch [B,T,H,W,3]."
        )

    tiled_summary = "enabled" if encode_tiled_used and decode_tiled_used else (
        "partial" if encode_tiled_used or decode_tiled_used else "disabled"
    )
    report = (
        f"Native batch preserved: {batch} image(s); sampler invoked once with seed={int(seed)}. "
        f"VAE tiling={tiled_summary}; tiled encode={'on' if encode_tiled_used else 'off'}; "
        f"tiled decode={'on' if decode_tiled_used else 'off'}; "
        f"tile={tile_size}, overlap={tile_overlap}; "
        f"device={plan['name']} ({plan['device']}).\n"
        + plan["report"]
    )
    if use_tiled_vae and not (encode_tiled_used and decode_tiled_used):
        report += (
            "\nA compatible tiled signature was unavailable for at least one VAE direction; "
            "that direction used the VAE's standard method."
        )
    return decoded, report

class FlashAutoVRAMManager:
    """Inspect VRAM and recommend tile, video-window and visual-token budgets."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "width": ("INT", {"default": 1920, "min": 1, "max": 32768}),
                "height": ("INT", {"default": 1080, "min": 1, "max": 32768}),
                "frames": ("INT", {"default": 1, "min": 1, "max": 100000}),
                "workload": (["low", "balanced", "heavy"],),
                "reserve_mb": ("INT", {"default": 1536, "min": 0, "max": 262144}),
                "safety_margin": ("FLOAT", {"default": 0.2, "min": 0.0, "max": 0.8, "step": 0.05}),
                "apply_memory_caps": ("BOOLEAN", {"default": True}),
                "ram_limit_percent": ("FLOAT", {"default": 50.0, "min": 0.0, "max": 100.0, "step": 1.0}),
                "vram_limit_percent": ("FLOAT", {"default": 50.0, "min": 0.0, "max": 100.0, "step": 1.0}),
                "max_visual_tokens": ("INT", {"default": 262144, "min": 0, "max": 2147483647, "step": 1024}),
                "vae_scale": ("INT", {"default": 8, "min": 1, "max": 128}),
                "latent_patch_size": ("INT", {"default": 1, "min": 1, "max": 32}),
                "token_policy": (["Preserve resolution", "Preserve frames"],),
            }
        }

    RETURN_TYPES = (
        "INT", "INT", "INT", "INT", "STRING",
        "INT", "INT", "INT", "INT", "INT", "STRING",
    )
    RETURN_NAMES = (
        "tile_size", "tile_overlap", "tile_batch", "video_window_frames", "memory_report",
        "estimated_visual_tokens", "recommended_visual_tokens",
        "recommended_width", "recommended_height", "recommended_frames", "token_report",
    )
    FUNCTION = "plan"
    CATEGORY = "Flash/Neural Rendering/Hardware"
    DESCRIPTION = (
        "Inspect ComfyUI VRAM and recommend tile/video settings. Estimate visual latent tokens "
        "using VAE scale and latent patch size, then recommend a resolution/frame limit for a configurable "
        "token budget. Token limits are advisory; connect the recommended dimensions/frame count "
        "to downstream nodes to enforce them."
    )

    def plan(
        self, width, height, frames, workload, reserve_mb, safety_margin,
        max_visual_tokens=262144, vae_scale=8, latent_patch_size=1,
        token_policy="Preserve resolution", apply_memory_caps=True,
        ram_limit_percent=50.0, vram_limit_percent=50.0,
    ):
        result = plan_vram_budget(
            width=width, height=height, frames=frames, workload=workload,
            reserve_mb=reserve_mb, safety_margin=safety_margin,
            apply_memory_caps=apply_memory_caps,
            ram_limit_percent=ram_limit_percent,
            vram_limit_percent=vram_limit_percent,
        )
        token_plan = plan_visual_token_budget(
            width=width, height=height, frames=frames,
            max_visual_tokens=max_visual_tokens, vae_scale=vae_scale,
            latent_patch_size=latent_patch_size, policy=token_policy,
        )

        # Feed the token cap into the downstream batch/window recommendations
        # without altering or dropping the source image/video in this inspector node.
        tile_batch = max(1, min(int(result["tile_batch"]), token_plan["recommended_frames"]))
        video_window = max(
            1, min(int(result["video_window_frames"]), token_plan["recommended_frames"])
        )
        memory_report = result["report"] + "\n" + token_plan["report"]
        return (
            result["tile_size"], result["tile_overlap"], tile_batch, video_window,
            memory_report, token_plan["estimated_tokens"], token_plan["recommended_tokens"],
            token_plan["recommended_width"], token_plan["recommended_height"],
            token_plan["recommended_frames"], token_plan["report"],
        )

class FlashChunkSizeTuner:
    """Recommend frame chunk size and overlap from current capped memory headroom."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "width": ("INT", {"default": 1920, "min": 1, "max": 32768}),
                "height": ("INT", {"default": 1080, "min": 1, "max": 32768}),
                "frames": ("INT", {"default": 24, "min": 1, "max": 100000}),
                "workload": (["low", "balanced", "heavy"],),
                "reserve_mb": ("INT", {"default": 1536, "min": 0, "max": 262144}),
                "safety_margin": ("FLOAT", {"default": 0.2, "min": 0.0, "max": 0.8, "step": 0.05}),
                "apply_memory_caps": ("BOOLEAN", {"default": True}),
                "ram_limit_percent": ("FLOAT", {"default": 50.0, "min": 0.0, "max": 100.0, "step": 1.0}),
                "vram_limit_percent": ("FLOAT", {"default": 50.0, "min": 0.0, "max": 100.0, "step": 1.0}),
                "estimated_mb_per_frame": ("INT", {"default": 512, "min": 1, "max": 1048576}),
                "preferred_chunk_size": ("INT", {"default": 16, "min": 1, "max": 512}),
                "maximum_chunk_size": ("INT", {"default": 32, "min": 1, "max": 512}),
                "overlap_percent": ("FLOAT", {"default": 10.0, "min": 0.0, "max": 50.0, "step": 1.0}),
            }
        }

    RETURN_TYPES = ("INT", "INT", "INT", "INT", "INT", "STRING")
    RETURN_NAMES = (
        "chunk_size", "chunk_overlap", "chunk_count",
        "usable_memory_mb", "estimated_chunk_memory_mb", "chunk_report",
    )
    FUNCTION = "tune"
    CATEGORY = "Flash/Neural Rendering/Hardware"
    DESCRIPTION = (
        "Tune a frame chunk size using the Auto VRAM planner, RAM/VRAM occupancy ceilings "
        "and a configurable working-set estimate per frame. Outputs integer chunk/overlap "
        "settings and an estimate; wire them into downstream chunking nodes. This node "
        "recommends settings only and does not allocate, lock, or split memory/data."
    )

    def tune(
        self, width, height, frames, workload, reserve_mb, safety_margin,
        apply_memory_caps=True, ram_limit_percent=50.0, vram_limit_percent=50.0,
        estimated_mb_per_frame=512, preferred_chunk_size=16,
        maximum_chunk_size=32, overlap_percent=10.0,
    ):
        result = plan_chunk_size(
            width=width, height=height, frames=frames, workload=workload,
            reserve_mb=reserve_mb, safety_margin=safety_margin,
            apply_memory_caps=apply_memory_caps,
            ram_limit_percent=ram_limit_percent,
            vram_limit_percent=vram_limit_percent,
            estimated_mb_per_frame=estimated_mb_per_frame,
            preferred_chunk_size=preferred_chunk_size,
            maximum_chunk_size=maximum_chunk_size,
            overlap_percent=overlap_percent,
        )
        return (
            result["chunk_size"], result["chunk_overlap"], result["chunk_count"],
            result["usable_memory_mb"], result["estimated_chunk_memory_mb"],
            result["report"],
        )


class FlashComfyModelRender:
    """Run real ComfyUI image-to-image inference with a connected diffusion model."""

    @classmethod
    def INPUT_TYPES(cls):
        samplers, schedulers = _sampler_options()
        return {
            "required": {
                "image": ("IMAGE",),
                "model": ("MODEL",),
                "vae": ("VAE",),
                "positive": ("CONDITIONING",),
                "negative": ("CONDITIONING",),
                "steps": ("INT", {"default": 20, "min": 1, "max": 200}),
                "cfg": ("FLOAT", {"default": 5.0, "min": 0.0, "max": 30.0, "step": 0.1}),
                "sampler_name": (samplers,),
                "scheduler": (schedulers,),
                "denoise": ("FLOAT", {"default": 0.35, "min": 0.0, "max": 1.0, "step": 0.01}),
                "vae_tiling": (["Auto", "Enabled", "Disabled"],),
            },
            "optional": {
                "control_net": ("CONTROL_NET",),
                "control_image": ("IMAGE",),
                "control_strength": ("FLOAT", {"default": 0.7, "min": 0.0, "max": 2.0, "step": 0.01}),
                "control_start": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.01}),
                "control_end": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01}),
            },
        }

    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("rendered_image", "inference_report")
    FUNCTION = "render"
    CATEGORY = "Flash/Neural Rendering/Inference"
    DESCRIPTION = (
        "Encode an image with the connected VAE and run the actual connected ComfyUI "
        "MODEL through the native KSampler, optionally with ControlNet conditioning."
    )

    def render(
        self, image, model, vae, positive, negative, steps, cfg,
        sampler_name, scheduler, denoise, vae_tiling, control_net=None, control_image=None,
        control_strength=0.7, control_start=0.0, control_end=1.0,
    ):
        seed = fresh_execution_seed()
        result, memory_report = _comfy_image_inference(
            image, model, vae, positive, negative,
            seed=seed, steps=steps, cfg=cfg, sampler_name=sampler_name,
            scheduler=scheduler, denoise=denoise, control_net=control_net,
            control_image=control_image, control_strength=control_strength,
            control_start=control_start, control_end=control_end,
            vae_tiling=vae_tiling,
        )
        info = hardware_info()
        report = (
            "Backend: ComfyUI model inference (VAE encode -> native KSampler -> VAE decode)\n"
            f"Device: {info['name']} ({info['device']}); vendor={info['vendor']}\n"
            f"Sampler: {sampler_name}/{scheduler}; steps={steps}; CFG={cfg}; denoise={denoise}; seed automatically generated\n"
            f"ControlNet: {'enabled' if control_net is not None else 'not connected'}\n"
            "Model placement, precision and offload remain controlled by ComfyUI.\n"
            + memory_report
        )
        return (result, report)


class FlashNeuralRenderAuto:
    """Automatically use real NVIDIA NR when ready, otherwise a connected Comfy model."""

    @classmethod
    def INPUT_TYPES(cls):
        samplers, schedulers = _sampler_options()
        return {
            "required": {
                "image": ("IMAGE",),
                "backend": (["Auto (DLSS NR if supported)", "NVIDIA DLSS NR only", "ComfyUI model only"],),
                "steps": ("INT", {"default": 20, "min": 1, "max": 200}),
                "cfg": ("FLOAT", {"default": 5.0, "min": 0.0, "max": 30.0, "step": 0.1}),
                "sampler_name": (samplers,),
                "scheduler": (schedulers,),
                "denoise": ("FLOAT", {"default": 0.35, "min": 0.0, "max": 1.0, "step": 0.01}),
                "vae_tiling": (["Auto", "Enabled", "Disabled"],),
                "style": ([0, 1, 2],),
                "style_strength": ("FLOAT", {"default": 0.7, "min": 0.0, "max": 1.0, "step": 0.01}),
                "intensity": ("FLOAT", {"default": 0.8, "min": 0.0, "max": 1.0, "step": 0.01}),
                "local_structure": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.01}),
                "skin_structure": ("FLOAT", {"default": -1.0, "min": -1.0, "max": 2.0, "step": 0.01}),
                "depth_inverted": ("BOOLEAN", {"default": False}),
            },
            "optional": {
                "runtime_config": ("STRING", {"default": "", "multiline": False}),
                "depth": ("IMAGE",),
                "motion_vectors": ("IMAGE",),
                "effect_mask": ("MASK",),
                "model": ("MODEL",),
                "vae": ("VAE",),
                "positive": ("CONDITIONING",),
                "negative": ("CONDITIONING",),
                "control_net": ("CONTROL_NET",),
                "control_image": ("IMAGE",),
            },
        }

    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("rendered_image", "backend_report")
    FUNCTION = "render"
    CATEGORY = "Flash/Neural Rendering/Inference"
    DESCRIPTION = (
        "Auto-select the configured NVIDIA DLSS-NR bridge only on a compatible RTX 50 "
        "system; use a connected ComfyUI diffusion MODEL on other supported backends."
    )

    def render(
        self, image, backend, steps, cfg, sampler_name, scheduler, denoise,
        vae_tiling, style, style_strength, intensity, local_structure, skin_structure,
        depth_inverted, runtime_config="", depth=None, motion_vectors=None,
        effect_mask=None, model=None, vae=None, positive=None, negative=None,
        control_net=None, control_image=None,
    ):
        dlss_inference_failure = None
        if backend != "ComfyUI model only":
            status = inspect_dlss_nr(runtime_config or None, probe=True)
            if status["ready"]:
                try:
                    result, report = run_dlss_nr(
                        image, runtime_config=runtime_config or None, depth=depth,
                        motion_vectors=motion_vectors, style=style,
                        style_strength=style_strength, intensity=intensity,
                        local_structure=local_structure, skin_structure=skin_structure,
                        depth_inverted=depth_inverted, effect_mask=effect_mask,
                    )
                    return (result, report)
                except Exception as exc:
                    if backend == "NVIDIA DLSS NR only":
                        raise
                    dlss_inference_failure = f"{type(exc).__name__}: {exc}"
            if backend == "NVIDIA DLSS NR only":
                raise RuntimeError(status["report"])
        else:
            status = None

        if control_image is None:
            control_image = depth
        seed = fresh_execution_seed()
        result, memory_report = _comfy_image_inference(
            image, model, vae, positive, negative, seed=seed, steps=steps,
            cfg=cfg, sampler_name=sampler_name, scheduler=scheduler,
            denoise=denoise, control_net=control_net, control_image=control_image,
            vae_tiling=vae_tiling,
        )
        if effect_mask is not None:
            mask = effect_mask.to(device=result.device, dtype=result.dtype)
            if mask.ndim == 2:
                mask = mask.unsqueeze(0)
            if mask.ndim != 3:
                raise ValueError("effect_mask must have shape [H,W] or [B,H,W].")
            if mask.shape[0] == 1 and result.shape[0] > 1:
                mask = mask.expand(result.shape[0], -1, -1)
            mask = torch.nn.functional.interpolate(
                mask[:, None], size=result.shape[1:3], mode="bilinear", align_corners=False
            ).permute(0, 2, 3, 1).clamp(0, 1)
            source = image.to(device=result.device, dtype=result.dtype)
            if source.shape[1:3] != result.shape[1:3]:
                source = torch.nn.functional.interpolate(
                    source.permute(0, 3, 1, 2), size=result.shape[1:3],
                    mode="bilinear", align_corners=False,
                ).permute(0, 2, 3, 1)
            result = torch.lerp(source, result, mask)
        info = hardware_info()
        report = (
            "Backend: ComfyUI diffusion-model fallback\n"
            f"Device: {info['name']} ({info['device']}); vendor={info['vendor']}\n"
            "Reason: NVIDIA DLSS-NR was not selected or its local runtime/hardware preflight did not pass.\n"
            "Inference used the connected ComfyUI MODEL and VAE; model placement/offload remain native.\n"
            + memory_report
        )
        if dlss_inference_failure is not None:
            report += "\nDLSS-NR inference failed; used ComfyUI fallback instead:\n" + dlss_inference_failure
        if status is not None:
            report += "\nDLSS-NR status:\n" + status["report"]
        return (result, report)


class FlashDLSSNRRuntimeStatus:
    """Read-only diagnostic for the user-configured proprietary DLSS-NR runtime."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {}, "optional": {
            "runtime_config": ("STRING", {"default": "", "multiline": False}),
        }}

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("runtime_report",)
    FUNCTION = "status"
    CATEGORY = "Flash/Neural Rendering/NVIDIA"
    OUTPUT_NODE = True

    def status(self, runtime_config=""):
        return (inspect_dlss_nr(runtime_config or None, probe=True)["report"],)


class FlashDLSSNRRender:
    """Strict NVIDIA-only node for the locally configured nvngx_dlssnr.dll bridge."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "style": ([0, 1, 2],),
                "style_strength": ("FLOAT", {"default": 0.7, "min": 0.0, "max": 1.0, "step": 0.01}),
                "intensity": ("FLOAT", {"default": 0.8, "min": 0.0, "max": 1.0, "step": 0.01}),
                "local_structure": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.01}),
                "skin_structure": ("FLOAT", {"default": -1.0, "min": -1.0, "max": 2.0, "step": 0.01}),
                "auto_mask": ("BOOLEAN", {"default": True}),
                "depth_inverted": ("BOOLEAN", {"default": False}),
                "motion_encoding": (["0.5-centered normalized", "pixel displacement"],),
            },
            "optional": {
                "runtime_config": ("STRING", {"default": "", "multiline": False}),
                "depth": ("IMAGE",),
                "motion_vectors": ("IMAGE",),
                "effect_mask": ("MASK",),
            },
        }

    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("rendered_image", "runtime_report")
    FUNCTION = "render"
    CATEGORY = "Flash/Neural Rendering/NVIDIA"
    DESCRIPTION = (
        "Run the user's local nvngx_dlssnr.dll through a configured x64 VapourSynth wrapper. "
        "Requires compatible Windows and GeForce RTX 50 hardware; the node does not install DLLs."
    )

    def render(
        self, image, style, style_strength, intensity, local_structure,
        skin_structure, auto_mask, depth_inverted, motion_encoding,
        runtime_config="", depth=None, motion_vectors=None, effect_mask=None,
    ):
        result, report = run_dlss_nr(
            image, runtime_config=runtime_config or None, depth=depth,
            motion_vectors=motion_vectors, motion_encoding=motion_encoding,
            style=style, style_strength=style_strength, intensity=intensity,
            local_structure=local_structure, skin_structure=skin_structure,
            auto_mask=auto_mask, depth_inverted=depth_inverted,
            effect_mask=effect_mask,
        )
        return (result, report)


class FlashTemporalVideoReconstruction:
    """Depth-aware, motion-reprojected temporal reconstruction for video IMAGE batches."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "frames": ("IMAGE",),
                "strength": ("FLOAT", {"default": 0.35, "min": 0.0, "max": 0.95, "step": 0.01}),
                "scene_cut_threshold": ("FLOAT", {"default": 0.22, "min": 0.01, "max": 1.0, "step": 0.01}),
                "depth_sensitivity": ("FLOAT", {"default": 12.0, "min": 0.0, "max": 100.0, "step": 0.5}),
                "motion_encoding": (["0.5-centered normalized", "pixel displacement"],),
            },
            "optional": {
                "motion_vectors": ("IMAGE",),
                "depth": ("IMAGE",),
                "mask": ("MASK",),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("reconstructed_frames",)
    FUNCTION = "reconstruct"
    CATEGORY = "Flash/Neural Rendering/Temporal"
    DESCRIPTION = (
        "Reproject previous output with backward motion, reject depth-disocclusion "
        "mismatches and reset history at scene cuts."
    )

    def reconstruct(
        self, frames, strength, scene_cut_threshold, depth_sensitivity,
        motion_encoding, motion_vectors=None, depth=None, mask=None,
    ):
        return (temporal_reconstruct(
            frames, motion_vectors=motion_vectors, depth=depth, mask=mask,
            strength=strength, scene_cut_threshold=scene_cut_threshold,
            depth_sensitivity=depth_sensitivity, motion_encoding=motion_encoding,
        ),)


class FlashVideoDiffusionSampler:
    """Run the entire video latent through ComfyUI's native sampler.

    Generic temporal slicing is intentionally not inferred from memory budget:
    model attention, positional encodings, noise and conditioning semantics vary.
    """
    @classmethod
    def INPUT_TYPES(cls):
        samplers, schedulers = _sampler_options()
        return {
            "required": {
                "model": ("MODEL",),
                "positive": ("CONDITIONING",),
                "negative": ("CONDITIONING",),
                "latent_image": ("LATENT",),
                "steps": ("INT", {"default": 20, "min": 1, "max": 200}),
                "cfg": ("FLOAT", {"default": 5.0, "min": 0.0, "max": 30.0, "step": 0.1}),
                "sampler_name": (samplers,),
                "scheduler": (schedulers,),
                "denoise": ("FLOAT", {"default": 0.35, "min": 0.0, "max": 1.0, "step": 0.01}),
                # Retained to keep existing workflow widgets/JSON loadable. Generic
                # windowing is not safe without an explicit model-owned chunk API.
                "window_mode": (["Full sequence", "Automatic VRAM window", "Manual window"],),
                "window_frames": ("INT", {"default": 16, "min": 2, "max": 512}),
                "overlap_frames": ("INT", {"default": 4, "min": 0, "max": 128}),
            }
        }

    RETURN_TYPES = ("LATENT", "STRING")
    RETURN_NAMES = ("samples", "sampling_report")
    FUNCTION = "sample"
    CATEGORY = "Flash/Neural Rendering/Video"
    DESCRIPTION = (
        "Run the complete 5D video latent through the connected ComfyUI MODEL and native KSampler. "
        "Legacy window widgets remain loadable but generic temporal slicing is bypassed to preserve "
        "model attention, positional encodings, noise and conditioning."
    )

    def sample(
        self, model, positive, negative, latent_image, steps, cfg,
        sampler_name, scheduler, denoise, window_mode, window_frames, overlap_frames,
    ):
        if not isinstance(latent_image, dict) or not isinstance(latent_image.get("samples"), torch.Tensor):
            raise TypeError("latent_image must be a ComfyUI LATENT.")
        samples = latent_image["samples"]
        if samples.ndim != 5:
            raise ValueError("latent_image.samples must be a 5D video latent [B,C,T,H,W].")
        if any(size < 1 for size in samples.shape):
            raise ValueError("Video latent dimensions must be non-empty.")
        if window_mode not in {"Full sequence", "Automatic VRAM window", "Manual window"}:
            raise ValueError(f"Unknown window_mode: {window_mode!r}.")

        # The sampler receives exactly one complete latent and the original
        # conditioning. A fresh seed is generated internally so this node does
        # not require a seed widget in API-format workflows.
        seed = fresh_execution_seed()
        out = _unwrap_ksampler_result(run_common_ksampler(
            model, int(seed), int(steps), float(cfg), sampler_name, scheduler,
            positive, negative, latent_image, denoise=float(denoise),
        ))
        frames = int(samples.shape[2])
        if window_mode == "Full sequence":
            note = "Full-sequence mode requested."
        else:
            note = (
                f"{window_mode} ({int(window_frames)} frame(s), overlap={int(overlap_frames)}) "
                "requested, but generic temporal windowing was bypassed because no universal "
                "ComfyUI model-window contract exists."
            )
        return (
            out,
            f"Video sampler: native full sequence; {frames} frames; automatically generated seed={int(seed)}. "
            f"{note} Model execution and placement remain under ComfyUI control.",
        )


NODE_CLASS_MAPPINGS = {
    "FlashAutoVRAMManager": FlashAutoVRAMManager,
    "FlashChunkSizeTuner": FlashChunkSizeTuner,
    "FlashComfyModelRender": FlashComfyModelRender,
    "FlashNeuralRenderAuto": FlashNeuralRenderAuto,
    "FlashDLSSNRRuntimeStatus": FlashDLSSNRRuntimeStatus,
    "FlashDLSSNRRender": FlashDLSSNRRender,
    "FlashTemporalVideoReconstruction": FlashTemporalVideoReconstruction,
    "FlashVideoDiffusionSampler": FlashVideoDiffusionSampler,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "FlashAutoVRAMManager": "Flash Auto VRAM Manager",
    "FlashChunkSizeTuner": "Flash Chunk Size Tuner",
    "FlashComfyModelRender": "Flash ComfyUI Model Neural Render",
    "FlashNeuralRenderAuto": "Flash Neural Render (Auto GPU Backend)",
    "FlashDLSSNRRuntimeStatus": "Flash DLSS-NR Runtime Status",
    "FlashDLSSNRRender": "Flash NVIDIA DLSS Neural Rendering",
    "FlashTemporalVideoReconstruction": "Flash Temporal Video Reconstruction",
    "FlashVideoDiffusionSampler": "Flash Video Diffusion Sampler",
}
