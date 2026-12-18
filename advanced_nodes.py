"""Advanced ComfyUI nodes: model inference, DLSS routing, VRAM and video."""
from __future__ import annotations

import math
import torch

try:
    from .hardware_ops import hardware_info, plan_vram_budget, plan_visual_token_budget
    from .temporal_ops import temporal_reconstruct
    from .dlss_nr_backend import inspect_dlss_nr, run_dlss_nr
except ImportError:  # pragma: no cover
    from hardware_ops import hardware_info, plan_vram_budget, plan_visual_token_budget
    from temporal_ops import temporal_reconstruct
    from dlss_nr_backend import inspect_dlss_nr, run_dlss_nr


def _sampler_options():
    try:
        import comfy.samplers
        return list(comfy.samplers.KSampler.SAMPLERS), list(comfy.samplers.KSampler.SCHEDULERS)
    except Exception:
        return ["euler"], ["normal"]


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
    """Call ComfyUI's KSampler, memory manager and optional tiled VAE paths."""
    if model is None or vae is None or positive is None or negative is None:
        raise ValueError(
            "ComfyUI model fallback requires MODEL, VAE, positive CONDITIONING, "
            "and negative CONDITIONING inputs."
        )
    if not isinstance(image, torch.Tensor) or image.ndim != 4 or image.shape[-1] != 3:
        raise ValueError("image must be a ComfyUI RGB IMAGE [B,H,W,3].")
    import nodes as comfy_nodes
    if not hasattr(comfy_nodes, "common_ksampler"):
        raise RuntimeError("This ComfyUI build does not expose nodes.common_ksampler.")

    batch, height, width, _ = image.shape
    # The planner subtracts a safety reserve and recommends a conservative
    # micro-batch. KSampler still performs ComfyUI's own model placement/offload.
    # Active model allocations are already reflected in ComfyUI's free-memory
    # query. Keep a fixed reserve rather than subtracting model weights twice.
    model_reserve_mb = 1536
    plan = plan_vram_budget(
        width=width, height=height, frames=batch,
        reserve_mb=model_reserve_mb, safety_margin=0.2, workload="heavy",
    )
    batch_limit = max(1, min(batch, int(plan["tile_batch"])))
    tile_size = max(64, (int(plan["tile_size"]) // 64) * 64)
    tile_overlap = min(64, tile_size // 4)
    try:
        decode_compression = int(vae.spacial_compression_decode())
    except Exception:
        decode_compression = 8
    has_tiled_vae = callable(getattr(vae, "encode_tiled", None)) and callable(
        getattr(vae, "decode_tiled", None)
    )
    use_tiled_vae = (
        vae_tiling == "Enabled"
        or (
            vae_tiling == "Auto"
            and max(height, width) > max(768, int(plan["tile_size"]) * 2)
        )
    )
    if vae_tiling not in {"Auto", "Enabled", "Disabled"}:
        raise ValueError("vae_tiling must be Auto, Enabled, or Disabled.")
    if use_tiled_vae and not has_tiled_vae:
        use_tiled_vae = False

    outputs = []
    for batch_start in range(0, batch, batch_limit):
        batch_end = min(batch, batch_start + batch_limit)
        image_part = image[batch_start:batch_end]
        if use_tiled_vae:
            encoded = vae.encode_tiled(
                image_part, tile_x=tile_size, tile_y=tile_size, overlap=tile_overlap
            )
        else:
            encoded = vae.encode(image_part)
        if not isinstance(encoded, torch.Tensor):
            raise TypeError("VAE encoder must return a latent tensor.")
        latent = {"samples": encoded}

        control_part = control_image
        if control_part is not None and isinstance(control_part, torch.Tensor):
            if control_part.shape[0] == batch:
                control_part = control_part[batch_start:batch_end]
        positive_part, negative_part = positive, negative
        if control_net is not None:
            if control_part is None:
                raise ValueError("Connect control_image (for example depth_guide) with control_net.")
            if not hasattr(comfy_nodes, "ControlNetApplyAdvanced"):
                raise RuntimeError("This ComfyUI build does not expose ControlNetApplyAdvanced.")
            positive_part, negative_part = comfy_nodes.ControlNetApplyAdvanced().apply_controlnet(
                positive_part, negative_part, control_net, control_part,
                float(control_strength), float(control_start), float(control_end),
            )
        sampled = _unwrap_ksampler_result(comfy_nodes.common_ksampler(
            model, int(seed + batch_start), int(steps), float(cfg), sampler_name, scheduler,
            positive_part, negative_part, latent, denoise=float(denoise),
        ))
        if use_tiled_vae:
            decoded = vae.decode_tiled(
                sampled["samples"],
                tile_x=max(1, tile_size // max(1, decode_compression)),
                tile_y=max(1, tile_size // max(1, decode_compression)),
                overlap=max(0, tile_overlap // max(1, decode_compression)),
            )
        else:
            decoded = vae.decode(sampled["samples"])
        if not isinstance(decoded, torch.Tensor) or decoded.ndim != 4 or decoded.shape[-1] != 3:
            raise RuntimeError("VAE decoder did not return a ComfyUI RGB IMAGE.")
        outputs.append(decoded)

    output = torch.cat(outputs, dim=0) if len(outputs) > 1 else outputs[0]
    report = (
        f"Automatic memory plan: {batch_limit} image(s) per sampler pass; "
        f"VAE tiling={'enabled' if use_tiled_vae else 'disabled'}; "
        f"tile={tile_size}, overlap={tile_overlap}; "
        f"device={plan['name']} ({plan['device']}).\n"
        + plan["report"]
    )
    if vae_tiling == "Enabled" and not has_tiled_vae:
        report += "\nThe connected VAE does not expose tiled methods; its own ComfyUI fallback was used."
    return output, report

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
        token_policy="Preserve resolution",
    ):
        result = plan_vram_budget(
            width=width, height=height, frames=frames, workload=workload,
            reserve_mb=reserve_mb, safety_margin=safety_margin,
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
                "seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff}),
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
        self, image, model, vae, positive, negative, seed, steps, cfg,
        sampler_name, scheduler, denoise, vae_tiling, control_net=None, control_image=None,
        control_strength=0.7, control_start=0.0, control_end=1.0,
    ):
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
            f"Sampler: {sampler_name}/{scheduler}; steps={steps}; CFG={cfg}; denoise={denoise}\n"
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
                "seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff}),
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
        self, image, backend, seed, steps, cfg, sampler_name, scheduler, denoise,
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
    """Run a connected ComfyUI MODEL over a video latent, optionally in overlapping windows."""

    @classmethod
    def INPUT_TYPES(cls):
        samplers, schedulers = _sampler_options()
        return {
            "required": {
                "model": ("MODEL",),
                "positive": ("CONDITIONING",),
                "negative": ("CONDITIONING",),
                "latent_image": ("LATENT",),
                "seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff}),
                "steps": ("INT", {"default": 20, "min": 1, "max": 200}),
                "cfg": ("FLOAT", {"default": 5.0, "min": 0.0, "max": 30.0, "step": 0.1}),
                "sampler_name": (samplers,),
                "scheduler": (schedulers,),
                "denoise": ("FLOAT", {"default": 0.35, "min": 0.0, "max": 1.0, "step": 0.01}),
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
        "Run a connected ComfyUI video-capable MODEL on a 5D latent. Optional overlapping "
        "windows bound each sampler pass; use a model with matching temporal conditioning."
    )

    def sample(
        self, model, positive, negative, latent_image, seed, steps, cfg,
        sampler_name, scheduler, denoise, window_mode, window_frames, overlap_frames,
    ):
        import nodes as comfy_nodes
        if not hasattr(comfy_nodes, "common_ksampler"):
            raise RuntimeError("This ComfyUI build does not expose nodes.common_ksampler.")
        if not isinstance(latent_image, dict) or not isinstance(latent_image.get("samples"), torch.Tensor):
            raise TypeError("latent_image must be a ComfyUI LATENT.")
        samples = latent_image["samples"]
        if samples.ndim != 5:
            raise ValueError("latent_image.samples must be a 5D video latent [B,C,T,H,W].")
        frames = samples.shape[2]
        if window_mode == "Full sequence":
            window = frames
        elif window_mode == "Automatic VRAM window":
            plan = plan_vram_budget(
                width=samples.shape[-1] * 8, height=samples.shape[-2] * 8,
                frames=frames, workload="heavy",
            )
            window = min(frames, max(2, plan["video_window_frames"]))
        else:
            window = min(frames, int(window_frames))
        overlap = min(int(overlap_frames), max(0, (window - 1) // 2))
        if window >= frames:
            out = _unwrap_ksampler_result(comfy_nodes.common_ksampler(
                model, int(seed), int(steps), float(cfg), sampler_name, scheduler,
                positive, negative, latent_image, denoise=float(denoise),
            ))
            return (out, f"Video sampler: full sequence; {frames} frames; native ComfyUI model offload.")
        stride = max(1, window - overlap)
        starts = list(range(0, max(1, frames - window + 1), stride))
        final_start = max(0, frames - window)
        if not starts or starts[-1] != final_start:
            starts.append(final_start)
        accum = torch.zeros_like(samples, dtype=torch.float32)
        weights = torch.zeros((1, 1, frames, 1, 1), device=samples.device, dtype=torch.float32)
        reports = []
        for index, start in enumerate(starts):
            stop = min(frames, start + window)
            local = dict(latent_image)
            local["samples"] = samples[:, :, start:stop]
            noise_mask = latent_image.get("noise_mask")
            if isinstance(noise_mask, torch.Tensor) and noise_mask.ndim == 5 and noise_mask.shape[2] > 1:
                local["noise_mask"] = noise_mask[:, :, start:stop]
            result = _unwrap_ksampler_result(comfy_nodes.common_ksampler(
                model, int(seed + index), int(steps), float(cfg), sampler_name, scheduler,
                positive, negative, local, denoise=float(denoise),
            ))
            chunk = result["samples"].float()
            if chunk.shape != local["samples"].shape:
                raise RuntimeError(
                    "Video model changed latent chunk shape; overlapping-window mode requires "
                    "one-to-one temporal output."
                )
            length = stop - start
            weight = torch.ones((length,), device=samples.device, dtype=torch.float32)
            ramp = min(overlap, length // 2)
            if ramp and start > 0:
                weight[:ramp] = torch.linspace(1.0 / (ramp + 1), 1.0, ramp, device=samples.device)
            if ramp and stop < frames:
                weight[-ramp:] = torch.minimum(
                    weight[-ramp:],
                    torch.linspace(1.0, 1.0 / (ramp + 1), ramp, device=samples.device),
                )
            weight = weight.view(1, 1, length, 1, 1)
            accum[:, :, start:stop] += chunk * weight
            weights[:, :, start:stop] += weight
            reports.append(f"{start}:{stop}")
        output = accum / weights.clamp_min(1e-8)
        return (
            {**latent_image, "samples": output.to(dtype=samples.dtype)},
            f"Video sampler: overlapping windows; window={window}; overlap={overlap}; "
            f"windows={','.join(reports)}. Overlap blending reduces joins but does not guarantee "
            "temporal consistency; use a video-native model and its temporal conditioning.",
        )


NODE_CLASS_MAPPINGS = {
    "FlashAutoVRAMManager": FlashAutoVRAMManager,
    "FlashComfyModelRender": FlashComfyModelRender,
    "FlashNeuralRenderAuto": FlashNeuralRenderAuto,
    "FlashDLSSNRRuntimeStatus": FlashDLSSNRRuntimeStatus,
    "FlashDLSSNRRender": FlashDLSSNRRender,
    "FlashTemporalVideoReconstruction": FlashTemporalVideoReconstruction,
    "FlashVideoDiffusionSampler": FlashVideoDiffusionSampler,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "FlashAutoVRAMManager": "Flash Auto VRAM Manager",
    "FlashComfyModelRender": "Flash ComfyUI Model Neural Render",
    "FlashNeuralRenderAuto": "Flash Neural Render (Auto GPU Backend)",
    "FlashDLSSNRRuntimeStatus": "Flash DLSS-NR Runtime Status",
    "FlashDLSSNRRender": "Flash NVIDIA DLSS Neural Rendering",
    "FlashTemporalVideoReconstruction": "Flash Temporal Video Reconstruction",
    "FlashVideoDiffusionSampler": "Flash Video Diffusion Sampler",
}
