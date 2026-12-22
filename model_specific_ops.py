"""Architecture-aware ComfyUI helpers for MiniMax, Wan, Flux and other families."""

from __future__ import annotations

import json
import math
import re
from typing import Any

import torch
import torch.nn.functional as F


MODEL_PROFILES: dict[str, dict[str, Any]] = {
    "minimax": {
        "name": "MiniMax H3 / H3 Image",
        "aliases": ("MiniMaxH3", "MiniMaxH3Model", "MiniMaxH3Image"),
        "width": 1344, "height": 768, "width_multiple": 32, "height_multiple": 32,
        "frame_offset": 5, "frame_multiple": 17, "temporal_factor": 17,
        "spatial_token": 32, "latent_channels": 24, "spatial_compression": 16,
        "steps": 28, "cfg": 1.0, "guidance": 1.0, "sampler": "euler", "scheduler": "simple",
        "fps": 24, "precision_bytes": 2, "activation_factor": 18,
        "prompt_guide": "Describe subject, scene, camera movement, temporal action, sound effects, ambience and dialogue as one continuous audiovisual event.",
        "negative_default": "flicker, identity drift, abrupt cuts, inconsistent motion, duplicated subjects, distorted anatomy, broken audio sync",
    },
    "wan": {
        "name": "Wan 2.1 / Wan 2.2 / Wan variants",
        "aliases": ("WAN21", "WAN22", "WanModel", "WanModel_S2V", "WAN21_Vace", "WAN22_Animate", "WAN21_Camera"),
        "width": 832, "height": 480, "width_multiple": 16, "height_multiple": 16,
        "frame_offset": 1, "frame_multiple": 4, "temporal_factor": 4,
        "spatial_token": 16, "latent_channels": 16, "spatial_compression": 8,
        "steps": 30, "cfg": 5.0, "guidance": 5.0, "sampler": "euler", "scheduler": "simple",
        "fps": 16, "precision_bytes": 2, "activation_factor": 16,
        "prompt_guide": "Describe the scene, subject identity, physical action, camera movement, shot composition and motion continuity. Keep actions temporally ordered.",
        "negative_default": "flicker, frame warping, identity drift, extra limbs, duplicated objects, abrupt camera jumps, low-detail motion",
    },
    "flux": {
        "name": "FLUX.1 / FLUX.2 / FLUX.3 / Kontext",
        "aliases": ("Flux", "Flux2", "Flux3"),
        "width": 1024, "height": 1024, "width_multiple": 16, "height_multiple": 16,
        "frame_offset": 1, "frame_multiple": 1, "temporal_factor": 1,
        "spatial_token": 16, "latent_channels": 16, "spatial_compression": 8,
        "steps": 24, "cfg": 1.0, "guidance": 3.5, "sampler": "euler", "scheduler": "simple",
        "fps": 1, "precision_bytes": 2, "activation_factor": 14,
        "prompt_guide": "Describe subject, composition, materials, lighting, lens, palette, typography and fine visual details in direct natural language.",
        "negative_default": "unwanted text, watermark, signature, malformed hands, inconsistent perspective, low-detail artifacts",
    },
    "qwen": {
        "name": "Qwen Image / Qwen Image Edit / Qwen Image 2.1",
        "aliases": ("QwenImage", "QwenImage21"),
        "width": 1024, "height": 1024, "width_multiple": 32, "height_multiple": 32,
        "frame_offset": 1, "frame_multiple": 1, "temporal_factor": 1,
        "spatial_token": 16, "latent_channels": 64, "spatial_compression": 16,
        "steps": 28, "cfg": 4.0, "guidance": 4.0, "sampler": "euler", "scheduler": "simple",
        "fps": 1, "precision_bytes": 2, "activation_factor": 14,
        "prompt_guide": "State the requested change precisely. Identify each reference image, preserve features that should remain unchanged and describe the desired final composition.",
        "negative_default": "unrequested edits, lost identity, altered text, incorrect object count, inconsistent perspective, artifacts",
    },
    "hunyuan": {
        "name": "Hunyuan Video / Hunyuan Video 1.5 / Hunyuan Image 2.1",
        "aliases": ("HunyuanVideo", "HunyuanVideo15", "HunyuanImage21"),
        "width": 1280, "height": 720, "width_multiple": 16, "height_multiple": 16,
        "frame_offset": 1, "frame_multiple": 4, "temporal_factor": 4,
        "spatial_token": 16, "latent_channels": 16, "spatial_compression": 8,
        "steps": 32, "cfg": 6.0, "guidance": 6.0, "sampler": "euler", "scheduler": "normal",
        "fps": 24, "precision_bytes": 2, "activation_factor": 16,
        "prompt_guide": "Describe a coherent cinematic shot with subject, environment, action, camera movement, lighting, atmosphere and temporal progression.",
        "negative_default": "temporal flicker, inconsistent character, warped faces, broken motion, excessive blur, duplicate objects",
    },
    "ltx": {
        "name": "LTX-Video / LTX-AV",
        "aliases": ("LTXV", "LTXAV"),
        "width": 768, "height": 512, "width_multiple": 32, "height_multiple": 32,
        "frame_offset": 1, "frame_multiple": 8, "temporal_factor": 8,
        "spatial_token": 32, "latent_channels": 128, "spatial_compression": 32,
        "steps": 28, "cfg": 3.0, "guidance": 3.0, "sampler": "euler", "scheduler": "normal",
        "fps": 24, "precision_bytes": 2, "activation_factor": 14,
        "prompt_guide": "Describe continuous motion, camera path, subject behavior, environment changes and optional synchronized sound in a concise temporal sequence.",
        "negative_default": "motion discontinuity, frame flicker, inconsistent subject, temporal artifacts, audio desynchronization",
    },
    "sd": {
        "name": "SDXL / SD 3.5",
        "aliases": ("SDXL", "SD3", "SD15", "SDXLRefiner"),
        "width": 1024, "height": 1024, "width_multiple": 8, "height_multiple": 8,
        "frame_offset": 1, "frame_multiple": 1, "temporal_factor": 1,
        "spatial_token": 16, "latent_channels": 4, "spatial_compression": 8,
        "steps": 30, "cfg": 6.5, "guidance": 6.5, "sampler": "dpmpp_2m", "scheduler": "karras",
        "fps": 1, "precision_bytes": 2, "activation_factor": 12,
        "prompt_guide": "Use clear subject-first phrasing, composition, environment, lighting, camera or medium, style and specific details.",
        "negative_default": "low quality, low resolution, malformed anatomy, distorted hands, artifacts, watermark, text errors",
    },
    "cosmos": {
        "name": "Cosmos Predict 2 / Cosmos Video / CogVideoX / Mochi",
        "aliases": ("CosmosVideo", "CosmosPredict2", "CogVideoX", "GenmoMochi"),
        "width": 1280, "height": 704, "width_multiple": 16, "height_multiple": 16,
        "frame_offset": 1, "frame_multiple": 8, "temporal_factor": 8,
        "spatial_token": 16, "latent_channels": 16, "spatial_compression": 8,
        "steps": 30, "cfg": 5.0, "guidance": 5.0, "sampler": "euler", "scheduler": "normal",
        "fps": 24, "precision_bytes": 2, "activation_factor": 16,
        "prompt_guide": "Describe physically plausible motion, object interactions, camera trajectory, environment dynamics and temporal cause-and-effect.",
        "negative_default": "physically impossible motion, temporal flicker, object teleportation, identity drift, inconsistent geometry",
    },
}


SCHEMAS: dict[str, tuple[dict[str, tuple], tuple[str, ...], tuple[str, ...], dict[str, tuple]]] = {
    "MODEL_CHECK": ({"model": ("MODEL",)}, ("STRING", "BOOLEAN"), ("report", "compatible"), {}),
    "MODEL_PROFILE": ({"model": ("MODEL",)}, ("STRING",), ("profile",), {}),
    "SIZE": ({"width": ("INT", {"default": 1024, "min": 16, "max": 8192}), "height": ("INT", {"default": 1024, "min": 16, "max": 8192})}, ("INT", "INT", "STRING"), ("width", "height", "report"), {"model": ("MODEL",)}),
    "FRAME": ({"frames": ("INT", {"default": 81, "min": 1, "max": 100000}), "fps": ("FLOAT", {"default": 24.0, "min": 0.1, "max": 240.0, "step": 0.1})}, ("INT", "INT", "FLOAT", "STRING"), ("aligned_frames", "latent_frames", "duration_seconds", "report"), {"model": ("MODEL",)}),
    "TOKEN": ({"width": ("INT", {"default": 1280, "min": 16, "max": 32768}), "height": ("INT", {"default": 720, "min": 16, "max": 32768}), "frames": ("INT", {"default": 81, "min": 1, "max": 100000}), "max_tokens": ("INT", {"default": 16384, "min": 256, "max": 10000000})}, ("INT", "FLOAT", "STRING"), ("estimated_tokens", "retained_budget", "report"), {"model": ("MODEL",)}),
    "MEMORY": ({"width": ("INT", {"default": 1280, "min": 16, "max": 32768}), "height": ("INT", {"default": 720, "min": 16, "max": 32768}), "frames": ("INT", {"default": 81, "min": 1, "max": 100000}), "budget_mb": ("INT", {"default": 8192, "min": 256, "max": 1048576})}, ("INT", "INT", "STRING"), ("recommended_window_frames", "estimated_mb_per_frame", "report"), {"model": ("MODEL",)}),
    "PROMPT": ({"prompt": ("STRING", {"default": "", "multiline": True}), "style": ("STRING", {"default": ""})}, ("STRING",), ("prompt",), {}),
    "NEGATIVE": ({"negative_prompt": ("STRING", {"default": "", "multiline": True})}, ("STRING",), ("negative_prompt",), {}),
    "ENCODE": ({"clip": ("CLIP",), "prompt": ("STRING", {"default": "", "multiline": True})}, ("CONDITIONING",), ("conditioning",), {}),
    "DUAL_ENCODE": ({"clip": ("CLIP",), "prompt_a": ("STRING", {"default": "", "multiline": True}), "prompt_b": ("STRING", {"default": "", "multiline": True}), "guidance": ("FLOAT", {"default": 3.5, "min": 0.0, "max": 100.0, "step": 0.1})}, ("CONDITIONING",), ("conditioning",), {}),
    "SAMPLING": ({"width": ("INT", {"default": 1024, "min": 16, "max": 8192}), "height": ("INT", {"default": 1024, "min": 16, "max": 8192}), "frames": ("INT", {"default": 1, "min": 1, "max": 100000})}, ("INT", "FLOAT", "FLOAT", "FLOAT", "STRING", "STRING", "STRING"), ("steps", "cfg", "denoise", "guidance", "sampler", "scheduler", "report"), {"model": ("MODEL",)}),
    "GUIDANCE": ({"conditioning": ("CONDITIONING",), "guidance": ("FLOAT", {"default": 3.5, "min": 0.0, "max": 100.0, "step": 0.1})}, ("CONDITIONING",), ("conditioning",), {}),
    "STRENGTH": ({"conditioning": ("CONDITIONING",), "strength": ("FLOAT", {"default": 1.0, "min": -4.0, "max": 4.0, "step": 0.01})}, ("CONDITIONING",), ("conditioning",), {}),
    "REFERENCE_RESIZE": ({"image": ("IMAGE",), "width": ("INT", {"default": 1024, "min": 16, "max": 8192}), "height": ("INT", {"default": 1024, "min": 16, "max": 8192}), "fit": (["cover", "contain", "stretch"],)}, ("IMAGE",), ("image",), {}),
    "REFERENCE_ENCODE": ({"conditioning": ("CONDITIONING",), "vae": ("VAE",), "image": ("IMAGE",)}, ("CONDITIONING", "LATENT"), ("conditioning", "reference_latent"), {}),
    "IMAGE_EDIT_ENCODE": ({"clip": ("CLIP",), "vae": ("VAE",), "image": ("IMAGE",), "prompt": ("STRING", {"default": "", "multiline": True})}, ("CONDITIONING", "LATENT"), ("conditioning", "reference_latent"), {}),
    "IMAGE_TO_VIDEO": ({"positive": ("CONDITIONING",), "negative": ("CONDITIONING",), "vae": ("VAE",), "width": ("INT", {"default": 832, "min": 16, "max": 8192}), "height": ("INT", {"default": 480, "min": 16, "max": 8192}), "frames": ("INT", {"default": 81, "min": 1, "max": 100000}), "batch_size": ("INT", {"default": 1, "min": 1, "max": 128})}, ("CONDITIONING", "CONDITIONING", "LATENT"), ("positive", "negative", "latent"), {"start_image": ("IMAGE",), "last_image": ("IMAGE",)}),
    "H3_IMAGE_TO_VIDEO": ({"clip": ("CLIP",), "vae": ("VAE",), "prompt": ("STRING", {"default": "", "multiline": True}), "width": ("INT", {"default": 1344, "min": 32, "max": 8192}), "height": ("INT", {"default": 768, "min": 32, "max": 8192}), "frames": ("INT", {"default": 124, "min": 5, "max": 3600, "step": 17})}, ("CONDITIONING", "LATENT"), ("positive", "latent"), {"first_frame": ("IMAGE",), "last_frame": ("IMAGE",)}),
    "EMPTY_LATENT": ({"width": ("INT", {"default": 1024, "min": 16, "max": 8192}), "height": ("INT", {"default": 1024, "min": 16, "max": 8192}), "frames": ("INT", {"default": 1, "min": 1, "max": 100000}), "batch_size": ("INT", {"default": 1, "min": 1, "max": 128})}, ("LATENT",), ("latent",), {"vae": ("VAE",), "model": ("MODEL",)}),
    "LATENT_INFO": ({"samples": ("LATENT",)}, ("INT", "INT", "INT", "INT", "STRING"), ("channels", "latent_frames", "height", "width", "report"), {}),
    "LATENT_WINDOW": ({"samples": ("LATENT",), "start_frame": ("INT", {"default": 0, "min": 0, "max": 100000}), "end_frame": ("INT", {"default": 16, "min": 1, "max": 100000})}, ("LATENT",), ("latent",), {}),
    "LATENT_NORMALIZE": ({"samples": ("LATENT",), "target_rms": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 10.0, "step": 0.01})}, ("LATENT",), ("latent",), {}),
    "H3_AV_PLAN": ({"width": ("INT", {"default": 1344, "min": 32, "max": 8192}), "height": ("INT", {"default": 768, "min": 32, "max": 8192}), "frames": ("INT", {"default": 124, "min": 5, "max": 3600}), "fps": ("FLOAT", {"default": 24.0, "min": 24.0, "max": 24.0})}, ("INT", "INT", "INT", "STRING"), ("video_channels", "video_latent_frames", "audio_latent_frames", "report"), {}),
    "H3_TIMELINE": ({"frame_positions": ("STRING", {"default": "0, 30, 60", "multiline": False}), "frame_count": ("INT", {"default": 124, "min": 5, "max": 100000})}, ("STRING",), ("timeline_json",), {}),
    "H3_AUDIO_GUIDE": ({"conditioning": ("CONDITIONING",), "latent": ("LATENT",), "audio": ("AUDIO",), "audio_vae": ("VAE",), "frame_idx": ("INT", {"default": 0, "min": -99999, "max": 99999})}, ("CONDITIONING",), ("conditioning",), {}),
    "H3_CHUNK": ({"free_vram_mb": ("INT", {"default": 8192, "min": 0, "max": 1048576}), "reserve_mb": ("INT", {"default": 1024, "min": 0, "max": 262144}), "preferred_rows": ("INT", {"default": 2048, "min": 256, "max": 65536, "step": 256})}, ("INT", "STRING"), ("chunk_rows", "report"), {}),
    "MUSIC3_AUDIO": ({"seconds": ("FLOAT", {"default": 30.0, "min": 0.04, "max": 360.0, "step": 0.04}), "batch_size": ("INT", {"default": 1, "min": 1, "max": 4096})}, ("LATENT", "FLOAT", "STRING"), ("latent", "duration_seconds", "report"), {}),
    "WAN_CONTROL": ({"positive": ("CONDITIONING",), "negative": ("CONDITIONING",), "vae": ("VAE",), "width": ("INT", {"default": 832, "min": 16, "max": 8192}), "height": ("INT", {"default": 480, "min": 16, "max": 8192}), "frames": ("INT", {"default": 81, "min": 1, "max": 100000}), "batch_size": ("INT", {"default": 1, "min": 1, "max": 4096})}, ("CONDITIONING", "CONDITIONING", "LATENT"), ("positive", "negative", "latent"), {"start_image": ("IMAGE",), "control_video": ("IMAGE",), "clip_vision_output": ("CLIP_VISION_OUTPUT",), "ref_image": ("IMAGE",)}),
    "WAN_VACE": ({"positive": ("CONDITIONING",), "negative": ("CONDITIONING",), "vae": ("VAE",), "width": ("INT", {"default": 832, "min": 16, "max": 8192}), "height": ("INT", {"default": 480, "min": 16, "max": 8192}), "frames": ("INT", {"default": 81, "min": 1, "max": 100000}), "batch_size": ("INT", {"default": 1, "min": 1, "max": 4096}), "strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1000.0, "step": 0.01})}, ("CONDITIONING", "CONDITIONING", "LATENT", "INT"), ("positive", "negative", "latent", "trim_latent"), {"control_video": ("IMAGE",), "control_masks": ("MASK",), "mask": ("MASK",), "reference_image": ("IMAGE",)}),
    "MODEL_ROUTER": ({"model_high": ("MODEL",), "model_low": ("MODEL",), "stage": (["high_noise", "low_noise"],)}, ("MODEL", "STRING"), ("model", "report"), {}),
    "CAMERA_PLAN": ({"frames": ("INT", {"default": 81, "min": 1, "max": 100000}), "pan_x": ("FLOAT", {"default": 0.0, "min": -1.0, "max": 1.0}), "pan_y": ("FLOAT", {"default": 0.0, "min": -1.0, "max": 1.0}), "zoom": ("FLOAT", {"default": 1.0, "min": 0.1, "max": 5.0}), "rotation": ("FLOAT", {"default": 0.0, "min": -180.0, "max": 180.0})}, ("STRING",), ("camera_curve_json",), {}),
    "INTERPOLATION_PLAN": ({"frames": ("INT", {"default": 81, "min": 1, "max": 100000}), "factor": ("INT", {"default": 2, "min": 2, "max": 8})}, ("INT", "STRING"), ("output_frames", "report"), {}),
    "FLUX_REF_METHOD": ({"conditioning": ("CONDITIONING",), "method": (["offset", "index", "uxo", "index_timestep_zero", "index_timestep_zero_isolated", "index_timestep_zero_text_start"],)}, ("CONDITIONING",), ("conditioning",), {}),
    "FLUX2_SIGMAS": ({"steps": ("INT", {"default": 20, "min": 1, "max": 4096}), "width": ("INT", {"default": 1024, "min": 16, "max": 32768}), "height": ("INT", {"default": 1024, "min": 16, "max": 32768})}, ("SIGMAS",), ("sigmas",), {}),
    "FLUX_KONTEXT": ({"image": ("IMAGE",)}, ("IMAGE", "INT", "INT"), ("image", "width", "height"), {}),
    "FLUX_LAYOUT": ({"prompt": ("STRING", {"default": "", "multiline": True}), "boxes": ("STRING", {"default": "subject:0.1,0.1,0.8,0.9", "multiline": True})}, ("STRING",), ("layout_prompt",), {}),
    "NO_GUIDANCE": ({"conditioning": ("CONDITIONING",)}, ("CONDITIONING",), ("conditioning",), {}),
    "QWEN_1MP": ({"image": ("IMAGE",)}, ("IMAGE", "INT", "INT"), ("image", "width", "height"), {}),
    "QWEN_MULTI_REF": ({"conditioning": ("CONDITIONING",), "vae": ("VAE",)}, ("CONDITIONING", "STRING"), ("conditioning", "report"), {"image1": ("IMAGE",), "image2": ("IMAGE",), "image3": ("IMAGE",)}),
    "QWEN_EDIT": ({"prompt": ("STRING", {"default": "", "multiline": True})}, ("STRING",), ("edit_instruction",), {}),
    "QWEN_VISION": ({"width": ("INT", {"default": 1024, "min": 32, "max": 8192}), "height": ("INT", {"default": 1024, "min": 32, "max": 8192}), "image_count": ("INT", {"default": 1, "min": 0, "max": 64})}, ("INT", "STRING"), ("estimated_vision_tokens", "report"), {}),
    "QWEN_LAYERED": ({"layers": ("INT", {"default": 4, "min": 1, "max": 64}), "alpha_output": ("BOOLEAN", {"default": True})}, ("STRING",), ("layer_plan",), {}),
    "HUNYUAN_SR": ({"width": ("INT", {"default": 1280, "min": 16, "max": 32768}), "height": ("INT", {"default": 720, "min": 16, "max": 32768}), "scale": ("INT", {"default": 2, "min": 2, "max": 4})}, ("INT", "INT", "INT", "STRING"), ("width", "height", "tile_size", "report"), {}),
    "MODEL_SWITCH": ({"base_model": ("MODEL",), "refiner_model": ("MODEL",), "progress": ("FLOAT", {"default": 0.8, "min": 0.0, "max": 1.0, "step": 0.01})}, ("MODEL", "STRING"), ("selected_model", "report"), {}),
    "HUNYUAN15_I2V": ({"positive": ("CONDITIONING",), "negative": ("CONDITIONING",), "vae": ("VAE",), "image": ("IMAGE",), "width": ("INT", {"default": 1280, "min": 16, "max": 8192}), "height": ("INT", {"default": 720, "min": 16, "max": 8192}), "frames": ("INT", {"default": 129, "min": 1, "max": 100000}), "batch_size": ("INT", {"default": 1, "min": 1, "max": 128})}, ("CONDITIONING", "CONDITIONING", "LATENT"), ("positive", "negative", "latent"), {"clip_vision_output": ("CLIP_VISION_OUTPUT",)}),
    "HUNYUAN_TEMPORAL": ({"width": ("INT", {"default": 1280, "min": 16, "max": 32768}), "height": ("INT", {"default": 720, "min": 16, "max": 32768}), "frames": ("INT", {"default": 129, "min": 1, "max": 100000}), "max_tokens": ("INT", {"default": 32768, "min": 256, "max": 10000000})}, ("INT", "INT", "STRING"), ("latent_frames", "video_tokens", "report"), {}),
    "HUNYUAN_ENCODE": ({"clip": ("CLIP",), "prompt": ("STRING", {"default": "", "multiline": True})}, ("CONDITIONING",), ("conditioning",), {}),
    "LTX_DURATION": ({"frames": ("INT", {"default": 97, "min": 1, "max": 100000}), "fps": ("FLOAT", {"default": 24.0, "min": 0.1, "max": 240.0, "step": 0.1})}, ("INT", "FLOAT", "STRING"), ("aligned_frames", "seconds", "report"), {}),
    "LTX_AUDIO_PLAN": ({"seconds": ("FLOAT", {"default": 5.0, "min": 0.04, "max": 600.0}), "fps": ("FLOAT", {"default": 24.0, "min": 0.1, "max": 240.0})}, ("INT", "INT", "STRING"), ("video_frames", "audio_latent_frames", "report"), {}),
    "NESTED_SPLIT": ({"samples": ("LATENT",)}, ("LATENT", "LATENT", "STRING"), ("video_or_primary", "audio_or_secondary", "report"), {}),
    "GUIDE_TIMELINE": ({"frame_positions": ("STRING", {"default": "0, 24, 48", "multiline": False}), "frame_count": ("INT", {"default": 97, "min": 1, "max": 100000})}, ("STRING",), ("timeline_json",), {}),
    "LTX_SPATIOTEMPORAL": ({"width": ("INT", {"default": 768, "min": 32, "max": 32768}), "height": ("INT", {"default": 512, "min": 32, "max": 32768}), "frames": ("INT", {"default": 97, "min": 1, "max": 100000}), "budget_mb": ("INT", {"default": 8192, "min": 256, "max": 1048576})}, ("INT", "INT", "STRING"), ("temporal_window", "estimated_tokens", "report"), {}),
    "SDXL_SIZE": ({"conditioning": ("CONDITIONING",), "width": ("INT", {"default": 1024, "min": 64, "max": 8192}), "height": ("INT", {"default": 1024, "min": 64, "max": 8192}), "crop_x": ("INT", {"default": 0, "min": 0, "max": 8192}), "crop_y": ("INT", {"default": 0, "min": 0, "max": 8192})}, ("CONDITIONING",), ("conditioning",), {}),
    "SD3_TRIPLE_ENCODE": ({"clip": ("CLIP",), "clip_l": ("STRING", {"default": "", "multiline": True}), "clip_g": ("STRING", {"default": "", "multiline": True}), "t5xxl": ("STRING", {"default": "", "multiline": True})}, ("CONDITIONING",), ("conditioning",), {}),
    "SD_AREA": ({"width": ("INT", {"default": 1024, "min": 64, "max": 8192}), "height": ("INT", {"default": 1024, "min": 64, "max": 8192}), "area_fraction": ("FLOAT", {"default": 0.5, "min": 0.01, "max": 1.0, "step": 0.01})}, ("INT", "INT", "STRING"), ("area_width", "area_height", "report"), {}),
    "SD_REF_SWITCH": ({"base_model": ("MODEL",), "refiner_model": ("MODEL",), "denoise": ("FLOAT", {"default": 0.2, "min": 0.0, "max": 1.0, "step": 0.01})}, ("MODEL", "STRING"), ("selected_model", "report"), {}),
    "SD_SKIP_GUIDANCE": ({"conditioning": ("CONDITIONING",), "scale": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 10.0, "step": 0.1}), "layers": ("STRING", {"default": "7,8,9", "multiline": False})}, ("CONDITIONING", "STRING"), ("conditioning", "report"), {}),
    "COSMOS_GRID": ({"frames": ("INT", {"default": 121, "min": 1, "max": 100000}), "fps": ("FLOAT", {"default": 24.0, "min": 0.1, "max": 240.0, "step": 0.1})}, ("INT", "INT", "FLOAT", "STRING"), ("aligned_frames", "latent_frames", "duration_seconds", "report"), {}),
    "MOCHI_GRID": ({"frames": ("INT", {"default": 25, "min": 1, "max": 100000}), "fps": ("FLOAT", {"default": 24.0, "min": 0.1, "max": 240.0, "step": 0.1})}, ("INT", "INT", "FLOAT", "STRING"), ("aligned_frames", "latent_frames", "duration_seconds", "report"), {}),
    "COG_GRID": ({"frames": ("INT", {"default": 49, "min": 1, "max": 100000}), "fps": ("FLOAT", {"default": 24.0, "min": 0.1, "max": 240.0, "step": 0.1})}, ("INT", "INT", "FLOAT", "STRING"), ("aligned_frames", "latent_frames", "duration_seconds", "report"), {}),
    "COSMOS_I2V": ({"vae": ("VAE",), "width": ("INT", {"default": 1280, "min": 16, "max": 8192}), "height": ("INT", {"default": 704, "min": 16, "max": 8192}), "frames": ("INT", {"default": 121, "min": 1, "max": 100000}), "batch_size": ("INT", {"default": 1, "min": 1, "max": 128})}, ("LATENT",), ("latent",), {"start_image": ("IMAGE",), "end_image": ("IMAGE",)}),
    "COSMOS_WINDOW": ({"samples": ("LATENT",), "window_frames": ("INT", {"default": 16, "min": 1, "max": 100000}), "overlap": ("INT", {"default": 2, "min": 0, "max": 100000})}, ("STRING",), ("window_plan",), {}),
}


def _model_objects(model: Any) -> list[Any]:
    objects: list[Any] = []
    if model is not None:
        objects.append(model)
        getter = getattr(model, "get_model_object", None)
        if callable(getter):
            for object_name in ("diffusion_model", "model_config"):
                try:
                    obj = getter(object_name)
                    if obj is not None:
                        objects.append(obj)
                except Exception:
                    pass
        inner = getattr(model, "model", None)
        if inner is not None:
            objects.append(inner)
            for attribute in ("diffusion_model", "model_config"):
                obj = getattr(inner, attribute, None)
                if obj is not None:
                    objects.append(obj)
        config = getattr(model, "model_config", None)
        if config is not None:
            objects.append(config)
    return objects


def _class_names(model: Any) -> set[str]:
    names: set[str] = set()
    for obj in _model_objects(model):
        for cls in type(obj).__mro__:
            names.add(cls.__name__.lower())
            names.add(f"{cls.__module__}.{cls.__name__}".lower())
    return names


def model_matches_family(model: Any, family: str) -> bool:
    if model is None or family not in MODEL_PROFILES:
        return False
    names = _class_names(model)
    if not names:
        return False
    aliases = tuple(alias.lower() for alias in MODEL_PROFILES[family]["aliases"])
    return any(alias in name for alias in aliases for name in names)


NATIVE_EMPTY_LATENT_VARIANTS = {
    # These current native ComfyUI models have conventional 2D image latents
    # compatible with the FLUX-family Empty Latent operation. They are only
    # accepted on that operation; they are not treated as FLUX samplers/models.
    "flux": (
        "zimage", "pixelditt2i", "pid", "hidreamo1", "sensenovau15",
        "chroma", "omnigen2", "boogu", "ideogram4", "mossimage",
        "fibo2", "mageflow", "kandinsky5image", "longcatimage", "ernieimage",
    ),
    # These use ordinary 3D video latents and expose their native format in
    # ComfyUI's ModelPatcher latent_format object.
    "wan": ("pan2", "seedvr2"),
    "hunyuan": ("kandinsky5",),
}


def _native_empty_latent_variant_family(model: Any) -> str | None:
    names = _class_names(model)
    if not names:
        return None

    # These formats are multimodal/audio or structured-3D payloads, not normal
    # image/video diffusion tensors. Keep them on their dedicated native nodes.
    excluded = (
        "minimaxh3", "aceaudio", "acemusicflash", "yue2", "minimaxmusic3",
        "trellis2", "direct3d", "triposplat", "hunyuan3d",
        "qwenimage", "anima", "krea2", "joyimage", "mingimage",
    )
    if any(token in name for token in excluded for name in names):
        return None
    if any("kandinsky5image" in name for name in names):
        return "flux"

    for family, aliases in NATIVE_EMPTY_LATENT_VARIANTS.items():
        if any(alias in name for alias in aliases for name in names):
            return family

    native = _native_latent_metadata(model)
    if native is None:
        return None
    format_name = native["format_name"].lower()
    if any(token in format_name for token in ("minimaxh3", "aceaudio", "acemusicflash", "yue2", "minimaxmusic3", "trellis", "direct3d", "triposplat", "hunyuan3d")):
        return None
    if native["dimensions"] == 2:
        # Shape-only creation is safe for conventional native 2D image latents:
        # exact channels and compression are taken from the loaded model.
        return "flux"
    if native["dimensions"] == 3:
        # Shape-only creation is safe for conventional native 3D video latents.
        return "wan"
    return None


def _native_latent_metadata(model: Any) -> dict[str, Any] | None:
    """Read the actual native ComfyUI latent_format contract when available."""
    if model is None:
        return None
    candidates = []
    getter = getattr(model, "get_model_object", None)
    if callable(getter):
        try:
            candidates.append(getter("latent_format"))
        except Exception:
            pass
    for obj in _model_objects(model):
        latent_format = getattr(obj, "latent_format", None)
        if latent_format is not None:
            candidates.append(latent_format)
    for latent_format in candidates:
        try:
            channels = int(getattr(latent_format, "latent_channels"))
            dimensions = int(getattr(latent_format, "latent_dimensions", 2))
            spatial = int(getattr(latent_format, "spacial_downscale_ratio", 8))
            temporal = int(getattr(latent_format, "temporal_downscale_ratio", 1))
        except (AttributeError, TypeError, ValueError, OverflowError):
            continue
        if channels > 0 and dimensions in (1, 2, 3) and spatial > 0 and temporal > 0:
            return {
                "channels": channels,
                "dimensions": dimensions,
                "spatial_compression": spatial,
                "temporal_factor": temporal,
                "format_name": getattr(
                    latent_format,
                    "format_name",
                    getattr(latent_format, "__name__", type(latent_format).__name__),
                ),
            }
    return None


def _profile_for_model(family: str, model: Any = None) -> dict[str, Any]:
    """Resolve the current model's native geometry, retaining safe family defaults."""
    profile = dict(MODEL_PROFILES[family])
    names = _class_names(model) if model is not None else set()

    if family == "minimax" and any("minimaxh3image" in name for name in names):
        profile.update({
            "name": "MiniMax H3 Image",
            "width": 1344, "height": 768,
            "width_multiple": 32, "height_multiple": 32,
            "frame_offset": 1, "frame_multiple": 1, "temporal_factor": 1,
            "spatial_token": 32, "latent_channels": 24, "spatial_compression": 16,
            "fps": 1, "steps": 1,
            "prompt_guide": "Describe one still image: subject, composition, visual hierarchy, lighting, materials, palette and exact details to preserve.",
            "negative_default": "unrequested text, identity drift, malformed anatomy, duplicate objects, distorted perspective, artifacts",
        })
    elif family == "hunyuan" and any("hunyuanimage21" in name for name in names):
        profile.update({
            "name": "Hunyuan Image 2.1",
            "width": 2048, "height": 2048,
            "width_multiple": 32, "height_multiple": 32,
            "frame_offset": 1, "frame_multiple": 1, "temporal_factor": 1,
            "spatial_token": 32, "latent_channels": 64, "spatial_compression": 32,
            "fps": 1,
        })
    elif family == "hunyuan" and any("hunyuanvideo15" in name for name in names):
        profile.update({"latent_channels": 32, "spatial_compression": 16})
    elif family == "qwen":
        if any("qwenimage21" in name for name in names):
            profile.update({"latent_channels": 64, "spatial_compression": 16})
        elif any("qwenimage" in name for name in names):
            profile.update({"latent_channels": 16, "spatial_compression": 8})
    elif family == "wan" and any("wan22" in name for name in names):
        profile.update({"latent_channels": 48, "spatial_compression": 16})
    elif family == "flux" and any("flux2" in name or "flux3" in name or "ideogram4" in name or "mossimage" in name or "fibo2" in name or "mageflow" in name or "ernieimage" in name for name in names):
        profile.update({"latent_channels": 128, "spatial_compression": 16})
    elif family == "flux" and any("zimagepixelspace" in name or "pixelditt2i" in name or "hidreamo1" in name or "sensenovau15" in name or "chromaradiance" in name or "pid" in name for name in names):
        profile.update({"latent_channels": 3, "spatial_compression": 1})
    elif family == "flux" and any(alias in name for alias in ("zimage", "chroma", "omnigen2", "boogu", "kandinsky5image", "longcatimage") for name in names):
        profile.update({"latent_channels": 16, "spatial_compression": 8})
    elif family == "wan" and any("pan2" in name for name in names):
        profile.update({"name": "PAN 2", "latent_channels": 48, "spatial_compression": 16, "temporal_factor": 4, "frame_offset": 1, "frame_multiple": 4})
    elif family == "wan" and any("seedvr2" in name for name in names):
        profile.update({"name": "SeedVR2", "latent_channels": 16, "spatial_compression": 8, "temporal_factor": 1, "frame_offset": 1, "frame_multiple": 1})
    elif family == "hunyuan" and any("kandinsky5" in name for name in names):
        profile.update({"name": "Kandinsky 5 Video", "latent_channels": 16, "spatial_compression": 8, "temporal_factor": 4, "frame_offset": 1, "frame_multiple": 4})

    native = _native_latent_metadata(model)
    if native is not None:
        # Qwen Image reuses the Wan21 format class despite producing a 2D
        # image latent; keep its explicit native model-class override above.
        if family in {"flux", "sd"} and native["dimensions"] == 2:
            profile.update({
                "latent_channels": native["channels"],
                "spatial_compression": native["spatial_compression"],
                "temporal_factor": 1,
                "frame_offset": 1,
                "frame_multiple": 1,
            })
        elif family in {"wan", "hunyuan", "ltx", "cosmos"} and native["dimensions"] == 3:
            profile.update({
                "latent_channels": native["channels"],
                "spatial_compression": native["spatial_compression"],
                "temporal_factor": native["temporal_factor"],
                "frame_offset": 1,
                "frame_multiple": max(1, native["temporal_factor"]),
            })
    return profile


def _assert_model_if_connected(model: Any, family: str, operation: str | None = None) -> None:
    if model is None:
        return
    native_variant_family = _native_empty_latent_variant_family(model)
    if not model_matches_family(model, family) and not (
        operation == "empty_latent" and native_variant_family == family
    ):
        profile = MODEL_PROFILES[family]["name"]
        names = ", ".join(sorted(n.rsplit(".", 1)[-1] for n in _class_names(model))) or type(model).__name__
        raise ValueError(f"Expected a {profile} MODEL, but received: {names}")

    names = _class_names(model)
    if family == "minimax" and any("minimaxh3image" in name for name in names):
        if operation in {"h3_image_to_video", "h3_av_plan", "h3_timeline", "h3_audio_guide", "h3_chunk", "image_to_video", "latent_window"}:
            raise ValueError("MiniMax H3 Image is image-only; connect a MiniMax H3 video model to this video operation.")
    if family == "hunyuan" and any("hunyuanimage21" in name for name in names):
        if operation in {"image_to_video", "hunyuan15_i2v", "hunyuan_temporal", "frame_grid", "latent_window"}:
            raise ValueError("Hunyuan Image 2.1 is image-only; connect a Hunyuan Video model to this video operation.")

def _intermediate_device():
    try:
        import comfy.model_management
        return comfy.model_management.intermediate_device()
    except Exception:
        return torch.device("cpu")


def _copy_conditioning(conditioning: Any, values: dict[str, Any]) -> list:
    if not isinstance(conditioning, (list, tuple)):
        raise TypeError("CONDITIONING must be a list of [embedding, metadata] entries.")
    output = []
    for item in conditioning:
        if not isinstance(item, (list, tuple)) or not item or not isinstance(item[0], torch.Tensor):
            raise ValueError("Each CONDITIONING entry must contain an embedding tensor.")
        metadata = dict(item[1]) if len(item) > 1 and isinstance(item[1], dict) else {}
        metadata.update(values)
        output.append([item[0], metadata])
    return output


def _append_conditioning(conditioning: Any, values: dict[str, list[Any]]) -> list:
    """Append per-item conditioning metadata without sharing lists across entries."""
    if not isinstance(conditioning, (list, tuple)):
        raise TypeError("CONDITIONING must be a list of [embedding, metadata] entries.")
    output = []
    for item in conditioning:
        if not isinstance(item, (list, tuple)) or not item or not isinstance(item[0], torch.Tensor):
            raise ValueError("Each CONDITIONING entry must contain an embedding tensor.")
        metadata = dict(item[1]) if len(item) > 1 and isinstance(item[1], dict) else {}
        for key, additions in values.items():
            existing = metadata.get(key, [])
            if not isinstance(existing, list):
                existing = [existing]
            metadata[key] = existing + list(additions)
        output.append([item[0], metadata])
    return output


def _family_name(family: str) -> str:
    return MODEL_PROFILES[family]["name"]


def _align_resolution(width: int, height: int, profile: dict[str, Any]) -> tuple[int, int]:
    width, height = int(width), int(height)
    if width < 16 or height < 16 or width > 32768 or height > 32768:
        raise ValueError("Resolution must be between 16 and 32768 pixels per axis.")
    wm, hm = profile["width_multiple"], profile["height_multiple"]
    width = max(wm, int(math.ceil(width / wm)) * wm)
    height = max(hm, int(math.ceil(height / hm)) * hm)
    return width, height


def _frame_grid(frames: int, fps: float, profile: dict[str, Any]) -> tuple[int, int, float, str]:
    frames = int(frames)
    fps = float(fps)
    if not 1 <= frames <= 100000:
        raise ValueError("frames must be between 1 and 100000.")
    if not math.isfinite(fps) or not 0.1 <= fps <= 240:
        raise ValueError("fps must be finite and between 0.1 and 240.")
    offset, multiple = profile["frame_offset"], profile["frame_multiple"]
    aligned = offset if frames <= offset else offset + int(math.ceil((frames - offset) / multiple)) * multiple
    if profile["name"].startswith("MiniMax H3"):
        latent_frames = 2 if aligned <= 5 else ((aligned - 5) // 17) * 5 + 2
        grid = "17k+5"
    else:
        latent_frames = ((aligned - offset) // multiple) + 1
        grid = f"{multiple}k+{offset}"
    duration = aligned / fps
    return aligned, latent_frames, duration, grid


def _encode_image(vae: Any, image: torch.Tensor) -> torch.Tensor:
    if not callable(getattr(vae, "encode", None)):
        raise TypeError("Connected VAE must expose encode(image).")
    if not isinstance(image, torch.Tensor) or image.ndim != 4 or image.shape[-1] not in (1, 3, 4):
        raise ValueError("IMAGE must have shape [B,H,W,C].")
    encoded = vae.encode(image[..., :3])
    if not isinstance(encoded, torch.Tensor):
        raise TypeError("VAE encode() must return a tensor.")
    return encoded


def _resize_image(image: torch.Tensor, width: int, height: int, fit: str = "cover") -> torch.Tensor:
    if not isinstance(image, torch.Tensor) or image.ndim != 4 or image.shape[-1] not in (1, 3, 4):
        raise ValueError("IMAGE must have shape [B,H,W,C].")
    if width < 1 or height < 1 or width * height > 67_108_864:
        raise ValueError("Target image dimensions must be positive and no more than 67,108,864 pixels.")
    x = image.movedim(-1, 1)
    src_h, src_w = x.shape[-2:]
    if fit == "stretch":
        resized = F.interpolate(x, size=(height, width), mode="bilinear", align_corners=False)
    elif fit in {"cover", "contain"}:
        ratio = max(width / src_w, height / src_h) if fit == "cover" else min(width / src_w, height / src_h)
        rw, rh = max(1, round(src_w * ratio)), max(1, round(src_h * ratio))
        resized = F.interpolate(x, size=(rh, rw), mode="bilinear", align_corners=False)
        if fit == "cover":
            left, top = max(0, (rw - width) // 2), max(0, (rh - height) // 2)
            resized = resized[..., top:top + height, left:left + width]
        else:
            left, top = max(0, (width - rw) // 2), max(0, (height - rh) // 2)
            canvas = torch.zeros((x.shape[0], x.shape[1], height, width), dtype=x.dtype, device=x.device)
            canvas[..., top:top + rh, left:left + rw] = resized
            resized = canvas
    else:
        raise ValueError("fit must be cover, contain, or stretch.")
    return resized.movedim(1, -1).to(dtype=image.dtype)


def _latent_samples(latent: dict[str, Any]) -> torch.Tensor:
    if not isinstance(latent, dict) or not isinstance(latent.get("samples"), torch.Tensor):
        raise TypeError("LATENT must be a dictionary containing tensor samples.")
    return latent["samples"]


def _latent_copy(latent: dict[str, Any], samples: torch.Tensor) -> dict[str, Any]:
    result = dict(latent)
    result["samples"] = samples
    return result


def _latent_channels(vae: Any, profile: dict[str, Any]) -> int:
    channels = getattr(vae, "latent_channels", None) if vae is not None else None
    if isinstance(channels, int) and 1 <= channels <= 1024:
        return channels
    return int(profile["latent_channels"])


def _spatial_compression(vae: Any, profile: dict[str, Any]) -> int:
    if vae is not None:
        for name in ("spacial_compression_encode", "spatial_compression_encode"):
            method = getattr(vae, name, None)
            if callable(method):
                try:
                    value = int(method())
                    if 1 <= value <= 256:
                        return value
                except Exception:
                    pass
    return int(profile["spatial_compression"])


def _video_latent_shape(family: str, width: int, height: int, frames: int, batch_size: int, vae: Any = None, model: Any = None):
    profile = _profile_for_model(family, model)
    effective_profile = profile
    names = _class_names(model) if model is not None else set()
    if family == "cosmos":
        if any("mochi" in name for name in names):
            effective_profile = dict(profile, frame_multiple=6, temporal_factor=6)
        elif any("cogvideox" in name or "cosmospredict2" in name for name in names):
            effective_profile = dict(profile, frame_multiple=4, temporal_factor=4)

    if family == "hunyuan" and any("hunyuanimage21" in name for name in names):
        raise ValueError("Hunyuan Image 2.1 is image-only; use the Hunyuan image latent path.")
    aligned, temporal, _, _ = _frame_grid(frames, float(profile["fps"]), effective_profile)

    native = _native_latent_metadata(model)
    if native is not None and native["dimensions"] == 3:
        channels = native["channels"]
        compression = native["spatial_compression"]
        temporal = ((aligned - 1) // native["temporal_factor"]) + 1
    else:
        channels = _latent_channels(vae, profile)
        compression = _spatial_compression(vae, profile)
        if family == "ltx":
            # Native LTX-V latent layout: 128 channels, /32 spatial, /8 temporal.
            channels, compression, temporal = 128, 32, ((aligned - 1) // 8) + 1
        elif family == "hunyuan":
            if any("hunyuanvideo15" in name for name in names):
                channels, compression = 32, 16
            else:
                channels, compression = 16, 8
        elif family == "wan":
            if any("wan22" in name for name in names) or any("pan2" in name for name in names):
                channels, compression = 48, 16
            elif any("seedvr2" in name for name in names):
                channels, compression = 16, 8
            temporal = ((aligned - 1) // int(profile["temporal_factor"])) + 1
        elif family == "cosmos":
            if any("mochi" in name for name in names):
                channels, compression, temporal = 12, 8, ((aligned - 1) // 6) + 1
            elif any("cogvideox" in name or "cosmospredict2" in name for name in names):
                channels, compression, temporal = 16, 8, ((aligned - 1) // 4) + 1
            else:
                channels, compression, temporal = 16, 8, ((aligned - 1) // 8) + 1

    if family == "minimax":
        raise ValueError("MiniMax H3 uses a nested audio/video latent; use the H3 AV planner or H3 Image-to-Video node.")
    return (
        int(batch_size),
        int(channels),
        int(temporal),
        max(1, height // int(compression)),
        max(1, width // int(compression)),
    )


def _build_video_latent(family: str, width: int, height: int, frames: int, batch_size: int, vae: Any = None, model: Any = None) -> dict[str, Any]:
    if not 1 <= int(batch_size) <= 128:
        raise ValueError("batch_size must be between 1 and 128.")
    if family == "minimax":
        raise ValueError("MiniMax H3 uses nested AV latents; use Flash MiniMax H3 AV Planner / Image to Video.")
    if family == "flux" or family == "qwen" or family == "sd":
        raise ValueError(f"{_family_name(family)} is an image model family; use frames=1 and its image latent node.")

    profile = _profile_for_model(family, model)
    shape = _video_latent_shape(family, width, height, frames, batch_size, vae, model)
    latent = torch.zeros(shape, device=_intermediate_device(), dtype=torch.float32)
    native = _native_latent_metadata(model)
    compression = native["spatial_compression"] if native is not None and native["dimensions"] == 3 else _spatial_compression(vae, profile)
    return {"samples": latent, "type": "video", "downscale_ratio_spacial": int(compression)}


def _build_empty_latent(family: str, width: int, height: int, frames: int, batch_size: int, vae: Any = None, model: Any = None) -> dict[str, Any]:
    if not 1 <= int(batch_size) <= 128:
        raise ValueError("batch_size must be between 1 and 128.")
    profile = _profile_for_model(family, model)
    width, height = _align_resolution(width, height, profile)
    names = _class_names(model) if model is not None else set()
    native = _native_latent_metadata(model)

    if family == "minimax":
        if any("minimaxh3image" in name for name in names):
            if int(batch_size) != 1:
                raise ValueError("MiniMax H3 Image currently requires batch_size=1.")
            # Native H3 Image uses the H3 video latent format with one temporal slice,
            # but has no audio stream and must not receive the H3 NestedTensor AV pair.
            samples = torch.zeros((1, 24, 1, height // 16, width // 16), device=_intermediate_device())
            return {"samples": samples, "type": "video", "downscale_ratio_spacial": 16, "downscale_ratio_temporal": 4}
        if int(batch_size) != 1:
            raise ValueError("MiniMax H3 native AV latent currently requires batch_size=1.")
        from comfy.nested_tensor import NestedTensor
        aligned, video_t, _, _ = _frame_grid(frames, 24.0, profile)
        audio_t = round(aligned / 24.0 * 40.0)
        video = torch.zeros((batch_size, 24, video_t, height // 16, width // 16), device=_intermediate_device())
        audio = torch.zeros((batch_size, 32, 2, audio_t), device=_intermediate_device())
        return {"samples": NestedTensor((video, audio))}

    if family == "hunyuan" and any("hunyuanimage21" in name for name in names):
        samples = torch.zeros((batch_size, 64, height // 32, width // 32), device=_intermediate_device())
        return {"samples": samples, "type": "image", "downscale_ratio_spacial": 32}

    if family == "flux":
        if native is not None and native["dimensions"] == 2:
            channels, compression = native["channels"], native["spatial_compression"]
        elif model is not None:
            channels, compression = int(profile["latent_channels"]), int(profile["spatial_compression"])
        elif vae is not None:
            channels, compression = _latent_channels(vae, profile), _spatial_compression(vae, profile)
        else:
            channels, compression = int(profile["latent_channels"]), int(profile["spatial_compression"])
        shape = (batch_size, channels, height // compression, width // compression)
    elif family == "qwen":
        channels = _latent_channels(vae, profile)
        compression = _spatial_compression(vae, profile)
        shape = (batch_size, channels, height // compression, width // compression)
    elif family == "sd":
        if native is not None and native["dimensions"] == 2:
            channels, compression = native["channels"], native["spatial_compression"]
        else:
            channels = _latent_channels(vae, profile) if vae is not None else int(profile["latent_channels"])
            compression = _spatial_compression(vae, profile)
        shape = (batch_size, channels, height // compression, width // compression)
    else:
        shape = _video_latent_shape(family, width, height, frames, batch_size, vae, model)

    latent = torch.zeros(shape, device=_intermediate_device(), dtype=torch.float32)
    result = {"samples": latent, "type": "image" if len(shape) == 4 else "video"}
    if len(shape) == 5:
        result["downscale_ratio_spacial"] = (
            native["spatial_compression"]
            if native is not None and native["dimensions"] == 3
            else int(profile["spatial_compression"])
        )
    elif family in {"flux", "sd", "qwen"}:
        result["downscale_ratio_spacial"] = (
            native["spatial_compression"]
            if native is not None and native["dimensions"] == 2 and family != "qwen"
            else int(profile["spatial_compression"])
        )
    return result

def _set_reference_conditioning(conditioning: Any, family: str, latent: torch.Tensor) -> list:
    if family == "minimax":
        existing = []
        if conditioning and len(conditioning[0]) > 1:
            existing = list(conditioning[0][1].get("minimax_keyframes", []))
        keyframe = {"resolved_frame_index": 0, "latent": latent}
        return _copy_conditioning(conditioning, {"minimax_keyframes": existing + [keyframe]})
    if family == "wan":
        mask = torch.zeros((1, 1, 1, latent.shape[-2], latent.shape[-1]), dtype=torch.float32, device=latent.device)
        return _copy_conditioning(conditioning, {"concat_latent_image": latent, "concat_mask": mask})
    if family in {"flux", "hunyuan", "ltx", "sd"}:
        return [[item[0], dict(item[1]) if len(item) > 1 and isinstance(item[1], dict) else {}] for item in conditioning]
    refs = []
    if conditioning and len(conditioning[0]) > 1:
        refs = list(conditioning[0][1].get("reference_latents", []))
    return _copy_conditioning(conditioning, {"reference_latents": refs + [latent]})


def _image_to_video(family: str, **kw):
    positive, negative = kw["positive"], kw["negative"]
    vae = kw["vae"]
    width, height = _align_resolution(kw["width"], kw["height"], MODEL_PROFILES[family])
    frames = int(kw["frames"])
    batch = int(kw["batch_size"])
    start_image, last_image = kw.get("start_image"), kw.get("last_image")
    model = kw.get("model")
    frame_profile = MODEL_PROFILES[family]
    if family == "cosmos" and model is not None:
        names = _class_names(model)
        if any("mochi" in name for name in names):
            frame_profile = dict(frame_profile, frame_multiple=6)
        elif any("cogvideox" in name or "cosmospredict2" in name for name in names):
            frame_profile = dict(frame_profile, frame_multiple=4)
    aligned, temporal, _, _ = _frame_grid(
        frames, float(MODEL_PROFILES[family]["fps"]), frame_profile
    )
    if family == "minimax":
        from comfy.nested_tensor import NestedTensor
        aligned, video_t, _, _ = _frame_grid(frames, 24.0, MODEL_PROFILES[family])
        audio_t = round(aligned / 24.0 * 40.0)
        video = torch.zeros((batch, 24, video_t, height // 16, width // 16), device=_intermediate_device())
        audio = torch.zeros((batch, 32, 2, audio_t), device=_intermediate_device())
        keyframes = []
        for index, image in ((0, start_image), (aligned - 1, last_image)):
            if image is not None:
                pixels = _resize_image(image[:1], width, height, "cover")
                keyframes.append({"resolved_frame_index": index, "latent": _encode_image(vae, pixels)})
        if keyframes:
            positive = _copy_conditioning(positive, {"minimax_keyframes": keyframes})
        latent = {"samples": NestedTensor((video, audio))}
        return positive, negative, latent

    latent = _build_video_latent(family, width, height, frames, batch, vae, kw.get("model"))
    if family == "wan":
        if start_image is not None:
            start = _resize_image(start_image[:max(1, min(start_image.shape[0], aligned))], width, height, "cover")
            padded = torch.full((aligned, height, width, 3), 0.5, dtype=start.dtype, device=start.device)
            padded[:start.shape[0]] = start[..., :3]
            encoded = vae.encode(padded)
            mask = torch.ones((1, 1, temporal, latent["samples"].shape[-2], latent["samples"].shape[-1]), dtype=torch.float32, device=latent["samples"].device)
            conditioned = min(temporal, ((start.shape[0] - 1) // 4) + 1)
            mask[:, :, :conditioned] = 0.0
            values = {"concat_latent_image": encoded, "concat_mask": mask}
            positive = _copy_conditioning(positive, values)
            negative = _copy_conditioning(negative, values)
    elif family == "ltx" and start_image is not None:
        pixels = _resize_image(start_image[:aligned], width, height, "cover")
        encoded = _encode_image(vae, pixels)
        samples = latent["samples"]
        if encoded.ndim == 4:
            encoded = encoded.unsqueeze(2)
        count = min(samples.shape[2], encoded.shape[2])
        samples[:, :, :count] = encoded[:, :, :count].to(samples)
        mask = torch.ones((batch, 1, samples.shape[2], 1, 1), device=samples.device, dtype=torch.float32)
        mask[:, :, :count] = 0.0
        latent["noise_mask"] = mask
    elif family == "hunyuan" and start_image is not None:
        frames_in = _resize_image(start_image[:aligned], width, height, "cover")
        encoded = _encode_image(vae, frames_in)
        if encoded.ndim == 4:
            encoded = encoded.unsqueeze(2)
        samples = latent["samples"]
        concat = torch.zeros_like(samples)
        count = min(samples.shape[2], encoded.shape[2])
        concat[:, :, :count] = encoded[:, :, :count].to(concat)
        mask = torch.ones((1, 1, samples.shape[2], samples.shape[-2], samples.shape[-1]), device=samples.device, dtype=torch.float32)
        mask[:, :, :min(samples.shape[2], ((frames_in.shape[0] - 1) // 4) + 1)] = 0.0
        values = {"concat_latent_image": concat, "concat_mask": mask}
        positive = _copy_conditioning(positive, values)
        negative = _copy_conditioning(negative, values)
    elif family == "cosmos" and (start_image is not None or last_image is not None):
        samples = latent["samples"]
        mask = torch.ones((batch, 1, samples.shape[2], samples.shape[-2], samples.shape[-1]), device=samples.device)
        for image, from_end in ((start_image, False), (last_image, True)):
            if image is None:
                continue
            encoded = _encode_image(vae, _resize_image(image[:1], width, height, "cover"))
            if encoded.ndim == 4:
                encoded = encoded.unsqueeze(2)
            count = min(samples.shape[2], encoded.shape[2])
            if from_end:
                samples[:, :, -count:] = encoded[:, :, -count:].to(samples)
                mask[:, :, -count:] = 0
            else:
                samples[:, :, :count] = encoded[:, :, :count].to(samples)
                mask[:, :, :count] = 0
        latent["noise_mask"] = mask
    elif start_image is not None:
        pixels = _resize_image(start_image[:1], width, height, "cover")
        ref = _encode_image(vae, pixels)
        positive = _set_reference_conditioning(positive, family, ref)
        negative = _set_reference_conditioning(negative, family, ref)
    return positive, negative, latent


def _flux2_sigmas(steps: int, width: int, height: int) -> torch.Tensor:
    if not 1 <= int(steps) <= 4096:
        raise ValueError("steps must be between 1 and 4096.")
    seq_len = max(1, round(width * height / 256))
    a1, b1 = 8.73809524e-05, 1.89833333
    a2, b2 = 0.00016927, 0.45666666
    if seq_len > 4300:
        mu = a2 * seq_len + b2
    else:
        m200 = a2 * seq_len + b2
        m10 = a1 * seq_len + b1
        slope = (m200 - m10) / 190.0
        mu = slope * steps + (m200 - 200.0 * slope)
    t = torch.linspace(1.0, 0.0, steps + 1, dtype=torch.float32)
    exp_mu = math.exp(max(-20.0, min(20.0, mu)))
    one_over_t = torch.where(t > 0, 1.0 / t.clamp_min(1e-12), torch.full_like(t, float("inf")))
    return exp_mu / (exp_mu + one_over_t - 1.0)


def execute_model_node(operation: str, family: str, **kw):
    profile = _profile_for_model(family, kw.get("model"))
    if "model" in kw and operation != "model_check":
        _assert_model_if_connected(kw["model"], family, operation)

    if operation == "model_check":
        model = kw["model"]
        ok = model_matches_family(model, family)
        classes = ", ".join(sorted(n.rsplit(".", 1)[-1] for n in _class_names(model))) or type(model).__name__
        return (f"{_family_name(family)} compatibility: {'MATCH' if ok else 'MISMATCH'}; detected classes: {classes}", ok)
    if operation == "model_profile":
        model = kw["model"]
        classes = ", ".join(sorted(n.rsplit(".", 1)[-1] for n in _class_names(model))) or type(model).__name__
        return (f"Architecture: {profile['name']}\nDetected model classes: {classes}\nCanvas alignment: {profile['width_multiple']}x{profile['height_multiple']}\nTemporal grid: {profile['frame_multiple']}k+{profile['frame_offset']}\nDefault: {profile['width']}x{profile['height']} @ {profile['fps']} fps\nSuggested sampler: {profile['sampler']} / {profile['scheduler']}\nSuggested steps={profile['steps']}, CFG={profile['cfg']}, guidance={profile['guidance']}\nProfile values are starting points, not universal quality guarantees.",)
    if operation == "resolution_plan":
        w, h = _align_resolution(kw["width"], kw["height"], profile)
        return (w, h, f"{profile['name']} canvas aligned to {profile['width_multiple']}x{profile['height_multiple']}: {w}x{h}.")
    if operation == "frame_grid":
        frame_profile = profile
        if family == "cosmos" and kw.get("model") is not None:
            names = _class_names(kw["model"])
            if any("mochi" in name for name in names):
                frame_profile = dict(profile, frame_multiple=6)
            elif any("cogvideox" in name or "cosmospredict2" in name for name in names):
                frame_profile = dict(profile, frame_multiple=4)
        aligned, latent_frames, duration, grid = _frame_grid(kw["frames"], kw["fps"], frame_profile)
        return (aligned, latent_frames, duration, f"{_family_name(family)} temporal grid {grid}: {kw['frames']} requested -> {aligned} frames -> {latent_frames} latent frames at {kw['fps']} fps.")
    if operation == "token_budget":
        w, h = _align_resolution(kw["width"], kw["height"], profile)
        aligned, temporal, _, _ = _frame_grid(kw["frames"], float(profile["fps"]), profile)
        tokens = math.ceil(w / profile["spatial_token"]) * math.ceil(h / profile["spatial_token"]) * temporal
        maximum = int(kw["max_tokens"])
        retained = min(1.0, maximum / max(1, tokens))
        if family == "minimax":
            try:
                from .h3_token_coordinator import estimate_h3_video_tokens
                tokens = estimate_h3_video_tokens(w, h, aligned)
                retained = min(1.0, maximum / max(1, tokens))
            except Exception:
                pass
        return (int(tokens), float(retained), f"{_family_name(family)} estimated spatial-temporal token rows: {tokens:,}; requested budget={maximum:,}; retained work fraction={retained:.2%}. This is a planning estimate, not the packed multimodal sequence length.")
    if operation == "memory_plan":
        w, h = _align_resolution(kw["width"], kw["height"], profile)
        aligned, temporal, _, _ = _frame_grid(kw["frames"], float(profile["fps"]), profile)
        spatial = math.ceil(w / profile["spatial_token"]) * math.ceil(h / profile["spatial_token"])
        per_latent = spatial * profile["latent_channels"] * profile["precision_bytes"] * profile["activation_factor"]
        per_frame = max(1, math.ceil(per_latent / max(1, temporal) / (1024 * 1024)))
        budget = int(kw["budget_mb"])
        window = max(1, min(aligned, budget // per_frame))
        return (window, per_frame, f"{_family_name(family)} estimate: ~{per_frame} MiB per latent frame-equivalent; budget={budget} MiB; suggested window={window}/{aligned} frames. Model weights, attention implementation, VAE and allocator overhead are not included.")
    if operation == "prompt_style":
        prompt, style = str(kw["prompt"]).strip(), str(kw["style"]).strip()
        if not prompt:
            raise ValueError("Prompt must not be empty.")
        instruction = profile["prompt_guide"]
        suffix = f" Style: {style}." if style else ""
        return (f"{prompt}\n\n{instruction}{suffix}",)
    if operation == "negative_prompt":
        prompt = str(kw["negative_prompt"]).strip()
        default = profile["negative_default"]
        return (f"{prompt}, {default}" if prompt else default,)
    if operation in {"text_encode", "hunyuan_encode"}:
        clip, prompt = kw["clip"], str(kw["prompt"])
        tokens = clip.tokenize(prompt)
        return (clip.encode_from_tokens_scheduled(tokens),)
    if operation == "dual_text_encode":
        clip = kw["clip"]
        first = clip.tokenize(str(kw["prompt_a"]))
        second = clip.tokenize(str(kw["prompt_b"]))
        # Flux's native encoder pairs CLIP-L tokens with the T5XXL token stream.
        if family == "flux":
            first["t5xxl"] = second["t5xxl"]
            return (clip.encode_from_tokens_scheduled(first, add_dict={"guidance": float(kw["guidance"])}),)
        # SD3 also carries three streams; the token dictionaries are merged by encoder key.
        first.update(second)
        return (clip.encode_from_tokens_scheduled(first),)
    if operation == "sampling_preset":
        return (int(profile["steps"]), float(profile["cfg"]), 1.0, float(profile["guidance"]), profile["sampler"], profile["scheduler"], f"{_family_name(family)} starting preset for {kw['width']}x{kw['height']} / {kw['frames']} frames. Tune against the checkpoint and workflow; this is not an enforced sampler.")
    if operation == "guidance":
        return (_copy_conditioning(kw["conditioning"], {"guidance": float(kw["guidance"])}),)
    if operation == "conditioning_strength":
        strength = float(kw["strength"])
        return ([[item[0] * strength, dict(item[1]) if len(item) > 1 and isinstance(item[1], dict) else {}] for item in kw["conditioning"]],)
    if operation == "reference_resize":
        return (_resize_image(kw["image"], int(kw["width"]), int(kw["height"]), kw["fit"]),)
    if operation == "reference_encode":
        encoded = _encode_image(kw["vae"], kw["image"])
        return (_set_reference_conditioning(kw["conditioning"], family, encoded), {"samples": encoded})
    if operation == "image_edit_encode":
        image = kw["image"]
        clip = kw["clip"]
        if family == "qwen":
            h, w = image.shape[1:3]
            ratio = math.sqrt(1024 * 1024 / max(1, h * w))
            image = _resize_image(image, max(32, round(w * ratio / 32) * 32), max(32, round(h * ratio / 32) * 32), "stretch")
            tokens = clip.tokenize(str(kw["prompt"]), images=[image[..., :3]])
        else:
            tokens = clip.tokenize(str(kw["prompt"]))
        conditioning = clip.encode_from_tokens_scheduled(tokens)
        encoded = _encode_image(kw["vae"], image)
        conditioning = _set_reference_conditioning(conditioning, family, encoded)
        return (conditioning, {"samples": encoded})
    if operation == "image_to_video":
        return _image_to_video(family, **kw)
    if operation == "h3_image_to_video":
        clip, vae, prompt = kw["clip"], kw["vae"], str(kw["prompt"])
        width, height = _align_resolution(kw["width"], kw["height"], profile)
        aligned, video_t, _, _ = _frame_grid(kw["frames"], 24.0, profile)
        audio_t = round(aligned / 24.0 * 40.0)
        try:
            from comfy.nested_tensor import NestedTensor
        except ImportError as exc:
            raise RuntimeError("MiniMax H3 nested latent support requires a ComfyUI build with comfy.nested_tensor.") from exc
        video = torch.zeros((1, 24, video_t, height // 16, width // 16), device=_intermediate_device())
        audio = torch.zeros((1, 32, 2, audio_t), device=_intermediate_device())
        images, keyframes = [], []
        for index, image, fit in ((0, kw.get("first_frame"), "stretch"), (aligned - 1, kw.get("last_frame"), "cover")):
            if image is not None:
                resized = _resize_image(image[:1], width, height, fit)
                images.append(resized)
                keyframes.append({"resolved_frame_index": index, "image": resized})
        conditioning = clip.encode_from_tokens_scheduled(clip.tokenize(prompt, images=images))
        if keyframes:
            for keyframe in keyframes:
                keyframe["latent"] = _encode_image(vae, keyframe.pop("image"))
            conditioning = _copy_conditioning(conditioning, {"minimax_keyframes": keyframes})
        return (conditioning, {"samples": NestedTensor((video, audio))})
    if operation == "empty_latent":
        return (_build_empty_latent(family, kw["width"], kw["height"], kw["frames"], kw["batch_size"], kw.get("vae"), kw.get("model")),)
    if operation == "latent_info":
        samples = _latent_samples(kw["samples"])
        if getattr(samples, "is_nested", False):
            tensors = list(getattr(samples, "tensors", []))
            if not tensors:
                raise ValueError("Nested LATENT has no component tensors.")
            primary = tensors[0]
            return (int(primary.shape[1]), int(primary.shape[2]), int(primary.shape[-2]), int(primary.shape[-1]), f"Nested {_family_name(family)} latent with {len(tensors)} components; primary shape={tuple(primary.shape)}.")
        if samples.ndim == 5:
            channels, frames, height, width = samples.shape[1], samples.shape[2], samples.shape[-2], samples.shape[-1]
        elif samples.ndim == 4:
            channels, frames, height, width = samples.shape[1], 1, samples.shape[-2], samples.shape[-1]
        else:
            channels, frames, height, width = samples.shape[1], 1, 1, int(samples.shape[-1])
        return (int(channels), int(frames), int(height), int(width), f"{_family_name(family)} latent tensor shape={tuple(samples.shape)}.")
    if operation == "latent_window":
        latent = kw["samples"]
        samples = _latent_samples(latent)
        if getattr(samples, "is_nested", False):
            raise ValueError("Generic temporal windows cannot slice nested multimodal latents; use the model-native video/audio tools.")
        if samples.ndim != 5:
            raise ValueError("Temporal windows require video LATENT samples shaped [B,C,T,H,W].")
        start, end = int(kw["start_frame"]), int(kw["end_frame"])
        if end <= start:
            raise ValueError("end_frame must be greater than start_frame.")
        temporal = profile["temporal_factor"]
        left = start // temporal
        right = min(samples.shape[2], math.ceil(end / temporal))
        if left >= samples.shape[2] or right <= left:
            raise ValueError("Requested source-frame window is outside the latent.")
        result = _latent_copy(latent, samples[:, :, left:right].clone())
        if isinstance(latent.get("noise_mask"), torch.Tensor):
            mask = latent["noise_mask"]
            result["noise_mask"] = mask[:, :, left:right].clone() if mask.ndim >= 3 else mask
        return (result,)
    if operation == "latent_normalize":
        latent = kw["samples"]
        samples = _latent_samples(latent)
        if getattr(samples, "is_nested", False):
            raise ValueError("Nested MiniMax H3 AV latents must be normalized by their model-native video/audio components.")
        target = float(kw["target_rms"])
        rms = samples.float().square().mean().sqrt()
        return (_latent_copy(latent, (samples * (target / rms.clamp_min(1e-8))).to(samples.dtype)),)

    # Architecture-specific extensions.
    if operation == "h3_av_plan":
        if __package__:
            from .h3_token_coordinator import align_h3_frames, h3_video_latent_frames
        else:  # pragma: no cover - direct local test import
            from h3_token_coordinator import align_h3_frames, h3_video_latent_frames
        aligned = align_h3_frames(kw["frames"])
        video_t = h3_video_latent_frames(aligned)
        audio_t = round(aligned / 24.0 * 40.0)
        return (24, video_t, audio_t, f"MiniMax H3 AV latent: nested tensors; video=[B,24,{video_t},H/16,W/16], audio=[B,32,2,{audio_t}]; {aligned} frames at 24 fps. H3 uses 17k+5 frame alignment and shared AV time.")
    if operation == "h3_timeline":
        frame_count = int(kw["frame_count"])
        indexes = []
        for raw in str(kw["frame_positions"]).split(","):
            if raw.strip():
                index = int(raw.strip())
                if index < 0:
                    index = frame_count + index
                if not 0 <= index < frame_count:
                    raise ValueError(f"H3 keyframe index {raw.strip()} is outside 0..{frame_count - 1}.")
                indexes.append(index)
        indexes = sorted(set(indexes))
        return (json.dumps([{"resolved_frame_index": i, "seconds": i / 24.0} for i in indexes]),)
    if operation == "h3_audio_guide":
        if kw.get("audio_vae") is None:
            raise ValueError("MiniMax H3 audio guide requires the audio_vae input.")
        latent = kw["latent"]["samples"]
        if not getattr(latent, "is_nested", False) or len(latent.tensors) != 2 or latent.tensors[0].shape[1] != 24:
            raise ValueError("MiniMax H3 audio guide requires the native nested 24-channel video + audio latent.")
        audio = kw["audio"]
        audio_vae = kw["audio_vae"]
        if not isinstance(audio, dict) or not isinstance(audio.get("waveform"), torch.Tensor):
            raise TypeError("AUDIO input must contain waveform and sample_rate.")
        waveform, sample_rate = audio["waveform"], int(audio["sample_rate"])
        target_rate = int(getattr(audio_vae, "audio_sample_rate", 32000))
        if sample_rate != target_rate:
            try:
                import comfy.audio
                waveform = comfy.audio.resample(waveform, sample_rate, target_rate)
            except Exception as exc:
                raise RuntimeError("Audio resampling needs the ComfyUI audio runtime.") from exc
        audio_latent = audio_vae.encode(waveform[:1].movedim(1, -1))
        video = latent.tensors[0]
        frame_count = 5 if video.shape[2] == 2 else ((video.shape[2] - 2) // 5) * 17 + 5
        index = int(kw["frame_idx"])
        resolved = index if index >= 0 else frame_count + index
        if not 0 <= resolved < frame_count:
            raise ValueError(f"frame_idx must resolve within 0..{frame_count - 1}.")
        max_audio = math.floor(latent.tensors[1].shape[-1] - (resolved / 24.0 * 40.0))
        if max_audio < 1:
            raise ValueError("Audio guide starts after the end of the H3 audio stream.")
        audio_latent = audio_latent[..., :max_audio].clone()
        keyframes = list(kw["conditioning"][0][1].get("minimax_keyframes", []))
        keyframes.append({"resolved_frame_index": resolved, "audio_latent": audio_latent})
        return (_copy_conditioning(kw["conditioning"], {"minimax_keyframes": keyframes}),)
    if operation == "h3_chunk":
        free = int(kw["free_vram_mb"])
        reserve = int(kw["reserve_mb"])
        usable = max(0, free - reserve)
        rows = 256 if usable < 2048 else 512 if usable < 4096 else 1024 if usable < 8192 else 2048 if usable < 12288 else 4096 if usable < 20480 else 8192 if usable < 32768 else 16384
        rows = min(rows, int(kw["preferred_rows"]))
        rows = max(256, rows - rows % 256)
        return (rows, f"MiniMax H3 activation chunk: {rows} rows; estimated free VRAM={free} MiB; reserve={reserve} MiB. This sets a processing chunk recommendation, not a total VRAM cap.")
    if operation == "music3_audio":
        seconds, batch = float(kw["seconds"]), int(kw["batch_size"])
        if not math.isfinite(seconds) or not 0.04 <= seconds <= 360.0 or not 1 <= batch <= 4096:
            raise ValueError("MiniMax Music 3 duration must be 0.04..360 seconds and batch_size 1..4096.")
        try:
            from comfy.ldm.minimax_music.ar import AUDIO_FRAMES_PER_SECOND, MAX_AUDIO_FRAMES
            from comfy.ldm.minimax_music.dit import latent_length
            audio_frames = min(MAX_AUDIO_FRAMES, max(1, round(seconds * AUDIO_FRAMES_PER_SECOND)))
            length = latent_length(audio_frames)
        except ImportError:
            AUDIO_FRAMES_PER_SECOND = 25
            audio_frames = min(9000, max(1, round(seconds * AUDIO_FRAMES_PER_SECOND)))
            length = max(1, int(audio_frames * 44100 / 24000 * 960 / 512))
        samples = torch.zeros((batch, 128, length), device=_intermediate_device(), dtype=torch.float32)
        return ({"samples": samples, "type": "audio", "downscale_ratio_temporal": 512}, length / AUDIO_FRAMES_PER_SECOND, f"MiniMax Music 3 audio latent: [B,128,{length}], {audio_frames} acoustic frames, {length / AUDIO_FRAMES_PER_SECOND:.2f} seconds. Native model code determines the compressed latent length.")

    if operation == "wan_control":
        pos, neg = kw["positive"], kw["negative"]
        vae = kw["vae"]
        model = kw.get("model")
        width, height = _align_resolution(kw["width"], kw["height"], profile)
        frames = int(kw["frames"])
        batch_size = int(kw["batch_size"])
        if not 1 <= batch_size <= 4096:
            raise ValueError("batch_size must be between 1 and 4096.")
        aligned, temporal, _, _ = _frame_grid(frames, 16.0, profile)

        channels = _latent_channels(vae, profile)
        compression = _spatial_compression(vae, profile)
        native = _native_latent_metadata(model)
        if native is not None and native["dimensions"] == 3:
            channels = native["channels"]
            compression = native["spatial_compression"]
        if channels < 1 or compression < 1:
            raise ValueError("Wan VAE has invalid native latent geometry.")
        latent_height, latent_width = height // compression, width // compression
        latent = torch.zeros(
            (batch_size, channels, temporal, latent_height, latent_width),
            device=_intermediate_device(), dtype=torch.float32,
        )

        is_wan22 = channels == 48 or any(
            "wan22" in name for name in (_class_names(model) if model is not None else set())
        )
        concat_base = torch.zeros_like(latent)
        try:
            import comfy.latent_formats
            latent_format = comfy.latent_formats.Wan22() if is_wan22 else comfy.latent_formats.Wan21()
            concat_base = latent_format.process_out(concat_base)
        except (ImportError, AttributeError):
            # Import-only tests have no ComfyUI package; retain the native tensor
            # shape while using a neutral zero conditioning payload.
            pass
        concat = concat_base.repeat(1, 2, 1, 1, 1)

        def encode_sequence(image, label):
            pixels = _resize_image(image[:aligned], width, height, "cover")
            encoded = _encode_image(vae, pixels[..., :3])
            if encoded.ndim == 4:
                if encoded.shape[0] == pixels.shape[0] and pixels.shape[0] > 1:
                    encoded = encoded.permute(1, 0, 2, 3).unsqueeze(0)
                else:
                    encoded = encoded.unsqueeze(2)
            if encoded.ndim != 5:
                raise ValueError(f"Wan {label} VAE encoding must be a 5D latent tensor.")
            if encoded.shape[0] != 1 or encoded.shape[1] != channels:
                raise ValueError(
                    f"Wan {label} VAE encoding shape {tuple(encoded.shape)} does not match "
                    f"the native {channels}-channel latent contract."
                )
            return encoded[:, :, :temporal].to(device=concat.device, dtype=concat.dtype)

        control_video = kw.get("control_video")
        start_image = kw.get("start_image")
        if control_video is not None:
            encoded = encode_sequence(control_video, "control-video")
            count = min(temporal, encoded.shape[2])
            concat[:, :channels, :count] = encoded[:, :, :count]
        if start_image is not None:
            encoded = encode_sequence(start_image, "start-image")
            count = min(temporal, encoded.shape[2])
            concat[:, channels:, :count] = encoded[:, :, :count]

        values = {"concat_latent_image": concat}
        clip_vision_output = kw.get("clip_vision_output")
        if clip_vision_output is not None:
            values["clip_vision_output"] = clip_vision_output

        ref_image = kw.get("ref_image")
        if ref_image is not None and not is_wan22:
            raise ValueError("ref_image is supported by Wan 2.2 Fun Control; use start_image for Wan 2.1.")
        pos, neg = _copy_conditioning(pos, values), _copy_conditioning(neg, values)
        if ref_image is not None:
            ref_latent = _encode_image(
                vae, _resize_image(ref_image[:1], width, height, "cover")[..., :3]
            )
            if ref_latent.ndim == 4:
                ref_latent = ref_latent.unsqueeze(2)
            if ref_latent.ndim != 5 or ref_latent.shape[1] != channels:
                raise ValueError("Wan 2.2 reference-image VAE encoding has an invalid native shape.")
            pos = _append_conditioning(pos, {"reference_latents": [ref_latent]})
            neg = _append_conditioning(neg, {"reference_latents": [ref_latent]})

        if is_wan22:
            # Wan 2.2 uses a 4x-expanded temporal mask and records the channel
            # boundary so the denoiser can distinguish reference/control halves.
            mask = torch.ones(
                (1, 1, temporal * 4, latent_height, latent_width),
                device=latent.device, dtype=latent.dtype,
            )
            if start_image is not None:
                mask[:, :, :min(mask.shape[2], int(start_image.shape[0]) + 3)] = 0.0
            mask = mask.view(
                1, mask.shape[2] // 4, 4, latent_height, latent_width
            ).transpose(1, 2)
            pos = _copy_conditioning(pos, {"concat_mask": mask, "concat_mask_index": channels})
            neg = _copy_conditioning(neg, {"concat_mask": mask, "concat_mask_index": channels})

        latent_result = {
            "samples": latent,
            "type": "video",
            "downscale_ratio_spacial": compression,
            "downscale_ratio_temporal": 4,
        }
        return (pos, neg, latent_result)
    if operation == "wan_vace":
        vae = kw["vae"]
        width, height = _align_resolution(kw["width"], kw["height"], profile)
        aligned, latent_length, _, _ = _frame_grid(kw["frames"], 16.0, profile)
        batch_size = int(kw["batch_size"])
        strength = float(kw["strength"])
        if not 1 <= batch_size <= 4096:
            raise ValueError("batch_size must be between 1 and 4096.")
        if not math.isfinite(strength) or not 0.0 <= strength <= 1000.0:
            raise ValueError("VACE strength must be finite and between 0 and 1000.")

        control_video = kw.get("control_video")
        if control_video is None:
            control = torch.full(
                (aligned, height, width, 3), 0.5,
                device=_intermediate_device(), dtype=torch.float32,
            )
        else:
            control = _resize_image(control_video[:aligned], width, height, "cover")
            if control.shape[0] < aligned:
                padded = torch.full(
                    (aligned, height, width, 3), 0.5,
                    device=control.device, dtype=control.dtype,
                )
                padded[:control.shape[0]] = control[..., :3]
                control = padded

        control_masks = kw.get("control_masks")
        if control_masks is None:
            control_masks = kw.get("mask")  # Legacy socket name, retained for saved workflows.
        if control_masks is None:
            mask = torch.ones(
                (aligned, height, width, 1),
                device=control.device, dtype=control.dtype,
            )
        else:
            mask, _ = _normalize_mask(control_masks)
            mask = F.interpolate(
                mask[:aligned], size=(height, width),
                mode="bilinear", align_corners=False,
            ).movedim(1, -1)
            if mask.shape[0] < aligned:
                padding = torch.ones(
                    (aligned - mask.shape[0], height, width, 1),
                    device=mask.device, dtype=mask.dtype,
                )
                mask = torch.cat((mask, padding), dim=0)
            else:
                mask = mask[:aligned]
            mask = mask.to(device=control.device, dtype=control.dtype)

        def as_video_latent(encoded, source_frames: int, label: str):
            if not isinstance(encoded, torch.Tensor):
                raise TypeError(f"VAE {label} encode() must return a tensor.")
            if encoded.ndim == 5:
                return encoded
            if encoded.ndim == 4:
                if encoded.shape[0] == source_frames and source_frames > 1:
                    return encoded.permute(1, 0, 2, 3).unsqueeze(0)
                return encoded.unsqueeze(2)
            raise ValueError(f"VAE {label} encoding must return a 4D image batch or 5D video latent.")

        inactive = (control - 0.5) * (1.0 - mask) + 0.5
        reactive = (control - 0.5) * mask + 0.5
        inactive_latent = as_video_latent(
            vae.encode(inactive[..., :3]), aligned, "inactive VACE video"
        )
        reactive_latent = as_video_latent(
            vae.encode(reactive[..., :3]), aligned, "reactive VACE video"
        )
        control_video_latent = torch.cat((inactive_latent, reactive_latent), dim=1)

        reference_image = kw.get("reference_image")
        trim_latent = 0
        if reference_image is not None:
            reference_pixels = _resize_image(reference_image[:1], width, height, "cover")
            reference_latent = as_video_latent(
                vae.encode(reference_pixels[..., :3]), 1, "VACE reference image"
            )
            # Native Wan VACE reserves 32 channels per reference slice:
            # the VAE image latent plus a Wan21.process_out zero latent.
            try:
                import comfy.latent_formats
                reference_padding = comfy.latent_formats.Wan21().process_out(
                    torch.zeros_like(reference_latent)
                )
            except (ImportError, AttributeError):
                reference_padding = torch.zeros_like(reference_latent)
            reference_latent = torch.cat(
                (reference_latent, reference_padding), dim=1
            )
            trim_latent = int(reference_latent.shape[2])
            control_video_latent = torch.cat(
                (reference_latent, control_video_latent), dim=2
            )
            latent_length += trim_latent

        # Match ComfyUI's native Wan VACE mask packing: 8x8 pixel masks become
        # 64 latent mask channels, then are resized onto the 4k+1 latent timeline.
        vae_stride = 8
        if height % vae_stride or width % vae_stride:
            raise ValueError("Wan VACE width and height must be divisible by 8.")
        height_mask, width_mask = height // vae_stride, width // vae_stride
        mask_grid = mask[..., 0].reshape(
            aligned, height_mask, vae_stride, width_mask, vae_stride
        )
        mask_grid = mask_grid.permute(2, 4, 0, 1, 3)
        mask_grid = mask_grid.reshape(
            vae_stride * vae_stride, aligned, height_mask, width_mask
        )
        mask_latent = F.interpolate(
            mask_grid.unsqueeze(0),
            size=(latent_length - trim_latent, height_mask, width_mask),
            mode="nearest-exact",
        ).squeeze(0)
        if trim_latent:
            mask_padding = torch.zeros_like(
                mask_latent[:, :trim_latent, :, :]
            )
            mask_latent = torch.cat((mask_padding, mask_latent), dim=1)
        mask_latent = mask_latent.unsqueeze(0)

        values = {
            "vace_frames": [control_video_latent],
            "vace_mask": [mask_latent],
            "vace_strength": [strength],
        }

        def append_conditioning(current):
            if not isinstance(current, (list, tuple)):
                raise TypeError("CONDITIONING must be a list of [embedding, metadata] entries.")
            output = []
            for item in current:
                if not isinstance(item, (list, tuple)) or not item or not isinstance(item[0], torch.Tensor):
                    raise ValueError("Each CONDITIONING entry must contain an embedding tensor.")
                metadata = dict(item[1]) if len(item) > 1 and isinstance(item[1], dict) else {}
                for key, new_values in values.items():
                    existing = metadata.get(key, [])
                    if not isinstance(existing, list):
                        existing = [existing]
                    metadata[key] = existing + list(new_values)
                output.append([item[0], metadata])
            return output

        pos = append_conditioning(kw["positive"])
        neg = append_conditioning(kw["negative"])
        latent = torch.zeros(
            (batch_size, 16, latent_length, height // 8, width // 8),
            device=_intermediate_device(), dtype=torch.float32,
        )
        return (
            pos,
            neg,
            {"samples": latent, "type": "video", "downscale_ratio_spacial": 8, "downscale_ratio_temporal": 4},
            trim_latent,
        )
    if operation == "model_router":
        model = kw["model_high"] if kw["stage"] == "high_noise" else kw["model_low"]
        _assert_model_if_connected(kw["model_high"], family)
        _assert_model_if_connected(kw["model_low"], family)
        return (model, f"Wan 2.2 dual-stage route selected: {kw['stage']}.")
    if operation == "camera_plan":
        count = int(kw["frames"])
        curve = [{"frame": i, "pan_x": float(kw["pan_x"]) * (i / max(1, count - 1)), "pan_y": float(kw["pan_y"]) * (i / max(1, count - 1)), "zoom": 1.0 + (float(kw["zoom"]) - 1.0) * (i / max(1, count - 1)), "rotation": float(kw["rotation"]) * (i / max(1, count - 1))} for i in range(count)]
        return (json.dumps({"frames": count, "camera_curve": curve}),)
    if operation == "interpolation_plan":
        factor, frames = int(kw["factor"]), int(kw["frames"])
        if factor not in range(2, 9):
            raise ValueError("Interpolation factor must be 2..8.")
        out_frames = (frames - 1) * factor + 1
        return (out_frames, f"Wan temporal expansion: {frames} source frames -> {out_frames} output frames at {factor}x intervals. This planner does not synthesize intermediate frames.")
    if operation == "flux_reference_method":
        method = kw["method"]
        if "uxo" in method or "uso" in method:
            method = "uxo"
        return (_copy_conditioning(kw["conditioning"], {"reference_latents_method": method}),)
    if operation == "flux2_sigmas":
        return (_flux2_sigmas(kw["steps"], kw["width"], kw["height"]),)
    if operation == "flux_kontext":
        image = kw["image"]
        h, w = image.shape[1:3]
        preferred = [(672,1568),(688,1504),(720,1456),(752,1392),(800,1328),(832,1248),(880,1184),(944,1104),(1024,1024),(1104,944),(1184,880),(1248,832),(1328,800),(1392,752),(1456,720),(1504,688),(1568,672)]
        aspect = w / h
        _, width, height = min((abs(aspect - pw / ph), pw, ph) for pw, ph in preferred)
        return (_resize_image(image, width, height, "cover"), width, height)
    if operation == "flux_layout":
        prompt = str(kw["prompt"]).strip()
        boxes = []
        for line in str(kw["boxes"]).splitlines():
            if line.strip():
                boxes.append(line.strip())
        if not boxes:
            raise ValueError("At least one layout box is required.")
        return (prompt + "\n\nFLUX layout constraints:\n" + "\n".join(boxes),)
    if operation == "no_guidance":
        return (_copy_conditioning(kw["conditioning"], {"guidance": None}),)

    if operation == "qwen_1mp":
        image = kw["image"]
        h, w = image.shape[1:3]
        ratio = math.sqrt(1024 * 1024 / max(1, h * w))
        new_w, new_h = max(32, round(w * ratio / 32) * 32), max(32, round(h * ratio / 32) * 32)
        return (_resize_image(image, new_w, new_h, "stretch"), new_w, new_h)
    if operation == "qwen_multi_ref":
        vae = kw["vae"]
        refs = []
        for key in ("image1", "image2", "image3"):
            image = kw.get(key)
            if image is not None:
                h, w = image.shape[1:3]
                ratio = math.sqrt(1024 * 1024 / max(1, h * w))
                resized = _resize_image(image[:1], max(32, round(w * ratio / 32) * 32), max(32, round(h * ratio / 32) * 32), "stretch")
                refs.append(_encode_image(vae, resized))
        existing = list(kw["conditioning"][0][1].get("reference_latents", []))
        cond = _copy_conditioning(kw["conditioning"], {"reference_latents": existing + refs})
        return (cond, f"Qwen Image Edit: encoded {len(refs)} reference images at approximately 1 MP each; reference latents appended in input order.")
    if operation == "qwen_edit":
        prompt = str(kw["prompt"]).strip()
        if not prompt:
            raise ValueError("Qwen edit instruction cannot be empty.")
        return (f"Edit the provided image according to this instruction while preserving all unrelated content: {prompt}",)
    if operation == "qwen_vision":
        w, h = int(kw["width"]), int(kw["height"])
        tokens = math.ceil(w / 28) * math.ceil(h / 28) * int(kw["image_count"])
        return (tokens, f"Qwen vision estimate: {kw['image_count']} image(s), {w}x{h}, approximately {tokens:,} 28-pixel vision patches. Exact tokenization depends on the loaded vision encoder.")
    if operation == "qwen_layered":
        return (f"Qwen layered image plan: {kw['layers']} output layers; alpha channel {'enabled' if kw['alpha_output'] else 'disabled'}. Render each layer with its own mask and composite in depth order.",)

    if operation == "hunyuan_sr":
        w, h = int(kw["width"]) * int(kw["scale"]), int(kw["height"]) * int(kw["scale"])
        tile = max(256, min(1024, int(2048 * math.sqrt(1024 * 1024 / max(1, w * h)))))
        return (w, h, tile, f"Hunyuan image SR plan: {kw['width']}x{kw['height']} -> {w}x{h} at {kw['scale']}x; suggested tile edge={tile}. This is a memory plan, not an upscaler model.")
    if operation == "model_switch":
        _assert_model_if_connected(kw["base_model"], family)
        _assert_model_if_connected(kw["refiner_model"], family)
        model = kw["base_model"] if kw["progress"] < 0.8 else kw["refiner_model"]
        return (model, f"Hunyuan base/refiner routing: {'base' if kw['progress'] < 0.8 else 'refiner'} model selected at progress={kw['progress']:.3f}.")
    if operation == "hunyuan15_i2v":
        positive, negative, latent = _image_to_video(
            family,
            positive=kw["positive"],
            negative=kw["negative"],
            vae=kw["vae"],
            width=kw["width"],
            height=kw["height"],
            frames=kw["frames"],
            batch_size=kw["batch_size"],
            start_image=kw["image"],
            model=kw.get("model"),
        )
        clip_vision_output = kw.get("clip_vision_output")
        if clip_vision_output is not None:
            values = {"clip_vision_output": clip_vision_output}
            positive = _copy_conditioning(positive, values)
            negative = _copy_conditioning(negative, values)
        return (positive, negative, latent)
    if operation == "hunyuan_temporal":
        w, h = _align_resolution(kw["width"], kw["height"], profile)
        aligned, temporal, _, _ = _frame_grid(kw["frames"], 24, profile)
        tokens = math.ceil(w / 16) * math.ceil(h / 16) * temporal
        return (temporal, tokens, f"Hunyuan video latent planner: {aligned} frames -> {temporal} temporal latents; estimated video patches={tokens:,}; cap={kw['max_tokens']:,}.")
    if operation == "ltx_duration":
        aligned, latent_t, seconds, grid = _frame_grid(kw["frames"], kw["fps"], profile)
        return (aligned, seconds, f"LTX-V duration: grid {grid}; {aligned} frames / {kw['fps']} fps = {seconds:.3f}s; {latent_t} temporal latent slices.")
    if operation == "ltx_audio_plan":
        seconds = float(kw["seconds"])
        if seconds <= 0 or seconds > 600:
            raise ValueError("LTX audio duration must be in (0, 600] seconds.")
        video_frames = max(1, round(seconds * float(kw["fps"])))
        aligned, _, _, _ = _frame_grid(video_frames, kw["fps"], profile)
        audio_latents = math.ceil(seconds * 25)
        return (aligned, audio_latents, f"LTX-AV synchronization plan: {aligned} video frames at {kw['fps']} fps; approximately {audio_latents} audio latent frames for {seconds:.2f}s. Exact compression is VAE-dependent.")
    if operation == "nested_split":
        samples = _latent_samples(kw["samples"])
        if not getattr(samples, "is_nested", False) or len(getattr(samples, "tensors", [])) != 2:
            raise ValueError("LTX AV split requires a nested two-component latent.")
        video, audio = samples.tensors
        return ({"samples": video, "type": "video"}, {"samples": audio, "type": "audio"}, f"Separated nested LTX AV latent: video={tuple(video.shape)}, audio={tuple(audio.shape)}.")
    if operation == "guide_timeline":
        count = int(kw["frame_count"])
        positions = sorted({int(x.strip()) for x in str(kw["frame_positions"]).split(",") if x.strip()})
        if any(x < 0 or x >= count for x in positions):
            raise ValueError("Guide position outside the requested frame range.")
        return (json.dumps([{"frame": x, "seconds": x / 24.0} for x in positions]),)
    if operation == "ltx_spatiotemporal":
        w, h = _align_resolution(kw["width"], kw["height"], profile)
        _, temporal, _, _ = _frame_grid(kw["frames"], 24, profile)
        tokens = math.ceil(w / 32) * math.ceil(h / 32) * temporal
        window = max(1, min(int(kw["frames"]), int(kw["budget_mb"]) * 1024 * 1024 // max(1, tokens * 128 * 2 * 14)))
        return (window, tokens, f"LTX spatiotemporal estimate: {tokens:,} latent patches; advisory temporal window={window} frames.")

    if operation == "sdxl_size":
        return (_copy_conditioning(kw["conditioning"], {"width": int(kw["width"]), "height": int(kw["height"]), "crop_w": int(kw["crop_x"]), "crop_h": int(kw["crop_y"]), "target_width": int(kw["width"]), "target_height": int(kw["height"])}),)
    if operation == "sd3_triple_encode":
        clip = kw["clip"]
        tokens = clip.tokenize(str(kw["clip_g"]))
        tokens["l"] = clip.tokenize(str(kw["clip_l"]))["l"]
        tokens["t5xxl"] = clip.tokenize(str(kw["t5xxl"]))["t5xxl"]
        return (clip.encode_from_tokens_scheduled(tokens),)
    if operation == "sd_area":
        w, h = int(kw["width"]), int(kw["height"])
        area = float(kw["area_fraction"])
        if not 0.01 <= area <= 1:
            raise ValueError("area_fraction must be between 0.01 and 1.")
        ratio = math.sqrt(area)
        aw = max(8, int(w * ratio) // 8 * 8)
        ah = max(8, int(h * ratio) // 8 * 8)
        return (aw, ah, f"SDXL/SD3 region plan: {aw}x{ah} area; connect to native Conditioning Set Area to apply it.")
    if operation == "sd_ref_switch":
        _assert_model_if_connected(kw["base_model"], family)
        _assert_model_if_connected(kw["refiner_model"], family)
        selected = kw["base_model"] if kw["denoise"] >= 0.5 else kw["refiner_model"]
        return (selected, f"SD refiner route: {'base' if kw['denoise'] >= 0.5 else 'refiner'} selected using denoise={kw['denoise']:.3f}.")
    if operation == "sd_skip_guidance":
        layers = [int(x.strip()) for x in str(kw["layers"]).split(",") if x.strip()]
        if any(x < 0 or x > 100 for x in layers):
            raise ValueError("Skip-layer indices must be between 0 and 100.")
        report = f"SD3 skip-layer guidance proposal: scale={kw['scale']}; layers={layers}. This node does not patch transformer blocks; connect the values to a compatible native skip-layer guidance node."
        return (kw["conditioning"], report)

    if operation == "cosmos_grid":
        local_profile = dict(profile, frame_offset=1, frame_multiple=4)
        aligned, latent_t, duration, _ = _frame_grid(kw["frames"], kw["fps"], local_profile)
        return (aligned, latent_t, duration, f"Cosmos Predict 2 grid 4k+1: {aligned} frames -> {latent_t} temporal latents.")
    if operation == "mochi_grid":
        local_profile = dict(profile, frame_offset=1, frame_multiple=6)
        aligned, latent_t, duration, _ = _frame_grid(kw["frames"], kw["fps"], local_profile)
        return (aligned, latent_t, duration, f"Mochi grid 6k+1: {aligned} frames -> {latent_t} temporal latents.")
    if operation == "cog_grid":
        local_profile = dict(profile, frame_offset=1, frame_multiple=4)
        aligned, latent_t, duration, _ = _frame_grid(kw["frames"], kw["fps"], local_profile)
        return (aligned, latent_t, duration, f"CogVideoX grid 4k+1: {aligned} frames -> {latent_t} temporal latents.")
    if operation == "cosmos_i2v":
        vae = kw["vae"]
        local_profile = dict(profile, frame_multiple=8)
        model = kw.get("model")
        if model is not None:
            names = _class_names(model)
            if any("mochi" in name for name in names):
                local_profile = dict(profile, frame_multiple=6)
            elif any("cogvideox" in name or "cosmospredict2" in name for name in names):
                local_profile = dict(profile, frame_multiple=4)
        aligned, temporal, _, _ = _frame_grid(kw["frames"], 24, local_profile)
        width, height = _align_resolution(kw["width"], kw["height"], profile)
        channels = _latent_channels(vae, profile)
        latent = torch.zeros((int(kw["batch_size"]), channels, temporal, height // 8, width // 8), device=_intermediate_device())
        mask = torch.ones((int(kw["batch_size"]), 1, temporal, height // 8, width // 8), device=latent.device)
        for image, at_end in ((kw.get("start_image"), False), (kw.get("end_image"), True)):
            if image is None:
                continue
            encoded = _encode_image(vae, _resize_image(image[:1], width, height, "cover"))
            if encoded.ndim == 4:
                encoded = encoded.unsqueeze(2)
            count = min(temporal, encoded.shape[2])
            if at_end:
                latent[:, :, -count:] = encoded[:, :, -count:].to(latent)
                mask[:, :, -count:] = 0
            else:
                latent[:, :, :count] = encoded[:, :, :count].to(latent)
                mask[:, :, :count] = 0
        return ({"samples": latent, "noise_mask": mask, "type": "video"},)
    if operation == "cosmos_window":
        latent = kw["samples"]
        samples = _latent_samples(latent)
        if samples.ndim != 5:
            raise ValueError("Cosmos temporal window expects [B,C,T,H,W] latent samples.")
        window, overlap = int(kw["window_frames"]), int(kw["overlap"])
        if window < 1 or overlap < 0 or overlap >= window:
            raise ValueError("Window must be positive and overlap must be smaller than the window.")
        total = samples.shape[2]
        spans = []
        start = 0
        while start < total:
            end = min(total, start + window)
            spans.append({"latent_start": start, "latent_end": end})
            if end == total:
                break
            start = end - overlap
        return (json.dumps({"latent_frames": total, "windows": spans}),)

    raise KeyError(f"Unknown model-specific operation '{operation}' for family '{family}'.")


def _normalize_mask(mask: torch.Tensor):
    if not isinstance(mask, torch.Tensor):
        raise TypeError("MASK must be a tensor.")
    if mask.ndim == 2:
        mask = mask.unsqueeze(0).unsqueeze(0)
    elif mask.ndim == 3:
        mask = mask.unsqueeze(1)
    elif mask.ndim == 4 and mask.shape[1] == 1:
        pass
    else:
        raise ValueError("MASK must have [H,W], [B,H,W], or [B,1,H,W] shape.")
    return mask.float(), mask.ndim
