"""Declarative registrations for the 200 architecture-specific Flash model nodes."""

from __future__ import annotations

import copy

if __package__:
    from .model_specific_ops import MODEL_PROFILES, SCHEMAS, execute_model_node
    from .universal_connector import ANY_TYPE
else:  # pragma: no cover
    from model_specific_ops import MODEL_PROFILES, SCHEMAS, execute_model_node
    from universal_connector import ANY_TYPE


# Family key, stable ComfyUI node ID, display name, schema, operation.
NODE_SPECS: list[tuple[str, str, str, str, str]] = []


def _family(family: str, prefix: str, display: str, profile_rows: list[tuple[str, str, str, str]]) -> None:
    common = [
        ("ModelCheck", f"Flash{prefix}ModelCheck", f"Flash {display} Model Check", "MODEL_CHECK", "model_check"),
        ("ModelProfile", f"Flash{prefix}ModelProfile", f"Flash {display} Model Profile", "MODEL_PROFILE", "model_profile"),
        ("ResolutionPlanner", f"Flash{prefix}ResolutionPlanner", f"Flash {display} Resolution Planner", "SIZE", "resolution_plan"),
        ("FrameGrid", f"Flash{prefix}FrameGrid", f"Flash {display} Frame Grid", "FRAME", "frame_grid"),
        ("TokenBudget", f"Flash{prefix}TokenBudget", f"Flash {display} Token Budget", "TOKEN", "token_budget"),
        ("MemoryPlanner", f"Flash{prefix}MemoryPlanner", f"Flash {display} Memory Planner", "MEMORY", "memory_plan"),
        ("PromptStyler", f"Flash{prefix}PromptStyler", f"Flash {display} Prompt Styler", "PROMPT", "prompt_style"),
        ("NegativePrompt", f"Flash{prefix}NegativePrompt", f"Flash {display} Negative Prompt", "NEGATIVE", "negative_prompt"),
        ("TextEncode", f"Flash{prefix}TextEncode", f"Flash {display} Text Encode", "ENCODE", "text_encode"),
        ("DualTextEncode", f"Flash{prefix}DualTextEncode", f"Flash {display} Dual Text Encode", "DUAL_ENCODE", "dual_text_encode"),
        ("SamplingPreset", f"Flash{prefix}SamplingPreset", f"Flash {display} Sampling Preset", "SAMPLING", "sampling_preset"),
        ("Guidance", f"Flash{prefix}Guidance", f"Flash {display} Guidance", "GUIDANCE", "guidance"),
        ("ConditioningStrength", f"Flash{prefix}ConditioningStrength", f"Flash {display} Conditioning Strength", "STRENGTH", "conditioning_strength"),
        ("ReferenceResize", f"Flash{prefix}ReferenceResize", f"Flash {display} Reference Resize", "REFERENCE_RESIZE", "reference_resize"),
        ("ReferenceEncode", f"Flash{prefix}ReferenceEncode", f"Flash {display} Reference Encode", "REFERENCE_ENCODE", "reference_encode"),
        (("ImageToVideo", f"Flash{prefix}ImageToVideo", f"Flash {display} Image-to-Video Conditioner", "H3_IMAGE_TO_VIDEO", "h3_image_to_video") if family == "minimax" else ("ImageToVideo", f"Flash{prefix}ImageToVideo", f"Flash {display} Image-to-Video Conditioner", "IMAGE_TO_VIDEO", "image_to_video") if family in {"wan", "hunyuan", "ltx", "cosmos"} else ("ImageEditCondition", f"Flash{prefix}ImageEditCondition", f"Flash {display} Image Edit Conditioning", "IMAGE_EDIT_ENCODE", "image_edit_encode")),
        ("EmptyLatent", f"Flash{prefix}EmptyLatent", f"Flash {display} Empty Latent", "EMPTY_LATENT", "empty_latent"),
        ("LatentInfo", f"Flash{prefix}LatentInfo", f"Flash {display} Latent Info", "LATENT_INFO", "latent_info"),
        ("LatentWindow", f"Flash{prefix}LatentWindow", f"Flash {display} Latent Window", "LATENT_WINDOW", "latent_window"),
        ("LatentNormalize", f"Flash{prefix}LatentNormalize", f"Flash {display} Latent Normalize", "LATENT_NORMALIZE", "latent_normalize"),
    ]
    for _, node_id, title, schema, operation in common:
        NODE_SPECS.append((family, node_id, title, schema, operation))
    for node_id, title, schema, operation in profile_rows:
        NODE_SPECS.append((family, f"Flash{prefix}{node_id}", f"Flash {display} {title}", schema, operation))


_family("minimax", "MiniMaxH3", "MiniMax H3", [
    ("HAVPlanner", "H3 Audio-Video Latent Planner", "H3_AV_PLAN", "h3_av_plan"),
    ("KeyframeTimeline", "H3 Keyframe Timeline", "H3_TIMELINE", "h3_timeline"),
    ("AudioGuide", "H3 Audio Guide Injector", "H3_AUDIO_GUIDE", "h3_audio_guide"),
    ("ActivationChunkPlanner", "H3 Activation Chunk Planner", "H3_CHUNK", "h3_chunk"),
    ("Music3AudioPlanner", "MiniMax Music 3 Audio Latent Planner", "MUSIC3_AUDIO", "music3_audio"),
])

_family("wan", "Wan", "Wan", [
    ("FirstLastFrameCondition", "Wan First/Last Frame Conditioner", "IMAGE_TO_VIDEO", "image_to_video"),
    ("FunControl", "Wan Fun Control Conditioner", "WAN_CONTROL", "wan_control"),
    ("VACEControl", "Wan VACE Control Conditioner", "WAN_VACE", "wan_vace"),
    ("HighLowNoiseRouter", "Wan 2.2 High/Low Noise Router", "MODEL_ROUTER", "model_router"),
    ("CameraMotionPlanner", "Wan Camera Motion Planner", "CAMERA_PLAN", "camera_plan"),
])

_family("flux", "Flux", "FLUX", [
    ("ReferenceMethod", "FLUX Reference Latent Method", "FLUX_REF_METHOD", "flux_reference_method"),
    ("2ResolutionScheduler", "FLUX.2 Resolution Scheduler", "FLUX2_SIGMAS", "flux2_sigmas"),
    ("KontextImageScale", "FLUX Kontext Image Scale", "FLUX_KONTEXT", "flux_kontext"),
    ("LayoutPrompt", "FLUX.3 Layout Prompt Builder", "FLUX_LAYOUT", "flux_layout"),
    ("DisableGuidance", "FLUX Disable Guidance", "NO_GUIDANCE", "no_guidance"),
])

_family("qwen", "Qwen", "Qwen Image", [
    ("Reference1MP", "Qwen 1MP Reference Preprocessor", "QWEN_1MP", "qwen_1mp"),
    ("MultiReferenceEncode", "Qwen Multi-Reference Encoder", "QWEN_MULTI_REF", "qwen_multi_ref"),
    ("EditInstruction", "Qwen Image Edit Instruction", "QWEN_EDIT", "qwen_edit"),
    ("VisionTokenBudget", "Qwen Vision Token Budget", "QWEN_VISION", "qwen_vision"),
    ("LayeredImagePlan", "Qwen Layered Image Plan", "QWEN_LAYERED", "qwen_layered"),
])

_family("hunyuan", "Hunyuan", "Hunyuan", [
    ("SuperResolutionPlanner", "Hunyuan Image Super-Resolution Planner", "HUNYUAN_SR", "hunyuan_sr"),
    ("RefinerSwitch", "Hunyuan Base/Refiner Switch", "MODEL_SWITCH", "model_switch"),
    ("Video15ImageToVideo", "Hunyuan Video 1.5 Image-to-Video", "HUNYUAN15_I2V", "hunyuan15_i2v"),
    ("TemporalBudget", "Hunyuan Video Temporal Budget", "HUNYUAN_TEMPORAL", "hunyuan_temporal"),
    ("PromptEncode", "Hunyuan Prompt Encoder", "HUNYUAN_ENCODE", "hunyuan_encode"),
])

_family("ltx", "LTX", "LTX", [
    ("DurationPredictor", "LTX Duration and Frame Predictor", "LTX_DURATION", "ltx_duration"),
    ("AudioLatentPlanner", "LTX Audio-Video Sync Planner", "LTX_AUDIO_PLAN", "ltx_audio_plan"),
    ("AVLatentSplit", "LTX Nested AV Latent Split", "NESTED_SPLIT", "nested_split"),
    ("GuideTimeline", "LTX Guide Timeline", "GUIDE_TIMELINE", "guide_timeline"),
    ("SpatioTemporalPlanner", "LTX Spatiotemporal Memory Planner", "LTX_SPATIOTEMPORAL", "ltx_spatiotemporal"),
])

_family("sd", "SD", "Stable Diffusion", [
    ("XLSizeConditioning", "SDXL Size Conditioning", "SDXL_SIZE", "sdxl_size"),
    ("SD3TripleTextEncode", "SD3 Triple Text Encoder", "SD3_TRIPLE_ENCODE", "sd3_triple_encode"),
    ("AreaConditionPlanner", "SD Area Conditioning Planner", "SD_AREA", "sd_area"),
    ("RefinerSwitch", "SDXL Refiner Switch", "SD_REF_SWITCH", "sd_ref_switch"),
    ("SkipLayerGuidancePlanner", "SD3 Skip-Layer Guidance Planner", "SD_SKIP_GUIDANCE", "sd_skip_guidance"),
])

_family("cosmos", "Cosmos", "Cosmos / CogVideoX / Mochi", [
    ("Predict2FrameGrid", "Cosmos Predict 2 Frame Grid", "COSMOS_GRID", "cosmos_grid"),
    ("MochiFrameGrid", "Mochi Frame Grid", "MOCHI_GRID", "mochi_grid"),
    ("CogVideoXFrameGrid", "CogVideoX Frame Grid", "COG_GRID", "cog_grid"),
    ("StartEndFrameLatent", "Cosmos Start/End Frame Latent", "COSMOS_I2V", "cosmos_i2v"),
    ("TemporalWindowPlanner", "Cosmos Temporal Window Planner", "COSMOS_WINDOW", "cosmos_window"),
])


# MODEL sockets are meaningful only on operations that inspect a loaded
# architecture, use its latent geometry, or explicitly route/condition a model.
# Do not expose a decorative MODEL port on pure prompt, sizing or utility nodes.
MODEL_AWARE_OPERATIONS = {
    "resolution_plan", "frame_grid", "token_budget", "memory_plan",
    "empty_latent", "image_to_video", "h3_image_to_video",
    "h3_av_plan", "h3_timeline", "h3_audio_guide", "h3_chunk",
    "hunyuan15_i2v", "hunyuan_temporal",
    "cosmos_grid", "mochi_grid", "cog_grid", "cosmos_i2v",
}


def _make_node(spec: tuple[str, str, str, str, str]):
    family, node_id, title, schema, operation = spec
    required, return_types, return_names, optional = SCHEMAS[schema]

    def input_types_method(cls):
        required_inputs = copy.deepcopy(required)
        optional_inputs = copy.deepcopy(optional)
        profile = MODEL_PROFILES[family]
        frame_defaults = {
            "minimax": (124, 5, 3600, 17),
            "wan": (81, 1, 100000, 4),
            "flux": (1, 1, 1, 1),
            "qwen": (1, 1, 1, 1),
            "hunyuan": (129, 1, 100000, 4),
            "ltx": (97, 9, 100000, 8),
            "sd": (1, 1, 1, 1),
            "cosmos": (121, 1, 100000, 1),
        }
        default_frames, frame_min, frame_max, frame_step = frame_defaults[family]
        for key, default, step in (
            ("width", int(profile["width"]), int(profile["width_multiple"])),
            ("height", int(profile["height"]), int(profile["height_multiple"])),
        ):
            if key in required_inputs and isinstance(required_inputs[key], tuple) and len(required_inputs[key]) > 1:
                options = dict(required_inputs[key][1])
                options.update({"default": default, "step": step})
                required_inputs[key] = (required_inputs[key][0], options)
        if "frames" in required_inputs and len(required_inputs["frames"]) > 1:
            options = dict(required_inputs["frames"][1])
            options.update({"default": default_frames, "min": frame_min, "max": frame_max, "step": frame_step})
            required_inputs["frames"] = (required_inputs["frames"][0], options)
        if "fps" in required_inputs and len(required_inputs["fps"]) > 1:
            options = dict(required_inputs["fps"][1])
            options.update({"default": float(profile["fps"])})
            required_inputs["fps"] = (required_inputs["fps"][0], options)
        if operation in MODEL_AWARE_OPERATIONS and "model" not in required_inputs and "model" not in optional_inputs:
            optional_inputs["model"] = ("MODEL",)

        # Keep LATENT sockets at the top of the left-hand input list. The public
        # socket is named "latent"; the operation adapter retains legacy kwargs.
        def order_inputs(inputs):
            ordered = []
            for index, (name, descriptor) in enumerate(inputs.items()):
                public_name = "latent" if name == "samples" and descriptor[0] == "LATENT" else name
                ordered.append((public_name, descriptor, index))
            ordered.sort(key=lambda item: (0 if item[1][0] == "LATENT" else 1, item[2]))
            return {name: descriptor for name, descriptor, _index in ordered}

        required_inputs = order_inputs(required_inputs)
        optional_inputs = order_inputs(optional_inputs)
        optional_inputs["universal_input"] = (ANY_TYPE,)
        return {"required": required_inputs, "optional": optional_inputs}

    def execute(self, universal_input=None, **kwargs):
        # Older operation implementations use the internal ComfyUI LATENT key
        # "samples"; expose the clearer public socket name "latent".
        if ("samples" in required or "samples" in optional) and "latent" in kwargs:
            kwargs["samples"] = kwargs.pop("latent")
        result = execute_model_node(operation, family, **kwargs)
        if not isinstance(result, tuple):
            raise TypeError(f"{node_id} operation must return a tuple of ComfyUI outputs.")
        if len(result) != len(return_types):
            raise RuntimeError(
                f"{node_id} returned {len(result)} values; its schema declares {len(return_types)}."
            )
        return (*result, universal_input)

    return type(node_id, (), {
        "__module__": __name__,
        "__doc__": f"{title}. Uses {_family_display(family)} architecture conventions.",
        "INPUT_TYPES": classmethod(input_types_method),
        "RETURN_TYPES": return_types + (ANY_TYPE,),
        "RETURN_NAMES": return_names + ("universal_output",),
        "FUNCTION": "execute",
        "CATEGORY": f"Flash/Models/{_family_display(family)}",
        "FLASH_UNIVERSAL_IO": True,
        "DESCRIPTION": f"{title}. Model-specific workflow node; uses the matching native ComfyUI latent, conditioning or scheduler conventions.",
        "execute": execute,
    })


def _family_display(family: str) -> str:
    return {
        "minimax": "MiniMax",
        "wan": "Wan 2.1 / 2.2",
        "flux": "FLUX.1 / 2 / 3",
        "qwen": "Qwen Image",
        "hunyuan": "Hunyuan",
        "ltx": "LTX Video / AV",
        "sd": "SDXL / SD3.5",
        "cosmos": "Cosmos / CogVideoX / Mochi",
    }[family]


def _validate_model_node_port_schemas() -> None:
    """Fail fast when any model node declares malformed ComfyUI ports."""
    for family, node_id, _title, schema_name, _operation in NODE_SPECS:
        if schema_name not in SCHEMAS:
            raise RuntimeError(f"{node_id} ({family}) references unknown schema {schema_name!r}.")
        required, return_types, return_names, optional = SCHEMAS[schema_name]
        if set(required) & set(optional):
            raise RuntimeError(f"{node_id} declares ports as both required and optional.")
        for group_name, group in (("required", required), ("optional", optional)):
            if not isinstance(group, dict):
                raise RuntimeError(f"{node_id} {group_name} inputs must be a mapping.")
            for input_name, descriptor in group.items():
                if not isinstance(input_name, str) or not input_name:
                    raise RuntimeError(f"{node_id} has an invalid {group_name} input name.")
                if not isinstance(descriptor, tuple) or not descriptor:
                    raise RuntimeError(f"{node_id}.{input_name} must use a non-empty descriptor tuple.")
                socket_type = descriptor[0]
                if isinstance(socket_type, list):
                    if not socket_type or any(not isinstance(choice, str) or not choice for choice in socket_type):
                        raise RuntimeError(f"{node_id}.{input_name} has invalid combo choices.")
                elif not isinstance(socket_type, str) or not socket_type:
                    raise RuntimeError(f"{node_id}.{input_name} has an invalid socket type.")
                if len(descriptor) > 1 and not isinstance(descriptor[1], dict):
                    raise RuntimeError(f"{node_id}.{input_name} options must be a mapping.")
        if not isinstance(return_types, tuple) or not return_types:
            raise RuntimeError(f"{node_id} must declare at least one output socket.")
        if not isinstance(return_names, tuple) or len(return_types) != len(return_names):
            raise RuntimeError(f"{node_id} output types and names must have identical arity.")
        if any(not isinstance(value, str) or not value for value in return_types + ("*",)):
            raise RuntimeError(f"{node_id} contains an invalid output socket type.")
        if any(not isinstance(value, str) or not value for value in return_names):
            raise RuntimeError(f"{node_id} contains an invalid output socket name.")


_validate_model_node_port_schemas()


NODE_CLASS_MAPPINGS = {spec[1]: _make_node(spec) for spec in NODE_SPECS}
NODE_DISPLAY_NAME_MAPPINGS = {spec[1]: spec[2] for spec in NODE_SPECS}

if len(NODE_SPECS) != 200 or len(NODE_CLASS_MAPPINGS) != 200 or len(NODE_DISPLAY_NAME_MAPPINGS) != 200:
    raise RuntimeError(f"Expected 200 model-specific nodes, found specs={len(NODE_SPECS)} classes={len(NODE_CLASS_MAPPINGS)}.")

# Import-time invariants make an accidental duplicate model node ID a startup error.
if len(set(spec[1] for spec in NODE_SPECS)) != 200:
    raise RuntimeError("Model-specific ComfyUI node IDs must all be unique.")
