from nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS


def test_all_nodes_are_registered_with_display_names():
    assert len(NODE_CLASS_MAPPINGS) == 38
    assert set(NODE_CLASS_MAPPINGS) == set(NODE_DISPLAY_NAME_MAPPINGS)


def test_nodes_expose_comfyui_execution_contract():
    for node in NODE_CLASS_MAPPINGS.values():
        assert callable(node.INPUT_TYPES)
        assert node.RETURN_TYPES
        assert isinstance(node.FUNCTION, str)
        assert callable(getattr(node, node.FUNCTION))


def test_legacy_latent_nodes_remain_registered():
    expected = {
        "FlashLatentScale", "FlashLatentResize", "FlashLatentBlend",
        "FlashLatentMaskedBlend", "FlashLatentNoise", "FlashLatentNormalize",
        "FlashLatentSharpen", "FlashLatentStatistics",
    }
    assert expected <= set(NODE_CLASS_MAPPINGS)


def test_first_neural_render_nodes_remain_registered():
    expected = {
        "FlashNeuralRenderPrep", "FlashNeuralRenderComposite",
        "FlashTemporalStabilize", "FlashRenderTileSplit", "FlashRenderTileMerge",
        "FlashRenderTileShatter", "FlashRenderTileReassemble",
    }
    assert expected <= set(NODE_CLASS_MAPPINGS)


def test_advanced_inference_nodes_are_registered():
    expected = {
        "FlashAutoVRAMManager", "FlashComfyModelRender", "FlashNeuralRenderAuto",
        "FlashDLSSNRRuntimeStatus", "FlashDLSSNRRender",
        "FlashTemporalVideoReconstruction", "FlashVideoDiffusionSampler",
    }
    assert expected <= set(NODE_CLASS_MAPPINGS)



def test_cross_vendor_gpu_optimization_nodes_are_registered():
    expected = {
        "FlashGPUOptimizationAdvisor", "FlashAttentionDiagnostics", "FlashMemoryReclaimer",
    }
    assert expected <= set(NODE_CLASS_MAPPINGS)


def test_dlss5_nodes_are_registered_with_legacy_and_flash_ids():
    expected = {
        "RH_DLSS5Enhance", "RH_DLSS5FrameInterpolation",
        "FlashDLSS5Enhance", "FlashDLSS5FrameInterpolation",
    }
    assert expected <= set(NODE_CLASS_MAPPINGS)
    assert NODE_CLASS_MAPPINGS["FlashDLSS5Enhance"] is NODE_CLASS_MAPPINGS["RH_DLSS5Enhance"]
    assert NODE_CLASS_MAPPINGS["FlashDLSS5FrameInterpolation"] is NODE_CLASS_MAPPINGS["RH_DLSS5FrameInterpolation"]


def test_device_independent_video_interpolator_is_registered():
    assert "FlashOpticalFlowFrameInterpolator" in NODE_CLASS_MAPPINGS



def test_flash_token_merging_model_patch_is_registered():
    assert "FlashTokenMergingModel" in NODE_CLASS_MAPPINGS
    node = NODE_CLASS_MAPPINGS["FlashTokenMergingModel"]
    required = node.INPUT_TYPES()["required"]
    assert {"model", "ratio", "minimum_tokens", "seed"} <= set(required)
    assert node.RETURN_TYPES == ("MODEL", "STRING")


def test_flash_attention_optimizer_patch_is_registered():
    assert "FlashAttentionOptimizerPatch" in NODE_CLASS_MAPPINGS
    required = NODE_CLASS_MAPPINGS["FlashAttentionOptimizerPatch"].INPUT_TYPES()["required"]
    assert required["enable_patch"][0] == "BOOLEAN"
    assert required["enable_triton"][0] == "BOOLEAN"
    assert required["enable_sageattention"][0] == "BOOLEAN"
    assert required["enable_width_range"][0] == "BOOLEAN"


def test_dlss5_nodes_use_standard_comfy_image_video_and_audio_sockets():
    enhance = NODE_CLASS_MAPPINGS["RH_DLSS5Enhance"]
    interpolate = NODE_CLASS_MAPPINGS["RH_DLSS5FrameInterpolation"]
    assert enhance.RETURN_TYPES == ("IMAGE", "VIDEO", "STRING")
    assert interpolate.RETURN_TYPES == ("IMAGE", "VIDEO", "STRING")
    enhance_optional = enhance.INPUT_TYPES()["optional"]
    interpolate_optional = interpolate.INPUT_TYPES()["optional"]
    assert enhance_optional["image"][0] == "IMAGE"
    assert enhance_optional["video"][0] == "VIDEO"
    assert interpolate_optional["image"][0] == "IMAGE"
    assert interpolate_optional["video"][0] == "VIDEO"
    assert interpolate_optional["audio"][0] == "AUDIO"



def test_flash_h3_token_coordinator_is_registered():
    assert "FlashH3TokenCoordinator" in NODE_CLASS_MAPPINGS
    node = NODE_CLASS_MAPPINGS["FlashH3TokenCoordinator"]
    required = node.INPUT_TYPES()["required"]
    assert {"model", "manual_video_attention_budget", "auto_resolution_budget",
            "target_width", "target_height", "target_frames",
            "max_video_attention_tokens", "activation_chunk_rows"} <= set(required)
    assert node.RETURN_TYPES == ("MODEL", "STRING")


def test_h3_sage_and_aimdo_nodes_are_registered():
    expected = {"FlashH3SageAttentionPatch", "FlashH3AIMDOResidencyLimiter"}
    assert expected <= set(NODE_CLASS_MAPPINGS)
    for key in expected:
        node = NODE_CLASS_MAPPINGS[key]
        assert key in NODE_DISPLAY_NAME_MAPPINGS
        assert node.RETURN_TYPES == ("MODEL", "STRING")


def test_comfy_memory_diagnostics_is_registered():
    node = NODE_CLASS_MAPPINGS["FlashComfyMemoryDiagnostics"]
    assert node.RETURN_TYPES == ("STRING", "STRING")
    assert callable(getattr(node, node.FUNCTION))
