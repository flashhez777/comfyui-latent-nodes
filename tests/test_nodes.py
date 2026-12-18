from nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS


def test_all_nodes_are_registered_with_display_names():
    assert len(NODE_CLASS_MAPPINGS) == 31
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



def test_flash_attention_optimizer_patch_is_registered():
    assert "FlashAttentionOptimizerPatch" in NODE_CLASS_MAPPINGS
    required = NODE_CLASS_MAPPINGS["FlashAttentionOptimizerPatch"].INPUT_TYPES()["required"]
    assert required["enable_patch"][0] == "BOOLEAN"
    assert required["enable_triton"][0] == "BOOLEAN"
    assert required["enable_sageattention"][0] == "BOOLEAN"
    assert required["enable_width_range"][0] == "BOOLEAN"
