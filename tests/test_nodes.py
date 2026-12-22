from nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS


def test_all_nodes_are_registered_with_display_names():
    assert len(NODE_CLASS_MAPPINGS) == 250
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
    assert {"model", "ratio", "minimum_tokens"} <= set(required)
    assert "seed" not in required
    assert node.RETURN_TYPES == ("MODEL", "STRING", "*")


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
    assert enhance.RETURN_TYPES == ("IMAGE", "VIDEO", "STRING", "*")
    assert interpolate.RETURN_TYPES == ("IMAGE", "VIDEO", "STRING", "*")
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
    assert node.RETURN_TYPES == ("MODEL", "STRING", "*")


def test_h3_sage_and_aimdo_nodes_are_registered():
    expected = {"FlashH3SageAttentionPatch", "FlashH3AIMDOResidencyLimiter"}
    assert expected <= set(NODE_CLASS_MAPPINGS)
    for key in expected:
        node = NODE_CLASS_MAPPINGS[key]
        assert key in NODE_DISPLAY_NAME_MAPPINGS
        assert node.RETURN_TYPES == ("MODEL", "STRING", "*")


def test_comfy_memory_diagnostics_is_registered():
    node = NODE_CLASS_MAPPINGS["FlashComfyMemoryDiagnostics"]
    assert node.RETURN_TYPES == ("STRING", "STRING", "*")
    assert callable(getattr(node, node.FUNCTION))



def test_latent_blend_uses_latent_named_inputs_without_legacy_samples_ports():
    for node_id in ("FlashLatentBlend", "FlashLatentMaskedBlend"):
        node = NODE_CLASS_MAPPINGS[node_id]
        required = node.INPUT_TYPES()["required"]
        assert required["latent_a"][0] == "LATENT"
        assert required["latent_b"][0] == "LATENT"
        assert "samples_a" not in required
        assert "samples_b" not in required
        assert "samples_c" not in required


def test_universal_multi_connector_exposes_three_wildcard_passthrough_ports():
    node = NODE_CLASS_MAPPINGS["FlashUniversalMultiConnector"]
    optional = node.INPUT_TYPES()["optional"]
    expected = {"value_a", "value_b", "value_c"}
    assert set(optional) == expected
    assert len(node.RETURN_TYPES) == 3
    assert node.RETURN_NAMES == ("value_a", "value_b", "value_c")
    for socket in optional.values():
        assert socket[0] == "*"
        assert not (socket[0] != "LATENT")
    for socket_type in node.RETURN_TYPES:
        assert socket_type == "*"
        assert not (socket_type != "IMAGE")


def test_universal_multi_connector_forwards_arbitrary_payloads_unchanged():
    node = NODE_CLASS_MAPPINGS["FlashUniversalMultiConnector"]()
    payload_a = {"custom_type": "graph", "data": [1, 2, 3]}
    payload_b = object()
    payload_c = ("opaque", 17)
    assert node.forward(payload_a, payload_b, payload_c) == (
        payload_a, payload_b, payload_c
    )
    result = node.forward(payload_a, payload_b, payload_c)
    assert result[0] is payload_a
    assert result[1] is payload_b
    assert result[2] is payload_c


def test_universal_multi_connector_allows_unconnected_optional_ports():
    node = NODE_CLASS_MAPPINGS["FlashUniversalMultiConnector"]()
    payload = object()
    result = node.forward(value_b=payload)
    assert result == (None, payload, None)
    assert result[1] is payload


def test_model_related_nodes_do_not_expose_seed_widgets_to_comfy_api():
    model_nodes = (
        "FlashComfyModelRender",
        "FlashNeuralRenderAuto",
        "FlashVideoDiffusionSampler",
        "FlashTokenMergingModel",
    )
    for node_id in model_nodes:
        required = NODE_CLASS_MAPPINGS[node_id].INPUT_TYPES()["required"]
        assert "seed" not in required, f"{node_id} still exposes a seed widget"

    # Explicit reproducibility remains available for latent-only noise operations.
    assert "seed" in NODE_CLASS_MAPPINGS["FlashLatentNoise"].INPUT_TYPES()["required"]



def test_flash_chunk_size_tuner_is_registered_as_a_comfyui_node():
    assert "FlashChunkSizeTuner" in NODE_CLASS_MAPPINGS
    node = NODE_CLASS_MAPPINGS["FlashChunkSizeTuner"]
    assert node.RETURN_NAMES == (
        "chunk_size", "chunk_overlap", "chunk_count",
        "usable_memory_mb", "estimated_chunk_memory_mb", "chunk_report",
        "universal_output",
    )



def test_ace_music_flash_audio_latent_matches_native_comfyui_contract():
    node_class = NODE_CLASS_MAPPINGS["FlashACEMusicFlashAudioLatent"]
    node = node_class()
    latent, duration, report, universal = getattr(node, node_class.FUNCTION)(
        seconds=30.0, batch_size=2, universal_input="roundtrip"
    )
    assert latent["samples"].shape == (2, 128, 750)
    assert latent["type"] == "audio"
    assert latent["downscale_ratio_temporal"] == 1920
    assert duration == 30.0
    assert "25 frames per second" in report
    assert universal == "roundtrip"


def test_all_registered_nodes_expose_universal_passthrough_contract():
    for node in NODE_CLASS_MAPPINGS.values():
        inputs = node.INPUT_TYPES()
        optional = inputs.get("optional", {})
        assert "universal_input" in optional or any(
            isinstance(desc, tuple) and desc and desc[0] == "*"
            for group in inputs.values() for desc in group.values()
        )
        assert "*" in node.RETURN_TYPES


def test_all_native_audio_latent_adapters_match_comfyui_tensor_contracts():
    cases = [
        ("FlashACEStep10AudioLatent", 2, {"seconds": 1.0, "batch_size": 2}, (2, 8, 16, 10), None),
        ("FlashACEStep15AudioLatent", 3, {"seconds": 2.0, "batch_size": 3}, (3, 64, 50), 1764),
        ("FlashYuE2AudioLatent", 1, {"seconds": 4.0, "batch_size": 1}, (1, 64, 100), 1920),
        ("FlashMiniMaxMusic3AudioLatent", 1, {"seconds": 4.0, "batch_size": 1}, (1, 128, 344), 512),
    ]
    for node_id, _expected_outputs, kwargs, expected_shape, temporal_ratio in cases:
        node_class = NODE_CLASS_MAPPINGS[node_id]
        result = getattr(node_class(), node_class.FUNCTION)(
            **kwargs, universal_input="native-audio"
        )
        latent, actual_seconds, report, universal = result
        assert tuple(latent["samples"].shape) == expected_shape
        assert latent["type"] == "audio"
        if temporal_ratio is None:
            assert "downscale_ratio_temporal" not in latent
        else:
            assert latent["downscale_ratio_temporal"] == temporal_ratio
        assert actual_seconds > 0
        assert isinstance(report, str) and report
        assert universal == "native-audio"


def test_audio_latent_adapters_reject_invalid_durations_and_batch_sizes():
    import pytest

    for node_id in (
        "FlashACEMusicFlashAudioLatent",
        "FlashACEStep10AudioLatent",
        "FlashACEStep15AudioLatent",
        "FlashYuE2AudioLatent",
        "FlashMiniMaxMusic3AudioLatent",
    ):
        node_class = NODE_CLASS_MAPPINGS[node_id]
        with pytest.raises(ValueError):
            getattr(node_class(), node_class.FUNCTION)(seconds=float("nan"), batch_size=1)
        with pytest.raises(ValueError):
            getattr(node_class(), node_class.FUNCTION)(seconds=30.0, batch_size=0)



class _NativeFormatForTest:
    def __init__(self, channels, dimensions, spatial, temporal, name):
        self.latent_channels = channels
        self.latent_dimensions = dimensions
        self.spacial_downscale_ratio = spatial
        self.temporal_downscale_ratio = temporal
        self.format_name = name


class _NativeModelForTest:
    def __init__(self, model_name, latent_format):
        self.diffusion_model = type("DiffusionModel", (), {})()
        self.model_config = type(model_name, (), {})()
        self.latent_format = latent_format

    def get_model_object(self, name):
        if name == "diffusion_model":
            return self.diffusion_model
        if name == "model_config":
            return self.model_config
        if name == "latent_format":
            return self.latent_format
        raise AttributeError(name)


def test_native_model_empty_latent_reads_native_2d_and_3d_comfyui_metadata():
    node_class = NODE_CLASS_MAPPINGS["FlashNativeModelEmptyLatent"]
    node = node_class()

    image_model = _NativeModelForTest(
        "Ideogram46",
        _NativeFormatForTest(128, 2, 16, 1, "Ideogram46"),
    )
    image, channels, dimensions, spatial, temporal, report, universal = getattr(
        node, node_class.FUNCTION
    )(
        model=image_model, width=128, height=128, frames=81,
        batch_size=2, universal_input="image-path",
    )
    assert image["samples"].shape == (2, 128, 8, 8)
    assert image["type"] == "image"
    assert (channels, dimensions, spatial, temporal) == (128, 2, 16, 1)
    assert "frames is ignored" in report
    assert universal == "image-path"

    video_model = _NativeModelForTest(
        "PAN2",
        _NativeFormatForTest(48, 3, 16, 4, "Wan22"),
    )
    video, channels, dimensions, spatial, temporal, report, universal = getattr(
        node, node_class.FUNCTION
    )(
        model=video_model, width=128, height=128, frames=5,
        batch_size=1, universal_input="video-path",
    )
    assert video["samples"].shape == (1, 48, 2, 8, 8)
    assert video["type"] == "video"
    assert (channels, dimensions, spatial, temporal) == (48, 3, 16, 4)
    assert "5 requested frames -> 5 aligned frames" in report
    assert universal == "video-path"


def test_native_model_empty_latent_rejects_audio_nested_and_structured_formats():
    import pytest

    node_class = NODE_CLASS_MAPPINGS["FlashNativeModelEmptyLatent"]
    node = node_class()
    unsupported = (
        _NativeModelForTest(
            "AceMusicFlash",
            _NativeFormatForTest(128, 1, 1, 1920, "AceMusicFlash"),
        ),
        _NativeModelForTest(
            "MiniMaxH3",
            _NativeFormatForTest(24, 3, 16, 4, "MiniMaxH3AV"),
        ),
        _NativeModelForTest(
            "Trellis2",
            _NativeFormatForTest(32, 3, 1, 1, "Trellis2"),
        ),
        _NativeModelForTest(
            "AceStep",
            _NativeFormatForTest(8, 2, 8, 1, "ACEAudio"),
        ),
        _NativeModelForTest(
            "MingImage",
            _NativeFormatForTest(16, 3, 8, 1, "MingImage"),
        ),
    )
    for model in unsupported:
        with pytest.raises(ValueError):
            getattr(node, node_class.FUNCTION)(
                model=model, width=128, height=128, frames=5, batch_size=1
            )



def test_native_model_empty_latent_aligns_canvas_to_spatial_compression():
    node_class = NODE_CLASS_MAPPINGS["FlashNativeModelEmptyLatent"]
    model = _NativeModelForTest(
        "ZImage",
        _NativeFormatForTest(16, 2, 16, 1, "Flux"),
    )
    latent, _, _, _, _, report, _ = getattr(
        node_class(), node_class.FUNCTION
    )(
        model=model, width=130, height=129, frames=1, batch_size=1
    )
    assert latent["samples"].shape == (1, 16, 9, 9)
    assert "aligned canvas=144x144" in report



def test_comfyui_050_kandinsky_imagesr_scheduler_matches_native_sigma_curve():
    import torch

    node_class = NODE_CLASS_MAPPINGS["FlashKandinskyImageSRScheduler"]
    node = node_class()
    cases = (
        (1.0, 0.0, 0.005),
        (2.0, 0.0, 0.07),
        (4.0, 8.0, 0.38),
    )
    for scale, creativity, expected_sigma in cases:
        sigmas, passthrough = getattr(node, node_class.FUNCTION)(
            scale=scale,
            creativity=creativity,
            universal_input="imagesr",
        )
        torch.testing.assert_close(
            sigmas,
            torch.tensor([expected_sigma, 0.0], dtype=torch.float32),
        )
        assert passthrough == "imagesr"


def test_comfyui_050_yue2_encoder_accepts_ace_music_flash_audio_codes():
    import torch

    class FakeYuE2Clip:
        def __init__(self):
            self.received = None

        def tokenize(self, style, *, lyrics, cot, audio_codes):
            self.received = {
                "style": style,
                "lyrics": lyrics,
                "cot": cot,
                "audio_codes": audio_codes,
            }
            return {"semantic": torch.ones((1, 4), dtype=torch.long)}

        def encode_from_tokens_scheduled(self, tokens):
            assert "semantic" in tokens
            return [[torch.zeros((1, 75, 8)), {"yue2_frames": 75}]]

    clip = FakeYuE2Clip()
    conditioning = [[
        torch.zeros((1, 4, 8)),
        {"audio_codes": torch.tensor([[11, 22, 33, 44]])},
    ]]
    node_class = NODE_CLASS_MAPPINGS["FlashYuE2EncodeAceMusicFlashCodes"]
    encoded, seconds, passthrough = getattr(node_class(), node_class.FUNCTION)(
        clip=clip,
        conditioning=conditioning,
        style="cinematic orchestral",
        lyrics="test lyrics",
        universal_input="audio-bridge",
    )

    assert clip.received == {
        "style": "cinematic orchestral",
        "lyrics": "test lyrics",
        "cot": "off",
        "audio_codes": [11, 22, 33, 44],
    }
    assert encoded[0][1]["yue2_frames"] == 75
    assert seconds == 3.0
    assert passthrough == "audio-bridge"


def test_native_empty_latent_supports_comfyui_050_kandinsky_imagesr_format():
    node_class = NODE_CLASS_MAPPINGS["FlashNativeModelEmptyLatent"]
    model = _NativeModelForTest(
        "KandinskyImageSR",
        _NativeFormatForTest(16, 2, 8, 1, "KandinskyImageSR"),
    )
    latent, channels, dimensions, spatial, temporal, report, passthrough = (
        getattr(node_class(), node_class.FUNCTION)(
            model=model,
            width=1024,
            height=1024,
            frames=1,
            batch_size=1,
            universal_input="kandinsky-imagesr",
        )
    )
    assert latent["samples"].shape == (1, 16, 128, 128)
    assert latent["type"] == "image"
    assert (channels, dimensions, spatial, temporal) == (16, 2, 8, 1)
    assert "KandinskyImageSR" in report
    assert passthrough == "kandinsky-imagesr"
