import pytest
import torch

from model_nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS, NODE_SPECS


class MiniMaxH3Model:
    pass


class MiniMaxH3Image:
    pass


class QwenImage:
    pass


class HunyuanImage21:
    pass


class WAN22:
    pass


class Flux2:
    pass


class QwenImage21:
    pass


class HunyuanVideo15:
    pass


class LTXV:
    pass


class SDXL:
    pass


class CosmosPredict2:
    pass


class NativeImageModel:
    pass


class NativeVideoModel:
    pass


class ModelConfigStub:
    pass


class NativeLatentFormat:
    def __init__(self, channels, dimensions, spatial, temporal, name="NativeLatentFormat"):
        self.latent_channels = channels
        self.latent_dimensions = dimensions
        self.spacial_downscale_ratio = spatial
        self.temporal_downscale_ratio = temporal
        self.format_name = name


class ModelPatcherStub:
    def __init__(self, diffusion_model):
        self.diffusion_model = diffusion_model
        self.model = diffusion_model

    def get_model_object(self, name):
        assert name == "diffusion_model"
        return self.diffusion_model


class NativeLatentPatcher(ModelPatcherStub):
    def __init__(self, diffusion_model, model_config, latent_format):
        super().__init__(diffusion_model)
        self.model_config = model_config
        self.latent_format = latent_format

    def get_model_object(self, name):
        if name == "latent_format":
            return self.latent_format
        if name == "model_config":
            return self.model_config
        if name == "diffusion_model":
            return self.diffusion_model
        raise AttributeError(name)


def test_exactly_200_model_specific_nodes_are_registered():
    assert len(NODE_SPECS) == 200
    assert len(NODE_CLASS_MAPPINGS) == 200
    assert set(NODE_CLASS_MAPPINGS) == set(NODE_DISPLAY_NAME_MAPPINGS)
    prefixes = ("FlashMiniMax", "FlashWan", "FlashFlux", "FlashQwen",
                "FlashHunyuan", "FlashLTX", "FlashSD", "FlashCosmos")
    assert all(any(node_id.startswith(prefix) for node_id in NODE_CLASS_MAPPINGS) for prefix in prefixes)


def test_all_model_nodes_expose_legacy_comfyui_contract():
    for node in NODE_CLASS_MAPPINGS.values():
        assert callable(node.INPUT_TYPES)
        assert node.RETURN_TYPES
        assert len(node.RETURN_TYPES) == len(node.RETURN_NAMES)
        assert isinstance(node.FUNCTION, str)
        assert callable(getattr(node, node.FUNCTION))
        assert node.CATEGORY.startswith("Flash/Models/")


def test_model_family_detection_rejects_mismatched_architectures():
    tests = [
        ("FlashMiniMaxH3ModelCheck", MiniMaxH3Model, "MiniMax H3"),
        ("FlashWanModelCheck", WAN22, "Wan"),
        ("FlashFluxModelCheck", Flux2, "FLUX"),
        ("FlashQwenModelCheck", QwenImage21, "Qwen Image"),
        ("FlashHunyuanModelCheck", HunyuanVideo15, "Hunyuan"),
        ("FlashLTXModelCheck", LTXV, "LTX"),
        ("FlashSDModelCheck", SDXL, "SDXL / SD 3.5"),
        ("FlashCosmosModelCheck", CosmosPredict2, "Cosmos Predict 2 / Cosmos Video / CogVideoX / Mochi"),
    ]
    for node_id, model_type, expected in tests:
        report, compatible, _passthrough = NODE_CLASS_MAPPINGS[node_id]().execute(
            model=ModelPatcherStub(model_type())
        )
        assert compatible is True
        assert expected in report


def test_minimax_h3_frame_alignment_uses_17k_plus_5_grid():
    frames, latent_frames, duration, report, _passthrough = NODE_CLASS_MAPPINGS[
        "FlashMiniMaxH3FrameGrid"
    ]().execute(frames=125, fps=24)
    assert frames == 141
    assert (frames - 5) % 17 == 0
    assert latent_frames == 42
    assert abs(duration - frames / 24) < 1e-8
    assert "17k+5" in report


def test_wan_and_ltx_have_different_temporal_grids():
    wan = NODE_CLASS_MAPPINGS["FlashWanFrameGrid"]().execute(frames=82, fps=16)
    ltx = NODE_CLASS_MAPPINGS["FlashLTXFrameGrid"]().execute(frames=98, fps=24)
    assert (wan[0] - 1) % 4 == 0
    assert wan[1] == (wan[0] - 1) // 4 + 1
    assert (ltx[0] - 1) % 8 == 0
    assert ltx[1] == (ltx[0] - 1) // 8 + 1


def test_flux_guidance_node_writes_comfy_conditioning_metadata():
    conditioning = [[torch.ones(1, 4, 8), {"pooled_output": torch.ones(1, 8)}]]
    result = NODE_CLASS_MAPPINGS["FlashFluxGuidance"]().execute(
        conditioning=conditioning, guidance=3.5
    )[0]
    assert result[0][1]["guidance"] == 3.5
    assert "pooled_output" in result[0][1]
    assert "guidance" not in conditioning[0][1]


def test_qwen_image_reference_prep_outputs_expected_pixel_budget():
    image = torch.rand(1, 120, 240, 3)
    result = NODE_CLASS_MAPPINGS["FlashQwenReference1MP"]().execute(image=image)[0]
    assert result.shape[0] == 1
    assert result.shape[-1] == 3
    assert abs(result.shape[1] * result.shape[2] - 1024 * 1024) <= 1024 * 64


def test_flux2_scheduler_is_monotonic_and_ends_at_zero():
    sigmas = NODE_CLASS_MAPPINGS["FlashFlux2ResolutionScheduler"]().execute(
        steps=20, width=1024, height=1024
    )[0]
    assert isinstance(sigmas, torch.Tensor)
    assert sigmas.numel() == 21
    assert bool(torch.all(sigmas[:-1] >= sigmas[1:]))
    assert abs(float(sigmas[-1])) < 1e-6


def test_model_specific_latent_nodes_keep_comfy_metadata():
    latent = {
        "samples": torch.ones(1, 16, 5, 8, 8),
        "noise_mask": torch.ones(1, 1, 5, 1, 1),
        "type": "video",
    }
    result = NODE_CLASS_MAPPINGS["FlashWanLatentNormalize"]().execute(
        samples=latent, target_rms=1.0
    )[0]
    assert result["samples"].shape == latent["samples"].shape
    assert result["noise_mask"] is latent["noise_mask"]
    assert result["type"] == "video"


def test_minimax_h3_audio_video_planner_reports_native_nested_geometry():
    result = NODE_CLASS_MAPPINGS["FlashMiniMaxH3HAVPlanner"]().execute(
        width=1344, height=768, frames=124, fps=24
    )
    assert result[0] == 24  # H3 video latent channels
    assert result[1] == 37  # H3 video temporal latent frames
    assert result[2] == 207  # 124/24 seconds at 40 audio latent steps/sec, rounded
    assert "nested" in result[3].lower()


def test_wan_image_to_video_builds_native_concat_conditioning_and_noise_mask():
    image = torch.rand(1, 64, 64, 3)
    conditioning = [[torch.ones(1, 2, 4), {}]]
    vae = type("FakeVAE", (), {"latent_channels": 16, "spacial_compression_encode": lambda self: 8,
                                "encode": lambda self, pixels: torch.ones(1, 16, max(1, (pixels.shape[0] - 1) // 4 + 1), pixels.shape[1] // 8, pixels.shape[2] // 8)})()
    positive, negative, latent, _passthrough = NODE_CLASS_MAPPINGS[
        "FlashWanImageToVideo"
    ]().execute(
        positive=conditioning, negative=conditioning, vae=vae,
        width=64, height=64, frames=9, batch_size=1, start_image=image
    )
    assert latent["samples"].shape == (1, 16, 3, 8, 8)
    assert "concat_latent_image" in positive[0][1]
    assert "concat_mask" in negative[0][1]
    assert "noise_mask" not in latent


def test_minimax_h3_model_check_reports_wrong_architecture_without_mutating_model():
    report, compatible, _passthrough = NODE_CLASS_MAPPINGS["FlashMiniMaxH3ModelCheck"]().execute(
        model=ModelPatcherStub(WAN22())
    )
    assert compatible is False
    assert "MISMATCH" in report
    assert "wan22" in report.lower()


def test_every_family_has_prompt_and_sampling_nodes():
    families = ("MiniMaxH3", "Wan", "Flux", "Qwen", "Hunyuan", "LTX", "SD", "Cosmos")
    for family in families:
        ids = [node_id for node_id in NODE_CLASS_MAPPINGS if node_id.startswith("Flash" + family)]
        assert any("Prompt" in node_id for node_id in ids)
        assert any("Sampling" in node_id for node_id in ids)
        assert any("Resolution" in node_id or "FrameGrid" in node_id for node_id in ids)



def test_minimax_h3_image_to_video_uses_native_prompt_and_nested_av_contract():
    node = NODE_CLASS_MAPPINGS["FlashMiniMaxH3ImageToVideo"]
    required = node.INPUT_TYPES()["required"]
    assert {"clip", "vae", "prompt", "width", "height", "frames"} <= set(required)
    assert "negative" not in required
    assert node.RETURN_TYPES == ("CONDITIONING", "LATENT", "*")
    assert node.RETURN_NAMES == ("positive", "latent", "universal_output")


def test_flux2_empty_latent_uses_native_128_channel_sixteenth_scale():
    node = NODE_CLASS_MAPPINGS["FlashFluxEmptyLatent"]()
    latent = node.execute(
        width=1024, height=1024, frames=1, batch_size=1,
        model=ModelPatcherStub(Flux2()),
    )[0]
    assert latent["samples"].shape == (1, 128, 64, 64)
    assert latent["type"] == "image"


def test_hunyuan_video_15_empty_latent_uses_32_channels_and_sixteenth_scale():
    node = NODE_CLASS_MAPPINGS["FlashHunyuanEmptyLatent"]()
    latent = node.execute(
        width=128, height=128, frames=5, batch_size=1,
        model=ModelPatcherStub(HunyuanVideo15()),
    )[0]
    assert latent["samples"].shape == (1, 32, 2, 8, 8)
    assert latent["downscale_ratio_spacial"] == 16


def test_qwen_image_21_empty_latent_uses_native_64_channel_grid():
    node = NODE_CLASS_MAPPINGS["FlashQwenEmptyLatent"]()
    latent = node.execute(
        width=1024, height=1024, frames=1, batch_size=1,
        model=ModelPatcherStub(QwenImage21()),
    )[0]
    assert latent["samples"].shape == (1, 64, 64, 64)


def test_sd3_empty_latent_uses_16_channels_at_eightfold_spatial_compression():
    class SD3:
        # Real ComfyUI BaseModel objects expose the model's native latent_format.
        latent_format = NativeLatentFormat(16, 2, 8, 1, "SD3")
    node = NODE_CLASS_MAPPINGS["FlashSDEmptyLatent"]()
    latent = node.execute(
        width=1024, height=1024, frames=1, batch_size=1,
        model=ModelPatcherStub(SD3()),
    )[0]
    assert latent["samples"].shape == (1, 16, 128, 128)


def test_hunyuan15_image_to_video_node_is_distinct_from_hunyuan_video_10():
    node = NODE_CLASS_MAPPINGS["FlashHunyuanVideo15ImageToVideo"]
    required = node.INPUT_TYPES()["required"]
    assert {"positive", "negative", "vae", "image", "width", "height", "frames", "batch_size"} <= set(required)



def test_hunyuan15_image_to_video_builds_native_concat_latent_and_mask():
    image = torch.rand(9, 128, 128, 3)
    conditioning = [[torch.ones(1, 2, 4), {}]]
    vae = type(
        "FakeHunyuan15VAE",
        (),
        {
            "latent_channels": 32,
            "spacial_compression_encode": lambda self: 16,
            "encode": lambda self, pixels: torch.ones(
                1, 32, max(1, (pixels.shape[0] - 1) // 4 + 1),
                pixels.shape[1] // 16, pixels.shape[2] // 16
            ),
        },
    )()
    positive, negative, latent, _passthrough = NODE_CLASS_MAPPINGS[
        "FlashHunyuanVideo15ImageToVideo"
    ]().execute(
        positive=conditioning,
        negative=conditioning,
        vae=vae,
        image=image,
        width=128,
        height=128,
        frames=9,
        batch_size=1,
        model=ModelPatcherStub(HunyuanVideo15()),
    )
    assert latent["samples"].shape == (1, 32, 3, 8, 8)
    assert positive[0][1]["concat_latent_image"].shape == (1, 32, 3, 8, 8)
    assert negative[0][1]["concat_mask"].shape == (1, 1, 3, 8, 8)



def test_wan_fun_control_uses_connected_vae_without_model_variable_errors():
    conditioning = [[torch.ones(1, 2, 4), {}]]
    start = torch.rand(1, 64, 64, 3)
    control = torch.rand(9, 64, 64, 3)
    vae = type(
        "FakeWanVAE",
        (),
        {
            "latent_channels": 16,
            "spacial_compression_encode": lambda self: 8,
            "encode": lambda self, pixels: torch.ones(
                1, 16, max(1, (pixels.shape[0] - 1) // 4 + 1),
                pixels.shape[1] // 8, pixels.shape[2] // 8
            ),
        },
    )()
    positive, negative, latent, _passthrough = NODE_CLASS_MAPPINGS["FlashWanFunControl"]().execute(
        positive=conditioning,
        negative=conditioning,
        vae=vae,
        width=64,
        height=64,
        frames=9,
        batch_size=1,
        start_image=start,
        control_video=control,
    )
    assert latent["samples"].shape == (1, 16, 3, 8, 8)
    assert positive[0][1]["concat_latent_image"].shape[1] == 32
    assert "concat_latent_image" in negative[0][1]


def test_ltx_image_to_video_uses_ltx_temporal_grid_and_noise_mask():
    conditioning = [[torch.ones(1, 2, 4), {}]]
    image = torch.rand(9, 64, 64, 3)
    vae = type(
        "FakeLTXVAE",
        (),
        {
            "latent_channels": 128,
            "spacial_compression_encode": lambda self: 32,
            "encode": lambda self, pixels: torch.ones(
                1, 128, max(1, (pixels.shape[0] - 1) // 8 + 1),
                pixels.shape[1] // 32, pixels.shape[2] // 32
            ),
        },
    )()
    positive, negative, latent, _passthrough = NODE_CLASS_MAPPINGS["FlashLTXImageToVideo"]().execute(
        positive=conditioning,
        negative=conditioning,
        vae=vae,
        width=64,
        height=64,
        frames=9,
        batch_size=1,
        start_image=image,
    )
    assert latent["samples"].shape == (1, 128, 2, 2, 2)
    assert latent["noise_mask"].shape == (1, 1, 2, 1, 1)
    assert torch.all(latent["noise_mask"] == 0)
    assert positive[0][0] is conditioning[0][0]
    assert negative[0][0] is conditioning[0][0]



def test_each_family_sets_its_native_canvas_temporal_grid_and_fps_defaults():
    expected = {
        "FlashMiniMaxH3FrameGrid": (124, 24.0, 17),
        "FlashWanFrameGrid": (81, 16.0, 4),
        "FlashLTXFrameGrid": (97, 24.0, 8),
        "FlashHunyuanFrameGrid": (129, 24.0, 4),
        "FlashCosmosFrameGrid": (121, 24.0, 1),
    }
    for node_id, (frames, fps, step) in expected.items():
        required = NODE_CLASS_MAPPINGS[node_id].INPUT_TYPES()["required"]
        assert required["frames"][1]["default"] == frames
        assert required["frames"][1]["step"] == step
        assert required["fps"][1]["default"] == fps

    wan_empty = NODE_CLASS_MAPPINGS["FlashWanEmptyLatent"].INPUT_TYPES()["required"]
    assert wan_empty["width"][1]["default"] == 832
    assert wan_empty["height"][1]["default"] == 480


def test_minimax_h3_image_empty_latent_is_single_frame_video_not_nested_av():
    latent = NODE_CLASS_MAPPINGS["FlashMiniMaxH3EmptyLatent"]().execute(
        width=128, height=128, frames=1, batch_size=1,
        model=ModelPatcherStub(MiniMaxH3Image()),
    )[0]
    assert isinstance(latent["samples"], torch.Tensor)
    assert latent["samples"].shape == (1, 24, 1, 8, 8)
    assert latent["type"] == "video"
    assert latent["downscale_ratio_spacial"] == 16


def test_minimax_h3_image_is_rejected_by_video_only_conditioning_nodes():
    with pytest.raises(ValueError, match="image-only"):
        NODE_CLASS_MAPPINGS["FlashMiniMaxH3ImageToVideo"]().execute(
            model=ModelPatcherStub(MiniMaxH3Image())
        )


def test_qwen_image_v1_empty_latent_uses_native_16_channel_eightfold_grid():
    latent = NODE_CLASS_MAPPINGS["FlashQwenEmptyLatent"]().execute(
        width=1024, height=1024, frames=1, batch_size=1,
        model=ModelPatcherStub(QwenImage()),
    )[0]
    assert latent["samples"].shape == (1, 16, 128, 128)
    assert latent["type"] == "image"


def test_hunyuan_image_21_empty_latent_uses_native_64_channel_32x_grid():
    latent = NODE_CLASS_MAPPINGS["FlashHunyuanEmptyLatent"]().execute(
        width=1024, height=1024, frames=1, batch_size=1,
        model=ModelPatcherStub(HunyuanImage21()),
    )[0]
    assert latent["samples"].shape == (1, 64, 32, 32)
    assert latent["type"] == "image"
    assert latent["downscale_ratio_spacial"] == 32


def test_hunyuan_image_21_is_rejected_by_video_only_conditioning_nodes():
    with pytest.raises(ValueError, match="image-only"):
        NODE_CLASS_MAPPINGS["FlashHunyuanVideo15ImageToVideo"]().execute(
            model=ModelPatcherStub(HunyuanImage21())
        )


def test_wan22_empty_latent_uses_native_48_channel_sixteenth_scale():
    latent = NODE_CLASS_MAPPINGS["FlashWanEmptyLatent"]().execute(
        width=128, height=128, frames=5, batch_size=1,
        model=ModelPatcherStub(WAN22()),
    )[0]
    assert latent["samples"].shape == (1, 48, 2, 8, 8)
    assert latent["downscale_ratio_spacial"] == 16



def test_model_input_is_only_exposed_by_operations_that_use_or_validate_it():
    music_inputs = NODE_CLASS_MAPPINGS["FlashMiniMaxH3Music3AudioPlanner"].INPUT_TYPES()
    assert "model" not in music_inputs["required"]
    assert "model" not in music_inputs.get("optional", {})

    prompt_inputs = NODE_CLASS_MAPPINGS["FlashWanPromptStyler"].INPUT_TYPES()
    assert "model" not in prompt_inputs["required"]
    assert "model" not in prompt_inputs.get("optional", {})

    latent_inputs = NODE_CLASS_MAPPINGS["FlashWanEmptyLatent"].INPUT_TYPES()
    assert "model" in latent_inputs.get("optional", {})

    video_inputs = NODE_CLASS_MAPPINGS["FlashHunyuanVideo15ImageToVideo"].INPUT_TYPES()
    assert "model" in video_inputs.get("optional", {})

    for node_id in (
        "FlashMiniMaxH3HAVPlanner",
        "FlashMiniMaxH3KeyframeTimeline",
        "FlashMiniMaxH3ActivationChunkPlanner",
        "FlashCosmosPredict2FrameGrid",
        "FlashCosmosMochiFrameGrid",
        "FlashCosmosCogVideoXFrameGrid",
    ):
        inputs = NODE_CLASS_MAPPINGS[node_id].INPUT_TYPES()
        assert "model" not in inputs["required"]
        assert "model" not in inputs.get("optional", {})

    assert "model" in NODE_CLASS_MAPPINGS["FlashMiniMaxH3ModelProfile"].INPUT_TYPES()["required"]



def test_native_latent_format_metadata_drives_new_2d_image_model_empty_latents():
    model = NativeLatentPatcher(
        NativeImageModel(),
        ModelConfigStub(),
        NativeLatentFormat(128, 2, 16, 1, "Flux2"),
    )
    latent = NODE_CLASS_MAPPINGS["FlashFluxEmptyLatent"]().execute(
        width=1024, height=1024, frames=1, batch_size=1, model=model,
    )[0]
    assert latent["samples"].shape == (1, 128, 64, 64)
    assert latent["type"] == "image"
    assert latent["downscale_ratio_spacial"] == 16


def test_native_latent_format_metadata_drives_new_3d_video_model_empty_latents():
    model = NativeLatentPatcher(
        NativeVideoModel(),
        ModelConfigStub(),
        NativeLatentFormat(48, 3, 16, 4, "Wan22"),
    )
    latent = NODE_CLASS_MAPPINGS["FlashWanEmptyLatent"]().execute(
        width=128, height=128, frames=5, batch_size=1, model=model,
    )[0]
    assert latent["samples"].shape == (1, 48, 2, 8, 8)
    assert latent["type"] == "video"
    assert latent["downscale_ratio_spacial"] == 16


def test_native_audio_or_nested_av_latents_are_not_accepted_by_image_video_empty_nodes():
    h3_model = NativeLatentPatcher(
        MiniMaxH3Model(),
        type("MiniMaxH3", (), {})(),
        NativeLatentFormat(24, 3, 16, 4, "MiniMaxH3AV"),
    )
    with pytest.raises(ValueError, match="Expected a Wan"):
        NODE_CLASS_MAPPINGS["FlashWanEmptyLatent"]().execute(
            width=128, height=128, frames=5, batch_size=1, model=h3_model,
        )

    audio_model = NativeLatentPatcher(
        type("AudioDiffusion", (), {})(),
        type("AceMusicFlash", (), {})(),
        NativeLatentFormat(128, 1, 1, 1920, "AceMusicFlash"),
    )
    with pytest.raises(ValueError, match="Expected a Wan"):
        NODE_CLASS_MAPPINGS["FlashWanEmptyLatent"]().execute(
            width=128, height=128, frames=5, batch_size=1, model=audio_model,
        )



class _NativeWanVAE:
    def encode(self, frames):
        count, height, width, _ = frames.shape
        temporal = ((count - 1) // 4) + 1
        return torch.zeros(
            (1, 16, temporal, height // 8, width // 8),
            dtype=frames.dtype,
            device=frames.device,
        )


def test_wan_vace_matches_native_conditioning_contract_and_keeps_legacy_mask():
    node_class = NODE_CLASS_MAPPINGS["FlashWanVACEControl"]
    node = node_class()
    positive = [[torch.zeros((1, 1, 8)), {}]]
    negative = [[torch.zeros((1, 1, 8)), {}]]
    result = getattr(node, node_class.FUNCTION)(
        positive=positive,
        negative=negative,
        vae=_NativeWanVAE(),
        width=128,
        height=128,
        frames=5,
        batch_size=2,
        strength=0.75,
        control_video=torch.rand((5, 128, 128, 3)),
        mask=torch.ones((5, 128, 128)),
        reference_image=torch.rand((1, 128, 128, 3)),
        universal_input="vace-passthrough",
    )

    pos, neg, latent, trim_latent, universal = result
    assert latent["samples"].shape == (2, 16, 3, 16, 16)
    assert latent["type"] == "video"
    assert latent["downscale_ratio_spacial"] == 8
    assert latent["downscale_ratio_temporal"] == 4
    assert trim_latent == 1
    assert universal == "vace-passthrough"

    for conditioning in (pos, neg):
        metadata = conditioning[0][1]
        assert set(("vace_frames", "vace_mask", "vace_strength")) <= set(metadata)
        assert metadata["vace_frames"][0].shape == (1, 32, 3, 16, 16)
        assert metadata["vace_mask"][0].shape == (1, 64, 3, 16, 16)
        assert metadata["vace_strength"] == [0.75]


def test_wan_vace_exposes_current_and_legacy_mask_inputs_and_four_native_outputs():
    node_class = NODE_CLASS_MAPPINGS["FlashWanVACEControl"]
    inputs = node_class.INPUT_TYPES()
    assert "control_masks" in inputs.get("optional", {})
    assert "mask" in inputs.get("optional", {})
    assert node_class.RETURN_TYPES[:4] == (
        "CONDITIONING", "CONDITIONING", "LATENT", "INT"
    )
    assert node_class.RETURN_NAMES[:4] == (
        "positive", "negative", "latent", "trim_latent"
    )



class _NativeWanControlVAE:
    def __init__(self, latent_channels=16, spatial_compression=8):
        self.latent_channels = latent_channels
        self.spatial_compression = spatial_compression

    def spacial_compression_encode(self):
        return self.spatial_compression

    def encode(self, frames):
        count, height, width, _ = frames.shape
        temporal = ((count - 1) // 4) + 1
        value = float(frames.mean())
        return torch.full(
            (
                1,
                self.latent_channels,
                temporal,
                height // self.spatial_compression,
                width // self.spatial_compression,
            ),
            value,
            dtype=frames.dtype,
            device=frames.device,
        )


def test_wan21_fun_control_matches_current_concat_latent_and_clip_vision_contract():
    node_class = NODE_CLASS_MAPPINGS["FlashWanFunControl"]
    result = getattr(node_class(), node_class.FUNCTION)(
        positive=[[torch.zeros((1, 1, 8)), {}]],
        negative=[[torch.zeros((1, 1, 8)), {}]],
        vae=_NativeWanControlVAE(16, 8),
        width=128,
        height=128,
        frames=5,
        batch_size=2,
        start_image=torch.ones((1, 128, 128, 3)),
        control_video=torch.zeros((5, 128, 128, 3)),
        clip_vision_output={"image_embeds": torch.ones((1, 8))},
        model=ModelPatcherStub(type("WAN21", (), {})()),
        universal_input="wan21-passthrough",
    )
    positive, negative, latent, universal = result
    assert latent["samples"].shape == (2, 16, 2, 16, 16)
    assert latent["type"] == "video"
    metadata = positive[0][1]
    concat = metadata["concat_latent_image"]
    assert concat.shape == (2, 32, 2, 16, 16)
    assert not torch.equal(concat[:, :16], concat[:, 16:])
    assert metadata["clip_vision_output"]["image_embeds"].shape == (1, 8)
    assert "concat_latent_image" in negative[0][1]
    assert universal == "wan21-passthrough"


def test_wan22_fun_control_uses_native_mask_index_and_reference_latents():
    node_class = NODE_CLASS_MAPPINGS["FlashWanFunControl"]
    result = getattr(node_class(), node_class.FUNCTION)(
        positive=[
            [torch.zeros((1, 1, 8)), {}],
            [torch.ones((1, 1, 8)), {"reference_latents": [torch.full((1, 48, 1, 8, 8), 0.1)]}],
        ],
        negative=[
            [torch.zeros((1, 1, 8)), {}],
            [torch.ones((1, 1, 8)), {"reference_latents": [torch.full((1, 48, 1, 8, 8), 0.2)]}],
        ],
        vae=_NativeWanControlVAE(48, 16),
        width=128,
        height=128,
        frames=5,
        batch_size=1,
        start_image=torch.ones((1, 128, 128, 3)),
        control_video=torch.zeros((5, 128, 128, 3)),
        ref_image=torch.full((1, 128, 128, 3), 0.25),
        model=ModelPatcherStub(WAN22()),
        universal_input="wan22-passthrough",
    )
    positive, negative, latent, universal = result
    assert latent["samples"].shape == (1, 48, 2, 8, 8)
    metadata = positive[0][1]
    assert metadata["concat_latent_image"].shape == (1, 96, 2, 8, 8)
    assert metadata["concat_mask"].shape == (1, 4, 2, 8, 8)
    assert metadata["concat_mask_index"] == 48
    assert len(metadata["reference_latents"]) == 1
    assert metadata["reference_latents"][0].shape == (1, 48, 1, 8, 8)
    assert len(positive[1][1]["reference_latents"]) == 2
    assert torch.all(positive[1][1]["reference_latents"][0] == 0.1)
    assert torch.all(positive[1][1]["reference_latents"][1] == metadata["reference_latents"][0])
    assert len(negative[1][1]["reference_latents"]) == 2
    assert torch.all(negative[1][1]["reference_latents"][0] == 0.2)
    assert "concat_mask" in negative[0][1]
    assert universal == "wan22-passthrough"



def test_wan_fun_control_declares_variant_model_and_current_native_optional_inputs():
    node_class = NODE_CLASS_MAPPINGS["FlashWanFunControl"]
    inputs = node_class.INPUT_TYPES()
    optional = inputs.get("optional", {})
    assert "model" in optional
    assert "clip_vision_output" in optional
    assert "ref_image" in optional
    assert "start_image" in optional
    assert "control_video" in optional
