import sys
import types

import pytest
import torch

import advanced_nodes


def memory_plan(**kwargs):
    return {
        "name": "Test GPU",
        "device": "cuda:0",
        "vendor": "NVIDIA",
        "tile_size": 256,
        "tile_overlap": 32,
        "tile_batch": 1,
        "video_window_frames": 4,
        "report": "fake memory plan",
    }


class FakeModel:
    def model_size(self):
        return 1024 * 1024


class FakeVAE:
    def __init__(self):
        self.encode_calls = 0
        self.decode_calls = 0
        self.encode_tile_args = []
        self.decode_tile_args = []

    def spacial_compression_encode(self):
        return 8

    def spacial_compression_decode(self):
        return 8

    def encode(self, image):
        self.encode_calls += 1
        return image.permute(0, 3, 1, 2)

    def decode(self, latent):
        self.decode_calls += 1
        return latent.permute(0, 2, 3, 1)

    def encode_tiled(self, image, **kwargs):
        self.encode_tile_args.append(kwargs)
        return self.encode(image)

    def decode_tiled(self, latent, **kwargs):
        self.decode_tile_args.append(kwargs)
        return self.decode(latent)


def fake_nodes_module(calls):
    module = types.ModuleType("nodes")

    def common_ksampler(model, seed, steps, cfg, sampler, scheduler, positive, negative, latent, denoise=1.0):
        calls.append((seed, latent["samples"].shape))
        return ({"samples": latent["samples"] + 0.1},)

    module.common_ksampler = common_ksampler
    return module


def test_unwrap_ksampler_accepts_comfyui_tuple_contract():
    latent = {"samples": torch.ones(1, 4, 8, 8)}
    assert advanced_nodes._unwrap_ksampler_result((latent,)) is latent


def test_comfy_image_model_inference_preserves_native_batch_and_seed(monkeypatch):
    calls = []
    monkeypatch.setitem(sys.modules, "nodes", fake_nodes_module(calls))
    monkeypatch.setattr(advanced_nodes, "plan_vram_budget", memory_plan)
    image = torch.zeros(2, 16, 20, 3)
    vae = FakeVAE()
    positive = ["positive"]
    negative = ["negative"]

    result, report = advanced_nodes._comfy_image_inference(
        image, FakeModel(), vae, positive, negative,
        seed=17, steps=4, cfg=3.0, sampler_name="euler", scheduler="normal",
        denoise=0.3, vae_tiling="Disabled",
    )
    assert result.shape == image.shape
    assert torch.allclose(result, image + 0.1)
    assert calls == [(17, (2, 3, 16, 20))]
    assert "fake memory plan" in report
    assert vae.encode_calls == 1 and vae.decode_calls == 1


def test_comfy_image_model_inference_uses_correct_tiled_vae_units(monkeypatch):
    calls = []
    monkeypatch.setitem(sys.modules, "nodes", fake_nodes_module(calls))
    monkeypatch.setattr(advanced_nodes, "plan_vram_budget", memory_plan)
    image = torch.zeros(1, 32, 48, 3)
    vae = FakeVAE()

    result, report = advanced_nodes._comfy_image_inference(
        image, FakeModel(), vae, ["positive"], ["negative"],
        seed=1, steps=2, cfg=1.0, sampler_name="euler", scheduler="normal",
        denoise=0.2, vae_tiling="Enabled",
    )
    assert result.shape == image.shape
    assert vae.encode_tile_args == [{"tile_x": 256, "tile_y": 256, "overlap": 64}]
    assert vae.decode_tile_args == [{"tile_x": 32, "tile_y": 32, "overlap": 8}]
    assert "VAE tiling=enabled" in report


def test_auto_backend_falls_back_to_real_comfy_model(monkeypatch):
    image = torch.rand(1, 16, 20, 3)
    calls = []
    monkeypatch.setattr(advanced_nodes, "fresh_execution_seed", lambda: 777)
    monkeypatch.setattr(
        advanced_nodes, "inspect_dlss_nr",
        lambda *args, **kwargs: {"ready": False, "report": "RTX 50 / runtime not available"},
    )

    def render_model(*args, **kwargs):
        calls.append(kwargs)
        return image.clone(), "model backend completed"

    monkeypatch.setattr(advanced_nodes, "_comfy_image_inference", render_model)
    monkeypatch.setattr(
        advanced_nodes, "hardware_info",
        lambda: {"name": "AMD Radeon test", "device": "cuda:0", "vendor": "AMD"},
    )
    node = advanced_nodes.FlashNeuralRenderAuto()
    out, report = node.render(
        image, "Auto (DLSS NR if supported)", 10, 4.0, "euler", "normal", 0.3,
        "Disabled", 0, 0.7, 0.8, 1.0, -1.0, False, depth=None, motion_vectors=None,
        model=FakeModel(), vae=FakeVAE(),
        positive=["positive"], negative=["negative"],
    )
    assert torch.equal(out, image)
    assert calls and "ComfyUI diffusion-model fallback" in report
    assert calls[0]["seed"] == 777
    assert "RTX 50 / runtime not available" in report


def test_strict_dlss_node_invokes_runtime_once(monkeypatch):
    image = torch.rand(1, 8, 8, 3)
    calls = []

    def render(*args, **kwargs):
        calls.append(kwargs)
        return image, "actual bridge call"

    monkeypatch.setattr(advanced_nodes, "run_dlss_nr", render)
    out, report = advanced_nodes.FlashDLSSNRRender().render(
        image, 0, 0.5, 0.8, 1.0, -1.0, True, False,
        "0.5-centered normalized",
    )
    assert torch.equal(out, image)
    assert report == "actual bridge call"
    assert len(calls) == 1


def test_video_sampler_preserves_full_sequence_for_generic_model_window_modes(monkeypatch):
    calls = []
    monkeypatch.setitem(sys.modules, "nodes", fake_nodes_module(calls))
    samples = torch.zeros(1, 4, 12, 4, 4)
    monkeypatch.setattr(advanced_nodes, "fresh_execution_seed", lambda: 100)
    node = advanced_nodes.FlashVideoDiffusionSampler()
    result, report = node.sample(
        FakeModel(), ["positive"], ["negative"], {"samples": samples},
        4, 3.0, "euler", "normal", 0.5, "Manual window", 6, 2,
    )
    assert result["samples"].shape == samples.shape
    assert torch.allclose(result["samples"], torch.full_like(samples, 0.1))
    assert calls == [(100, (1, 4, 12, 4, 4))]
    assert "full sequence" in report.lower()
    assert "temporal windowing was bypassed" in report.lower()



def test_auto_vram_manager_exposes_and_returns_visual_token_budget(monkeypatch):
    monkeypatch.setattr(advanced_nodes, "plan_vram_budget", memory_plan)
    node = advanced_nodes.FlashAutoVRAMManager()
    result = node.plan(
        width=1920, height=1080, frames=4, workload="balanced",
        reserve_mb=512, safety_margin=0.2, max_visual_tokens=20000,
        vae_scale=8, latent_patch_size=2, token_policy="Preserve resolution",
    )
    assert len(result) == 11
    assert result[0:4] == (256, 32, 1, 2)
    assert result[5] == 32640
    assert result[6] == 16320
    assert result[7:10] == (1920, 1080, 2)
    assert "visual tokens" in result[4].lower()
    assert "Preserve resolution" in result[10]


def test_auto_vram_manager_declares_token_limiter_widgets():
    required = advanced_nodes.FlashAutoVRAMManager.INPUT_TYPES()["required"]
    assert required["max_visual_tokens"][1]["default"] > 0
    assert required["vae_scale"][1]["default"] == 8
    assert required["latent_patch_size"][1]["default"] == 1
    assert "Preserve frames" in required["token_policy"][0]



def test_video_vae_inference_uses_comfy_temporal_tiling_and_flattens_frames(monkeypatch):
    calls = []
    monkeypatch.setitem(sys.modules, "nodes", fake_nodes_module(calls))
    monkeypatch.setattr(advanced_nodes, "plan_vram_budget", memory_plan)

    class VideoVAE(FakeVAE):
        latent_dim = 3

        def __init__(self):
            super().__init__()
            self.encode_temporal_args = []
            self.decode_temporal_args = []

        def spacial_compression_decode(self):
            return 8

        def temporal_compression_decode(self):
            return 4

        def encode_tiled(self, image, **kwargs):
            self.encode_temporal_args.append(kwargs)
            return torch.zeros(1, 4, 3, 4, 6)

        def encode(self, image):
            raise AssertionError("tiled video encode should be used")

        def decode_tiled(self, latent, **kwargs):
            self.decode_temporal_args.append(kwargs)
            return torch.zeros(1, 3, 32, 48, 3)

        def decode(self, latent):
            raise AssertionError("tiled video decode should be used")

    image = torch.zeros(3, 32, 48, 3)
    vae = VideoVAE()
    result, report = advanced_nodes._comfy_image_inference(
        image, FakeModel(), vae, ["positive"], ["negative"],
        seed=17, steps=4, cfg=3.0, sampler_name="euler", scheduler="normal",
        denoise=0.3, vae_tiling="Enabled",
    )

    assert result.shape == (3, 32, 48, 3)
    assert calls == [(17, (1, 4, 3, 4, 6))]
    assert vae.encode_temporal_args == [{
        "tile_x": 256, "tile_y": 256, "overlap": 64,
        "tile_t": 64, "overlap_t": 8,
    }]
    assert vae.decode_temporal_args == [{
        "tile_x": 32, "tile_y": 32, "overlap": 8,
        "tile_t": 16, "overlap_t": 2,
    }]
    assert "tiled encode=on" in report
    assert "tiled decode=on" in report



def test_comfy_model_render_autogenerates_sampler_seed_without_seed_argument(monkeypatch):
    image = torch.zeros(1, 8, 8, 3)
    calls = []
    monkeypatch.setattr(advanced_nodes, "fresh_execution_seed", lambda: 123456789)

    def fake_inference(*args, **kwargs):
        calls.append(kwargs)
        return image.clone(), "native inference"

    monkeypatch.setattr(advanced_nodes, "_comfy_image_inference", fake_inference)
    monkeypatch.setattr(
        advanced_nodes, "hardware_info",
        lambda: {"name": "test device", "device": "cpu", "vendor": "CPU"},
    )
    result, report = advanced_nodes.FlashComfyModelRender().render(
        image, FakeModel(), FakeVAE(), ["positive"], ["negative"],
        4, 3.0, "euler", "normal", 0.35, "Disabled",
    )
    assert torch.equal(result, image)
    assert calls[0]["seed"] == 123456789
    assert "automatically generated" in report.lower()



def test_auto_vram_manager_exposes_50_percent_ram_and_vram_overrides(monkeypatch):
    required = advanced_nodes.FlashAutoVRAMManager.INPUT_TYPES()["required"]
    assert required["apply_memory_caps"][0] == "BOOLEAN"
    assert required["apply_memory_caps"][1]["default"] is True
    assert required["ram_limit_percent"][1]["default"] == 50
    assert required["vram_limit_percent"][1]["default"] == 50

    calls = []
    def plan(**kwargs):
        calls.append(kwargs)
        return {
            "tile_size": 256, "tile_overlap": 32, "tile_batch": 1,
            "video_window_frames": 4, "report": "memory plan",
        }
    monkeypatch.setattr(advanced_nodes, "plan_vram_budget", plan)
    monkeypatch.setattr(advanced_nodes, "plan_visual_token_budget",
        lambda **kwargs: {
            "recommended_frames": 1, "estimated_tokens": 64,
            "recommended_tokens": 64, "recommended_width": 64,
            "recommended_height": 64, "report": "token plan",
        })
    result = advanced_nodes.FlashAutoVRAMManager().plan(
        width=64, height=64, frames=1, workload="balanced", reserve_mb=512,
        safety_margin=0.2, apply_memory_caps=True,
        ram_limit_percent=50, vram_limit_percent=50,
        max_visual_tokens=0, vae_scale=8, latent_patch_size=1,
        token_policy="Preserve resolution",
    )
    assert calls[0]["apply_memory_caps"] is True
    assert calls[0]["ram_limit_percent"] == 50
    assert calls[0]["vram_limit_percent"] == 50
    assert len(result) == 11



def test_auto_vram_manager_passes_50_percent_ram_and_vram_defaults(monkeypatch):
    required = advanced_nodes.FlashAutoVRAMManager.INPUT_TYPES()["required"]
    assert required["ram_limit_percent"][1]["default"] == 50
    assert required["vram_limit_percent"][1]["default"] == 50

    calls = []
    def plan(**kwargs):
        calls.append(kwargs)
        return {
            "tile_size": 256, "tile_overlap": 32, "tile_batch": 1,
            "video_window_frames": 4, "report": "memory plan",
        }
    monkeypatch.setattr(advanced_nodes, "plan_vram_budget", plan)
    monkeypatch.setattr(advanced_nodes, "plan_visual_token_budget",
        lambda **kwargs: {
            "recommended_frames": 1, "estimated_tokens": 64,
            "recommended_tokens": 64, "recommended_width": 64,
            "recommended_height": 64, "report": "token plan",
        })
    result = advanced_nodes.FlashAutoVRAMManager().plan(
        width=64, height=64, frames=1, workload="balanced", reserve_mb=512,
        safety_margin=0.2, apply_memory_caps=True,
        ram_limit_percent=50, vram_limit_percent=50,
        max_visual_tokens=0, vae_scale=8, latent_patch_size=1,
        token_policy="Preserve resolution",
    )
    assert calls[0]["ram_limit_percent"] == 50
    assert calls[0]["vram_limit_percent"] == 50


def test_chunk_size_tuner_exposes_composable_integer_outputs(monkeypatch):
    required = advanced_nodes.FlashChunkSizeTuner.INPUT_TYPES()["required"]
    assert required["apply_memory_caps"][1]["default"] is True
    assert required["ram_limit_percent"][1]["default"] == 50
    assert required["vram_limit_percent"][1]["default"] == 50
    assert advanced_nodes.FlashChunkSizeTuner.RETURN_TYPES == (
        "INT", "INT", "INT", "INT", "INT", "STRING"
    )

    calls = []
    def plan(**kwargs):
        calls.append(kwargs)
        return {
            "chunk_size": 4, "chunk_overlap": 1, "chunk_count": 7,
            "usable_bytes": 1024**3, "usable_memory_mb": 1024,
            "estimated_chunk_memory_mb": 1024,
            "recommended_frames": 4, "safe_budget_available": True,
            "report": "planner",
        }
    monkeypatch.setattr(advanced_nodes, "plan_chunk_size", plan)
    outputs = advanced_nodes.FlashChunkSizeTuner().tune(
        width=1920, height=1080, frames=24, workload="balanced",
        reserve_mb=512, safety_margin=0.2, apply_memory_caps=True,
        ram_limit_percent=50, vram_limit_percent=50,
        estimated_mb_per_frame=256, preferred_chunk_size=16,
        maximum_chunk_size=16, overlap_percent=25,
    )
    assert calls[0]["vram_limit_percent"] == 50
    assert outputs[:5] == (4, 1, 7, 1024, 1024)



def test_chunk_size_tuner_forwards_payload_and_reports_plan(monkeypatch):
    payload = {"samples": torch.zeros(8, 4, 16, 16)}
    calls = []

    def fake_plan(**kwargs):
        calls.append(kwargs)
        return {
            "chunk_size": 3,
            "chunk_count": 3,
            "estimated_chunk_bytes": 3 * 4 * 16 * 16 * 4 * 4,
            "usable_bytes": 2 * 1024**3,
            "chunk_memory_budget_bytes": 1600 * 1024**2,
            "report": "safe chunk plan",
        }

    monkeypatch.setattr(advanced_nodes, "plan_chunk_size", fake_plan)
    node = advanced_nodes.FlashChunkSizeTuner()
    output, chunk_size, chunk_count, chunk_mb, report = node.tune(
        payload, 0, 0.0, 4.0, 1, 64, 0.8, 1536, 0.2, True, 50, 50,
    )
    assert output is payload
    assert chunk_size == 3
    assert chunk_count == 3
    assert chunk_mb == 1
    assert "safe chunk plan" in report
    assert calls[0]["item_count"] == 8
    assert calls[0]["estimated_item_bytes"] == 4 * 16 * 16 * 4 * 4
    assert calls[0]["ram_limit_percent"] == 50
    assert calls[0]["vram_limit_percent"] == 50


def test_chunk_size_tuner_accepts_an_explicit_estimate_for_opaque_values(monkeypatch):
    payload = object()
    captured = {}

    def fake_plan(**kwargs):
        captured.update(kwargs)
        return {
            "chunk_size": 2, "chunk_count": 4,
            "estimated_chunk_bytes": 128 * 1024**2,
            "usable_bytes": 512 * 1024**2,
            "chunk_memory_budget_bytes": 400 * 1024**2,
            "report": "opaque estimate",
        }

    monkeypatch.setattr(advanced_nodes, "plan_chunk_size", fake_plan)
    output = advanced_nodes.FlashChunkSizeTuner().tune(
        payload, 8, 64.0, 2.0, 1, 8, 0.8, 512, 0.1, True, 50, 50,
    )
    assert output[0] is payload
    assert output[1:3] == (2, 4)
    assert captured["item_count"] == 8
    assert captured["estimated_item_bytes"] == 64 * 1024**2 * 2.0
