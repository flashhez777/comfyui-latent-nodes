from __future__ import annotations

import sys
import types

import pytest
import torch

import comfy_compat


def install_nodes_module(monkeypatch, **attributes):
    module = types.ModuleType("nodes")
    for name, value in attributes.items():
        setattr(module, name, value)
    monkeypatch.setitem(sys.modules, "nodes", module)
    return module


def test_common_sampler_adapts_optional_parameters(monkeypatch):
    calls = []

    def common_ksampler(
        model, seed, steps, cfg, sampler_name, scheduler, positive, negative, latent,
        denoise=1.0,
    ):
        calls.append((model, seed, steps, cfg, sampler_name, scheduler, positive, negative, latent, denoise))
        return (latent,)

    install_nodes_module(monkeypatch, common_ksampler=common_ksampler)
    latent = {"samples": torch.ones(1, 4, 8, 8)}

    result = comfy_compat.run_common_ksampler(
        "model", 7, 20, 6.0, "euler", "normal", "positive", "negative", latent,
        denoise=0.4, disable_noise=True, last_step=10,
    )

    assert result == (latent,)
    assert calls == [("model", 7, 20, 6.0, "euler", "normal", "positive", "negative", latent, 0.4)]


def test_common_sampler_reports_missing_api(monkeypatch):
    install_nodes_module(monkeypatch)

    with pytest.raises(comfy_compat.ComfyUICompatibilityError, match="common_ksampler"):
        comfy_compat.run_common_ksampler(
            "model", 1, 20, 5.0, "euler", "normal", [], [], {"samples": torch.zeros(1, 4, 8, 8)}
        )


def test_controlnet_adapts_to_versions_without_optional_vae(monkeypatch):
    calls = []

    class ControlNetApplyAdvanced:
        def apply_controlnet(
            self, positive, negative, control_net, image, strength, start_percent, end_percent
        ):
            calls.append((positive, negative, control_net, image, strength, start_percent, end_percent))
            return positive, negative

    install_nodes_module(monkeypatch, ControlNetApplyAdvanced=ControlNetApplyAdvanced)
    image = torch.zeros(1, 8, 8, 3)

    result = comfy_compat.apply_controlnet(
        "positive", "negative", "control", image, 1.0, 0.0, 1.0, vae=object(), extra_concat=[]
    )

    assert result == ("positive", "negative")
    assert calls[0][2:4] == ("control", image)


def test_tiled_vae_drops_unsupported_temporal_arguments():
    class VAE:
        def encode(self, image):
            return image + 1

        def encode_tiled(self, image, tile_x=512, tile_y=512, overlap=64):
            return image + tile_x + tile_y + overlap

    image = torch.zeros(1, 8, 8, 3)
    result, tiled = comfy_compat.encode_vae(
        VAE(), image, tiled=True, tile_x=128, tile_y=128, overlap=16,
        tile_t=8, overlap_t=2,
    )

    assert tiled is True
    assert torch.equal(result, image + 272)


def test_tiled_vae_supports_legacy_single_tile_size_signature():
    class VAE:
        def encode(self, image):
            return image - 1

        def encode_tiled(self, image, tile_size=512, overlap=64):
            return image + tile_size + overlap

    image = torch.zeros(1, 8, 8, 3)
    result, tiled = comfy_compat.encode_vae(
        VAE(), image, tiled=True, tile_x=128, tile_y=128, overlap=16
    )

    assert tiled is True
    assert torch.equal(result, image + 144)


def test_tiled_vae_falls_back_when_required_tile_arguments_are_unavailable():
    class VAE:
        def __init__(self):
            self.tiled_calls = 0

        def encode(self, image):
            return image + 2

        def encode_tiled(self, image, tile_mode):
            self.tiled_calls += 1
            return image + 100

    vae = VAE()
    image = torch.zeros(1, 8, 8, 3)
    result, tiled = comfy_compat.encode_vae(vae, image, tiled=True)

    assert tiled is False
    assert vae.tiled_calls == 0
    assert torch.equal(result, image + 2)


def test_tiled_vae_uses_regular_method_when_tiling_disabled():
    class VAE:
        def encode(self, image):
            return image + 3

        def encode_tiled(self, image, tile_x=512, tile_y=512):
            raise AssertionError("tiled method must not be used")

    image = torch.zeros(1, 8, 8, 3)
    result, tiled = comfy_compat.encode_vae(VAE(), image, tiled=False)

    assert tiled is False
    assert torch.equal(result, image + 3)


def test_progress_bar_has_noop_fallback(monkeypatch):
    monkeypatch.delitem(sys.modules, "comfy.utils", raising=False)
    monkeypatch.delitem(sys.modules, "comfy", raising=False)

    bar = comfy_compat.create_progress_bar(100)
    bar.update_absolute(45)

    assert bar.current == 45


def test_vae_spatial_compression_supports_historical_and_correct_spellings():
    class HistoricalVAE:
        def spacial_compression_decode(self):
            return 8

    class CorrectedVAE:
        def spatial_compression_decode(self):
            return 16

    assert comfy_compat.vae_spatial_compression(HistoricalVAE()) == 8
    assert comfy_compat.vae_spatial_compression(CorrectedVAE()) == 16
    assert comfy_compat.vae_spatial_compression(object(), default=4) == 4


def test_comfy_memory_query_adapts_older_signatures(monkeypatch):
    comfy_package = types.ModuleType("comfy")
    comfy_package.__path__ = []
    memory = types.ModuleType("comfy.model_management")
    memory.get_free_memory = lambda device: (512, 128)
    memory.get_total_memory = lambda device: (1024, 256)
    comfy_package.model_management = memory
    monkeypatch.setitem(sys.modules, "comfy", comfy_package)
    monkeypatch.setitem(sys.modules, "comfy.model_management", memory)

    assert comfy_compat.query_comfy_memory("cuda:0") == ((512, 128), (1024, 256))


def test_decode_tiled_vae_uses_legacy_tile_size_signature():
    class VAE:
        def decode(self, samples):
            return samples - 2

        def decode_tiled(self, samples, tile_size=64, overlap=16):
            return samples + tile_size + overlap

    latent = torch.zeros(1, 4, 8, 8)
    result, tiled = comfy_compat.decode_vae(
        VAE(), latent, tiled=True, tile_x=32, tile_y=32, overlap=8,
        tile_t=4, overlap_t=1,
    )

    assert tiled is True
    assert torch.equal(result, latent + 40)


def test_progress_adapter_uses_incremental_api_when_absolute_update_is_missing(monkeypatch):
    class IncrementalBar:
        def __init__(self, total):
            self.total = total
            self.updates = []

        def update(self, amount=1):
            self.updates.append(amount)

    comfy_package = types.ModuleType("comfy")
    comfy_package.__path__ = []
    utils = types.ModuleType("comfy.utils")
    utils.ProgressBar = IncrementalBar
    comfy_package.utils = utils
    monkeypatch.setitem(sys.modules, "comfy", comfy_package)
    monkeypatch.setitem(sys.modules, "comfy.utils", utils)

    bar = comfy_compat.create_progress_bar(100)
    bar.update_absolute(45)
    bar.update_absolute(70)
    bar.update(5)

    assert bar.current == 75
    assert bar._progress_bar.updates == [45, 25, 5]


def test_registered_ksampler_fallback_when_common_helper_is_missing(monkeypatch):
    calls = []

    class KSampler:
        @classmethod
        def INPUT_TYPES(cls):
            return {"required": {
                "sampler_name": (["euler", "heun"],),
                "scheduler": (["normal", "simple"],),
            }}

        def sample(
            self, model, seed, steps, cfg, sampler_name, scheduler,
            positive, negative, latent, denoise=1.0,
        ):
            calls.append((model, seed, sampler_name, scheduler, latent, denoise))
            return (latent,)

    install_nodes_module(monkeypatch, NODE_CLASS_MAPPINGS={"KSampler": KSampler})
    latent = {"samples": torch.ones(1, 4, 8, 8)}
    result = comfy_compat.run_common_ksampler(
        "model", 9, 12, 4.5, "heun", "simple", "pos", "neg", latent, denoise=0.25,
        disable_noise=True,
    )

    assert result == (latent,)
    assert calls == [("model", 9, "heun", "simple", latent, 0.25)]


def test_sampler_options_fall_back_to_registered_ksampler_combos(monkeypatch):
    class KSampler:
        @classmethod
        def INPUT_TYPES(cls):
            return {"required": {
                "sampler_name": (["euler", "heun"],),
                "scheduler": (["normal", "simple"],),
            }}

    install_nodes_module(monkeypatch, NODE_CLASS_MAPPINGS={"KSampler": KSampler})
    assert comfy_compat.sampler_options() == (["euler", "heun"], ["normal", "simple"])



def test_temporal_vae_compression_reads_positive_decode_ratio():
    class VideoVAE:
        def temporal_compression_decode(self):
            return 4

    class InvalidVideoVAE:
        def temporal_compression_decode(self):
            return 0

    assert comfy_compat.vae_temporal_compression_decode(VideoVAE()) == 4
    assert comfy_compat.vae_temporal_compression_decode(InvalidVideoVAE()) is None
    assert comfy_compat.vae_temporal_compression_decode(object()) is None
