import pytest

import hardware_ops


def fake_device_info(vendor="NVIDIA", backend="cuda", free=8 * 1024**3, total=12 * 1024**3):
    return {
        "device": f"{backend}:0" if backend != "cpu" else "cpu",
        "name": f"{vendor} Test GPU" if vendor != "CPU" else "CPU",
        "backend": backend,
        "vendor": vendor,
        "free_bytes": free,
        "total_bytes": total,
        "memory_source": "test fixture",
        "ram_available_bytes": 24 * 1024**3,
        "ram_total_bytes": 32 * 1024**3,
        "ram_source": "test system RAM fixture",
        "is_nvidia_rtx50": vendor == "NVIDIA",
        "system": "TestOS",
        "python_bits": 64,
    }


@pytest.mark.parametrize("vendor,backend", [
    ("NVIDIA", "cuda"), ("AMD", "cuda"), ("CPU", "cpu")
])
def test_vram_plan_returns_safe_workload_recommendations_for_supported_backends(monkeypatch, vendor, backend):
    monkeypatch.setattr(hardware_ops, "hardware_info", lambda: fake_device_info(vendor, backend))
    result = hardware_ops.plan_vram_budget(
        width=1920, height=1080, frames=24, workload="balanced", reserve_mb=512
    )
    assert result["tile_size"] >= 64
    assert result["tile_overlap"] >= 0
    assert result["tile_batch"] >= 1
    assert result["video_window_frames"] >= 1
    assert result["usable_bytes"] >= 0
    assert "Memory source" in result["report"]
    assert vendor in result["report"]


def test_vram_plan_uses_conservative_cpu_settings(monkeypatch):
    monkeypatch.setattr(
        hardware_ops, "hardware_info",
        lambda: fake_device_info("CPU", "cpu", free=16 * 1024**3, total=32 * 1024**3),
    )
    result = hardware_ops.plan_vram_budget(width=3840, height=2160, frames=90)
    assert result["tile_size"] == 256
    assert result["tile_batch"] == 1
    assert result["video_window_frames"] == 1


@pytest.mark.parametrize("kwargs", [
    {"width": 0, "height": 10, "frames": 1},
    {"width": 10, "height": 0, "frames": 1},
    {"width": 10, "height": 10, "frames": 0},
    {"width": 10, "height": 10, "frames": 1, "reserve_mb": -1},
    {"width": 10, "height": 10, "frames": 1, "safety_margin": 0.9},
    {"width": 10, "height": 10, "frames": 1, "workload": "wild"},
])
def test_vram_planner_rejects_invalid_requests(kwargs):
    with pytest.raises(ValueError):
        hardware_ops.plan_vram_budget(**kwargs)


def test_comfy_memory_api_uses_total_free_not_allocator_only_free(monkeypatch):
    import sys
    import types

    comfy_package = types.ModuleType("comfy")
    comfy_package.__path__ = []
    mm = types.ModuleType("comfy.model_management")
    mm.get_torch_device = lambda: "cuda:0"
    mm.get_torch_device_name = lambda device: "NVIDIA GeForce RTX 5090"
    mm.get_free_memory = lambda device, torch_free_too=False: (
        10 * 1024**3, 128 * 1024**2
    )
    mm.get_total_memory = lambda device, torch_total_too=False: (
        24 * 1024**3, 512 * 1024**2
    )
    comfy_package.model_management = mm
    monkeypatch.setitem(sys.modules, "comfy", comfy_package)
    monkeypatch.setitem(sys.modules, "comfy.model_management", mm)

    device, name, free, total, source = hardware_ops._memory_from_comfy()
    assert device == "cuda:0"
    assert "RTX 5090" in name
    assert free == 10 * 1024**3
    assert total == 24 * 1024**3
    assert source == "ComfyUI model_management"


def test_visual_token_budget_caps_frame_count_before_reducing_resolution():
    result = hardware_ops.plan_visual_token_budget(
        width=1920, height=1080, frames=4,
        max_visual_tokens=20000, vae_scale=8, latent_patch_size=2,
        policy="Preserve resolution",
    )
    assert result["estimated_tokens"] == 32640
    assert result["recommended_frames"] == 2
    assert result["recommended_width"] == 1920
    assert result["recommended_height"] == 1080
    assert result["recommended_tokens"] == 16320
    assert result["recommended_tokens"] <= 20000
    assert result["limit_applied"] is True


def test_visual_token_budget_reduces_spatial_grid_when_single_frame_exceeds_limit():
    result = hardware_ops.plan_visual_token_budget(
        width=4096, height=4096, frames=1,
        max_visual_tokens=4096, vae_scale=8, latent_patch_size=2,
        policy="Preserve resolution",
    )
    assert result["recommended_frames"] == 1
    assert result["recommended_width"] < 4096
    assert result["recommended_height"] < 4096
    assert result["recommended_tokens"] <= 4096
    assert result["recommended_tokens"] >= 1


def test_visual_token_budget_preserves_frames_by_downscaling_spatial_grid():
    result = hardware_ops.plan_visual_token_budget(
        width=1920, height=1080, frames=4,
        max_visual_tokens=20000, vae_scale=8, latent_patch_size=2,
        policy="Preserve frames",
    )
    assert result["recommended_frames"] == 4
    assert result["recommended_width"] < 1920
    assert result["recommended_height"] < 1080
    assert result["recommended_tokens"] <= 20000
    assert result["recommended_tokens"] >= 4


def test_visual_token_budget_zero_disables_limiter_without_changing_request():
    result = hardware_ops.plan_visual_token_budget(
        width=1920, height=1080, frames=4,
        max_visual_tokens=0, vae_scale=8, latent_patch_size=2,
    )
    assert result["limit_applied"] is False
    assert result["recommended_width"] == 1920
    assert result["recommended_height"] == 1080
    assert result["recommended_frames"] == 4
    assert result["recommended_tokens"] == result["estimated_tokens"]


@pytest.mark.parametrize("kwargs", [
    {"width": 0, "height": 10, "frames": 1},
    {"width": 10, "height": 0, "frames": 1},
    {"width": 10, "height": 10, "frames": 0},
    {"width": 10, "height": 10, "frames": 1, "max_visual_tokens": -1},
    {"width": 10, "height": 10, "frames": 1, "vae_scale": 0},
    {"width": 10, "height": 10, "frames": 1, "latent_patch_size": 0},
    {"width": 10, "height": 10, "frames": 1, "policy": "Aggressive"},
])
def test_visual_token_budget_rejects_invalid_requests(kwargs):
    with pytest.raises(ValueError):
        hardware_ops.plan_visual_token_budget(**kwargs)


def test_visual_token_budget_caps_frames_when_budget_is_smaller_than_frame_count():
    result = hardware_ops.plan_visual_token_budget(
        width=1024, height=1024, frames=10,
        max_visual_tokens=3, vae_scale=8, latent_patch_size=1,
        policy="Preserve frames",
    )
    assert result["recommended_frames"] == 3
    assert result["recommended_tokens"] == 3
    assert result["recommended_width"] == 8
    assert result["recommended_height"] == 8
    assert result["recommended_tokens"] <= 3


@pytest.mark.parametrize("width,height,frames,limit,vae_scale,patch_size", [
    (1920, 1080, 1, 10000, 8, 1),
    (3840, 2160, 24, 262144, 8, 1),
    (1025, 513, 7, 4096, 8, 2),
    (7680, 4320, 2, 1, 8, 1),
    (512, 512, 32, 32768, 8, 2),
])
@pytest.mark.parametrize("policy", ["Preserve resolution", "Preserve frames"])
def test_visual_token_budget_never_exceeds_a_positive_cap(
    width, height, frames, limit, vae_scale, patch_size, policy
):
    result = hardware_ops.plan_visual_token_budget(
        width=width, height=height, frames=frames,
        max_visual_tokens=limit, vae_scale=vae_scale,
        latent_patch_size=patch_size, policy=policy,
    )
    assert result["recommended_tokens"] <= limit
    assert 1 <= result["recommended_frames"] <= frames
    assert 1 <= result["recommended_width"] <= width
    assert 1 <= result["recommended_height"] <= height


def test_torch_memory_probe_continues_when_cuda_api_raises(monkeypatch):
    import sys
    import types

    class BrokenCuda:
        @staticmethod
        def is_available():
            raise RuntimeError("CUDA runtime is unavailable")

    monkeypatch.setattr(hardware_ops.torch, "cuda", BrokenCuda(), raising=False)
    monkeypatch.setattr(hardware_ops.platform, "processor", lambda: "Test CPU")
    monkeypatch.setitem(
        sys.modules,
        "psutil",
        types.SimpleNamespace(
            virtual_memory=lambda: types.SimpleNamespace(available=4096, total=8192)
        ),
    )
    monkeypatch.setattr(
        hardware_ops.torch,
        "backends",
        types.SimpleNamespace(mps=types.SimpleNamespace(is_available=lambda: False)),
        raising=False,
    )

    device, name, free, total, source = hardware_ops._memory_from_torch()

    assert device == "cpu"
    assert name == "Test CPU"
    assert free == 4096
    assert total == 8192
    assert source == "psutil system RAM"


def test_comfy_memory_api_falls_back_to_torch_when_memory_methods_are_missing(monkeypatch):
    import sys
    import types

    comfy_package = types.ModuleType("comfy")
    comfy_package.__path__ = []
    mm = types.ModuleType("comfy.model_management")
    mm.get_torch_device = lambda: "cuda:0"
    mm.get_torch_device_name = lambda device: "NVIDIA Test GPU"
    comfy_package.model_management = mm
    monkeypatch.setitem(sys.modules, "comfy", comfy_package)
    monkeypatch.setitem(sys.modules, "comfy.model_management", mm)
    fallback = ("cuda:1", "Fallback GPU", 2048, 4096, "torch.cuda")
    monkeypatch.setattr(hardware_ops, "_memory_from_torch", lambda: fallback)

    assert hardware_ops._memory_from_comfy() == fallback



def test_vram_plan_applies_ram_50_and_vram_77_percent_caps(monkeypatch):
    info = fake_device_info(
        "NVIDIA", "cuda", free=8 * 1024**3, total=12 * 1024**3
    )
    info.update({
        "ram_available_bytes": 24 * 1024**3,
        "ram_total_bytes": 32 * 1024**3,
        "ram_source": "test system RAM fixture",
    })
    monkeypatch.setattr(hardware_ops, "hardware_info", lambda: info)
    result = hardware_ops.plan_vram_budget(
        width=1920, height=1080, frames=1, reserve_mb=0, safety_margin=0.0,
        apply_memory_caps=True, ram_limit_percent=50, vram_limit_percent=77,
    )
    assert result["ram_cap_bytes"] == 16 * 1024**3
    assert result["ram_headroom_bytes"] == 8 * 1024**3
    assert result["vram_cap_bytes"] == int(12 * 1024**3 * 0.77)
    assert result["vram_headroom_bytes"] == int(12 * 1024**3 * 0.77) - 4 * 1024**3
    assert result["usable_bytes"] == result["vram_headroom_bytes"]
    assert "RAM cap=50%" in result["report"]
    assert "VRAM cap=77%" in result["report"]


def test_vram_plan_uses_ram_ceiling_when_host_ram_is_the_active_device(monkeypatch):
    info = fake_device_info(
        "CPU", "cpu", free=12 * 1024**3, total=32 * 1024**3
    )
    info.update({
        "ram_available_bytes": 12 * 1024**3,
        "ram_total_bytes": 32 * 1024**3,
        "ram_source": "test system RAM fixture",
    })
    monkeypatch.setattr(hardware_ops, "hardware_info", lambda: info)
    result = hardware_ops.plan_vram_budget(
        width=1920, height=1080, frames=24, reserve_mb=0, safety_margin=0.0,
        apply_memory_caps=True, ram_limit_percent=50, vram_limit_percent=77,
    )
    assert result["usable_bytes"] == 0
    assert result["ram_headroom_bytes"] == 0
    assert "RAM cap=50%" in result["report"]
    assert "CPU" in result["report"]


def test_vram_plan_can_disable_percentage_caps_without_changing_legacy_budget(monkeypatch):
    info = fake_device_info(
        "NVIDIA", "cuda", free=8 * 1024**3, total=12 * 1024**3
    )
    info.update({
        "ram_available_bytes": 24 * 1024**3,
        "ram_total_bytes": 32 * 1024**3,
        "ram_source": "test system RAM fixture",
    })
    monkeypatch.setattr(hardware_ops, "hardware_info", lambda: info)
    result = hardware_ops.plan_vram_budget(
        width=1920, height=1080, frames=1, reserve_mb=0, safety_margin=0.0,
        apply_memory_caps=False, ram_limit_percent=50, vram_limit_percent=77,
    )
    assert result["usable_bytes"] == 8 * 1024**3
    assert result["ram_cap_bytes"] is None
    assert result["vram_cap_bytes"] is None
    assert "percentage caps disabled" in result["report"]


@pytest.mark.parametrize("kwargs", [
    {"ram_limit_percent": -1},
    {"ram_limit_percent": 101},
    {"vram_limit_percent": -1},
    {"vram_limit_percent": 101},
])
def test_vram_plan_rejects_out_of_range_memory_caps(monkeypatch, kwargs):
    monkeypatch.setattr(hardware_ops, "hardware_info", lambda: fake_device_info())
    with pytest.raises(ValueError, match="between 0 and 100"):
        hardware_ops.plan_vram_budget(
            width=512, height=512, apply_memory_caps=True, **kwargs
        )


def test_system_ram_probe_reports_available_and_total_memory(monkeypatch):
    import sys
    import types

    monkeypatch.setitem(
        sys.modules, "psutil",
        types.SimpleNamespace(
            virtual_memory=lambda: types.SimpleNamespace(
                available=6 * 1024**3, total=16 * 1024**3
            )
        )
    )
    available, total, source = hardware_ops._system_memory_info()
    assert available == 6 * 1024**3
    assert total == 16 * 1024**3
    assert source == "psutil"
