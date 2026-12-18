import hashlib
import json
from pathlib import Path
import platform
import subprocess

import numpy as np
import torch

import dlss_nr_backend as backend


def write_x64_pe(path: Path):
    payload = bytearray(512)
    payload[:2] = b"MZ"
    payload[0x3C:0x40] = (0x80).to_bytes(4, "little")
    payload[0x80:0x84] = b"PE\0\0"
    payload[0x84:0x86] = (0x8664).to_bytes(2, "little")
    path.write_bytes(payload)


def fake_rtx50():
    return {
        "device": "cuda:0", "name": "NVIDIA GeForce RTX 5090",
        "backend": "cuda", "vendor": "NVIDIA",
        "free_bytes": 16 * 1024**3, "total_bytes": 32 * 1024**3,
        "memory_source": "test", "is_nvidia_rtx50": True,
        "system": "Windows", "python_bits": 64,
    }


def test_motion_normalization_decodes_half_centered_vector_values():
    encoded = torch.full((1, 4, 6, 2), 0.5)
    result = backend._normalize_motion(
        encoded, 1, 4, 6, "0.5-centered normalized"
    )
    assert result.shape == (1, 4, 6, 2)
    assert torch.allclose(result, torch.zeros_like(result))


def test_motion_pixel_displacement_rescales_with_image_size():
    flow = torch.zeros(1, 2, 3, 2)
    flow[..., 0] = 1.0
    flow[..., 1] = 2.0
    result = backend._normalize_motion(flow, 1, 4, 6, "pixel displacement")
    assert torch.allclose(result[..., 0], torch.full((1, 4, 6), 2.0))
    assert torch.allclose(result[..., 1], torch.full((1, 4, 6), 4.0))


def test_depth_normalization_accepts_one_or_three_channel_guide():
    depth = torch.rand(1, 12, 10, 1)
    result = backend._normalize_depth(depth, 2, 6, 5)
    assert result.shape == (2, 6, 5)


def test_x64_pe_validation_checks_machine_type(tmp_path):
    dll = tmp_path / "nvngx_dlssnr.dll"
    write_x64_pe(dll)
    assert backend._is_x64_pe(dll)
    dll.write_bytes(b"not-a-pe")
    assert not backend._is_x64_pe(dll)


def test_inspection_requires_supported_hardware_and_local_files(monkeypatch, tmp_path):
    config_path = tmp_path / "config.json"
    python = tmp_path / "python.exe"
    plugin = tmp_path / "vsdlssnr.dll"
    runtime = tmp_path / "nvngx_dlssnr.dll"
    python.write_bytes(b"python placeholder")
    write_x64_pe(plugin)
    write_x64_pe(runtime)
    config_path.write_text(json.dumps({
        "python": str(python), "nr_plugin": str(plugin), "nr_runtime": str(runtime),
        "nvidia_dlssnr_sha256": hashlib.sha256(runtime.read_bytes()).hexdigest(),
    }), encoding="utf-8")
    monkeypatch.setattr(backend.platform, "system", lambda: "Windows")
    monkeypatch.setattr(backend, "hardware_info", fake_rtx50)
    monkeypatch.setattr(
        backend.subprocess, "run",
        lambda *args, **kwargs: subprocess.CompletedProcess(args[0], 0, "FLASH_DLSS_NR_PLUGIN_OK\n", ""),
    )
    result = backend.inspect_dlss_nr(str(config_path), probe=True)
    assert result["ready"] is True
    assert "plugin load: PASS" in result["report"]


def test_inspection_refuses_amd_for_nvidia_only_dlss5_path(monkeypatch, tmp_path):
    config_path = tmp_path / "config.json"
    config_path.write_text("{}", encoding="utf-8")
    amd = fake_rtx50()
    amd.update({"name": "AMD Radeon", "vendor": "AMD", "is_nvidia_rtx50": False})
    monkeypatch.setattr(backend.platform, "system", lambda: "Windows")
    monkeypatch.setattr(backend, "hardware_info", lambda: amd)
    result = backend.inspect_dlss_nr(str(config_path), probe=False)
    assert result["ready"] is False
    assert "RTX 50 Series" in result["report"]


def test_local_runtime_is_not_patched_with_caller_check_bypass():
    runner = Path(__file__).resolve().parents[1] / "dlss_nr_bridge_runner.py"
    source = runner.read_text(encoding="utf-8")
    assert "bypass_caller_check=" not in source
