import sys
import types

import optimizer_nodes


def test_comfy_memory_diagnostics_uses_read_only_model_management_apis(monkeypatch):
    calls = []
    comfy = types.ModuleType("comfy")
    comfy.__path__ = []
    mm = types.ModuleType("comfy.model_management")
    mm.NUM_STREAMS = 2
    mm.vram_state = types.SimpleNamespace(name="LOW_VRAM")
    mm.get_torch_device = lambda: "cuda:0"
    mm.get_torch_device_name = lambda device: "NVIDIA Test GPU"
    mm.get_free_memory = lambda device, torch_free_too=False: (
        calls.append(("free", device, torch_free_too)) or
        ((7 * 1024**3, 512 * 1024**2) if torch_free_too else 7 * 1024**3)
    )
    mm.get_total_memory = lambda device, torch_total_too=False: (
        calls.append(("total", device, torch_total_too)) or
        ((12 * 1024**3, 2 * 1024**3) if torch_total_too else 12 * 1024**3)
    )
    comfy.model_management = mm
    monkeypatch.setitem(sys.modules, "comfy", comfy)
    monkeypatch.setitem(sys.modules, "comfy.model_management", mm)
    monkeypatch.setattr(optimizer_nodes, "device_snapshot", lambda: {
        "device": "cuda:0", "name": "NVIDIA Test GPU", "backend": "cuda",
        "vendor": "NVIDIA", "free_bytes": 7 * 1024**3, "total_bytes": 12 * 1024**3,
        "memory_source": "ComfyUI model_management",
    })

    report, policy = optimizer_nodes.FlashComfyMemoryDiagnostics().inspect()
    assert "7,168 MiB" in report
    assert "12,288 MiB" in report
    assert "512 MiB" in report
    assert "2,048 MiB" in report
    assert "LOW_VRAM" in policy
    assert "NUM_STREAMS=2" in policy
    assert calls == [
        ("free", "cuda:0", True),
        ("total", "cuda:0", True),
    ]


def test_comfy_memory_diagnostics_falls_back_when_manager_api_is_missing(monkeypatch):
    comfy = types.ModuleType("comfy")
    comfy.__path__ = []
    mm = types.ModuleType("comfy.model_management")
    comfy.model_management = mm
    monkeypatch.setitem(sys.modules, "comfy", comfy)
    monkeypatch.setitem(sys.modules, "comfy.model_management", mm)
    monkeypatch.setattr(optimizer_nodes, "device_snapshot", lambda: {
        "device": "cpu", "name": "CPU", "backend": "cpu", "vendor": "CPU",
        "free_bytes": None, "total_bytes": None, "memory_source": "unavailable",
    })
    report, policy = optimizer_nodes.FlashComfyMemoryDiagnostics().inspect()
    assert "unavailable" in report.lower()
    assert "not fully available" in policy.lower()
