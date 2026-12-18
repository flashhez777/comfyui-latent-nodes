import torch

import gpu_ops


def test_precision_advice_uses_bfloat16_when_backend_reports_support():
    result = gpu_ops.precision_recommendation({
        "backend": "cuda", "vendor": "NVIDIA", "bf16_supported": True,
    })
    assert result["dtype"] == "bfloat16"
    assert result["tf32_recommended"] is True


def test_precision_advice_uses_float16_on_legacy_cuda_without_bfloat16():
    result = gpu_ops.precision_recommendation({
        "backend": "cuda", "vendor": "NVIDIA", "bf16_supported": False,
        "compute_capability": (6, 1),
    })
    assert result["dtype"] == "float16"
    assert result["tf32_recommended"] is False


def test_precision_advice_does_not_recommend_cuda_tf32_for_rocm():
    result = gpu_ops.precision_recommendation({
        "backend": "cuda", "vendor": "AMD", "runtime": "ROCm",
        "bf16_supported": True,
    })
    assert result["dtype"] == "bfloat16"
    assert result["tf32_recommended"] is False


def test_precision_advice_keeps_cpu_safe_and_does_not_force_half_precision():
    result = gpu_ops.precision_recommendation({
        "backend": "cpu", "vendor": "CPU", "bf16_supported": False,
    })
    assert result["dtype"] == "float32"
    assert result["tf32_recommended"] is False


def test_precision_advice_uses_bf16_only_when_intel_xpu_reports_support():
    yes = gpu_ops.precision_recommendation({
        "backend": "xpu", "vendor": "Intel", "bf16_supported": True,
    })
    no = gpu_ops.precision_recommendation({
        "backend": "xpu", "vendor": "Intel", "bf16_supported": False,
    })
    assert yes["dtype"] == "bfloat16"
    assert no["dtype"] == "float16"


def test_attention_report_never_claims_external_packages_are_active_by_name_alone(monkeypatch):
    monkeypatch.setattr(gpu_ops, "_optional_package_status", lambda: {
        "flash_attn": True, "sageattention": True, "xformers": False, "triton": True,
    })
    result = gpu_ops.attention_capabilities("cuda")
    assert result["sdpa"] is True
    assert "installed" in result["report"].lower()
    assert "not automatically enabled" in result["report"].lower()


def test_performance_profile_is_conservative_for_legacy_and_cpu_devices():
    legacy = gpu_ops.performance_profile(
        {"backend": "cuda", "vendor": "NVIDIA", "free_bytes": 2 * 1024**3},
        width=3840, height=2160, frames=60, workload="heavy",
    )
    cpu = gpu_ops.performance_profile(
        {"backend": "cpu", "vendor": "CPU", "free_bytes": 8 * 1024**3},
        width=1920, height=1080, frames=24, workload="balanced",
    )
    assert legacy["batch_size"] == 1
    assert legacy["video_window"] == 1
    assert cpu["batch_size"] == 1
    assert cpu["video_window"] == 1
    assert legacy["report"] and cpu["report"]


def test_memory_reclaim_reports_when_cache_release_is_disabled(monkeypatch):
    monkeypatch.setattr(gpu_ops.gc, "collect", lambda: 3)
    result = gpu_ops.reclaim_runtime_memory(clear_backend_cache=False)
    assert result["collected_objects"] == 3
    assert result["cache_cleared"] is False
