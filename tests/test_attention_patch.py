import sys
import types

import pytest
import torch

import attention_patch


def device(backend="cuda", vendor="NVIDIA", runtime="CUDA", capability=(8, 9)):
    return {
        "backend": backend,
        "vendor": vendor,
        "runtime": runtime,
        "compute_capability": capability,
        "bf16_supported": True,
    }


@pytest.mark.parametrize("head_dim,enabled,minimum,maximum,expected", [
    (64, True, 64, 128, True),
    (128, True, 64, 128, True),
    (32, True, 64, 128, False),
    (256, True, 64, 128, False),
    (64, False, 64, 128, True),
])
def test_head_width_range_is_optional_and_inclusive(head_dim, enabled, minimum, maximum, expected):
    assert attention_patch.width_in_range(
        head_dim, enabled=enabled, minimum=minimum, maximum=maximum
    ) is expected


def test_invalid_head_width_range_is_rejected():
    with pytest.raises(ValueError):
        attention_patch.validate_width_range(128, 64)


def test_sage_attention_requires_supported_nvidia_ampere_or_newer_cuda():
    yes = attention_patch.select_attention_backend(
        device(), head_dim=64, dtype=torch.float16, mask_present=False,
        enable_sageattention=True, enable_triton=False,
    )
    old = attention_patch.select_attention_backend(
        device(capability=(7, 5)), head_dim=64, dtype=torch.float16, mask_present=False,
        enable_sageattention=True, enable_triton=False,
    )
    amd = attention_patch.select_attention_backend(
        device(vendor="AMD", runtime="ROCm", capability=None), head_dim=64,
        dtype=torch.float16, mask_present=False,
        enable_sageattention=True, enable_triton=False,
    )
    assert yes["backend"] == "sageattention"
    assert old["backend"] == "pytorch"
    assert amd["backend"] == "pytorch"


def test_sage_attention_requires_enabled_boolean_and_half_precision():
    disabled = attention_patch.select_attention_backend(
        device(), head_dim=64, dtype=torch.float16, mask_present=False,
        enable_sageattention=False, enable_triton=False,
    )
    fp32 = attention_patch.select_attention_backend(
        device(), head_dim=64, dtype=torch.float32, mask_present=False,
        enable_sageattention=True, enable_triton=False,
    )
    assert disabled["backend"] == "pytorch"
    assert fp32["backend"] == "pytorch"


def test_triton_dispatch_supports_cuda_and_rocm_only_when_enabled(monkeypatch):
    monkeypatch.setattr(attention_patch, "triton_runtime_available", lambda: True)
    cuda = attention_patch.select_attention_backend(
        device(), head_dim=64, dtype=torch.float16, mask_present=False,
        enable_sageattention=False, enable_triton=True,
    )
    rocm = attention_patch.select_attention_backend(
        device(runtime="ROCm", vendor="AMD", capability=None), head_dim=64,
        dtype=torch.float16, mask_present=False,
        enable_sageattention=False, enable_triton=True,
    )
    assert cuda["backend"] == "triton"
    assert rocm["backend"] == "triton"


def test_masked_attention_uses_fallback_instead_of_unsafe_fast_kernel(monkeypatch):
    monkeypatch.setattr(attention_patch, "triton_runtime_available", lambda: True)
    result = attention_patch.select_attention_backend(
        device(), head_dim=64, dtype=torch.float16, mask_present=True,
        enable_sageattention=True, enable_triton=True,
    )
    assert result["backend"] == "pytorch"


def test_override_respects_disabled_switches_and_width_filter(monkeypatch):
    called = []
    def base(q, k, v, heads, **kwargs):
        called.append("base")
        return q

    override = attention_patch.build_attention_override(
        enable_triton=False, enable_sageattention=False,
        enable_width_range=True, minimum_head_width=64, maximum_head_width=128,
    )
    q = torch.rand(1, 4, 8, 32)
    result = override(base, q, q, q, 4, skip_reshape=True)
    assert result is q
    assert called == ["base"]


def test_model_patch_node_clones_model_and_sets_only_clone_override(monkeypatch):
    monkeypatch.setattr(attention_patch, "comfy_attention_override_supported", lambda: True)
    class FakePatcher:
        def __init__(self):
            self.model_options = {"transformer_options": {"keep": "yes"}}
            self.clones = 0

        def clone(self):
            self.clones += 1
            cloned = FakePatcher()
            cloned.model_options = {
                "transformer_options": dict(self.model_options["transformer_options"])
            }
            return cloned

    original = FakePatcher()
    result, report = attention_patch.apply_attention_patch(
        original, enable_patch=True, enable_triton=True,
        enable_sageattention=False, enable_width_range=True,
        minimum_head_width=64, maximum_head_width=128,
    )
    assert original.clones == 1
    assert "optimized_attention_override" not in original.model_options["transformer_options"]
    options = result.model_options["transformer_options"]
    assert options["keep"] == "yes"
    assert callable(options["optimized_attention_override"])
    assert "Triton" in report



def test_model_patch_falls_back_when_comfy_core_hook_is_missing(monkeypatch):
    class FakePatcher:
        def __init__(self):
            self.model_options = {"transformer_options": {"keep": "yes"}}

        def clone(self):
            cloned = FakePatcher()
            cloned.model_options = {
                "transformer_options": dict(self.model_options["transformer_options"])
            }
            return cloned

    monkeypatch.setattr(attention_patch, "comfy_attention_override_supported", lambda: False)
    original = FakePatcher()
    result, report = attention_patch.apply_attention_patch(
        original, enable_patch=True, enable_triton=True,
        enable_sageattention=False, enable_width_range=False,
        minimum_head_width=64, maximum_head_width=128,
    )

    assert result is not original
    assert "optimized_attention_override" not in result.model_options["transformer_options"]
    assert "does not expose" in report
    assert "native comfyui/pytorch attention" in report.lower()

def test_disabled_model_patch_returns_clone_without_attention_override():
    class FakePatcher:
        model_options = {"transformer_options": {"keep": True}}
        def clone(self):
            clone = FakePatcher()
            clone.model_options = {"transformer_options": dict(self.model_options["transformer_options"])}
            return clone

    result, report = attention_patch.apply_attention_patch(
        FakePatcher(), enable_patch=False, enable_triton=True,
        enable_sageattention=True, enable_width_range=False,
        minimum_head_width=64, maximum_head_width=128,
    )
    assert "optimized_attention_override" not in result.model_options["transformer_options"]
    assert "disabled" in report.lower()


def test_model_patch_returns_clone_when_optional_model_options_are_missing(monkeypatch):
    monkeypatch.setattr(attention_patch, "comfy_attention_override_supported", lambda: True)

    class MinimalModel:
        def clone(self):
            return MinimalModel()

    original = MinimalModel()
    patched, report = attention_patch.apply_attention_patch(
        original, enable_patch=True, enable_triton=True,
        enable_sageattention=False, enable_width_range=False,
        minimum_head_width=64, maximum_head_width=128,
    )
    assert patched is not original
    assert not hasattr(patched, "model_options")
    assert "not applied" in report.lower()
    assert "native comfyui attention" in report.lower()
