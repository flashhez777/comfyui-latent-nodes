import importlib.util
import math
import sys
import types
from pathlib import Path

import pytest

MODULE_PATH = Path(__file__).parents[1] / "h3_token_coordinator.py"
spec = importlib.util.spec_from_file_location("h3_token_coordinator_under_test", MODULE_PATH)
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)


def test_estimates_video_token_grid_using_h3_public_compression_factors():
    # 125 requested frames snap to 141 (17k+5), yielding 42 temporal latents.
    # Spatial tokens are ceil(1280/32) * ceil(720/32) = 40 * 23.
    assert module.estimate_h3_video_tokens(1280, 720, 125) == 38640
    assert module.align_h3_frames(125) == 141
    assert module.h3_video_latent_frames(125) == 42


def test_resolution_budget_scales_quadratically_to_attention_token_cap():
    settings = module.normalize_settings(
        target_width=1280, target_height=720, target_frames=125,
        max_video_attention_tokens=16384,
    )
    estimated, budget = module.resolve_video_attention_budget(settings)
    assert estimated == 29440
    assert math.isclose(budget, (16384 / 38640) ** 2, rel_tol=1e-12)


def test_dense_manual_mode_preserves_full_attention_even_when_estimate_is_large():
    settings = module.normalize_settings(
        auto_resolution_budget=False, manual_video_attention_budget=1.0,
        target_width=4096, target_height=4096, target_frames=1000,
    )
    estimated, budget = module.resolve_video_attention_budget(settings)
    assert estimated > settings.max_video_attention_tokens
    assert budget == 1.0


def test_lower_manual_budget_is_never_overridden_by_auto_mode():
    settings = module.normalize_settings(
        manual_video_attention_budget=0.2,
        target_width=4096, target_height=4096, target_frames=1000,
    )
    _, budget = module.resolve_video_attention_budget(settings)
    assert budget <= 0.2


@pytest.mark.parametrize("value", [float("nan"), float("inf"), 0.0, 1.01])
def test_rejects_invalid_attention_budget(value):
    with pytest.raises(ValueError):
        module.normalize_settings(manual_video_attention_budget=value)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"target_width": 31},
        {"target_height": 8193},
        {"target_frames": 4},
        {"max_video_attention_tokens": 511},
        {"activation_chunk_rows": True},
    ],
)
def test_rejects_invalid_resolution_and_memory_controls(kwargs):
    with pytest.raises(ValueError):
        module.normalize_settings(**kwargs)


def test_status_explains_that_sparse_attention_does_not_remove_token_rows():
    settings = module.normalize_settings()
    tokens, budget = module.resolve_video_attention_budget(settings)
    report = module.format_report(settings, tokens, budget)
    assert "does not delete latent rows" in report
    assert "remain dense" in report


def _install_fake_h3_backend(monkeypatch, is_h3=True):
    calls = {}
    h3 = types.ModuleType("h3_optimizations")
    apply_policy = types.ModuleType("h3_optimizations.apply_policy")
    model_module = types.ModuleType("h3_optimizations.model")
    plan_module = types.ModuleType("h3_optimizations.plan")

    class Request:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    class Plan:
        def __init__(self):
            self.memory = None
            self.sparse = None

        def with_memory(self, request):
            self.memory = request
            return self

        def with_sparse(self, request):
            self.sparse = request
            return self

    plan = Plan()
    model_module.is_minimax_h3 = lambda model: is_h3
    plan_module.read_plan = lambda model: plan
    apply_policy.apply_plan = lambda model, value: (calls.update(model=model, plan=value) or (model, value))
    for key, value in {
        "ATTENTION_EXISTING": "existing",
        "DEFAULT_VIDEO_TOKEN_ORDER": "1x8x8",
        "FUSED_QKV_AUTO": "auto",
        "MLP_MEMORY_AUTO": "auto",
        "QKV_STREAMING_AUTO": "auto",
        "SPARSE_BACKEND_AUTO": "auto",
        "V_MEMORY_CHUNK_SCALED": "chunk_scaled",
        "V_MEMORY_RETAIN": "retain",
        "MemoryRequest": Request,
        "SparseRequest": Request,
    }.items():
        setattr(plan_module, key, value)
    monkeypatch.setitem(sys.modules, "h3_optimizations", h3)
    monkeypatch.setitem(sys.modules, "h3_optimizations.apply_policy", apply_policy)
    monkeypatch.setitem(sys.modules, "h3_optimizations.model", model_module)
    monkeypatch.setitem(sys.modules, "h3_optimizations.plan", plan_module)
    return calls, plan


def test_node_composes_memory_and_sparse_policy(monkeypatch):
    calls, plan = _install_fake_h3_backend(monkeypatch)
    model = object()
    patched, report = module.FlashH3TokenCoordinator().patch(
        model, manual_video_attention_budget=1.0, auto_resolution_budget=True,
        target_width=1280, target_height=720, target_frames=125,
        max_video_attention_tokens=16384, activation_chunk_rows=1024,
        lower_attention_vram=True,
    )
    assert calls["model"] is model
    assert plan.memory.kwargs["chunk_rows"] == 1024
    assert plan.memory.kwargs["attention_v_memory"] == "chunk_scaled"
    assert plan.sparse.kwargs["video_budget"] < 1.0
    assert patched[0] is model
    assert "38,640" in report


def test_node_does_not_install_sparse_request_when_full_dense_budget_is_safe(monkeypatch):
    _, plan = _install_fake_h3_backend(monkeypatch)
    module.FlashH3TokenCoordinator().patch(
        object(), auto_resolution_budget=False, manual_video_attention_budget=1.0,
    )
    assert plan.memory is not None
    assert plan.sparse is None


def test_node_rejects_non_h3_model(monkeypatch):
    _install_fake_h3_backend(monkeypatch, is_h3=False)
    with pytest.raises(TypeError, match="MiniMax H3 MODEL"):
        module.FlashH3TokenCoordinator().patch(object())


def test_node_exposes_all_resolution_and_memory_controls():
    required = module.FlashH3TokenCoordinator.INPUT_TYPES()["required"]
    assert required["model"] == ("MODEL",)
    expected = {
        "manual_video_attention_budget", "auto_resolution_budget", "target_width",
        "target_height", "target_frames", "max_video_attention_tokens",
        "early_dense_ramp", "activation_chunk_rows", "lower_attention_vram",
    }
    assert expected <= set(required)



def test_recommends_h3_qkv_chunk_rows_from_comfyui_free_memory():
    recommend = module.recommend_activation_chunk_rows
    assert recommend(2 * 1024**3, reserve_mb=1024) == 256
    assert recommend(8 * 1024**3, reserve_mb=1024) == 1024
    assert recommend(16 * 1024**3, reserve_mb=1024) == 4096
    assert recommend(None, reserve_mb=1024) == 2048


def test_adaptive_chunk_settings_are_validated_and_reported():
    settings = module.normalize_settings(
        automatic_vram_chunking=True,
        memory_reserve_mb=2048,
    )
    tokens, budget = module.resolve_video_attention_budget(settings)
    report = module.format_report(settings, tokens, budget)
    assert settings.automatic_vram_chunking is True
    assert settings.memory_reserve_mb == 2048
    assert "17k+5" in report
    assert "automatic VRAM-aware chunking" in report


def test_adaptive_chunk_can_be_disabled_to_preserve_manual_rows():
    settings = module.normalize_settings(
        automatic_vram_chunking=False,
        activation_chunk_rows=4096,
    )
    assert settings.activation_chunk_rows == 4096
