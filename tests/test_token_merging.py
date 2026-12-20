import pytest
import torch

from token_merging import (
    apply_token_merging,
    bipartite_soft_matching_random2d,
    get_token_merge_functions,
)


def test_token_merging_reduces_sequence_and_unmerges_to_original_shape():
    metric = torch.randn(2, 64, 16)
    merge, unmerge = bipartite_soft_matching_random2d(
        metric, width=8, height=8, stride_x=2, stride_y=2,
        tokens_to_merge=16, seed=17,
    )

    reduced = merge(metric)
    restored = unmerge(reduced)

    assert reduced.shape == (2, 48, 16)
    assert restored.shape == metric.shape
    assert torch.isfinite(restored).all()


def test_token_merge_partition_is_deterministic_without_consuming_global_rng():
    metric = torch.randn(1, 64, 8)
    before = torch.random.get_rng_state()

    merge_a, _ = bipartite_soft_matching_random2d(
        metric, 8, 8, 2, 2, 16, seed=1234,
    )
    merge_b, _ = bipartite_soft_matching_random2d(
        metric, 8, 8, 2, 2, 16, seed=1234,
    )

    after = torch.random.get_rng_state()
    assert torch.equal(before, after)
    assert torch.equal(merge_a(metric), merge_b(metric))


def test_token_merge_returns_identity_for_zero_ratio_or_below_threshold():
    metric = torch.randn(1, 64, 8)
    for ratio, minimum_tokens in ((0.0, 1), (0.3, 128)):
        merge, unmerge = get_token_merge_functions(
            metric, ratio, (1, 4, 8, 8),
            minimum_tokens=minimum_tokens, seed=0,
        )
        assert merge(metric) is metric
        assert unmerge(metric) is metric


@pytest.mark.parametrize(
    "original_shape",
    [
        (1, 4, 4, 8),        # token count does not match the spatial grid
        (1, 4, 2, 8, 8),     # video / 5D tensor metadata
        None,
    ],
)
def test_token_merge_safely_skips_non_2d_or_mismatched_shapes(original_shape):
    metric = torch.randn(1, 64, 8)
    merge, unmerge = get_token_merge_functions(
        metric, 0.3, original_shape, minimum_tokens=1, seed=0,
    )
    assert merge(metric) is metric
    assert unmerge(metric) is metric


class FakeModelPatcher:
    def __init__(self):
        self.attn1_patch = None
        self.attn1_output_patch = None
        self.clone_count = 0

    def clone(self):
        self.clone_count += 1
        return FakeModelPatcher()

    def set_model_attn1_patch(self, patch):
        self.attn1_patch = patch

    def set_model_attn1_output_patch(self, patch):
        self.attn1_output_patch = patch


def test_model_patch_clones_model_reduces_self_attention_and_restores_shape():
    original = FakeModelPatcher()
    patched, report = apply_token_merging(
        original, ratio=0.25, minimum_tokens=8, seed=21,
    )

    assert original.clone_count == 1
    assert original.attn1_patch is None
    assert callable(patched.attn1_patch)
    assert callable(patched.attn1_output_patch)

    q = torch.randn(2, 64, 16)
    k = torch.randn(2, 64, 16)
    v = torch.randn(2, 64, 16)
    reduced_q, patched_k, patched_v = patched.attn1_patch(
        q, k, v, {"original_shape": (2, 4, 8, 8)},
    )
    restored = patched.attn1_output_patch(reduced_q, {})

    assert reduced_q.shape[1] == 48
    assert patched_k is k
    assert patched_v is v
    assert restored.shape == q.shape
    assert "25%" in report
    assert "seed=21" in report


def test_ratio_zero_returns_an_independent_unpatched_clone():
    original = FakeModelPatcher()
    patched, report = apply_token_merging(
        original, ratio=0.0, minimum_tokens=8, seed=0,
    )

    assert patched is not original
    assert patched.attn1_patch is None
    assert patched.attn1_output_patch is None
    assert "disabled" in report.lower()


@pytest.mark.parametrize(
    "ratio,minimum_tokens,seed",
    [
        (-0.01, 1, 0),
        (0.76, 1, 0),
        (0.3, 0, 0),
        (0.3, 1, -1),
    ],
)
def test_invalid_token_merge_configuration_is_rejected(ratio, minimum_tokens, seed):
    with pytest.raises(ValueError):
        apply_token_merging(
            FakeModelPatcher(), ratio=ratio,
            minimum_tokens=minimum_tokens, seed=seed,
        )


def test_model_without_comfyui_attention_patch_hooks_returns_safe_clone():
    class UnsupportedModel:
        def clone(self):
            return UnsupportedModel()

    original = UnsupportedModel()
    patched, report = apply_token_merging(
        original, ratio=0.3, minimum_tokens=8, seed=0,
    )
    assert patched is not original
    assert "not applied" in report.lower()
    assert "native model behavior" in report.lower()



def test_token_merging_handles_non_divisible_spatial_dimensions():
    metric = torch.randn(2, 63, 12)
    merge, unmerge = bipartite_soft_matching_random2d(
        metric, width=9, height=7, stride_x=2, stride_y=2,
        tokens_to_merge=12, seed=9,
    )

    reduced = merge(metric)
    restored = unmerge(reduced)

    assert reduced.shape == (2, 51, 12)
    assert restored.shape == metric.shape
    assert torch.isfinite(restored).all()


def test_zero_similarity_vectors_do_not_create_nan_values():
    metric = torch.zeros(1, 64, 8)
    merge, unmerge = bipartite_soft_matching_random2d(
        metric, 8, 8, 2, 2, 16, seed=0,
    )

    restored = unmerge(merge(metric))
    assert torch.isfinite(restored).all()


def test_best_match_chunking_matches_dense_similarity_result():
    from token_merging import _best_matches

    generator = torch.Generator(device="cpu").manual_seed(1234)
    source = torch.randn(2, 31, 16, generator=generator)
    destination = torch.randn(2, 13, 16, generator=generator)
    dense_values, dense_indices = (
        source @ destination.transpose(-1, -2)
    ).max(dim=-1)
    chunked_values, chunked_indices = _best_matches(
        source, destination, max_score_elements=104,
    )

    assert torch.allclose(chunked_values, dense_values, rtol=1e-5, atol=1e-6)
    assert torch.equal(chunked_indices, dense_indices)



def test_model_token_merge_node_autogenerates_seed_without_api_seed_widget(monkeypatch):
    import token_merging

    calls = []
    generated = 0x7FFFFFFFFFFFFFFF - 5
    monkeypatch.setattr(
        token_merging, "fresh_execution_seed",
        lambda maximum=0xFFFFFFFFFFFFFFFF: generated,
    )

    def fake_apply(model, *, ratio, minimum_tokens, seed):
        calls.append((model, ratio, minimum_tokens, seed))
        return model, f"generated token merge seed={seed}"

    monkeypatch.setattr(token_merging, "apply_token_merging", fake_apply)
    model = FakeModelPatcher()
    patched, report = token_merging.FlashTokenMergingModel().patch(
        model, ratio=0.25, minimum_tokens=64,
    )
    assert patched is model
    assert calls == [(model, 0.25, 64, generated)]
    assert f"seed={generated}" in report
