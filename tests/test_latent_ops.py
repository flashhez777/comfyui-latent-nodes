import pytest
import torch

from latent_ops import (
    add_latent_noise, blend_latents, latent_statistics, masked_blend_latents,
    normalize_latent, resize_latent, scale_latent, sharpen_latent,
)


def lat(x, **metadata):
    return {"samples": torch.as_tensor(x, dtype=torch.float32), **metadata}


def test_scale_is_non_mutating_and_keeps_metadata():
    source = lat(torch.ones(2, 4, 8, 8), marker="keep")
    result = scale_latent(source, 2.5)
    assert torch.all(result["samples"] == 2.5)
    assert result["marker"] == "keep"
    assert torch.all(source["samples"] == 1)


def test_resize_image_and_noise_mask():
    source = lat(torch.ones(2, 4, 8, 12), noise_mask=torch.ones(2, 1, 8, 12))
    result = resize_latent(source, height_scale=0.5, width_scale=2)
    assert result["samples"].shape == (2, 4, 4, 24)
    assert result["noise_mask"].shape == (2, 1, 4, 24)


def test_resize_video_latents():
    source = lat(torch.ones(1, 4, 6, 8, 10))
    result = resize_latent(source, height_scale=0.5, width_scale=2, temporal_scale=1.5)
    assert result["samples"].shape == (1, 4, 9, 4, 20)


def test_resize_rejects_non_positive_scale():
    with pytest.raises(ValueError, match="positive"):
        resize_latent(lat(torch.ones(1, 4, 8, 8)), height_scale=0, width_scale=1)


def test_blend_resizes_and_broadcasts_second_latent():
    a, b = lat(torch.zeros(2, 4, 8, 8), tag="a"), lat(torch.ones(1, 4, 4, 4))
    result = blend_latents(a, b, 0.25)
    assert result["samples"].shape == a["samples"].shape
    assert torch.allclose(result["samples"], torch.full_like(result["samples"], 0.25))
    assert result["tag"] == "a"


def test_blend_rejects_channel_mismatch():
    with pytest.raises(ValueError, match="channel"):
        blend_latents(lat(torch.zeros(1, 4, 8, 8)), lat(torch.ones(1, 8, 8, 8)), 0.5)


def test_masked_blend_interpolates_using_comfy_mask():
    a, b = lat(torch.zeros(2, 4, 8, 8)), lat(torch.ones(1, 4, 4, 4))
    result = masked_blend_latents(a, b, torch.full((1, 8, 8), 0.5), strength=0.8)
    assert torch.allclose(result["samples"], torch.full_like(result["samples"], 0.4))


def test_video_masked_blend_supports_per_frame_masks():
    a, b = lat(torch.zeros(1, 4, 3, 8, 8)), lat(torch.ones(1, 4, 3, 8, 8))
    mask = torch.zeros(1, 1, 3, 8, 8)
    mask[:, :, 1] = 1
    result = masked_blend_latents(a, b, mask)
    assert torch.all(result["samples"][:, :, 0] == 0)
    assert torch.all(result["samples"][:, :, 1] == 1)
    assert torch.all(result["samples"][:, :, 2] == 0)


def test_seeded_noise_is_repeatable_and_does_not_mutate_input():
    source = lat(torch.zeros(2, 4, 8, 8))
    x = add_latent_noise(source, strength=0.7, seed=1234)
    y = add_latent_noise(source, strength=0.7, seed=1234)
    z = add_latent_noise(source, strength=0.7, seed=4321)
    assert torch.equal(x["samples"], y["samples"])
    assert not torch.equal(x["samples"], z["samples"])
    assert torch.count_nonzero(source["samples"]) == 0


def test_noise_strength_zero_is_identity():
    source = lat(torch.randn(1, 4, 8, 8))
    assert torch.equal(add_latent_noise(source, strength=0, seed=7)["samples"], source["samples"])


def test_noise_does_not_reseed_global_rng():
    source = lat(torch.zeros(1, 4, 8, 8))
    torch.manual_seed(99)
    expected = torch.rand(3)
    torch.manual_seed(99)
    add_latent_noise(source, strength=0.2, seed=3)
    assert torch.equal(torch.rand(3), expected)


def test_normalize_handles_zero_and_supports_per_channel():
    source = lat(torch.tensor([[[[3.0, 4.0]]], [[[0.0, 0.0]]]]))
    result = normalize_latent(source, target_rms=2)
    rms = result["samples"].square().mean(dim=(1, 2, 3)).sqrt()
    assert torch.allclose(rms, torch.tensor([2.0, 0.0]))
    assert torch.isfinite(result["samples"]).all()


def test_sharpen_preserves_constant_image_and_video_latents():
    for x in (torch.ones(1, 4, 8, 8), torch.ones(1, 4, 3, 8, 8)):
        result = sharpen_latent(lat(x), amount=1.5, kernel_size=3)
        assert torch.allclose(result["samples"], x)


def test_sharpen_rejects_even_kernel_sizes():
    with pytest.raises(ValueError, match="odd"):
        sharpen_latent(lat(torch.ones(1, 4, 8, 8)), amount=1, kernel_size=4)


def test_statistics_return_python_scalars():
    values = torch.tensor([0.0, 1.0, 2.0, 3.0])
    result = latent_statistics(lat(values.reshape(1, 1, 2, 2)))
    assert result[:3] == (0.0, 3.0, 1.5)
    assert result[3] == pytest.approx(values.std(unbiased=False).item())
    assert result[4] == pytest.approx(3.5**0.5)


def test_rescale_latent_contain_preserves_aspect_and_pads_center():
    from latent_ops import rescale_latent

    source = lat(torch.ones(1, 4, 8, 16), noise_mask=torch.ones(1, 1, 8, 16), tag="keep")
    result = rescale_latent(
        source, target_width=64, target_height=64, vae_scale=8,
        fit_mode="contain", interpolation="nearest", padding_mode="zeros",
    )
    assert result["samples"].shape == (1, 4, 8, 8)
    assert torch.all(result["samples"][:, :, 2:6] == 1)
    assert torch.all(result["samples"][:, :, :2] == 0)
    assert torch.all(result["samples"][:, :, 6:] == 0)
    assert result["noise_mask"].shape == (1, 1, 8, 8)
    assert result["tag"] == "keep"


def test_rescale_latent_cover_crops_and_stretch_uses_exact_canvas():
    from latent_ops import rescale_latent

    source = lat(torch.arange(8 * 16).reshape(1, 1, 8, 16))
    cover = rescale_latent(
        source, target_width=64, target_height=64, vae_scale=8,
        fit_mode="cover", interpolation="nearest",
    )
    stretch = rescale_latent(
        source, target_width=64, target_height=64, vae_scale=8,
        fit_mode="stretch", interpolation="nearest",
    )
    assert cover["samples"].shape == (1, 1, 8, 8)
    assert stretch["samples"].shape == (1, 1, 8, 8)
    assert not torch.equal(cover["samples"], stretch["samples"])


def test_rescale_latent_supports_5d_video_and_preserves_frame_count():
    from latent_ops import rescale_latent

    source = lat(torch.randn(2, 4, 5, 8, 16), marker="video")
    result = rescale_latent(
        source, target_width=96, target_height=64, vae_scale=8,
        fit_mode="contain", interpolation="bilinear",
    )
    assert result["samples"].shape == (2, 4, 5, 8, 12)
    assert result["marker"] == "video"


def test_rescale_latent_uses_connected_vae_scale_when_available():
    from latent_ops import rescale_latent

    class VAE:
        downscale_ratio = 8

    source = lat(torch.ones(1, 4, 8, 8))
    result = rescale_latent(
        source, target_width=1024, target_height=512, vae_scale=16,
        vae=VAE(), fit_mode="stretch",
    )
    assert result["samples"].shape == (1, 4, 64, 128)


@pytest.mark.parametrize("kwargs", [
    {"target_width": 0, "target_height": 64, "vae_scale": 8},
    {"target_width": 64, "target_height": -1, "vae_scale": 8},
    {"target_width": 64, "target_height": 64, "vae_scale": 0},
    {"target_width": 64, "target_height": 64, "vae_scale": 8, "fit_mode": "unknown"},
    {"target_width": 64, "target_height": 64, "vae_scale": 8, "interpolation": "unknown"},
    {"target_width": 64, "target_height": 64, "vae_scale": 8, "padding_mode": "unknown"},
])
def test_rescale_latent_rejects_invalid_settings(kwargs):
    from latent_ops import rescale_latent

    with pytest.raises((TypeError, ValueError)):
        rescale_latent(lat(torch.ones(1, 4, 8, 8)), **kwargs)


def test_normalize_small_fp16_latents_uses_stable_accumulation():
    samples = torch.full((1, 4, 8, 8), 1e-5, dtype=torch.float16)
    result = normalize_latent({"samples": samples}, target_rms=1.0)["samples"]
    assert result.dtype == torch.float16
    assert torch.isfinite(result).all()
    assert torch.allclose(result.float().square().mean().sqrt(), torch.tensor(1.0), atol=2e-3)


def test_resolve_vae_scale_uses_encode_compression_method_on_legacy_wrappers():
    from latent_ops import resolve_vae_spatial_scale

    class MethodOnlyVAE:
        def spacial_compression_encode(self):
            return 16

    assert resolve_vae_spatial_scale(MethodOnlyVAE(), fallback=8) == 16


def test_rescale_video_noise_mask_keeps_temporal_dimension_and_batch():
    from latent_ops import rescale_latent

    samples = torch.ones(2, 4, 3, 8, 16)
    noise_mask = torch.zeros(2, 1, 3, 8, 16)
    noise_mask[:, :, 1] = 1
    result = rescale_latent(
        {"samples": samples, "noise_mask": noise_mask},
        target_width=64, target_height=64, vae_scale=8,
        fit_mode="stretch", interpolation="nearest",
    )
    assert result["samples"].shape == (2, 4, 3, 8, 8)
    assert result["noise_mask"].shape == (2, 1, 3, 8, 8)
    assert torch.equal(result["noise_mask"][:, :, 0], torch.zeros(2, 1, 8, 8))
    assert torch.equal(result["noise_mask"][:, :, 1], torch.ones(2, 1, 8, 8))
