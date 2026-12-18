import torch

from latent_ops import masked_blend_latents, normalize_latent, resize_latent


def test_video_resize_keeps_spatial_noise_mask_broadcastable():
    latent = {
        "samples": torch.ones(1, 4, 3, 8, 8),
        "noise_mask": torch.ones(1, 1, 8, 8),
    }
    out = resize_latent(latent, height_scale=2, width_scale=0.5, temporal_scale=2)
    assert out["samples"].shape == (1, 4, 6, 16, 4)
    assert out["noise_mask"].shape == (1, 1, 16, 4)


def test_mask_nan_and_infinities_are_safely_clamped():
    a = {"samples": torch.zeros(1, 4, 2, 2)}
    b = {"samples": torch.ones(1, 4, 2, 2)}
    mask = torch.tensor([[[float("nan"), float("inf")], [float("-inf"), 0.5]]])
    out = masked_blend_latents(a, b, mask)
    assert torch.isfinite(out["samples"]).all()
    assert torch.allclose(out["samples"][0, 0], torch.tensor([[0.0, 1.0], [0.0, 0.5]]))


def test_normalize_can_target_each_channel_separately():
    samples = torch.stack([torch.ones(1, 2, 2), torch.full((1, 2, 2), 3.0)]).unsqueeze(0)
    out = normalize_latent({"samples": samples}, target_rms=2, per_channel=True)
    channel_rms = out["samples"].square().mean(dim=(2, 3)).sqrt()
    assert torch.allclose(channel_rms, torch.tensor([[2.0, 2.0]]))
