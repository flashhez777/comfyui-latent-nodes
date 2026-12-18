import torch

from temporal_ops import temporal_reconstruct


def test_temporal_reconstruction_reduces_small_frame_flicker_without_mutating_source():
    frames = torch.stack([
        torch.full((8, 8, 3), 0.0),
        torch.full((8, 8, 3), 0.1),
        torch.full((8, 8, 3), 0.0),
        torch.full((8, 8, 3), 0.1),
    ])
    original = frames.clone()
    out = temporal_reconstruct(
        frames, strength=0.5, scene_cut_threshold=0.5, motion_vectors=None
    )
    assert out.shape == frames.shape
    assert torch.equal(out[0], frames[0])
    assert out[2].mean() > 0
    assert out[2].mean() < frames[1].mean()
    assert torch.equal(frames, original)


def test_temporal_reconstruction_resets_history_at_scene_cut():
    frames = torch.stack([
        torch.zeros(8, 8, 3),
        torch.full((8, 8, 3), 0.9),
        torch.full((8, 8, 3), 0.95),
    ])
    out = temporal_reconstruct(frames, strength=0.9, scene_cut_threshold=0.2)
    assert torch.equal(out[1], frames[1])


def test_depth_disagreement_rejects_previous_frame_reprojection():
    h = w = 16
    frames = torch.stack([
        torch.zeros(h, w, 3),
        torch.full((h, w, 3), 0.05),
    ])
    depth = torch.zeros(2, h, w, 1)
    depth[0, :, : w // 2, 0] = 0.0
    depth[0, :, w // 2 :, 0] = 1.0
    depth[1, :, : w // 2, 0] = 1.0
    depth[1, :, w // 2 :, 0] = 0.0
    out = temporal_reconstruct(
        frames, depth=depth, strength=0.9, scene_cut_threshold=0.5,
        depth_sensitivity=100.0,
    )
    assert torch.allclose(out[1], frames[1], atol=1e-4)


def test_backward_flow_and_pixel_encoding_keep_frame_shape():
    frames = torch.rand(3, 10, 12, 3)
    flow = torch.zeros(3, 10, 12, 2)
    out = temporal_reconstruct(
        frames, motion_vectors=flow, motion_encoding="pixel displacement", strength=0.3
    )
    assert out.shape == frames.shape
    assert torch.isfinite(out).all()


def test_mask_zero_disables_temporal_reconstruction():
    frames = torch.rand(4, 12, 12, 3)
    mask = torch.zeros(4, 12, 12)
    out = temporal_reconstruct(frames, mask=mask, strength=0.8)
    assert torch.equal(out, frames)


def test_temporal_reconstruction_validates_controls():
    frames = torch.rand(2, 8, 8, 3)
    try:
        temporal_reconstruct(frames, strength=2.0)
    except ValueError as exc:
        assert "strength" in str(exc)
    else:
        raise AssertionError("invalid strength should raise ValueError")
