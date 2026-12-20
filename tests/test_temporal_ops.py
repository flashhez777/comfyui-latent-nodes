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


def test_pixel_displacement_flow_scales_vectors_when_resized():
    from temporal_ops import _flow

    source = torch.ones(2, 4, 8, 2)
    result = _flow(
        source, batch=2, height=8, width=16,
        device=torch.device("cpu"), encoding="pixel displacement",
    )
    assert torch.allclose(result[:, 0], torch.full((2, 8, 16), 2.0))
    assert torch.allclose(result[:, 1], torch.full((2, 8, 16), 2.0))


def test_normalized_flow_is_not_double_scaled_when_resized():
    from temporal_ops import _flow

    source = torch.full((2, 4, 8, 2), 0.75)
    result = _flow(
        source, batch=2, height=8, width=16,
        device=torch.device("cpu"), encoding="0.5-centered normalized",
    )
    assert torch.allclose(result[:, 0], torch.full((2, 8, 16), 8.0))
    assert torch.allclose(result[:, 1], torch.full((2, 8, 16), 4.0))


def test_temporal_reconstruction_preserves_input_floating_dtype():
    frames = torch.rand(3, 8, 8, 3, dtype=torch.float64)
    result = temporal_reconstruct(frames, strength=0.25, motion_vectors=None)
    assert result.dtype == frames.dtype
    assert result.device == frames.device
    assert result.shape == frames.shape
    assert torch.isfinite(result).all()
