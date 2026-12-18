import pytest
import torch

import optical_flow_ops


def test_linear_fallback_interpolates_between_source_frames_and_keeps_endpoints():
    images = torch.zeros(2, 8, 8, 3)
    images[1].fill_(1.0)
    output, report = optical_flow_ops.interpolate_frames(
        images, multiplier=2, motion="none"
    )
    assert output.shape == (3, 8, 8, 3)
    assert torch.equal(output[0], images[0])
    assert torch.equal(output[2], images[1])
    assert torch.allclose(output[1], torch.full((8, 8, 3), 0.5))
    assert "linear" in report.lower()


def test_single_frame_is_returned_without_creating_interpolated_frames():
    image = torch.rand(1, 12, 16, 3)
    output, report = optical_flow_ops.interpolate_frames(image, multiplier=4)
    assert torch.equal(output, image)
    assert "one frame" in report.lower()


@pytest.mark.parametrize("kwargs", [
    {"multiplier": 1},
    {"multiplier": 5},
    {"multiplier": 2, "scene_change_threshold": 0.0},
    {"multiplier": 2, "scene_change_threshold": 1.1},
    {"multiplier": 2, "motion": "unknown"},
])
def test_interpolator_rejects_invalid_settings(kwargs):
    image = torch.rand(2, 8, 8, 3)
    with pytest.raises(ValueError):
        optical_flow_ops.interpolate_frames(image, **kwargs)


def test_interpolator_rejects_non_comfy_image_tensor():
    with pytest.raises(ValueError):
        optical_flow_ops.interpolate_frames(torch.rand(2, 3, 8, 8))
