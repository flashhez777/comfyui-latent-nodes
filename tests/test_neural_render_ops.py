import pytest
import torch

from neural_render_ops import (
    composite_neural_render,
    merge_image_tiles,
    prepare_neural_render,
    split_image_tiles,
    temporal_stabilize,
)


def test_prepare_guides_resizes_to_budget_and_preserves_original_context():
    frame = torch.rand(2, 65, 97, 3)
    depth = torch.rand(1, 65, 97, 1)
    normal = torch.rand(2, 65, 97, 3)
    mask = torch.zeros(2, 65, 97)
    mask[:, 10:50, 20:80] = 1
    outputs = prepare_neural_render(
        frame, depth=depth, normals=normal, region_mask=mask, render_scale=0.5, alignment=8
    )
    work, depth_out, normal_out, albedo_out, flow_out, mask_out, context = outputs
    assert work.shape == (2, 32, 48, 3)
    assert depth_out.shape == (2, 32, 48, 3)
    assert normal_out.shape == (2, 32, 48, 3)
    assert albedo_out.shape == (2, 32, 48, 3)
    assert flow_out.shape == (2, 32, 48, 3)
    assert mask_out.shape == (2, 32, 48)
    assert context["source_frame"].shape == frame.shape
    assert context["source_size"] == (65, 97)


def test_prep_rejects_upscale_render_scale():
    with pytest.raises(ValueError, match="render_scale"):
        prepare_neural_render(torch.rand(1, 32, 32, 3), render_scale=1.5)


def test_composite_restores_original_size_and_respects_protection_mask():
    frame = torch.zeros(1, 32, 40, 3)
    mask = torch.zeros(1, 32, 40)
    mask[:, :, 20:] = 1
    context = prepare_neural_render(frame, region_mask=mask, render_scale=0.5)[-1]
    generated = torch.ones(1, 16, 20, 3)
    out = composite_neural_render(context, generated, tone_intensity=1, structure_intensity=0)
    assert out.shape == frame.shape
    assert torch.all(out[:, :, :20] == 0)
    assert torch.allclose(out[:, :, 20:], torch.ones_like(out[:, :, 20:]))


def test_composite_supports_external_mask_and_detail_preservation():
    frame = torch.rand(1, 24, 24, 3)
    context = prepare_neural_render(frame)[-1]
    generated = torch.zeros_like(frame)
    mask = torch.ones(1, 24, 24)
    out = composite_neural_render(
        context, generated, tone_intensity=1, structure_intensity=0.2, mask=mask
    )
    assert out.shape == frame.shape
    assert torch.isfinite(out).all()
    assert out.max() <= 1 and out.min() >= 0


def test_temporal_stabilization_keeps_first_frame_and_reduces_flicker():
    frames = torch.zeros(4, 16, 16, 3)
    frames[1::2] = 1
    out = temporal_stabilize(frames, strength=0.5)
    assert torch.equal(out[0], frames[0])
    assert torch.var(out[1:]) < torch.var(frames[1:])


def test_temporal_flow_input_is_supported_and_shape_preserved():
    frames = torch.rand(3, 12, 14, 3)
    flow = torch.zeros(3, 12, 14, 2)
    out = temporal_stabilize(frames, motion_vectors=flow, strength=0.3)
    assert out.shape == frames.shape
    assert torch.isfinite(out).all()


def test_temporal_mask_can_protect_regions():
    frames = torch.rand(3, 12, 12, 3)
    mask = torch.zeros(3, 12, 12)
    out = temporal_stabilize(frames, mask=mask, strength=0.9)
    assert torch.equal(out, frames)


def test_single_tile_split_avoids_redundant_concatenation(monkeypatch):
    def unexpected_cat(*args, **kwargs):
        raise AssertionError("single-tile path must not concatenate a one-element list")

    monkeypatch.setattr(torch, "cat", unexpected_cat)
    source = torch.rand(1, 64, 64, 3)
    tiles, layout = split_image_tiles(source, tile_size=128, overlap=0)

    assert tiles.shape == (1, 128, 128, 3)
    assert layout["positions"] == [(0, 0, 0, 64, 64)]
    assert torch.equal(tiles[:, :64, :64], source)


def test_tile_split_merge_roundtrip_without_processing():
    source = torch.rand(2, 700, 910, 3)
    tiles, layout = split_image_tiles(source, tile_size=256, overlap=32)
    out = merge_image_tiles(tiles, layout)
    assert tiles.shape[0] > source.shape[0]
    assert out.shape == source.shape
    assert torch.allclose(out, source, atol=1e-5)


def test_tile_merge_supports_uniform_upscale():
    source = torch.rand(1, 280, 390, 3)
    tiles, layout = split_image_tiles(source, tile_size=256, overlap=32)
    enlarged = torch.nn.functional.interpolate(
        tiles.permute(0, 3, 1, 2), scale_factor=2, mode="bilinear", align_corners=False
    ).permute(0, 2, 3, 1)
    merged = merge_image_tiles(enlarged, layout)
    assert merged.shape == (1, 560, 780, 3)


def test_tile_split_validates_overlap_and_layout():
    with pytest.raises(ValueError, match="overlap"):
        split_image_tiles(torch.rand(1, 64, 64, 3), tile_size=128, overlap=80)
    tiles, layout = split_image_tiles(torch.rand(1, 64, 64, 3), tile_size=128, overlap=0)
    with pytest.raises(ValueError, match="tile count"):
        merge_image_tiles(tiles.repeat(2, 1, 1, 1), layout)


def test_prepare_scales_pixel_flow_vectors_to_the_reduced_render_grid():
    frame = torch.zeros(1, 64, 96, 3)
    flow = torch.ones(1, 64, 96, 2)
    result = prepare_neural_render(
        frame, motion_vectors=flow, render_scale=0.5, alignment=1,
    )
    flow_guide = result[4]
    assert flow_guide.shape == (1, 32, 48, 3)
    assert torch.allclose(flow_guide[..., 0], torch.full((1, 32, 48), 0.5))
    assert torch.allclose(flow_guide[..., 1], torch.full((1, 32, 48), 0.5))


def test_temporal_stabilize_uses_supported_compute_dtype_and_preserves_fp16():
    frames = torch.rand(3, 8, 8, 3, dtype=torch.float16)
    flow = torch.zeros(3, 8, 8, 2, dtype=torch.float16)
    result = temporal_stabilize(frames, motion_vectors=flow, strength=0.25)
    assert result.dtype == frames.dtype
    assert result.device == frames.device
    assert result.shape == frames.shape
    assert torch.isfinite(result).all()


def test_neural_render_composite_preserves_fp16_cpu_output():
    frame = torch.rand(1, 24, 24, 3, dtype=torch.float16)
    context = prepare_neural_render(frame)[-1]
    generated = torch.zeros_like(frame)
    result = composite_neural_render(
        context, generated, tone_intensity=1.0, structure_intensity=0.2
    )
    assert result.dtype == frame.dtype
    assert result.device == frame.device
    assert torch.isfinite(result).all()
