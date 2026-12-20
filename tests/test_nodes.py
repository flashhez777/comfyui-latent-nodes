import torch

from neural_render_nodes import NODE_CLASS_MAPPINGS as RENDER_NODES
from neural_render_ops import (
    merge_image_tiles_streaming,
    split_image_tiles_streaming,
)


def test_streaming_tile_shatter_emits_individual_cpu_tiles_without_batch_concat():
    source = torch.rand(1, 100, 130, 3)
    tiles, layout = split_image_tiles_streaming(
        source, tile_size=64, overlap=16, storage_device="cpu"
    )
    assert isinstance(tiles, list)
    assert len(tiles) == len(layout["positions"])
    assert len(tiles) > 1
    assert all(tile.shape == (1, 64, 64, 3) for tile in tiles)
    assert all(tile.device.type == "cpu" for tile in tiles)


def test_streaming_tile_reassembly_roundtrips_with_overlaps():
    source = torch.rand(2, 100, 130, 3)
    tiles, layout = split_image_tiles_streaming(
        source, tile_size=64, overlap=16, storage_device="cpu"
    )
    merged = merge_image_tiles_streaming(tiles, layout, output_device="cpu")
    assert merged.shape == source.shape
    assert torch.allclose(merged, source, atol=1e-5)


def test_streaming_tile_reassembly_accepts_uniform_upscaled_tiles():
    source = torch.rand(1, 96, 128, 3)
    tiles, layout = split_image_tiles_streaming(
        source, tile_size=64, overlap=16, storage_device="cpu"
    )
    enlarged = [
        torch.nn.functional.interpolate(
            tile.permute(0, 3, 1, 2),
            scale_factor=2,
            mode="bilinear",
            align_corners=False,
        ).permute(0, 2, 3, 1)
        for tile in tiles
    ]
    merged = merge_image_tiles_streaming(enlarged, layout, output_device="cpu")
    assert merged.shape == (1, 192, 256, 3)


def test_streaming_tile_nodes_use_comfyui_list_execution_contract():
    shatter = RENDER_NODES["FlashRenderTileShatter"]
    reassemble = RENDER_NODES["FlashRenderTileReassemble"]
    assert shatter.OUTPUT_IS_LIST == (True, False)
    assert reassemble.INPUT_IS_LIST is True
    assert reassemble.RETURN_TYPES == ("IMAGE",)


def test_h3_sage_and_aimdo_nodes_are_registered():
    expected = {"FlashH3SageAttentionPatch", "FlashH3AIMDOResidencyLimiter"}
    assert expected <= set(NODE_CLASS_MAPPINGS)
    for key in expected:
        node = NODE_CLASS_MAPPINGS[key]
        assert key in NODE_DISPLAY_NAME_MAPPINGS
        assert node.RETURN_TYPES == ("MODEL", "STRING")


def test_comfy_memory_diagnostics_is_registered():
    node = NODE_CLASS_MAPPINGS["FlashComfyMemoryDiagnostics"]
    assert node.RETURN_TYPES == ("STRING", "STRING")
    assert callable(getattr(node, node.FUNCTION))
