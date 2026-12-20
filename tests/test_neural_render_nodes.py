from neural_render_nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS


def test_neural_render_nodes_are_registered():
    expected = {
        "FlashNeuralRenderPrep", "FlashNeuralRenderComposite", "FlashTemporalStabilize",
        "FlashRenderTileSplit", "FlashRenderTileMerge", "FlashRenderTileShatter", "FlashRenderTileReassemble",
    }
    assert expected <= set(NODE_CLASS_MAPPINGS)
    for key in expected:
        node = NODE_CLASS_MAPPINGS[key]
        assert key in NODE_DISPLAY_NAME_MAPPINGS
        assert callable(node.INPUT_TYPES)
        assert callable(getattr(node, node.FUNCTION))


def test_render_prep_exposes_scene_guides_and_context():
    node = NODE_CLASS_MAPPINGS["FlashNeuralRenderPrep"]
    assert node.RETURN_TYPES[-1] == "FLASH_RENDER_CONTEXT"
    assert "depth" in node.INPUT_TYPES()["optional"]
    assert "motion_vectors" in node.INPUT_TYPES()["optional"]


def test_tile_nodes_use_matching_custom_layout_type():
    splitter = NODE_CLASS_MAPPINGS["FlashRenderTileSplit"]
    merger = NODE_CLASS_MAPPINGS["FlashRenderTileMerge"]
    assert splitter.RETURN_TYPES[1] == "FLASH_TILE_LAYOUT"
    assert merger.INPUT_TYPES()["required"]["layout"] == ("FLASH_TILE_LAYOUT",)
