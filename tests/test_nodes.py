from nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS


def test_all_nodes_are_registered_with_display_names():
    assert len(NODE_CLASS_MAPPINGS) == 13
    assert set(NODE_CLASS_MAPPINGS) == set(NODE_DISPLAY_NAME_MAPPINGS)


def test_nodes_expose_comfy_execution_contract():
    for node in NODE_CLASS_MAPPINGS.values():
        assert callable(node.INPUT_TYPES)
        assert node.RETURN_TYPES
        assert isinstance(node.FUNCTION, str)
        assert callable(getattr(node, node.FUNCTION))


def test_legacy_latent_nodes_remain_registered():
    expected = {
        "FlashLatentScale", "FlashLatentResize", "FlashLatentBlend",
        "FlashLatentMaskedBlend", "FlashLatentNoise", "FlashLatentNormalize",
        "FlashLatentSharpen", "FlashLatentStatistics",
    }
    assert expected <= set(NODE_CLASS_MAPPINGS)
