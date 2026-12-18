from nodes import NODE_CLASS_MAPPINGS


def test_target_resolution_latent_rescale_node_is_registered_and_native():
    node = NODE_CLASS_MAPPINGS["FlashLatentRescale"]
    required = node.INPUT_TYPES()["required"]
    assert required["samples"][0] == "LATENT"
    assert required["target_width"][0] == "INT"
    assert required["target_height"][0] == "INT"
    assert required["fit_mode"][0] == ["stretch", "contain", "cover"]
    assert "vae" in node.INPUT_TYPES()["optional"]
    assert node.RETURN_TYPES[0] == "LATENT"
    assert node.RETURN_TYPES[1:3] == ("INT", "INT")


def test_universal_connector_uses_comfy_wildcard_socket():
    node = NODE_CLASS_MAPPINGS["FlashUniversalConnector"]
    assert node.INPUT_TYPES()["required"]["value"][0] == "*"
    assert node.RETURN_TYPES == ("*",)


def test_latent_rescale_node_exposes_vae_aligned_report():
    node = NODE_CLASS_MAPPINGS["FlashLatentRescale"]
    assert node.RETURN_NAMES == ("samples", "actual_width", "actual_height", "rescale_report")
