from nodes import NODE_CLASS_MAPPINGS


def test_target_resolution_latent_rescale_node_is_registered_and_native():
    node = NODE_CLASS_MAPPINGS["FlashLatentRescale"]
    required = node.INPUT_TYPES()["required"]
    assert required["latent"][0] == "LATENT"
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
    assert node.RETURN_NAMES == ("latent", "actual_width", "actual_height", "rescale_report", "universal_output")


def test_latent_rescale_node_executes_and_returns_native_latent():
    import torch

    node = NODE_CLASS_MAPPINGS["FlashLatentRescale"]()
    latent = {"samples": torch.ones(1, 4, 8, 16), "noise_mask": torch.ones(1, 1, 8, 16)}
    result, width, height, report = node.rescale(
        latent, 64, 64, 8, "contain", "nearest", "zeros", None,
    )
    assert result["samples"].shape == (1, 4, 8, 8)
    assert result["noise_mask"].shape == (1, 1, 8, 8)
    assert (width, height) == (64, 64)
    assert "contain" in report


def test_universal_connector_forwards_the_original_payload():
    node = NODE_CLASS_MAPPINGS["FlashUniversalConnector"]()
    payload = {"arbitrary": object(), "samples": [1, 2, 3]}
    assert node.forward(payload)[0] is payload
