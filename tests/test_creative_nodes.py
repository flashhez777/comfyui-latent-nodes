import torch

from creative_nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS, NODE_SPECS


def _image(batch=2, height=8, width=8):
    return torch.linspace(0, 1, batch * height * width * 3).reshape(batch, height, width, 3)


def test_exactly_200_distinct_creative_nodes_are_registered():
    assert len(NODE_SPECS) == 200
    assert len(NODE_CLASS_MAPPINGS) == 200
    assert len(NODE_DISPLAY_NAME_MAPPINGS) == 200
    assert len(set(NODE_CLASS_MAPPINGS)) == 200
    assert set(NODE_CLASS_MAPPINGS) == set(NODE_DISPLAY_NAME_MAPPINGS)


def test_every_creative_node_exposes_a_valid_comfy_contract():
    for node in NODE_CLASS_MAPPINGS.values():
        assert callable(node.INPUT_TYPES)
        assert node.RETURN_TYPES
        assert len(node.RETURN_TYPES) == len(node.RETURN_NAMES)
        assert callable(getattr(node, node.FUNCTION))
        assert node.CATEGORY.startswith("Flash/Creative/")


def test_image_grayscale_and_channel_extraction_return_comfy_layouts():
    image = _image()
    gray = NODE_CLASS_MAPPINGS["FlashImageGrayscale"]().execute(image=image)[0]
    red = NODE_CLASS_MAPPINGS["FlashImageExtractChannel"]().execute(image=image, channel="red")[0]
    assert gray.shape == image.shape
    assert red.shape == image.shape[:3]
    assert torch.allclose(gray[..., 0], gray[..., 1])
    assert torch.allclose(gray[..., 1], gray[..., 2])


def test_seeded_image_grain_is_repeatable_without_mutating_input():
    image = _image()
    before = image.clone()
    node = NODE_CLASS_MAPPINGS["FlashImageFilmGrain"]()
    first = node.execute(image=image, amount=0.1, seed=123)[0]
    second = node.execute(image=image, amount=0.1, seed=123)[0]
    assert torch.equal(first, second)
    assert torch.equal(image, before)


def test_mask_morphology_and_pattern_generator_are_bounded():
    source = torch.zeros(1, 16, 16)
    source[:, 7:9, 7:9] = 1
    grown = NODE_CLASS_MAPPINGS["FlashMaskGrow"]().execute(mask=source, radius=2)[0]
    gradient = NODE_CLASS_MAPPINGS["FlashMaskGradientHorizontal"]().execute(width=16, height=8, scale=8)[0]
    assert grown.sum() > source.sum()
    assert gradient.shape == (1, 8, 16)
    assert torch.all((gradient >= 0) & (gradient <= 1))


def test_mask_from_luminance_uses_image_socket_and_comfy_mask_shape():
    image = _image(batch=1, height=5, width=7)
    mask = NODE_CLASS_MAPPINGS["FlashMaskFromLuminance"]().execute(image=image)[0]
    assert mask.shape == (1, 5, 7)


def test_latent_operations_preserve_metadata_and_seeded_noise_is_repeatable():
    latent = {"samples": torch.ones(2, 4, 8, 8), "noise_mask": torch.ones(2, 8, 8), "type": "image"}
    scaled = NODE_CLASS_MAPPINGS["FlashLatentScaleAdvanced"]().execute(samples=latent, value=2.0)[0]
    node = NODE_CLASS_MAPPINGS["FlashLatentGaussianNoise"]()
    first = node.execute(samples=latent, amount=0.2, seed=99)[0]
    second = node.execute(samples=latent, amount=0.2, seed=99)[0]
    assert torch.equal(scaled["samples"], torch.full_like(latent["samples"], 2.0))
    assert scaled["noise_mask"] is latent["noise_mask"]
    assert torch.equal(first["samples"], second["samples"])
    assert first["type"] == "image"


def test_spatial_latent_nodes_reject_typed_non_spatial_layouts():
    latent = {"samples": torch.ones(1, 8, 12), "type": "audio"}
    node = NODE_CLASS_MAPPINGS["FlashLatentFlipHorizontal"]()
    try:
        node.execute(samples=latent)
    except ValueError as exc:
        assert "image/video" in str(exc)
    else:
        raise AssertionError("Expected model-specific audio latent to be rejected")


def test_conditioning_strength_preserves_metadata_and_scales_embedding():
    embedding = torch.ones(1, 4, 8)
    metadata = {"pooled_output": torch.ones(1, 8), "tag": "keep"}
    conditioning = [[embedding, metadata]]
    result = NODE_CLASS_MAPPINGS["FlashConditioningStrength"]().execute(conditioning=conditioning, strength=0.25)[0]
    assert torch.allclose(result[0][0], torch.full_like(embedding, 0.25))
    assert result[0][1]["tag"] == "keep"
    assert result[0][1]["pooled_output"] is metadata["pooled_output"]


def test_batch_shuffle_is_deterministic_and_select_returns_singleton_batch():
    image = _image(batch=5, height=2, width=2)
    node = NODE_CLASS_MAPPINGS["FlashImageBatchShuffle"]()
    first = node.execute(image=image, seed=17)[0]
    second = node.execute(image=image, seed=17)[0]
    selected = NODE_CLASS_MAPPINGS["FlashImageBatchSelect"]().execute(image=image, index=2)[0]
    assert torch.equal(first, second)
    assert selected.shape[0] == 1
    assert torch.equal(selected[0], image[2])


def test_text_and_math_nodes_cover_prompt_helpers_and_reject_zero_division():
    text = NODE_CLASS_MAPPINGS["FlashTextSlug"]().execute(text="Flash Nodes / Hello World!")[0]
    count = NODE_CLASS_MAPPINGS["FlashTextWordCount"]().execute(text="one two three")[0]
    smooth = NODE_CLASS_MAPPINGS["FlashMathSmoothstep"]().execute(value=0.5, minimum=0.0, maximum=1.0)[0]
    assert text == "flash-nodes-hello-world"
    assert count == 3
    assert abs(smooth - 0.5) < 1e-8
    try:
        NODE_CLASS_MAPPINGS["FlashMathDivide"]().execute(a=2, b=0)
    except ValueError as exc:
        assert "zero" in str(exc).lower()
    else:
        raise AssertionError("Division by zero must be rejected")


def test_procedural_image_generators_emit_rgb_comfy_images():
    image = NODE_CLASS_MAPPINGS["FlashGeneratorCheckerboard"]().execute(width=13, height=9, scale=4)[0]
    assert image.shape == (1, 9, 13, 3)
    assert image.dtype == torch.float32
    assert float(image.min()) >= 0 and float(image.max()) <= 1
