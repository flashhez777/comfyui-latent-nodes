from pathlib import Path

import torch

from nodes import NODE_CLASS_MAPPINGS
from optimization_budget import (
    PACKAGE_PAYLOAD_BUDGET_BYTES,
    WORKSPACE_BUDGET_BYTES,
    WORKSPACE_BUDGET_MIB,
    attention_tile_shape,
    clamp_h3_chunk_rows,
    maximum_h3_chunk_rows,
)


def _socket_type(descriptor):
    return descriptor[0] if isinstance(descriptor, (tuple, list)) and descriptor else None


def test_every_registered_node_has_universal_input_and_output():
    for node_id, node in NODE_CLASS_MAPPINGS.items():
        schema = node.INPUT_TYPES()
        inputs = [
            descriptor
            for group_name in ("required", "optional")
            for descriptor in schema.get(group_name, {}).values()
        ]
        has_universal_input = any(_socket_type(item) == "*" for item in inputs)
        has_universal_output = any(item == "*" for item in node.RETURN_TYPES)
        assert has_universal_input, f"{node_id} has no wildcard input"
        assert has_universal_output, f"{node_id} has no wildcard output"
        assert len(node.RETURN_TYPES) == len(node.RETURN_NAMES)


def test_latent_sockets_are_first_and_old_samples_labels_are_hidden():
    for node_id, node in NODE_CLASS_MAPPINGS.items():
        schema = node.INPUT_TYPES()
        for group_name in ("required", "optional"):
            group = schema.get(group_name, {})
            latent_names = [
                name for name, descriptor in group.items()
                if _socket_type(descriptor) == "LATENT"
            ]
            if latent_names:
                assert list(group).index(latent_names[0]) == 0, (
                    f"{node_id} does not put its LATENT input first in {group_name}"
                )
            assert not any(
                name == "samples" and _socket_type(descriptor) == "LATENT"
                for name, descriptor in group.items()
            ), f"{node_id} still exposes the legacy samples socket name"

        for socket_type, output_name in zip(node.RETURN_TYPES, node.RETURN_NAMES):
            assert not (socket_type == "LATENT" and output_name == "samples"), (
                f"{node_id} exposes a LATENT output named samples"
            )


def test_legacy_latent_node_passes_through_arbitrary_payload_and_renames_socket():
    node_class = NODE_CLASS_MAPPINGS["FlashLatentStatistics"]
    assert node_class.INPUT_TYPES()["required"]["latent"][0] == "LATENT"

    sentinel = {"opaque": object()}
    instance = node_class()
    result = getattr(instance, node_class.FUNCTION)(
        latent={"samples": torch.ones(1, 4, 8, 8)},
        universal_input=sentinel,
    )
    assert len(result) == len(node_class.RETURN_TYPES)
    assert result[-1] is sentinel


def test_model_family_optimizer_nodes_are_registered():
    assert {
        "FlashMiniMaxH3Optimizer",
        "FlashWanFluxOptimizer",
    } <= set(NODE_CLASS_MAPPINGS)


def test_40_mib_workspace_budget_clamps_h3_activation_chunks():
    assert WORKSPACE_BUDGET_MIB == 40
    assert WORKSPACE_BUDGET_BYTES == 40 * 1024 * 1024
    assert maximum_h3_chunk_rows() == 1280
    assert clamp_h3_chunk_rows(16384) == (1280, 1280)
    assert clamp_h3_chunk_rows(512) == (512, 1280)


def test_attention_tiles_fit_the_40_mib_flash_workspace():
    for head_dim in (16, 32, 64, 128, 256):
        block_m, block_n, estimated_bytes = attention_tile_shape(head_dim)
        assert block_m in (8, 16, 32, 64)
        assert block_n in (8, 16, 32, 64)
        assert estimated_bytes <= WORKSPACE_BUDGET_BYTES


def test_repository_payload_is_below_40_mib():
    root = Path(__file__).resolve().parents[1]
    excluded = {".git", ".pytest_cache", "__pycache__", ".mypy_cache", ".ruff_cache"}
    payload_bytes = sum(
        path.stat().st_size
        for path in root.rglob("*")
        if path.is_file() and not any(part in excluded for part in path.parts)
    )
    assert payload_bytes <= PACKAGE_PAYLOAD_BUDGET_BYTES, (
        f"Repository payload is {payload_bytes:,} bytes; "
        f"40 MiB budget is {PACKAGE_PAYLOAD_BUDGET_BYTES:,} bytes."
    )
