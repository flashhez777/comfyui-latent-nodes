"""Universal wildcard I/O adapter for every registered Flash ComfyUI node.

Native sockets remain typed. Each wrapped node receives one optional wildcard
passthrough input and exposes one wildcard passthrough output. LATENT inputs are
shown first and the UI-facing samples port is presented as latent.
"""
from __future__ import annotations

import copy
from typing import Any

if __package__:
    from .universal_connector import ANY_TYPE
else:  # pragma: no cover - direct local test import
    from universal_connector import ANY_TYPE


def _socket_type(descriptor: Any):
    if isinstance(descriptor, (tuple, list)) and descriptor:
        return descriptor[0]
    return None


def _ordered_group(group: dict, *, rename_samples: bool) -> tuple[dict, dict[str, str]]:
    """Put LATENT sockets first and expose the old samples label as latent."""
    renamed: dict[str, str] = {}
    latent_items, other_items = [], []
    for key, value in group.items():
        socket_type = _socket_type(value)
        public_key = "latent" if rename_samples and key == "samples" and socket_type == "LATENT" else key
        if public_key != key:
            renamed[public_key] = key
        item = (public_key, value)
        (latent_items if socket_type == "LATENT" else other_items).append(item)
    ordered = {}
    for key, value in latent_items + other_items:
        if key in ordered:
            raise RuntimeError(f"Universal I/O adapter found duplicate input socket {key!r}.")
        ordered[key] = value
    return ordered, renamed


def _has_wildcard_input(input_types: dict) -> bool:
    for group_name in ("required", "optional"):
        for descriptor in input_types.get(group_name, {}).values():
            if _socket_type(descriptor) == "*":
                return True
    return False


def wrap_node_class(node_id: str, node_class: type) -> type:
    """Return a ComfyUI-compatible subclass with universal passthrough I/O."""
    if getattr(node_class, "FLASH_UNIVERSAL_IO", False):
        return node_class

    original_inputs = node_class.INPUT_TYPES()
    original_returns = tuple(getattr(node_class, "RETURN_TYPES", ()))
    original_names = tuple(getattr(node_class, "RETURN_NAMES", ()))
    if not original_returns:
        raise RuntimeError(f"{node_id} has no RETURN_TYPES; cannot add universal output.")
    if not original_names:
        original_names = tuple(f"output_{index + 1}" for index in range(len(original_returns)))
    if len(original_names) != len(original_returns):
        raise RuntimeError(f"{node_id} RETURN_TYPES and RETURN_NAMES arity differ.")

    # Existing wildcard connectors already provide arbitrary input and output.
    has_wildcard_output = any(socket_type == "*" for socket_type in original_returns)
    if _has_wildcard_input(original_inputs) and has_wildcard_output:
        return node_class

    original_function = getattr(node_class, "FUNCTION", None)
    if not isinstance(original_function, str) or not callable(getattr(node_class, original_function, None)):
        raise RuntimeError(f"{node_id} has no callable ComfyUI FUNCTION.")

    required_schema = original_inputs.get("required", {})
    optional_schema = original_inputs.get("optional", {})
    _, required_renames = _ordered_group(required_schema, rename_samples=True)
    _, optional_renames = _ordered_group(optional_schema, rename_samples=True)
    renamed_ports = {**required_renames, **optional_renames}

    def input_types(cls):
        schema = copy.deepcopy(original_inputs)
        required = schema.setdefault("required", {})
        optional = schema.setdefault("optional", {})
        required_ordered, _ = _ordered_group(required, rename_samples=True)
        optional_ordered, _ = _ordered_group(optional, rename_samples=True)
        optional_ordered.setdefault("universal_input", (ANY_TYPE,))
        schema["required"] = required_ordered
        schema["optional"] = optional_ordered
        return schema

    def universal_forward(self, universal_input=None, **kwargs):
        # Preserve old Python-call compatibility while ComfyUI uses the clearer
        # public LATENT socket name "latent".
        for public_name, internal_name in renamed_ports.items():
            if public_name in kwargs:
                kwargs[internal_name] = kwargs.pop(public_name)
        result = getattr(self, original_function)(**kwargs)
        if not isinstance(result, tuple):
            if isinstance(result, list):
                result = tuple(result)
            else:
                result = (result,)
        if len(result) != len(original_returns):
            raise RuntimeError(
                f"{node_id}.{original_function} returned {len(result)} values; "
                f"its schema declares {len(original_returns)}."
            )
        return (*result, universal_input)

    output_names = list(original_names)
    for index, (socket_type, output_name) in enumerate(zip(original_returns, output_names)):
        if socket_type == "LATENT" and output_name == "samples":
            output_names[index] = "latent"

    attrs = {
        "__module__": node_class.__module__,
        "__doc__": getattr(node_class, "__doc__", None),
        "INPUT_TYPES": classmethod(input_types),
        "RETURN_TYPES": original_returns + (ANY_TYPE,),
        "RETURN_NAMES": tuple(output_names) + ("universal_output",),
        "FUNCTION": "_flash_universal_forward",
        "FLASH_UNIVERSAL_IO": True,
        "_flash_original_function": original_function,
        "_flash_renamed_ports": renamed_ports,
        "_flash_universal_forward": universal_forward,
    }
    return type(f"{node_class.__name__}UniversalIO", (node_class,), attrs)


def apply_universal_io(node_mappings: dict[str, type]) -> dict[str, type]:
    """Wrap all nodes while preserving aliases that reference the same class."""
    wrapped_classes: dict[type, type] = {}
    for node_id, node_class in tuple(node_mappings.items()):
        if node_class not in wrapped_classes:
            wrapped_classes[node_class] = wrap_node_class(node_id, node_class)
        node_mappings[node_id] = wrapped_classes[node_class]
    return node_mappings
