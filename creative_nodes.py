"""Flash Creative Nodes: 200 model-agnostic ComfyUI utility nodes."""

if __package__:
    from .creative_nodes_specs import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS, NODE_SPECS
else:  # pragma: no cover - direct local test import
    from creative_nodes_specs import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS, NODE_SPECS

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "NODE_SPECS"]
