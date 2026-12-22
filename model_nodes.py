"""Public ComfyUI registry for 200 model-family-specific Flash nodes."""

if __package__:
    from .model_specific_specs import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS, NODE_SPECS
else:  # pragma: no cover - direct local test import
    from model_specific_specs import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS, NODE_SPECS

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "NODE_SPECS"]
