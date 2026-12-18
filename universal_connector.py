"""Universal ComfyUI wildcard connector for forwarding arbitrary socket payloads."""
from __future__ import annotations


class AnyType(str):
    """ComfyUI wildcard socket type; compatible with any registered socket type."""

    def __ne__(self, _other):
        return False

    __hash__ = str.__hash__


ANY_TYPE = AnyType("*")


class FlashUniversalConnector:
    """Forward any ComfyUI socket value without changing the payload."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"value": (ANY_TYPE,)}}

    RETURN_TYPES = (ANY_TYPE,)
    RETURN_NAMES = ("value",)
    FUNCTION = "forward"
    CATEGORY = "Flash/Utility/Connectivity"
    DESCRIPTION = (
        "Wildcard connector for passing through any ComfyUI socket payload. It does not "
        "convert types; downstream nodes still receive the original object unchanged."
    )

    def forward(self, value):
        return (value,)


NODE_CLASS_MAPPINGS = {"FlashUniversalConnector": FlashUniversalConnector}
NODE_DISPLAY_NAME_MAPPINGS = {"FlashUniversalConnector": "Flash Universal Connector (Any Type)"}
