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


NODE_CLASS_MAPPINGS = {
    "FlashUniversalConnector": FlashUniversalConnector,
    "FlashUniversalMultiConnector": FlashUniversalMultiConnector,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "FlashUniversalConnector": "Flash Universal Connector (Any Type)",
    "FlashUniversalMultiConnector": "Flash Universal Multi Connector (3 × Any Type)",
}


class FlashUniversalMultiConnector:
    """Route up to three arbitrary ComfyUI payloads through wildcard sockets.

    This node is a pass-through router, not a type converter or value merger.
    Each output preserves the exact Python object received by its matching input.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {},
            "optional": {
                "value_a": (ANY_TYPE,),
                "value_b": (ANY_TYPE,),
                "value_c": (ANY_TYPE,),
            },
        }

    RETURN_TYPES = (ANY_TYPE, ANY_TYPE, ANY_TYPE)
    RETURN_NAMES = ("value_a", "value_b", "value_c")
    FUNCTION = "forward"
    CATEGORY = "Flash/Utility/Connectivity"
    DESCRIPTION = (
        "Three independent wildcard pass-through channels. Connect LATENT, IMAGE, "
        "MASK, MODEL, CONDITIONING, VAE, AUDIO, VIDEO or other ComfyUI socket types "
        "and each channel forwards its original payload unchanged. No conversion "
        "or cross-channel mixing is performed."
    )

    def forward(self, value_a=None, value_b=None, value_c=None):
        return (value_a, value_b, value_c)


