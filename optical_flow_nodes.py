"""GPU-independent optical-flow frame interpolation ComfyUI node."""
from __future__ import annotations

if __package__:
    from .optical_flow_ops import interpolate_frames
else:  # pragma: no cover - direct local test import
    from optical_flow_ops import interpolate_frames
class FlashOpticalFlowFrameInterpolator:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "images": ("IMAGE",),
            "multiplier": ([2, 3, 4],),
            "motion": (["auto", "dis", "farneback", "none"],),
            "scene_change_threshold": (
                "FLOAT", {"default": 0.24, "min": 0.01, "max": 1.0, "step": 0.01}
            ),
        }}

    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("interpolated_images", "interpolation_report")
    FUNCTION = "interpolate"
    CATEGORY = "Flash/Neural Rendering/Video"
    DESCRIPTION = (
        "Create intermediate frames using CPU OpenCV DIS/Farneback optical flow. Works with "
        "ComfyUI builds on any GPU vendor or CPU because flow runs on CPU. Falls back "
        "to linear blends when OpenCV is missing or a scene cut is detected; not AI generation."
    )

    def interpolate(self, images, multiplier, motion, scene_change_threshold):
        return interpolate_frames(
            images, multiplier=int(multiplier), motion=motion,
            scene_change_threshold=float(scene_change_threshold),
        )


NODE_CLASS_MAPPINGS = {
    "FlashOpticalFlowFrameInterpolator": FlashOpticalFlowFrameInterpolator,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "FlashOpticalFlowFrameInterpolator": "Flash Optical Flow Frame Interpolator",
}
