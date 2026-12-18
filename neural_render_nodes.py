"""ComfyUI nodes for model-agnostic, DLSS-inspired neural-render workflows.

These nodes prepare guide buffers, compose outputs from any connected image model,
provide temporal stabilization, and split/merge tiles for lower peak VRAM use.
They do not load or claim to implement NVIDIA DLSS 5.
"""
from __future__ import annotations

try:
    from .neural_render_ops import (
        composite_neural_render,
        merge_image_tiles,
        prepare_neural_render,
        split_image_tiles,
        temporal_stabilize,
    )
except ImportError:  # pragma: no cover - direct local test import
    from neural_render_ops import (
        composite_neural_render,
        merge_image_tiles,
        prepare_neural_render,
        split_image_tiles,
        temporal_stabilize,
    )


class FlashNeuralRenderPrep:
    """Prepare aligned scene guides and a source-preserving render context."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "frame": ("IMAGE",),
                "render_scale": ("FLOAT", {"default": 1.0, "min": 0.125, "max": 1.0, "step": 0.025}),
                "alignment": ([1, 2, 4, 8, 16, 32, 64],),
            },
            "optional": {
                "depth": ("IMAGE",),
                "normals": ("IMAGE",),
                "albedo": ("IMAGE",),
                "motion_vectors": ("IMAGE",),
                "region_mask": ("MASK",),
            },
        }

    RETURN_TYPES = (
        "IMAGE", "IMAGE", "IMAGE", "IMAGE", "IMAGE", "MASK", "FLASH_RENDER_CONTEXT"
    )
    RETURN_NAMES = (
        "render_frame", "depth_guide", "normal_guide", "albedo_guide",
        "motion_guide", "edit_mask", "render_context",
    )
    FUNCTION = "prepare"
    CATEGORY = "Flash/Neural Rendering/Guidance"
    DESCRIPTION = (
        "Prepare frame, depth, normals, albedo, motion and edit-mask guides for a connected "
        "ComfyUI image model. Scale below 1 reduces inference resolution. Not NVIDIA DLSS 5."
    )

    def prepare(
        self, frame, render_scale, alignment, depth=None, normals=None, albedo=None,
        motion_vectors=None, region_mask=None,
    ):
        return prepare_neural_render(
            frame,
            depth=depth,
            normals=normals,
            albedo=albedo,
            motion_vectors=motion_vectors,
            region_mask=region_mask,
            render_scale=render_scale,
            alignment=alignment,
        )


class FlashNeuralRenderComposite:
    """Restore generated output and preserve masked source structure and detail."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "render_context": ("FLASH_RENDER_CONTEXT",),
                "generated_image": ("IMAGE",),
                "tone_intensity": ("FLOAT", {"default": 0.8, "min": 0.0, "max": 1.0, "step": 0.01}),
                "structure_intensity": ("FLOAT", {"default": 0.25, "min": 0.0, "max": 1.0, "step": 0.01}),
                "detail_radius": ([1, 2, 3, 4, 5, 7],),
            },
            "optional": {"edit_mask": ("MASK",)},
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("rendered_image",)
    FUNCTION = "composite"
    CATEGORY = "Flash/Neural Rendering/Composition"
    DESCRIPTION = (
        "Composite any model output at source resolution, protect masked regions, and "
        "reintroduce original high-frequency details. DLSS-inspired controls, not DLSS 5."
    )

    def composite(
        self, render_context, generated_image, tone_intensity, structure_intensity,
        detail_radius, edit_mask=None,
    ):
        return (
            composite_neural_render(
                render_context,
                generated_image,
                tone_intensity=tone_intensity,
                structure_intensity=structure_intensity,
                detail_radius=detail_radius,
                mask=edit_mask,
            ),
        )


class FlashTemporalStabilize:
    """Causally reduce frame-to-frame flicker, optionally using backward flow."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "frames": ("IMAGE",),
                "strength": ("FLOAT", {"default": 0.25, "min": 0.0, "max": 0.95, "step": 0.01}),
            },
            "optional": {
                "motion_vectors": ("IMAGE",),
                "mask": ("MASK",),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("stabilized_frames",)
    FUNCTION = "stabilize"
    CATEGORY = "Flash/Neural Rendering/Temporal"
    DESCRIPTION = (
        "Causally stabilize a frame batch. Motion vectors, when supplied, must be backward "
        "pixel displacements from each current frame into the previous frame."
    )

    def stabilize(self, frames, strength, motion_vectors=None, mask=None):
        return (temporal_stabilize(frames, motion_vectors=motion_vectors, mask=mask, strength=strength),)


class FlashRenderTileSplit:
    """Split image batches into overlapping, edge-padded tiles for low-VRAM model passes."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "tile_size": ("INT", {"default": 512, "min": 64, "max": 4096, "step": 64}),
                "overlap": ("INT", {"default": 64, "min": 0, "max": 1024, "step": 8}),
            }
        }

    RETURN_TYPES = ("IMAGE", "FLASH_TILE_LAYOUT")
    RETURN_NAMES = ("tiles", "layout")
    FUNCTION = "split"
    CATEGORY = "Flash/Neural Rendering/Optimization"
    DESCRIPTION = (
        "Create fixed-size overlapping tiles so an image model can process smaller batches. "
        "Connect the layout to Flash Render Tile Merge after processing."
    )

    def split(self, image, tile_size, overlap):
        return split_image_tiles(image, tile_size=tile_size, overlap=overlap)


class FlashRenderTileMerge:
    """Feather processed tiles into one seamless image or upscaled result."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"tiles": ("IMAGE",), "layout": ("FLASH_TILE_LAYOUT",)}}

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("merged_image",)
    FUNCTION = "merge"
    CATEGORY = "Flash/Neural Rendering/Optimization"
    DESCRIPTION = "Blend overlapping model tiles and reconstruct the original canvas dimensions."

    def merge(self, tiles, layout):
        return (merge_image_tiles(tiles, layout),)


NODE_CLASS_MAPPINGS = {
    "FlashNeuralRenderPrep": FlashNeuralRenderPrep,
    "FlashNeuralRenderComposite": FlashNeuralRenderComposite,
    "FlashTemporalStabilize": FlashTemporalStabilize,
    "FlashRenderTileSplit": FlashRenderTileSplit,
    "FlashRenderTileMerge": FlashRenderTileMerge,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "FlashNeuralRenderPrep": "Flash Neural Render Prep (DLSS-style)",
    "FlashNeuralRenderComposite": "Flash Neural Render Composite",
    "FlashTemporalStabilize": "Flash Temporal Stabilize",
    "FlashRenderTileSplit": "Flash Render Tile Split",
    "FlashRenderTileMerge": "Flash Render Tile Merge",
}
