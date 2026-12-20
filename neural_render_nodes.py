"""ComfyUI nodes for model-agnostic, DLSS-inspired neural-render workflows.

These nodes prepare guide buffers, compose outputs from any connected image model,
provide temporal stabilization, and split/merge tiles for lower peak VRAM use.
They do not load or claim to implement NVIDIA DLSS 5.
"""
from __future__ import annotations

if __package__:
    from .neural_render_ops import (
        composite_neural_render,
        merge_image_tiles,
        prepare_neural_render,
        split_image_tiles,
        split_image_tiles_streaming,
        merge_image_tiles_streaming,
        temporal_stabilize,
    )
else:  # pragma: no cover - direct local test import
    from neural_render_ops import (
        composite_neural_render,
        merge_image_tiles,
        merge_image_tiles_streaming,
        prepare_neural_render,
        split_image_tiles,
        split_image_tiles_streaming,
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


class FlashRenderTileShatter:
    """Emit a list of independent image tiles for sequential downstream execution."""

    OUTPUT_IS_LIST = (True, False)

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "tile_size": ("INT", {"default": 512, "min": 64, "max": 4096, "step": 64}),
                "overlap": ("INT", {"default": 64, "min": 0, "max": 1024, "step": 8}),
                "storage_device": (["CPU (low VRAM)", "Keep source device"],),
            }
        }

    RETURN_TYPES = ("IMAGE", "FLASH_TILE_LAYOUT")
    RETURN_NAMES = ("tile_list", "layout")
    FUNCTION = "shatter"
    CATEGORY = "Flash/Neural Rendering/Optimization"
    DESCRIPTION = (
        "Split an image into overlapping tiles and emit each as a separate list item. "
        "ComfyUI executes downstream single-image nodes once per tile. CPU storage is "
        "the low-VRAM default; the entire tile batch is never concatenated on the GPU."
    )

    def shatter(self, image, tile_size, overlap, storage_device="CPU (low VRAM)"):
        target = "cpu" if storage_device == "CPU (low VRAM)" else "source"
        return split_image_tiles_streaming(
            image, tile_size=tile_size, overlap=overlap, storage_device=target
        )


class FlashRenderTileReassemble:
    """Consume list-executed tile results and blend them into one image."""

    INPUT_IS_LIST = True

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "tiles": ("IMAGE",),
                "layout": ("FLASH_TILE_LAYOUT",),
                "output_device": (["CPU (low VRAM)", "Restore source device"],),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("merged_image",)
    FUNCTION = "reassemble"
    CATEGORY = "Flash/Neural Rendering/Optimization"
    DESCRIPTION = (
        "Reassemble list-executed tiles with overlap feathering. Blending accumulates "
        "on CPU one tile at a time; output remains CPU-resident by default."
    )

    def reassemble(self, tiles, layout, output_device="CPU (low VRAM)"):
        if isinstance(layout, (list, tuple)):
            if len(layout) != 1:
                raise ValueError("The tile layout input must contain exactly one layout.")
            layout = layout[0]
        if isinstance(output_device, (list, tuple)):
            if len(output_device) != 1:
                raise ValueError("The output_device input must contain exactly one value.")
            output_device = output_device[0]
        target = "cpu" if output_device == "CPU (low VRAM)" else "source"
        return (merge_image_tiles_streaming(tiles, layout, output_device=target),)


NODE_CLASS_MAPPINGS = {
    "FlashNeuralRenderPrep": FlashNeuralRenderPrep,
    "FlashNeuralRenderComposite": FlashNeuralRenderComposite,
    "FlashTemporalStabilize": FlashTemporalStabilize,
    "FlashRenderTileSplit": FlashRenderTileSplit,
    "FlashRenderTileMerge": FlashRenderTileMerge,
    "FlashRenderTileShatter": FlashRenderTileShatter,
    "FlashRenderTileReassemble": FlashRenderTileReassemble,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "FlashNeuralRenderPrep": "Flash Neural Render Prep (DLSS-style)",
    "FlashNeuralRenderComposite": "Flash Neural Render Composite",
    "FlashTemporalStabilize": "Flash Temporal Stabilize",
    "FlashRenderTileSplit": "Flash Render Tile Split",
    "FlashRenderTileMerge": "Flash Render Tile Merge",
    "FlashRenderTileShatter": "Flash Render Tile Shatter (Streaming)",
    "FlashRenderTileReassemble": "Flash Render Tile Reassemble (Streaming)",
}
