from __future__ import annotations

import torch
import torch.nn.functional as F

if __package__:
    from .creative_nodes_common import _image_nchw, _mask_nchw, _mask_out, _box_blur, _gaussian_blur
else:  # pragma: no cover
    from creative_nodes_common import _image_nchw, _mask_nchw, _mask_out, _box_blur, _gaussian_blur


def _exec_mask(operation: str, **kw):
    if operation == "from_luma":
        image, _ = _image_nchw(kw["image"])
        rgb = image[:, :3]
        lum = rgb[:, 0:1] * 0.2126 + rgb[:, 1:2] * 0.7152 + rgb[:, 2:3] * 0.0722 if rgb.shape[1] >= 3 else rgb.mean(1, keepdim=True)
        return (lum[:, 0].clamp(0, 1),)
    if operation == "from_channel":
        image, _ = _image_nchw(kw["image"])
        index = {"red": 0, "green": 1, "blue": 2}[kw["channel"]]
        if image.shape[1] <= index:
            raise ValueError("Selected image channel is unavailable.")
        return (image[:, index].clamp(0, 1),)
    if operation in {"add", "subtract", "multiply", "maximum", "minimum", "difference", "union", "intersection", "xor", "blend"}:
        a, rank = _mask_nchw(kw["mask_a"])
        b, _ = _mask_nchw(kw["mask_b"])
        if b.shape[0] == 1 and a.shape[0] > 1:
            b = b.expand(a.shape[0], -1, -1, -1)
        if a.shape[0] != b.shape[0]:
            raise ValueError("Mask batches must match or one mask must contain one item.")
        if b.shape[-2:] != a.shape[-2:]:
            b = F.interpolate(b, size=a.shape[-2:], mode="bilinear", align_corners=False)
        if operation == "add":
            out = a + b
        elif operation == "subtract":
            out = a - b
        elif operation == "multiply":
            out = a * b
        elif operation in {"maximum", "union"}:
            out = torch.maximum(a, b)
        elif operation in {"minimum", "intersection"}:
            out = torch.minimum(a, b)
        elif operation == "difference":
            out = torch.abs(a - b)
        elif operation == "xor":
            out = torch.abs((a >= 0.5).float() - (b >= 0.5).float())
        else:
            out = a * (1.0 - float(kw["weight"])) + b * float(kw["weight"])
        return (_mask_out(out, rank),)
    if operation in {"gradient_horizontal", "gradient_vertical", "radial", "checkerboard", "stripes", "circle", "border", "vignette"}:
        h, w = int(kw["height"]), int(kw["width"])
        if h < 1 or w < 1 or h * w > 16_777_216:
            raise ValueError("Generated mask dimensions must be positive and at most 16,777,216 pixels.")
        y = torch.linspace(0, 1, h)
        x = torch.linspace(0, 1, w)
        yy, xx = torch.meshgrid(y, x, indexing="ij")
        if operation == "gradient_horizontal":
            out = xx
        elif operation == "gradient_vertical":
            out = yy
        elif operation == "radial":
            out = (1.0 - torch.sqrt((xx - .5).square() + (yy - .5).square()) * float(kw["scale"]) / 8.0).clamp(0, 1)
        elif operation == "checkerboard":
            out = (((xx * float(kw["scale"]) + yy * float(kw["scale"])).floor().long() % 2) == 0).float()
        elif operation == "stripes":
            out = ((xx * float(kw["scale"]) * 2).floor().long() % 2 == 0).float()
        elif operation == "circle":
            out = (torch.sqrt((xx - .5).square() + (yy - .5).square()) <= .35).float()
        elif operation == "border":
            out = ((xx < .08) | (xx > .92) | (yy < .08) | (yy > .92)).float()
        else:
            out = (1.0 - torch.sqrt((xx - .5).square() + (yy - .5).square()) * 1.8).clamp(0, 1)
        return (out.unsqueeze(0),)

    mask, rank = _mask_nchw(kw["mask"])
    amount = float(kw.get("amount", 1.0))
    radius = int(kw.get("radius", max(1, round(amount))))
    if operation == "invert":
        out = 1.0 - mask
    elif operation == "threshold":
        out = (mask >= float(kw["level"])).float()
    elif operation in {"blur", "feather", "gaussian_blur"}:
        out = _box_blur(mask, radius) if operation == "blur" else _gaussian_blur(mask, radius)
    elif operation in {"grow", "dilate", "morph_close"}:
        dilated = F.max_pool2d(mask, radius * 2 + 1, stride=1, padding=radius)
        out = -F.max_pool2d(-dilated, radius * 2 + 1, stride=1, padding=radius) if operation == "morph_close" else dilated
    elif operation in {"shrink", "erode", "morph_open"}:
        eroded = -F.max_pool2d(-mask, radius * 2 + 1, stride=1, padding=radius)
        out = F.max_pool2d(eroded, radius * 2 + 1, stride=1, padding=radius) if operation == "morph_open" else eroded
    elif operation == "normalize":
        low = mask.amin(dim=(2, 3), keepdim=True)
        high = mask.amax(dim=(2, 3), keepdim=True)
        out = (mask - low) / (high - low).clamp_min(1e-8)
    elif operation == "posterize":
        levels = max(2, int(round(amount)))
        out = torch.round(mask.clamp(0, 1) * (levels - 1)) / (levels - 1)
    elif operation == "remap":
        out = (mask - .5) * amount + .5
    elif operation == "strength":
        out = mask * amount
    elif operation == "resize":
        out = F.interpolate(mask, size=(int(kw["height"]), int(kw["width"])), mode="bilinear", align_corners=False)
    else:
        raise KeyError(f"Unknown mask operation: {operation}")
    return (_mask_out(out, rank),)
