from __future__ import annotations

import math
import torch
import torch.nn.functional as F

if __package__:
    from .creative_nodes_common import _image_nchw, _image_out, _mask_nchw, _align_image_pair, _resize_nchw, _box_blur, _gaussian_blur, _seeded_noise
else:  # pragma: no cover
    from creative_nodes_common import _image_nchw, _image_out, _mask_nchw, _align_image_pair, _resize_nchw, _box_blur, _gaussian_blur, _seeded_noise

def _exec_image(operation: str, **kw):
    if operation in {"rgb_merge"}:
        masks = [_mask_nchw(kw[name])[0] for name in ("red", "green", "blue")]
        batch, height, width = masks[0].shape[0], masks[0].shape[-2], masks[0].shape[-1]
        channels = []
        for channel in masks:
            if channel.shape[0] == 1 and batch > 1:
                channel = channel.expand(batch, -1, -1, -1)
            if channel.shape[-2:] != (height, width):
                channel = F.interpolate(channel, size=(height, width), mode="bilinear", align_corners=False)
            channels.append(channel)
        return (torch.cat(channels, dim=1).movedim(1, -1).clamp(0, 1),)
    if operation in {"blend", "screen", "multiply", "add", "maximum", "minimum", "difference", "mask_blend"}:
        a, b, dtype = _align_image_pair(kw["image_a"], kw["image_b"])
        if operation == "blend": out = a * (1.0 - kw["weight"]) + b * kw["weight"]
        elif operation == "screen": out = 1.0 - (1.0 - a) * (1.0 - b)
        elif operation == "multiply": out = a * b
        elif operation == "add": out = a + b
        elif operation == "maximum": out = torch.maximum(a, b)
        elif operation == "minimum": out = torch.minimum(a, b)
        elif operation == "difference": out = torch.abs(a - b)
        else:
            mask, _ = _mask_nchw(kw["mask"])
            if mask.shape[0] == 1 and a.shape[0] > 1: mask = mask.expand(a.shape[0], -1, -1, -1)
            if mask.shape[-2:] != a.shape[-2:]: mask = F.interpolate(mask, size=a.shape[-2:], mode="bilinear", align_corners=False)
            alpha = mask.clamp(0, 1) * float(kw["strength"])
            out = a * (1.0 - alpha) + b * alpha
        return (_image_out(out, dtype),)

    image = kw.get("image")
    x, dtype = _image_nchw(image)
    value = float(kw.get("value", kw.get("amount", 1.0)))
    rgb = x[:, :3] if x.shape[1] >= 3 else x
    if operation == "exposure": x = x * (2.0 ** value)
    elif operation == "brightness": x = x + value
    elif operation == "contrast":
        mean = x.mean(dim=(2, 3), keepdim=True); x = (x - mean) * (1.0 + value) + mean
    elif operation == "saturation":
        if x.shape[1] >= 3:
            lum = (rgb[:, 0:1] * 0.2126 + rgb[:, 1:2] * 0.7152 + rgb[:, 2:3] * 0.0722)
            x = torch.cat((lum + (rgb - lum) * (1 + value), x[:, 3:]), dim=1)
    elif operation == "temperature" or operation == "white_balance":
        if x.shape[1] >= 3:
            rgb = rgb.clone(); rgb[:, 0] += value * 0.15; rgb[:, 2] -= value * 0.15
            x = torch.cat((rgb, x[:, 3:]), dim=1)
    elif operation == "tint":
        if x.shape[1] >= 3:
            rgb = rgb.clone(); rgb[:, 1] += value * 0.15
            x = torch.cat((rgb, x[:, 3:]), dim=1)
    elif operation == "hue_shift":
        if x.shape[1] >= 3:
            # Rotate RGB around the neutral gray axis (Rodrigues' formula).
            angle = value * math.pi
            root = 1.0 / math.sqrt(3.0)
            axis = torch.tensor([root, root, root], device=x.device, dtype=x.dtype)
            matrix = (torch.eye(3, device=x.device, dtype=x.dtype) * math.cos(angle)
                      + (1 - math.cos(angle)) * torch.outer(axis, axis)
                      + torch.tensor([[0, -root, root], [root, 0, -root], [-root, root, 0]], device=x.device, dtype=x.dtype) * math.sin(angle))
            rgb = torch.einsum("ij,bjhw->bihw", matrix, rgb)
            x = torch.cat((rgb, x[:, 3:]), dim=1)
    elif operation == "gamma":
        gamma = max(0.05, float(kw.get("value", 1.0))); x = x.clamp(0, 1).pow(1.0 / gamma)
    elif operation == "solarize": x = torch.where(x >= float(kw["level"]), 1.0 - x, x)
    elif operation == "threshold":
        lum = rgb.mean(dim=1, keepdim=True)
        return ((lum >= float(kw["level"])).to(dtype=torch.float32)[:, 0],)
    elif operation == "posterize" or operation == "quantize":
        levels = max(2, int(kw["levels"])); x = torch.round(x.clamp(0, 1) * (levels - 1)) / (levels - 1)
    elif operation == "normalize":
        low = x.amin(dim=(1, 2, 3), keepdim=True); high = x.amax(dim=(1, 2, 3), keepdim=True)
        x = (x - low) / (high - low).clamp_min(1e-8)
    elif operation == "invert": x = 1.0 - x
    elif operation == "grayscale":
        lum = (rgb[:, 0:1] * 0.2126 + rgb[:, 1:2] * 0.7152 + rgb[:, 2:3] * 0.0722) if rgb.shape[1] == 3 else rgb.mean(1, keepdim=True)
        x = torch.cat((lum.expand(-1, min(3, x.shape[1]), -1, -1), x[:, 3:]), dim=1)
    elif operation == "sepia":
        if x.shape[1] >= 3:
            matrix = torch.tensor([[0.393, 0.769, 0.189], [0.349, 0.686, 0.168], [0.272, 0.534, 0.131]], device=x.device, dtype=x.dtype)
            sepia = torch.einsum("ij,bjhw->bihw", matrix, rgb)
            x = torch.cat((sepia, x[:, 3:]), dim=1)
    elif operation == "clamp": x = x.clamp(0, 1)
    elif operation in {"blur", "gaussian_blur"}:
        radius = max(1, int(round(float(kw["amount"]))))
        x = _box_blur(x, radius) if operation == "blur" else _gaussian_blur(x, radius)
    elif operation in {"sharpen", "unsharp"}:
        radius = max(1, int(round(float(kw["amount"]))))
        blurred = _gaussian_blur(x, radius)
        x = x + (x - blurred) * (1.0 if operation == "sharpen" else 1.5)
    elif operation == "emboss":
        kernel = torch.tensor([[-2, -1, 0], [-1, 1, 1], [0, 1, 2]], device=x.device, dtype=x.dtype).view(1, 1, 3, 3).expand(x.shape[1], 1, 3, 3)
        x = F.conv2d(F.pad(x, (1, 1, 1, 1), mode="replicate"), kernel, groups=x.shape[1]) * (0.25 + value * 0.1) + 0.5
    elif operation == "edge_detect":
        gray = rgb.mean(1, keepdim=True)
        sx = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], device=x.device, dtype=x.dtype).view(1, 1, 3, 3)
        sy = sx.transpose(2, 3)
        padded = F.pad(gray, (1, 1, 1, 1), mode="replicate")
        edge = torch.sqrt(F.conv2d(padded, sx).square() + F.conv2d(padded, sy).square())
        x = edge.expand(-1, x.shape[1], -1, -1)
    elif operation == "luminance_mask":
        lum = rgb[:, 0:1] * 0.2126 + rgb[:, 1:2] * 0.7152 + rgb[:, 2:3] * 0.0722 if rgb.shape[1] == 3 else rgb.mean(1, keepdim=True)
        return (lum[:, 0].clamp(0, 1),)
    elif operation == "channel":
        idx = {"red": 0, "green": 1, "blue": 2}[kw["channel"]]
        if x.shape[1] <= idx: raise ValueError("The selected RGB channel is not present in this image.")
        return (x[:, idx].clamp(0, 1),)
    elif operation == "rgb_split":
        if x.shape[1] < 3: raise ValueError("RGB Split requires at least three channels.")
        return (x[:, 0].clamp(0, 1), x[:, 1].clamp(0, 1), x[:, 2].clamp(0, 1))
    elif operation == "vignette":
        h, w = x.shape[-2:]; yy, xx = torch.meshgrid(torch.linspace(-1, 1, h, device=x.device), torch.linspace(-1, 1, w, device=x.device), indexing="ij")
        factor = (1.0 - (xx.square() + yy.square()).clamp(0, 2) * min(1.0, value * 0.25)).clamp(0, 1)
        x = x * factor.view(1, 1, h, w)
    elif operation in {"film_grain", "salt_pepper"}:
        noise = _seeded_noise(x.shape, x.device, kw["seed"], "gaussian")
        if operation == "film_grain": x = x + noise * float(kw["amount"])
        else:
            random = (noise * 0.5 + 0.5)
            amount = float(kw["amount"]) * 0.1
            x = torch.where(random < amount, torch.zeros_like(x), torch.where(random > 1.0 - amount, torch.ones_like(x), x))
    elif operation == "pixelate":
        h, w = x.shape[-2:]; block = max(1, int(kw["block_size"]))
        x = _resize_nchw(_resize_nchw(x, max(1, w // block), max(1, h // block), "area"), w, h, "nearest")
    elif operation == "flip_horizontal": x = x.flip(-1)
    elif operation == "flip_vertical": x = x.flip(-2)
    elif operation == "rotate90": x = torch.rot90(x, int(kw["turns"]), dims=(-2, -1))
    elif operation == "resize": x = _resize_nchw(x, kw["width"], kw["height"], kw["mode"])
    elif operation == "crop_center":
        height, width = min(int(kw["height"]), x.shape[-2]), min(int(kw["width"]), x.shape[-1])
        y = (x.shape[-2] - height) // 2; xx = (x.shape[-1] - width) // 2
        x = x[..., y:y + height, xx:xx + width]
    elif operation == "border":
        amount = max(1, int(round(float(kw["amount"]))))
        x = F.pad(x, (amount, amount, amount, amount), mode="replicate")
    else:
        raise KeyError(f"Unknown image operation: {operation}")

    return (_image_out(x, dtype),)



def _exec_generator(operation: str, **kw):
    width, height = int(kw["width"]), int(kw["height"])
    if not (1 <= width <= 8192 and 1 <= height <= 8192) or width * height > 16_777_216: raise ValueError("Generated image dimensions must be between 1 and 8192 and at most 16,777,216 pixels.")
    scale = max(1.0, float(kw.get("scale", 8.0)))
    device = torch.device("cpu")
    yy, xx = torch.meshgrid(torch.linspace(0, 1, height), torch.linspace(0, 1, width), indexing="ij")
    if operation == "noise":
        seed = int(kw.get("seed", 0)); noise = _seeded_noise((1, 3, height, width), device, seed, "gaussian")
        x = (noise * .25 + .5).clamp(0, 1)
    elif operation == "clouds":
        seed = int(kw.get("seed", 0)); noise = _seeded_noise((1, 1, height, width), device, seed, "gaussian")
        coarse = F.interpolate(noise, size=(max(2, int(height / scale)), max(2, int(width / scale))), mode="bilinear", align_corners=False)
        smooth = F.interpolate(coarse, size=(height, width), mode="bilinear", align_corners=False)
        x = smooth.expand(-1, 3, -1, -1).mul(.25).add(.5).clamp(0, 1)
    elif operation == "checkerboard":
        pattern = (((xx * scale + yy * scale).floor().long() % 2) == 0).float(); x = pattern.unsqueeze(0).unsqueeze(0).expand(1, 3, -1, -1)
    elif operation == "gradient_horizontal": x = xx.unsqueeze(0).unsqueeze(0).expand(1, 3, -1, -1)
    elif operation == "gradient_vertical": x = yy.unsqueeze(0).unsqueeze(0).expand(1, 3, -1, -1)
    elif operation == "gradient_radial":
        pattern = (1 - torch.sqrt((xx - .5).square() + (yy - .5).square()) * 1.8).clamp(0, 1); x = pattern.unsqueeze(0).unsqueeze(0).expand(1, 3, -1, -1)
    elif operation == "stripes":
        pattern = ((xx * scale * 2).floor().long() % 2 == 0).float(); x = pattern.unsqueeze(0).unsqueeze(0).expand(1, 3, -1, -1)
    elif operation == "grid":
        line_x = (xx * scale).remainder(1) < .05; line_y = (yy * scale).remainder(1) < .05
        pattern = (line_x | line_y).float(); x = pattern.unsqueeze(0).unsqueeze(0).expand(1, 3, -1, -1)
    elif operation == "dots":
        dx = (xx * scale).remainder(1) - .5; dy = (yy * scale).remainder(1) - .5
        pattern = ((dx.square() + dy.square()) < .06).float(); x = pattern.unsqueeze(0).unsqueeze(0).expand(1, 3, -1, -1)
    elif operation == "voronoi":
        # A compact deterministic cell pattern; no external noise package is needed.
        sx, sy = max(2, int(scale)), max(2, int(scale))
        points = _seeded_noise((1, 2, sy, sx), device, int(kw.get("seed", 0)), "uniform")[0].movedim(0, -1) * .35 + .5
        gx = (xx * (sx - 1)).round().long().clamp(0, sx - 1); gy = (yy * (sy - 1)).round().long().clamp(0, sy - 1)
        centers = points[gy, gx]; distance = torch.sqrt((xx - centers[..., 0]).square() + (yy - centers[..., 1]).square())
        pattern = (distance * 6).remainder(1); x = pattern.unsqueeze(0).unsqueeze(0).expand(1, 3, -1, -1)
    elif operation == "solid":
        x = torch.zeros((1, 3, height, width)); x[:, 0] = .18; x[:, 1] = .18; x[:, 2] = .18
    else: raise KeyError(f"Unknown generator operation: {operation}")
    return (x.movedim(1, -1).clamp(0, 1),)


