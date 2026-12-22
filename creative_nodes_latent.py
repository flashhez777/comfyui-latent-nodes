from __future__ import annotations

import torch

if __package__:
    from .creative_nodes_common import _latent_tensor, _latent_copy, _seeded_noise, _conditioning_map
else:  # pragma: no cover
    from creative_nodes_common import _latent_tensor, _latent_copy, _seeded_noise, _conditioning_map


def _exec_latent(operation: str, **kw):
    if operation in {"add", "subtract", "multiply", "average", "difference", "maximum", "minimum", "screen", "overlay"}:
        a, b = _latent_tensor(kw["latent_a"]), _latent_tensor(kw["latent_b"])
        if b.shape[0] == 1 and a.shape[0] > 1:
            b = b.expand(a.shape[0], *b.shape[1:])
        if a.shape != b.shape:
            raise ValueError("Latent shapes must match (batch-one broadcasting is supported).")
        if operation == "add":
            out = a + b
        elif operation == "subtract":
            out = a - b
        elif operation == "multiply":
            out = a * b
        elif operation == "average":
            out = (a + b) * .5
        elif operation == "difference":
            out = (a - b).abs()
        elif operation == "maximum":
            out = torch.maximum(a, b)
        elif operation == "minimum":
            out = torch.minimum(a, b)
        elif operation == "screen":
            out = 1 - (1 - a) * (1 - b)
        else:
            out = torch.where(a < .5, 2 * a * b, 1 - 2 * (1 - a) * (1 - b))
        return (_latent_copy(kw["latent_a"], out),)

    latent = kw["samples"]
    x = _latent_tensor(latent)
    value = float(kw.get("value", 1.0))
    if operation == "scale":
        out = x * value
    elif operation == "offset":
        out = x + value
    elif operation == "invert":
        out = -x
    elif operation == "absolute":
        out = x.abs()
    elif operation == "square":
        out = x.square()
    elif operation == "sqrt":
        out = x.abs().sqrt()
    elif operation == "clamp":
        lo, hi = float(kw["minimum"]), float(kw["maximum"])
        if lo > hi:
            raise ValueError("minimum cannot be greater than maximum.")
        out = x.clamp(lo, hi)
    elif operation == "normalize_rms":
        rms = x.square().mean().sqrt()
        out = x * (float(kw.get("value", 1.0)) / rms.clamp_min(1e-8))
    elif operation == "normalize_range":
        low, high = x.amin(), x.amax()
        out = (x - low) / (high - low).clamp_min(1e-8) * 2 - 1
    elif operation in {"gaussian_noise", "uniform_noise", "speckle_noise", "salt_pepper_noise"}:
        kind = "uniform" if operation == "uniform_noise" else "gaussian"
        noise = _seeded_noise(x.shape, x.device, kw["seed"], kind)
        if operation == "speckle_noise":
            out = x + x * noise * float(kw["amount"])
        elif operation == "salt_pepper_noise":
            probability = min(.49, float(kw["amount"]) * .1)
            out = torch.where(noise < -1 + probability * 2, torch.full_like(x, -1), torch.where(noise > 1 - probability * 2, torch.full_like(x, 1), x))
        else:
            out = x + noise * float(kw["amount"])
    elif operation == "dropout":
        keep = 1.0 - min(1.0, max(0.0, float(kw.get("amount", value))))
        generator_noise = _seeded_noise(x.shape, x.device, kw.get("seed", 0), "uniform")
        mask = (generator_noise * .5 + .5 < keep).to(x.dtype)
        out = x * mask / max(keep, 1e-8)
    elif operation in {"channel_scale", "channel_offset"}:
        channel = int(kw["channel"])
        if channel >= x.shape[1]:
            raise ValueError(f"Latent has only {x.shape[1]} channels.")
        out = x.clone()
        if operation == "channel_scale":
            out[:, channel] *= value
        else:
            out[:, channel] += value
    elif operation in {"flip_horizontal", "flip_vertical", "rotate90"}:
        if latent.get("type") not in (None, "image", "video") or x.ndim not in (4, 5):
            raise ValueError("Spatial latent transforms support only image/video LATENT tensors.")
        if operation == "flip_horizontal":
            out = x.flip(-1)
        elif operation == "flip_vertical":
            out = x.flip(-2)
        else:
            out = torch.rot90(x, int(kw.get("turns", 1)), dims=(-2, -1))
    else:
        raise KeyError(f"Unknown latent operation: {operation}")
    return (_latent_copy(latent, out),)


def _exec_conditioning(operation: str, **kw):
    if operation in {"combine", "concatenate", "add"}:
        a, b = kw["conditioning_a"], kw["conditioning_b"]
        if not isinstance(a, (list, tuple)) or not isinstance(b, (list, tuple)):
            raise TypeError("Both CONDITIONING inputs must be lists.")
        return (list(a) + list(b),)
    if operation == "average":
        a, b = kw["conditioning_a"], kw["conditioning_b"]
        if not a or not b or a[0][0].shape != b[0][0].shape:
            raise ValueError("Conditioning average requires non-empty inputs with matching first embedding shapes.")
        embedding = (a[0][0] + b[0][0]) * .5
        metadata = dict(a[0][1]) if len(a[0]) > 1 and isinstance(a[0][1], dict) else {}
        return ([[embedding, metadata]],)
    conditioning = kw["conditioning"]
    if operation == "strength":
        strength = float(kw["strength"])
        return (_conditioning_map(conditioning, lambda tensor: tensor * strength),)
    if operation == "zero":
        return (_conditioning_map(conditioning, torch.zeros_like),)
    if operation == "normalize":
        return (_conditioning_map(conditioning, lambda t: t / t.norm(dim=-1, keepdim=True).clamp_min(1e-8)),)
    if operation == "duplicate":
        cloned = [[item[0], dict(item[1]) if len(item) > 1 and isinstance(item[1], dict) else {}] for item in conditioning]
        return (cloned + [[item[0], dict(item[1])] for item in cloned],)
    if operation == "repeat":
        return (list(conditioning) * 2,)
    if operation == "clear_metadata":
        return ([[item[0], {}] for item in conditioning],)
    if operation == "set_mask":
        mask = kw["mask"]
        if mask is None:
            return (list(conditioning),)
        return ([[item[0], {**(dict(item[1]) if len(item) > 1 and isinstance(item[1], dict) else {}), "mask": mask, "mask_strength": float(kw["strength"])}] for item in conditioning],)
    if operation == "info":
        entries = len(conditioning) if isinstance(conditioning, (list, tuple)) else 0
        tokens = sum(int(item[0].shape[-2]) if isinstance(item, (list, tuple)) and item and isinstance(item[0], torch.Tensor) and item[0].ndim >= 2 else 0 for item in conditioning)
        return (entries, tokens, f"Conditioning entries: {entries}; estimated token rows: {tokens}.")
    if operation == "first":
        return ([conditioning[0]] if conditioning else [],)
    if operation == "last":
        return ([conditioning[-1]] if conditioning else [],)
    raise KeyError(f"Unknown conditioning operation: {operation}")
