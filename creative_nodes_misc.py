from __future__ import annotations

import math
import re
import torch

if __package__:
    from .creative_nodes_common import _image_nchw, _image_out, _align_image_pair
else:  # pragma: no cover
    from creative_nodes_common import _image_nchw, _image_out, _align_image_pair


def _exec_batch(operation: str, **kw):
    image = kw.get("image")
    if operation in {"batch_concat", "batch_interleave", "batch_difference", "batch_crossfade"}:
        a, b, dtype = _align_image_pair(kw["image_a"], kw["image_b"])
        first = kw["image_a"]
        if operation == "batch_concat":
            return (torch.cat((first, kw["image_b"]), dim=0),)
        if operation == "batch_interleave":
            count = min(a.shape[0], b.shape[0])
            return (torch.stack((a[:count], b[:count]), dim=1).flatten(0, 1).movedim(1, -1).to(dtype),)
        if operation == "batch_difference":
            return (_image_out((a - b).abs(), dtype),)
        alpha = torch.linspace(0, 1, max(a.shape[0], b.shape[0]), device=a.device).view(-1, 1, 1, 1)
        if a.shape[0] == 1:
            a = a.expand(alpha.shape[0], -1, -1, -1)
        if b.shape[0] == 1:
            b = b.expand(alpha.shape[0], -1, -1, -1)
        return (_image_out(a * (1 - alpha) + b * alpha, dtype),)

    x, dtype = _image_nchw(image)
    batch = x.shape[0]
    if operation == "batch_reverse":
        out = x.flip(0)
    elif operation == "batch_first":
        out = x[:1]
    elif operation == "batch_last":
        out = x[-1:]
    elif operation == "batch_normalize_frames":
        low = x.amin(dim=(1, 2, 3), keepdim=True)
        high = x.amax(dim=(1, 2, 3), keepdim=True)
        out = (x - low) / (high - low).clamp_min(1e-8)
    elif operation == "batch_shuffle":
        generator = torch.Generator(device=x.device)
        generator.manual_seed(int(kw["seed"]) % (2**63 - 1))
        out = x[torch.randperm(batch, generator=generator, device=x.device)]
    elif operation == "batch_select":
        index = int(kw["index"])
        if not 0 <= index < batch:
            raise ValueError(f"Batch index must be between 0 and {batch - 1}.")
        out = x[index:index + 1]
    elif operation == "batch_stride":
        stride = max(1, int(kw.get("index", 1)))
        out = x[::stride]
    elif operation == "batch_repeat":
        out = x.repeat((int(kw["repeats"]), 1, 1, 1))
    elif operation == "batch_split":
        index = max(0, min(batch, int(kw["split_index"])))
        first, second = x[:index], x[index:]
        return (first.movedim(1, -1).to(dtype), second.movedim(1, -1).to(dtype))
    elif operation in {"batch_even", "batch_odd"}:
        out = x[::2] if operation == "batch_even" else x[1::2]
    elif operation == "batch_stats":
        std = x.std(dim=(1, 2, 3), unbiased=False).mean()
        delta = (x[1:] - x[:-1]).abs().mean() if batch > 1 else torch.tensor(0.0, device=x.device)
        return (batch, float(std.item()), float(delta.item()))
    else:
        raise KeyError(f"Unknown batch operation: {operation}")
    return (out.movedim(1, -1).to(dtype),)


def _exec_text(operation: str, **kw):
    text = str(kw.get("text", ""))
    if operation in {"append", "prepend", "join"}:
        a, b = str(kw["text_a"]), str(kw["text_b"])
        if operation == "append":
            return (a + b,)
        if operation == "prepend":
            return (b + a,)
        return (a + "\n" + b,)
    if operation == "replace":
        return (text.replace(str(kw["find"]), str(kw["replace"])),)
    if operation == "lower":
        return (text.lower(),)
    if operation == "upper":
        return (text.upper(),)
    if operation == "trim":
        return (text.strip(),)
    if operation == "reverse":
        return (text[::-1],)
    if operation == "remove_empty_lines":
        return ("\n".join(line for line in text.splitlines() if line.strip()),)
    if operation == "unique_lines":
        return ("\n".join(dict.fromkeys(text.splitlines())),)
    if operation == "dedupe_words":
        return (" ".join(dict.fromkeys(text.split())),)
    if operation == "sort_words":
        return (" ".join(sorted(text.split(), key=str.casefold)),)
    if operation == "slug":
        return (re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-"),)
    if operation == "word_count":
        return (len(text.split()),)
    if operation == "char_count":
        return (len(text),)
    if operation == "line_count":
        return (len(text.splitlines()),)
    if operation == "contains":
        return (str(kw["query"]).casefold() in text.casefold(),)
    if operation == "prefix":
        return (str(kw["value"]) + text,)
    if operation == "suffix":
        return (text + str(kw["value"]),)
    if operation == "wrap":
        width = max(1, min(10000, int(kw["value"])))
        words = text.split()
        lines, current = [], ""
        for word in words:
            if current and len(current) + len(word) + 1 > width:
                lines.append(current)
                current = word
            else:
                current = (current + " " + word).strip()
        if current:
            lines.append(current)
        return ("\n".join(lines),)
    if operation == "template":
        template = str(kw["template"])
        return (template.replace("{subject}", str(kw["subject"])).replace("{style}", str(kw["style"])),)
    if operation == "token":
        return (text.replace(str(kw["value"]), "").strip(),)
    raise KeyError(f"Unknown text operation: {operation}")


def _exec_math(operation: str, **kw):
    a = float(kw.get("a", kw.get("value", 0.0)))
    b = float(kw.get("b", 1.0))
    value = float(kw.get("value", a))
    if operation == "add": result = a + b
    elif operation == "subtract": result = a - b
    elif operation == "multiply": result = a * b
    elif operation == "divide":
        if b == 0: raise ValueError("Division by zero is undefined.")
        result = a / b
    elif operation == "power":
        try: result = a ** b
        except (OverflowError, ValueError) as exc: raise ValueError("Invalid power operation.") from exc
    elif operation == "modulo":
        if b == 0: raise ValueError("Modulo by zero is undefined.")
        result = a % b
    elif operation == "minimum": result = min(a, b)
    elif operation == "maximum": result = max(a, b)
    elif operation == "absolute": result = abs(value)
    elif operation == "sqrt":
        if value < 0: raise ValueError("Square root requires a non-negative input.")
        result = math.sqrt(value)
    elif operation == "square": result = value * value
    elif operation == "log":
        if value <= 0: raise ValueError("Logarithm requires a positive input.")
        result = math.log(value)
    elif operation == "log10":
        if value <= 0: raise ValueError("Logarithm requires a positive input.")
        result = math.log10(value)
    elif operation == "exp": result = math.exp(value)
    elif operation == "sin": result = math.sin(value)
    elif operation == "cos": result = math.cos(value)
    elif operation == "floor": result = math.floor(value)
    elif operation == "ceil": result = math.ceil(value)
    elif operation == "round": result = round(value)
    elif operation == "fraction": result = value - math.floor(value)
    elif operation == "saturate": result = min(1.0, max(0.0, value))
    elif operation == "negate": result = -value
    elif operation == "clamp":
        low, high = float(kw["minimum"]), float(kw["maximum"])
        if low > high: raise ValueError("minimum cannot exceed maximum.")
        result = min(high, max(low, value))
    elif operation == "smoothstep":
        low, high = float(kw["minimum"]), float(kw["maximum"])
        t = 0.0 if high == low and value < low else (1.0 if high == low else min(1.0, max(0.0, (value - low) / (high - low))))
        result = t * t * (3 - 2 * t)
    elif operation == "map_range":
        in_min, in_max = float(kw["in_min"]), float(kw["in_max"])
        if in_min == in_max: raise ValueError("Input range cannot have zero length.")
        result = float(kw["out_min"]) + (value - in_min) * (float(kw["out_max"]) - float(kw["out_min"])) / (in_max - in_min)
    elif operation == "compare_gt": return (a > b,)
    elif operation == "compare_lt": return (a < b,)
    elif operation == "compare_eq": return (math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12),)
    else: raise KeyError(f"Unknown math operation: {operation}")
    if not math.isfinite(float(result)):
        raise ValueError("Math operation produced a non-finite result.")
    return (result,)
