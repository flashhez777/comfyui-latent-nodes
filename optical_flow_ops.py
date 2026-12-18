"""Device-independent optical-flow frame interpolation with a linear fallback."""
from __future__ import annotations

import numpy as np
import torch


def _load_cv2():
    try:
        import cv2
        return cv2
    except Exception:
        return None


def _make_flow(cv2, previous: np.ndarray, current: np.ndarray, motion: str):
    """Return forward/backward dense flow, preferring DIS where requested."""
    gray_a = cv2.cvtColor(previous, cv2.COLOR_RGB2GRAY)
    gray_b = cv2.cvtColor(current, cv2.COLOR_RGB2GRAY)
    engine = "Farneback"
    if motion in {"auto", "dis"} and callable(getattr(cv2, "DISOpticalFlow_create", None)):
        try:
            preset = getattr(cv2, "DISOPTICAL_FLOW_PRESET_MEDIUM", 1)
            dis = cv2.DISOpticalFlow_create(preset)
            forward = dis.calc(gray_a, gray_b, None)
            backward = dis.calc(gray_b, gray_a, None)
            engine = "OpenCV DIS"
            return forward, backward, engine
        except Exception:
            if motion == "dis":
                # A failed DIS initialization is not fatal: use the portable
                # Farneback CPU fallback and expose the actual engine in report.
                pass
    if motion in {"auto", "dis", "farneback"}:
        forward = cv2.calcOpticalFlowFarneback(
            gray_a, gray_b, None, 0.5, 3, 15, 3, 5, 1.2, 0
        )
        backward = cv2.calcOpticalFlowFarneback(
            gray_b, gray_a, None, 0.5, 3, 15, 3, 5, 1.2, 0
        )
        engine = "OpenCV Farneback"
        return forward, backward, engine
    return None, None, "linear blend"


def interpolate_frames(
    images: torch.Tensor,
    *,
    multiplier: int = 2,
    motion: str = "auto",
    scene_change_threshold: float = 0.24,
) -> tuple[torch.Tensor, str]:
    """Interpolate an IMAGE batch; result has (T-1)*multiplier+1 frames.

    OpenCV flow estimation runs on CPU and therefore works independently of the
    active CUDA/ROCm/XPU/MPS backend. When flow is unavailable or a scene cut is
    detected, intermediate frames use native-precision torch.lerp. Original
    endpoints are preserved without 8-bit quantization.
    """
    if not isinstance(images, torch.Tensor) or images.ndim != 4 or images.shape[-1] != 3:
        raise ValueError("images must be a ComfyUI RGB IMAGE tensor [T,H,W,3].")
    if not images.is_floating_point():
        raise TypeError("ComfyUI IMAGE frames must use a floating-point dtype.")
    if images.shape[0] < 1 or images.shape[1] < 1 or images.shape[2] < 1:
        raise ValueError("images must contain at least one non-empty frame.")
    if multiplier not in {2, 3, 4}:
        raise ValueError("multiplier must be 2, 3 or 4.")
    if motion not in {"auto", "dis", "farneback", "none"}:
        raise ValueError("motion must be auto, dis, farneback or none.")
    threshold = float(scene_change_threshold)
    if not np.isfinite(threshold) or not 0.01 <= threshold <= 1.0:
        raise ValueError("scene_change_threshold must be between 0.01 and 1.0.")

    frame_count = int(images.shape[0])
    if frame_count == 1:
        return images, "One frame supplied; interpolation is a pass-through."

    cv2 = _load_cv2() if motion != "none" else None
    h, w = int(images.shape[1]), int(images.shape[2])
    grid_x, grid_y = np.meshgrid(
        np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32)
    )
    output_frames: list[torch.Tensor] = [images[0]]
    actual_engines: set[str] = set()

    previous_tensor = images[0]
    previous = np.clip(
        previous_tensor.detach().to(device="cpu", dtype=torch.float32).numpy(), 0, 1
    )
    previous_u8 = np.round(previous * 255).astype(np.uint8)

    for index in range(1, frame_count):
        current_tensor = images[index]
        current = np.clip(
            current_tensor.detach().to(device="cpu", dtype=torch.float32).numpy(), 0, 1
        )
        current_u8 = np.round(current * 255).astype(np.uint8)
        scene_change = float(np.mean(np.abs(
            previous_u8.astype(np.float32) - current_u8.astype(np.float32)
        ))) / 255.0

        forward = backward = None
        engine = "linear blend"
        if cv2 is not None and motion != "none" and scene_change < threshold:
            try:
                forward, backward, engine = _make_flow(
                    cv2, previous_u8, current_u8, motion
                )
            except Exception:
                forward = backward = None
                engine = "linear fallback (flow error)"
        elif scene_change >= threshold:
            engine = "linear blend (scene cut)"
        actual_engines.add(engine)

        for step in range(1, multiplier):
            alpha = step / float(multiplier)
            if forward is None or backward is None or cv2 is None:
                # Keep the no-flow path in the source precision and on the
                # source device; do not round-trip through uint8.
                middle_tensor = torch.lerp(previous_tensor, current_tensor, alpha)
            else:
                # Backward sampling maps synthesize an intermediate frame from
                # forward/backward flow fields. CPU remap is backend-neutral.
                map_ax = grid_x - alpha * forward[..., 0]
                map_ay = grid_y - alpha * forward[..., 1]
                map_bx = grid_x - (1.0 - alpha) * backward[..., 0]
                map_by = grid_y - (1.0 - alpha) * backward[..., 1]
                warped_a = cv2.remap(
                    previous_u8, map_ax, map_ay, cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_REPLICATE,
                ).astype(np.float32)
                warped_b = cv2.remap(
                    current_u8, map_bx, map_by, cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_REPLICATE,
                ).astype(np.float32)
                middle = (warped_a * (1.0 - alpha) + warped_b * alpha) / 255.0
                middle_tensor = torch.from_numpy(middle).to(
                    device=images.device, dtype=images.dtype
                )
            output_frames.append(middle_tensor)

        output_frames.append(current_tensor)
        previous_tensor = current_tensor
        previous_u8 = current_u8

    output = torch.stack(output_frames, dim=0)
    engine_report = ", ".join(sorted(actual_engines))
    report = (
        f"Generated {output.shape[0]} frames from {frame_count} source frames "
        f"({multiplier}x timeline); flow engine(s): {engine_report}. "
        "OpenCV flow is CPU-based and device-independent; missing flow falls back to native-precision "
        "linear blending. Original source frames are preserved. This is classical motion "
        "compensation, not AI frame generation."
    )
    return output, report
