"""Isolated VapourSynth runner for an authorized local DLSS-NR bridge.

The NVIDIA runtime and the VapourSynth wrapper are supplied by the user or a
separately licensed integration. This runner deliberately does not enable any
caller-check bypass option.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import vapoursynth as vs


def _parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--plugin", required=True)
    parser.add_argument("--runtime", required=True)
    parser.add_argument("--settings", required=True)
    parser.add_argument("--depth")
    parser.add_argument("--motion")
    return parser


def _load_array(path, name):
    array = np.load(path, mmap_mode="r", allow_pickle=False)
    if array.dtype != np.float32:
        raise ValueError(f"{name} must be float32.")
    return array


def _upload_rgb(array, blank, core):
    height, width = array.shape[1:3]
    def upload(index, frame):
        output = frame.copy()
        for plane in range(3):
            np.asarray(output[plane])[:, :width] = array[index, :, :, plane]
        return output
    return core.std.ModifyFrame(blank, blank, upload)


def _build_clip(args, arrays, count):
    settings = json.loads(args.settings)
    frames = arrays["frames"]
    height, width = frames.shape[1:3]
    core = vs.core
    if not hasattr(core, "dlssnr"):
        core.std.LoadPlugin(path=str(Path(args.plugin).resolve()))
    if not hasattr(core.dlssnr, "Enhance"):
        raise RuntimeError("The configured VapourSynth plugin does not expose dlssnr.Enhance.")

    blank = core.std.BlankClip(
        width=width, height=height, length=count, format=vs.RGBS,
        color=[0.0, 0.0, 0.0],
    )
    source = _upload_rgb(frames, blank, core)
    kwargs = {
        "snippet": str(Path(args.runtime).resolve()),
        "style": int(settings["style"]),
        "style_strength": float(settings["style_strength"]),
        "intensity": float(settings["intensity"]),
        "local_structure": float(settings["local_structure"]),
        "skin_structure": float(settings["skin_structure"]),
        "auto_mask": int(bool(settings["auto_mask"])),
        "preset": int(settings.get("preset", 0)),
        "feature_id": int(settings.get("feature_id", 18)),
        "depth_inverted": int(bool(settings.get("depth_inverted", False))),
    }

    if "depth" in arrays:
        depth_blank = core.std.BlankClip(
            width=width, height=height, length=count, format=vs.GRAYS, color=[0.0]
        )
        motion_blank = core.std.BlankClip(
            width=width, height=height, length=count, format=vs.RGBS,
            color=[0.0, 0.0, 0.0],
        )

        def upload_depth(index, frame):
            output = frame.copy()
            np.asarray(output[0])[:, :width] = arrays["depth"][index]
            return output

        def upload_motion(index, frame):
            output = frame.copy()
            np.asarray(output[0])[:, :width] = arrays["motion"][index, :, :, 0]
            np.asarray(output[1])[:, :width] = arrays["motion"][index, :, :, 1]
            return output

        kwargs.update({
            "depth": core.std.ModifyFrame(depth_blank, depth_blank, upload_depth),
            "mvec": core.std.ModifyFrame(motion_blank, motion_blank, upload_motion),
            "mvec_scale_x": 1.0,
            "mvec_scale_y": 1.0,
        })

    # Do not set bypass_caller_check or patch the NVIDIA runtime.
    return core.dlssnr.Enhance(source, **kwargs)


def main():
    args = _parser().parse_args()
    frames = _load_array(args.input, "frames")
    if frames.ndim != 4 or frames.shape[-1] != 3:
        raise ValueError("frames must have shape [B,H,W,3].")
    original_count, height, width, _ = frames.shape
    arrays = {"frames": frames}
    if bool(args.depth) != bool(args.motion):
        raise ValueError("depth and motion must be supplied together.")
    if args.depth:
        depth = _load_array(args.depth, "depth")
        motion = _load_array(args.motion, "motion")
        if depth.shape != (original_count, height, width):
            raise ValueError("depth must have shape [B,H,W] matching frames.")
        if motion.shape != (original_count, height, width, 2):
            raise ValueError("motion must have shape [B,H,W,2] matching frames.")
        arrays.update({"depth": depth, "motion": motion})

    if original_count == 1:
        arrays = {key: np.concatenate((value, value), axis=0) for key, value in arrays.items()}
    count = len(arrays["frames"])
    enhanced = _build_clip(args, arrays, count)
    if enhanced.width != width or enhanced.height != height or enhanced.num_frames < count:
        raise RuntimeError("DLSS-NR returned unexpected frame dimensions or frame count.")

    output = np.lib.format.open_memmap(
        args.output, mode="w+", dtype=np.float32,
        shape=(original_count, height, width, 3),
    )
    start = count - original_count
    try:
        for index in range(original_count):
            frame = enhanced.get_frame(start + index)
            for plane in range(3):
                output[index, :, :, plane] = np.asarray(frame[plane])[:, :width]
            print(f"FLASH_DLSS_PROGRESS {index + 1} {original_count}", flush=True)
        output.flush()
    finally:
        output._mmap.close()


if __name__ == "__main__":
    main()
