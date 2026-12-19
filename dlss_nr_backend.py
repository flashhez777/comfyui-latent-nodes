"""Safe discovery and execution of a user-configured NVIDIA DLSS-NR bridge.

The proprietary DLL is never downloaded, modified, or redistributed here. A
separately licensed local VapourSynth wrapper is required. The runner does not
enable caller-check compatibility bypasses.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import struct
import subprocess
import sys
import tempfile
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

if __package__:
    from .hardware_ops import hardware_info
else:  # pragma: no cover - direct local test import
    from hardware_ops import hardware_info
def _discover_config() -> Path | None:
    env_path = os.environ.get("FLASH_DLSSNR_CONFIG")
    candidates: list[Path] = []
    if env_path:
        candidates.append(Path(env_path).expanduser())
    custom_nodes = Path(__file__).resolve().parent.parent
    candidates.extend([
        custom_nodes / "ComfyUI-DLSS5" / "runtime" / "config.json",
        custom_nodes / "comfyui-dlss5" / "runtime" / "config.json",
    ])
    try:
        import folder_paths
        comfy_root = Path(folder_paths.__file__).resolve().parent
        custom = comfy_root / "custom_nodes"
        candidates.extend(custom.glob("*/runtime/config.json"))
    except Exception:
        pass
    for candidate in candidates:
        try:
            if candidate.is_file():
                return candidate.resolve()
        except OSError:
            continue
    return None


def _load_config(config_path: str | None = None) -> tuple[Path, dict[str, Any]]:
    candidate = Path(config_path).expanduser() if config_path and config_path.strip() else _discover_config()
    if candidate is None:
        raise FileNotFoundError(
            "No DLSS-NR runtime config was found. Install/configure a separately licensed "
            "VapourSynth DLSS-NR bridge and set FLASH_DLSSNR_CONFIG to its runtime/config.json."
        )
    candidate = candidate.resolve()
    try:
        config = json.loads(candidate.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError) as exc:
        raise RuntimeError(f"Unable to read DLSS-NR config {candidate}: {exc}") from exc
    if not isinstance(config, dict):
        raise RuntimeError(f"DLSS-NR config must be a JSON object: {candidate}")
    return candidate, config


def _path(config_path: Path, value: Any, label: str) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise FileNotFoundError(f"Runtime config is missing '{label}'.")
    result = Path(value).expanduser()
    if not result.is_absolute():
        result = config_path.parent / result
    return result.resolve()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _is_x64_pe(path: Path) -> bool:
    try:
        with path.open("rb") as stream:
            if stream.read(2) != b"MZ":
                return False
            stream.seek(0x3C)
            offset = struct.unpack("<I", stream.read(4))[0]
            stream.seek(offset)
            if stream.read(4) != b"PE\0\0":
                return False
            machine = struct.unpack("<H", stream.read(2))[0]
            return machine == 0x8664
    except (OSError, ValueError, struct.error):
        return False


def inspect_dlss_nr(config_path: str | None = None, *, probe: bool = True) -> dict[str, Any]:
    """Check OS, architecture, GPU, runtime files, hashes and VapourSynth plugin load."""
    info = hardware_info()
    report: list[str] = [
        "Flash NVIDIA DLSS Neural Rendering — runtime diagnostics",
        f"Device: {info['name']} ({info['device']}); vendor={info['vendor']}",
        f"DLSS 5 hardware requirement: GeForce RTX 50 Series; detected support candidate={info['is_nvidia_rtx50']}",
        f"OS/architecture: {platform.system()} / {struct.calcsize('P') * 8}-bit",
        "This check validates files and bridge loading only; a real inference pass is still required.",
    ]
    result: dict[str, Any] = {
        "ready": False,
        "config_path": None,
        "python": None,
        "plugin": None,
        "runtime": None,
        "hardware": info,
        "report": "",
    }
    errors: list[str] = []
    if platform.system() != "Windows":
        errors.append("The configured VapourSynth/NGX bridge is Windows-only.")
    if struct.calcsize("P") != 8:
        errors.append("A 64-bit ComfyUI Python process is required.")
    if not info["is_nvidia_rtx50"]:
        errors.append(
            "The official DLSS 5 Neural Rendering hardware target is GeForce RTX 50 Series. "
            "Use the ComfyUI model backend on other GPUs."
        )

    try:
        cfg_file, config = _load_config(config_path)
        python = _path(cfg_file, config.get("python"), "python")
        plugin = _path(cfg_file, config.get("nr_plugin"), "nr_plugin")
        runtime = _path(cfg_file, config.get("nr_runtime"), "nr_runtime")
        result.update({
            "config_path": str(cfg_file),
            "python": str(python),
            "plugin": str(plugin),
            "runtime": str(runtime),
        })
        for label, path in (("VapourSynth Python", python), ("NR wrapper plugin", plugin),
                            ("NVIDIA nvngx_dlssnr.dll", runtime)):
            if not path.is_file():
                errors.append(f"{label} is missing: {path}")
            else:
                report.append(f"{label}: PRESENT ({path})")
        if plugin.is_file() and not _is_x64_pe(plugin):
            errors.append(f"NR wrapper is not a valid Windows x64 PE file: {plugin}")
        if runtime.is_file() and not _is_x64_pe(runtime):
            errors.append(f"nvngx_dlssnr.dll is not a valid Windows x64 PE file: {runtime}")
        expected = config.get("nvidia_dlssnr_sha256")
        if runtime.is_file() and isinstance(expected, str) and expected:
            actual = _sha256(runtime)
            if actual.lower() != expected.strip().lower():
                errors.append(
                    f"DLSS-NR runtime SHA-256 mismatch (configured {expected}, found {actual})."
                )
            else:
                report.append(f"DLSS-NR runtime SHA-256: verified ({actual})")
        if python.is_file():
            if probe and not errors:
                script = (
                    "import sys, vapoursynth as vs; "
                    "vs.core.std.LoadPlugin(path=sys.argv[1]); "
                    "assert callable(vs.core.dlssnr.Enhance); "
                    "print('FLASH_DLSS_NR_PLUGIN_OK')"
                )
                try:
                    proc = subprocess.run(
                        [str(python), "-c", script, str(plugin)],
                        capture_output=True, text=True, encoding="utf-8",
                        errors="replace", timeout=25,
                    )
                except (OSError, subprocess.TimeoutExpired) as exc:
                    errors.append(f"VapourSynth plugin probe failed: {exc}")
                else:
                    if proc.returncode != 0 or "FLASH_DLSS_NR_PLUGIN_OK" not in proc.stdout:
                        detail = (proc.stderr or proc.stdout or "no diagnostic")[-3000:]
                        errors.append(f"VapourSynth plugin probe failed: {detail}")
                    else:
                        report.append("VapourSynth dlssnr.Enhance plugin load: PASS")
            elif not probe:
                report.append("VapourSynth plugin load: NOT PROBED")
        else:
            errors.append(f"VapourSynth Python does not exist: {python}")
    except (OSError, RuntimeError, FileNotFoundError) as exc:
        errors.append(str(exc))

    if errors:
        report.extend("NOT READY: " + error for error in errors)
    else:
        result["ready"] = True
        report.append("Preflight: PASS. Actual GPU inference has not yet been tested.")
    result["report"] = "\n".join(report)
    return result


def _normalize_depth(depth: torch.Tensor, batch: int, height: int, width: int) -> torch.Tensor:
    if depth.ndim != 4 or depth.shape[-1] not in (1, 3):
        raise ValueError("depth must be an IMAGE with one or three channels.")
    if depth.shape[0] == 1 and batch > 1:
        depth = depth.expand(batch, -1, -1, -1)
    if depth.shape[0] != batch:
        raise ValueError("depth batch must match image batch or be one.")
    depth = F.interpolate(
        depth.detach().to(device="cpu", dtype=torch.float32).permute(0, 3, 1, 2),
        size=(height, width), mode="bilinear", align_corners=False,
    )[:, 0]
    return depth.contiguous()


def _normalize_motion(
    motion: torch.Tensor, batch: int, height: int, width: int, encoding: str
) -> torch.Tensor:
    if motion.ndim != 4 or motion.shape[-1] not in (2, 3):
        raise ValueError("motion_vectors must be an IMAGE with two or three channels.")
    if motion.shape[0] == 1 and batch > 1:
        motion = motion.expand(batch, -1, -1, -1)
    if motion.shape[0] != batch:
        raise ValueError("motion_vectors batch must match image batch or be one.")
    original_h, original_w = motion.shape[1:3]
    flow = F.interpolate(
        motion.detach().to(device="cpu", dtype=torch.float32).permute(0, 3, 1, 2)[:, :2],
        size=(height, width), mode="bilinear", align_corners=False,
    )
    if encoding == "0.5-centered normalized":
        flow[:, 0] = (flow[:, 0] - 0.5) * (2.0 * width)
        flow[:, 1] = (flow[:, 1] - 0.5) * (2.0 * height)
    elif encoding == "pixel displacement":
        flow[:, 0] *= width / max(original_w, 1)
        flow[:, 1] *= height / max(original_h, 1)
    else:
        raise ValueError("motion_encoding must be 0.5-centered normalized or pixel displacement.")
    return flow.permute(0, 2, 3, 1).contiguous()


def run_dlss_nr(
    image: torch.Tensor,
    *,
    runtime_config: str | None = None,
    depth: torch.Tensor | None = None,
    motion_vectors: torch.Tensor | None = None,
    motion_encoding: str = "0.5-centered normalized",
    style: int = 0,
    style_strength: float = 0.7,
    intensity: float = 0.8,
    local_structure: float = 1.0,
    skin_structure: float = -1.0,
    auto_mask: bool = True,
    depth_inverted: bool = False,
    effect_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, str]:
    """Call the installed DLSS-NR VapourSynth bridge with no caller-check bypass."""
    status = inspect_dlss_nr(runtime_config, probe=True)
    if not status["ready"]:
        raise RuntimeError(status["report"])
    if (depth is None) != (motion_vectors is None):
        raise ValueError("depth and motion_vectors must be connected together.")
    image = image.detach()
    if image.ndim != 4 or image.shape[-1] != 3:
        raise ValueError("image must be a ComfyUI IMAGE with shape [B,H,W,3].")
    values = (style_strength, intensity, local_structure, skin_structure)
    if not all(np.isfinite(float(value)) for value in values):
        raise ValueError("DLSS render controls must be finite.")
    if int(style) not in (0, 1, 2):
        raise ValueError("style must be 0, 1, or 2.")
    if not 0 <= float(style_strength) <= 1 or not 0 <= float(intensity) <= 1:
        raise ValueError("style_strength and intensity must be between 0 and 1.")
    if not 0 <= float(local_structure) <= 2 or not -1 <= float(skin_structure) <= 2:
        raise ValueError("local_structure must be 0..2 and skin_structure must be -1..2.")

    config_file, config = _load_config(runtime_config)
    python = _path(config_file, config.get("python"), "python")
    plugin = _path(config_file, config.get("nr_plugin"), "nr_plugin")
    runtime = _path(config_file, config.get("nr_runtime"), "nr_runtime")
    source = image.to(device="cpu", dtype=torch.float32).contiguous()
    batch, height, width, _ = source.shape
    arrays: dict[str, np.ndarray] = {"frames": source.numpy()}
    if depth is not None:
        arrays["depth"] = _normalize_depth(depth, batch, height, width).numpy()
        arrays["motion"] = _normalize_motion(
            motion_vectors, batch, height, width, motion_encoding
        ).numpy()

    temp_root_value = config.get("temp_dir")
    temp_root = Path(temp_root_value).expanduser() if isinstance(temp_root_value, str) and temp_root_value else Path(tempfile.gettempdir())
    temp_root.mkdir(parents=True, exist_ok=True)
    required_bytes = sum(array.nbytes for array in arrays.values()) * 2 + source.numel() * 4
    free_disk = shutil.disk_usage(temp_root).free
    if free_disk < required_bytes * 1.2:
        raise RuntimeError(
            f"Insufficient temporary disk space in {temp_root}: need approximately "
            f"{required_bytes / (1024**3):.2f} GiB including working copies."
        )

    settings = {
        "style": int(style),
        "style_strength": float(style_strength),
        "intensity": float(intensity),
        "local_structure": float(local_structure),
        "skin_structure": float(skin_structure),
        "auto_mask": bool(auto_mask),
        "depth_inverted": bool(depth_inverted),
        "preset": 0,
        "feature_id": 18,
    }
    timeout = int(config.get("timeout_seconds", 0) or 1800)
    runner = Path(__file__).resolve().with_name("dlss_nr_bridge_runner.py")
    with tempfile.TemporaryDirectory(prefix="flash-dlssnr-", dir=temp_root) as tmp:
        tmp_path = Path(tmp)
        input_path = tmp_path / "frames.npy"
        output_path = tmp_path / "output.npy"
        np.save(input_path, arrays["frames"], allow_pickle=False)
        command = [
            str(python), str(runner),
            "--input", str(input_path),
            "--output", str(output_path),
            "--plugin", str(plugin),
            "--runtime", str(runtime),
            "--settings", json.dumps(settings, separators=(",", ":")),
        ]
        if depth is not None:
            depth_path = tmp_path / "depth.npy"
            motion_path = tmp_path / "motion.npy"
            np.save(depth_path, arrays["depth"], allow_pickle=False)
            np.save(motion_path, arrays["motion"], allow_pickle=False)
            command += ["--depth", str(depth_path), "--motion", str(motion_path)]
        try:
            completed = subprocess.run(
                command, capture_output=True, text=True, encoding="utf-8",
                errors="replace", timeout=timeout, check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError(f"DLSS-NR inference exceeded timeout ({timeout}s).") from exc
        except OSError as exc:
            raise RuntimeError(f"Unable to launch the configured VapourSynth Python: {exc}") from exc
        if completed.returncode != 0:
            detail = (completed.stdout + "\n" + completed.stderr)[-6000:]
            raise RuntimeError("DLSS-NR inference failed:\n" + detail)
        if not output_path.is_file():
            raise RuntimeError("DLSS-NR bridge exited successfully without producing output.npy.")
        try:
            output = np.load(output_path, allow_pickle=False)
        except Exception as exc:
            raise RuntimeError(f"DLSS-NR output could not be decoded: {exc}") from exc
        if output.shape != tuple(source.shape):
            raise RuntimeError(
                f"DLSS-NR output shape {output.shape} does not match input {tuple(source.shape)}."
            )
        output = np.nan_to_num(output, nan=0.0, posinf=1.0, neginf=0.0).clip(0, 1)
        result = torch.from_numpy(np.asarray(output).copy()).to(
            device=image.device, dtype=image.dtype
        )

    if effect_mask is not None:
        if not isinstance(effect_mask, torch.Tensor):
            raise TypeError("effect_mask must be a ComfyUI MASK.")
        mask = effect_mask.detach().to(device=result.device, dtype=result.dtype)
        if mask.ndim == 2:
            mask = mask.unsqueeze(0)
        if mask.ndim != 3:
            raise ValueError("effect_mask must have shape [H,W] or [B,H,W].")
        if mask.shape[0] == 1 and batch > 1:
            mask = mask.expand(batch, -1, -1)
        if mask.shape[0] != batch:
            raise ValueError("effect_mask batch must match image batch or be one.")
        mask = F.interpolate(mask[:, None], size=(height, width),
                             mode="bilinear", align_corners=False).permute(0, 2, 3, 1)
        mask = torch.nan_to_num(mask, nan=0.0, posinf=1.0, neginf=0.0).clamp(0, 1)
        result = torch.lerp(image, result, mask)
    report = (
        "Backend: NVIDIA DLSS Neural Rendering via configured VapourSynth bridge\n"
        f"GPU: {status['hardware']['name']}\n"
        f"Frames: {batch}; resolution: {width}x{height}; guides="
        f"{'depth+motion' if depth is not None else 'none'}\n"
        "Runtime: local user-configured nvngx_dlssnr.dll; caller-check bypass disabled.\n"
        + (completed.stdout[-2000:] if completed.stdout else "")
    )
    return result, report
