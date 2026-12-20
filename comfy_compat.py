"""Runtime adapters for ComfyUI API and optional PyTorch feature drift.

The package deliberately delegates model execution and placement to ComfyUI.
Adapters inspect callable signatures and use conservative fallbacks when an
optional API is unavailable instead of relying on a particular ComfyUI commit.
"""
from __future__ import annotations

import importlib
import inspect
from typing import Any, Callable


class ComfyUICompatibilityError(RuntimeError):
    """Raised when a required ComfyUI integration point is unavailable."""


class _NoopProgressBar:
    """ProgressBar-compatible no-op used outside ComfyUI or on older builds."""

    def __init__(self, total: int = 0) -> None:
        self.total = max(0, int(total))
        self.current = 0

    def update(self, value: int = 1) -> None:
        self.current = min(self.total, self.current + int(value)) if self.total else self.current + int(value)

    def update_absolute(self, value: int, total: int | None = None) -> None:
        if total is not None:
            self.total = max(0, int(total))
        self.current = max(0, int(value))
        if self.total:
            self.current = min(self.current, self.total)


class _ProgressBarAdapter:
    """Normalize absolute and incremental ComfyUI progress APIs."""

    def __init__(self, progress_bar: Any, total: int) -> None:
        self._progress_bar = progress_bar
        self.total = max(0, int(total))
        self.current = 0

    def update_absolute(self, value: int, total: int | None = None) -> None:
        if total is not None:
            self.total = max(0, int(total))
        target = max(0, int(value))
        if self.total:
            target = min(target, self.total)
        method = getattr(self._progress_bar, "update_absolute", None)
        if callable(method):
            kwargs = {"total": self.total} if total is not None else {}
            call_with_supported_kwargs(method, target, **kwargs)
        else:
            update = getattr(self._progress_bar, "update", None)
            if callable(update):
                call_with_supported_kwargs(update, max(0, target - self.current))
        self.current = target

    def update(self, value: int = 1) -> None:
        increment = max(0, int(value))
        update = getattr(self._progress_bar, "update", None)
        if callable(update):
            call_with_supported_kwargs(update, increment)
            self.current += increment
            if self.total:
                self.current = min(self.current, self.total)
        else:
            self.update_absolute(self.current + increment)


def _signature(function: Callable[..., Any]) -> inspect.Signature | None:
    try:
        return inspect.signature(function)
    except (TypeError, ValueError):
        return None


def call_with_supported_kwargs(
    function: Callable[..., Any],
    *args: Any,
    **kwargs: Any,
) -> Any:
    """Call a Python API with only keyword arguments accepted by its signature.

    Callables that cannot be inspected receive the original arguments. This is
    intentionally not a broad TypeError retry: exceptions raised inside the
    target function must remain visible rather than being mistaken for API drift.
    """
    signature = _signature(function)
    if signature is None:
        return function(*args, **kwargs)

    parameters = signature.parameters
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in parameters.values()):
        accepted = dict(kwargs)
    else:
        accepted = {
            name: value
            for name, value in kwargs.items()
            if name in parameters
            and parameters[name].kind
            in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
        }

    positional_names = [
        name for name, parameter in parameters.items()
        if parameter.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    for name in positional_names[:len(args)]:
        accepted.pop(name, None)
    return function(*args, **accepted)


def get_nodes_module():
    """Return ComfyUI's root nodes module without importing this extension's nodes."""
    try:
        return importlib.import_module("nodes")
    except Exception as exc:
        raise ComfyUICompatibilityError(
            "ComfyUI's root 'nodes' module could not be imported. Run this node pack "
            "inside an active ComfyUI Python environment."
        ) from exc


def _registered_core_node_class(name: str, *aliases: str) -> type | None:
    """Resolve a core node class from either its module attribute or registry."""
    nodes_module = get_nodes_module()
    for attribute in (name, *aliases):
        candidate = getattr(nodes_module, attribute, None)
        if callable(candidate):
            return candidate
    mappings = getattr(nodes_module, "NODE_CLASS_MAPPINGS", None)
    if isinstance(mappings, dict):
        for key in (name, *aliases):
            candidate = mappings.get(key)
            if callable(candidate):
                return candidate
    return None


def _combo_values(input_types: Any, name: str) -> list[str] | None:
    """Extract a ComfyUI combo widget's values without assuming widget metadata."""
    if not isinstance(input_types, dict):
        return None
    required = input_types.get("required")
    if not isinstance(required, dict):
        return None
    socket = required.get(name)
    if not isinstance(socket, (tuple, list)) or not socket:
        return None
    values = socket[0]
    if isinstance(values, (tuple, list)) and values and all(isinstance(v, str) for v in values):
        return list(values)
    return None


def sampler_options() -> tuple[list[str], list[str]]:
    """Return sampler/scheduler options from the active ComfyUI runtime."""
    samplers = schedulers = None
    try:
        samplers_module = importlib.import_module("comfy.samplers")
        sampler_class = getattr(samplers_module, "KSampler", None)
        samplers = getattr(sampler_class, "SAMPLERS", None)
        schedulers = getattr(sampler_class, "SCHEDULERS", None)
    except Exception:
        pass
    if samplers and schedulers:
        return list(samplers), list(schedulers)

    try:
        node_class = _registered_core_node_class("KSampler")
        input_types = node_class.INPUT_TYPES() if node_class and callable(
            getattr(node_class, "INPUT_TYPES", None)
        ) else None
        registered_samplers = _combo_values(input_types, "sampler_name")
        registered_schedulers = _combo_values(input_types, "scheduler")
        if registered_samplers and registered_schedulers:
            return registered_samplers, registered_schedulers
    except Exception:
        pass
    return ["euler"], ["normal"]


def run_common_ksampler(
    model: Any,
    seed: int,
    steps: int,
    cfg: float,
    sampler_name: str,
    scheduler: str,
    positive: Any,
    negative: Any,
    latent: dict[str, Any],
    *,
    denoise: float = 1.0,
    **optional_parameters: Any,
) -> Any:
    """Invoke ComfyUI's native sampler across legacy and registered-node APIs.

    Prefer the common helper when available. Some releases/forks expose the
    same native operation only through the registered core KSampler node.
    """
    nodes_module = get_nodes_module()
    args = (
        model, seed, steps, cfg, sampler_name, scheduler,
        positive, negative, latent,
    )
    kwargs = {"denoise": denoise, **optional_parameters}
    sampler = getattr(nodes_module, "common_ksampler", None)
    if callable(sampler):
        return call_with_supported_kwargs(sampler, *args, **kwargs)

    node_class = _registered_core_node_class("KSampler")
    if node_class is not None:
        node = node_class()
        method = getattr(node, "sample", None)
        if callable(method):
            return call_with_supported_kwargs(method, *args, **kwargs)

    raise ComfyUICompatibilityError(
        "This ComfyUI build exposes neither nodes.common_ksampler nor a registered "
        "KSampler node with a callable sample() method. A compatible native sampler "
        "API is required; no private sampler internals were called."
    )

def _controlnet_node_class() -> type:
    node_class = _registered_core_node_class("ControlNetApplyAdvanced")
    if not callable(node_class):
        raise ComfyUICompatibilityError(
            "This ComfyUI build does not expose ControlNetApplyAdvanced. "
            "Install/enable the core ControlNet node pack or run without ControlNet."
        )
    return node_class


def apply_controlnet(
    positive: Any,
    negative: Any,
    control_net: Any,
    image: Any,
    strength: float,
    start_percent: float,
    end_percent: float,
    *,
    vae: Any = None,
    extra_concat: Any = None,
) -> Any:
    """Apply ControlNet through ComfyUI's node class with optional-arg adaptation."""
    node = _controlnet_node_class()()
    method = getattr(node, "apply_controlnet", None)
    if not callable(method):
        raise ComfyUICompatibilityError(
            "ControlNetApplyAdvanced is registered but has no apply_controlnet method."
        )
    args = (
        positive, negative, control_net, image,
        strength, start_percent, end_percent,
    )
    optional: dict[str, Any] = {}
    if vae is not None:
        optional["vae"] = vae
    if extra_concat is not None:
        optional["extra_concat"] = extra_concat
    return call_with_supported_kwargs(method, *args, **optional)


def _tiled_kwargs(
    method: Callable[..., Any],
    *,
    tile_x: int,
    tile_y: int,
    overlap: int,
    tile_t: int | None,
    overlap_t: int | None,
) -> dict[str, Any] | None:
    """Build supported tiled-VAE keyword arguments; None means unsafe to call."""
    signature = _signature(method)
    if signature is None:
        return None
    parameters = signature.parameters
    accepts_arbitrary = any(
        p.kind is inspect.Parameter.VAR_KEYWORD for p in parameters.values()
    )

    if accepts_arbitrary:
        result: dict[str, Any] = {
            "tile_x": int(tile_x),
            "tile_y": int(tile_y),
            "overlap": int(overlap),
        }
        if tile_t is not None:
            result["tile_t"] = int(tile_t)
        if overlap_t is not None:
            result["overlap_t"] = int(overlap_t)
        return result

    result = {}
    if "tile_x" in parameters and "tile_y" in parameters:
        result["tile_x"] = int(tile_x)
        result["tile_y"] = int(tile_y)
    elif "tile_size" in parameters and int(tile_x) == int(tile_y):
        result["tile_size"] = int(tile_x)
    elif "tile" in parameters and int(tile_x) == int(tile_y):
        result["tile"] = int(tile_x)
    else:
        return None

    if "overlap" in parameters:
        result["overlap"] = int(overlap)
    elif "tile_overlap" in parameters:
        result["tile_overlap"] = int(overlap)

    if tile_t is not None:
        for name in ("tile_t", "temporal_tile_size", "temporal_size"):
            if name in parameters:
                result[name] = int(tile_t)
                break
    if overlap_t is not None:
        for name in ("overlap_t", "temporal_overlap"):
            if name in parameters:
                result[name] = int(overlap_t)
                break

    # Ignore the first positional parameter: it is the image/latent tensor
    # supplied by _call_vae, and ComfyUI versions use different names for it.
    positional_parameters = [
        name for name, parameter in parameters.items()
        if parameter.kind in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        )
    ]
    value_parameter = positional_parameters[0] if positional_parameters else None

    # A required parameter that we cannot supply means the method belongs to
    # another tiling contract. Prefer the normal VAE path over a guessed call.
    for name, parameter in parameters.items():
        if name in result or name == value_parameter or parameter.kind in (
            inspect.Parameter.VAR_POSITIONAL,
            inspect.Parameter.VAR_KEYWORD,
        ):
            continue
        if parameter.default is inspect.Parameter.empty:
            return None
    return result


def _call_vae(
    vae: Any,
    value: Any,
    *,
    tiled: bool,
    tiled_method_name: str,
    regular_method_name: str,
    tile_x: int,
    tile_y: int,
    overlap: int,
    tile_t: int | None = None,
    overlap_t: int | None = None,
) -> tuple[Any, bool]:
    if tiled:
        tiled_method = getattr(vae, tiled_method_name, None)
        if callable(tiled_method):
            kwargs = _tiled_kwargs(
                tiled_method,
                tile_x=tile_x,
                tile_y=tile_y,
                overlap=overlap,
                tile_t=tile_t,
                overlap_t=overlap_t,
            )
            if kwargs is not None:
                return call_with_supported_kwargs(tiled_method, value, **kwargs), True

    regular_method = getattr(vae, regular_method_name, None)
    if not callable(regular_method):
        raise ComfyUICompatibilityError(
            f"The connected VAE does not provide a usable {regular_method_name} method."
        )
    return regular_method(value), False


def encode_vae(
    vae: Any,
    pixels: Any,
    *,
    tiled: bool = False,
    tile_x: int = 512,
    tile_y: int = 512,
    overlap: int = 64,
    tile_t: int | None = None,
    overlap_t: int | None = None,
) -> tuple[Any, bool]:
    """Encode pixels; return (latent, tiled_was_used)."""
    return _call_vae(
        vae, pixels, tiled=tiled, tiled_method_name="encode_tiled",
        regular_method_name="encode", tile_x=tile_x, tile_y=tile_y,
        overlap=overlap, tile_t=tile_t, overlap_t=overlap_t,
    )


def decode_vae(
    vae: Any,
    samples: Any,
    *,
    tiled: bool = False,
    tile_x: int = 64,
    tile_y: int = 64,
    overlap: int = 16,
    tile_t: int | None = None,
    overlap_t: int | None = None,
) -> tuple[Any, bool]:
    """Decode latents; return (image, tiled_was_used)."""
    return _call_vae(
        vae, samples, tiled=tiled, tiled_method_name="decode_tiled",
        regular_method_name="decode", tile_x=tile_x, tile_y=tile_y,
        overlap=overlap, tile_t=tile_t, overlap_t=overlap_t,
    )


def create_progress_bar(total: int) -> Any:
    """Return ComfyUI's ProgressBar or a compatible no-op implementation."""
    try:
        utils = importlib.import_module("comfy.utils")
        progress_bar = getattr(utils, "ProgressBar", None)
        if callable(progress_bar):
            return _ProgressBarAdapter(progress_bar(int(total)), int(total))
    except Exception:
        pass
    return _NoopProgressBar(total)


def _call_memory_api(function: Callable[..., Any], device: Any, flag_name: str) -> Any:
    return call_with_supported_kwargs(function, device, **{flag_name: True})


def query_comfy_memory(device: Any) -> tuple[Any, Any] | None:
    """Return (free, total) bytes from ComfyUI when the APIs are available."""
    try:
        module = importlib.import_module("comfy.model_management")
        free_function = getattr(module, "get_free_memory", None)
        total_function = getattr(module, "get_total_memory", None)
        if not callable(free_function) or not callable(total_function):
            return None
        free = _call_memory_api(free_function, device, "torch_free_too")
        total = _call_memory_api(total_function, device, "torch_total_too")
        return free, total
    except Exception:
        return None


def vae_spatial_compression(vae: Any, *, direction: str = "decode", default: int = 8) -> int:
    """Read ComfyUI's spatial VAE compression despite historical spelling drift."""
    if direction not in {"encode", "decode"}:
        raise ValueError("direction must be 'encode' or 'decode'.")
    fallback = max(1, int(default))
    for spelling in ("spacial", "spatial"):
        method = getattr(vae, f"{spelling}_compression_{direction}", None)
        if callable(method):
            try:
                value = method()
                value = int(value)
                if value > 0:
                    return value
            except (TypeError, ValueError, RuntimeError, AttributeError):
                continue
    return fallback

def vae_temporal_compression_decode(vae: Any) -> int | None:
    """Return a positive integer video-frame decode ratio, when the VAE exposes one.

    ComfyUI's temporal decoder ratio is model-owned and may be absent for image
    VAEs. Invalid or unavailable values deliberately disable temporal tiling.
    """
    method = getattr(vae, "temporal_compression_decode", None)
    if not callable(method):
        return None
    try:
        value = method()
        ratio = int(round(float(value)))
    except (TypeError, ValueError, OverflowError, RuntimeError, AttributeError):
        return None
    return ratio if ratio > 0 else None


def runtime_versions() -> dict[str, str]:
    """Return Python and Torch version strings without importing ComfyUI."""
    import platform

    try:
        torch_module = importlib.import_module("torch")
        torch_version = str(getattr(torch_module, "__version__", "unknown"))
    except Exception:
        torch_version = "unavailable"
    return {
        "python_version": platform.python_version(),
        "torch_version": torch_version,
    }
