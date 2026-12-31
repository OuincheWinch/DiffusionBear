"""Three-stage memory lifecycle for mflux text-to-image pipelines.

The stock mflux pipeline owns text encoder, DiT and VAE for the whole call. On a
16 GB Mac the text encoder is dead weight after the prompt is encoded, and the
DiT is dead weight after the last denoise step; keeping both resident turns the
peak into a swap event. This module mirrors tools/fibo2/fibo2_q4_inference.py:

    Stage 1  text encoder -> embeddings -> del encoder -> gc -> clear_cache
    Stage 2  DiT          -> latents     -> del DiT     -> gc -> clear_cache
    Stage 3  VAE          -> pixels      -> del VAE     -> gc -> clear_cache

Only one model tree is resident at a time, except for Krea txt2img with LoRA
adapters: that DiT can stay warm across consecutive prompts to avoid repeated
adapter application. The intermediate tensors are tiny compared with the
weights. Each stage loads one component through mflux's own
WeightLoader/WeightApplier so quantisation, LoRA maps and checkpoint layouts are
identical to the monolithic pipeline.

Supported now: FLUX.2 Klein 4B/9B, Krea 2 Turbo, Qwen-Image 2.1 / Turbo.
Reference-image and edit variants deliberately fall back to the stock pipeline:
they need the VAE during latent preparation and/or a KV cache, which is not a
three-stage txt2img lifecycle.
"""
from __future__ import annotations

import gc
import hashlib
import math
import os
import tempfile
import threading
import time
import uuid
from collections import Counter, OrderedDict
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import mlx.core as mx
from mlx import nn
from PIL import Image, ImageFilter

from mflux.models.common.config.config import Config
from mflux.models.common.config.model_config import ModelConfig
from mflux.models.common.vae.tiling_config import TilingConfig
from mflux.models.common.weights.loading.loaded_weights import LoadedWeights
from mflux.models.common.weights.loading.weight_applier import WeightApplier
from mflux.models.common.weights.loading.weight_loader import WeightLoader
from mflux.utils.generated_image import GeneratedImage
from mflux.utils.image_util import ImageUtil


_STAGE_MODELS = {
    "flux1-schnell",
    "flux2-klein-4b",
    "flux2-klein-9b",
    "flux3-klein",
    "krea2-turbo",
    "qwen-image-2.1",
    "qwen-image-2.1-turbo",
    "qwen-image-edit",
    "z-image-turbo",
    "ernie-image-turbo",
    "ideogram-4-fp8",
    "ideogram-4.6-dev-fp8",
}


_REFERENCE_MODELS = {
    "flux1-schnell",
    "flux2-klein-4b",
    "flux2-klein-9b",
    "flux3-klein",
    "krea2-turbo",
    "qwen-image-edit",
    "z-image-turbo",
    "ernie-image-turbo",
    "ideogram-4.6-dev-fp8",
}


_COMPACT_RESIDENT_MODELS = {
    "flux2-klein-4b",
    "flux3-klein",
}

_STAGED_PROMPT_CACHE: OrderedDict[tuple, tuple[dict[str, Any], int]] = OrderedDict()
_STAGED_PROMPT_CACHE_MAX = 16
# Entry count alone does not bound memory: Qwen-VL / Krea embeddings are far
# larger than FLUX.2's ~16 MB. Same byte budget as generator's prompt cache.
_STAGED_PROMPT_CACHE_MAX_BYTES = 256 * (1 << 20)


def _embeddings_nbytes(embeddings: Any) -> int:
    if isinstance(embeddings, dict):
        return sum(_embeddings_nbytes(value) for value in embeddings.values())
    if isinstance(embeddings, (tuple, list)):
        return sum(_embeddings_nbytes(item) for item in embeddings)
    return int(getattr(embeddings, "nbytes", 0) or 0)


def _staged_prompt_cache_bytes() -> int:
    return sum(_embeddings_nbytes(e) for e, _bits in _STAGED_PROMPT_CACHE.values())


def _staged_prompt_cache_put(cache_key: tuple, embeddings: dict[str, Any], bits: int) -> None:
    # Only one model's embeddings are ever useful: a switch makes the others dead weight.
    for key in [k for k in _STAGED_PROMPT_CACHE if k[0] != cache_key[0]]:
        _STAGED_PROMPT_CACHE.pop(key, None)
    _STAGED_PROMPT_CACHE[cache_key] = (dict(embeddings), bits)
    _STAGED_PROMPT_CACHE.move_to_end(cache_key)
    while len(_STAGED_PROMPT_CACHE) > 1 and (
        len(_STAGED_PROMPT_CACHE) > _STAGED_PROMPT_CACHE_MAX
        or _staged_prompt_cache_bytes() > _STAGED_PROMPT_CACHE_MAX_BYTES
    ):
        _STAGED_PROMPT_CACHE.popitem(last=False)


_staged_cache_put = _staged_prompt_cache_put


# Disk-cache namespace for Qwen-Image-Edit reference-conditioned prompt
# embeddings. Distinct from the plain "staged_mflux" engine so a
# reference-conditioned entry can never alias a txt2img entry or another
# model's entry. Bump the suffix whenever the key schema below changes.
_QWENEDIT_REF_DISK_CACHE_ENGINE = "staged_mflux_qwenedit_ref_v1"


def _qwenedit_ref_disk_key(
    disk_cache,
    *,
    model_id: str,
    root,
    quantization: int,
    prompt: str,
    negative_prompt: str,
    guidance,
    lora_key: tuple,
    ref_files,
    width: int,
    height: int,
    te_variant: str,
    compute_precision,
    vl_width,
    vl_height,
) -> str | None:
    """Disk-cache identity for Qwen-Image-Edit reference-conditioned embeddings.

    The Qwen-Image-Edit VLM tokenizer and vision transformer consume the
    reference image pixels (``tokenize_with_image``) plus the reference-derived
    ``vl_width``/``vl_height``, so every conditioning input is part of the key:
    model/root/quantization/mflux version/TE variant, prompt, negative prompt,
    guidance, LoRA TE signature, per-reference resolved path + mtime_ns + size,
    output width/height, compute precision and the VL grid. Any missing identity
    component (unset VL dims, stat-failed references) returns ``None`` so the
    caller bypasses the disk cache instead of aliasing another request.
    """
    if not ref_files:
        return None
    if vl_width is None or vl_height is None:
        return None
    try:
        return disk_cache.key(
            engine=_QWENEDIT_REF_DISK_CACHE_ENGINE,
            model_fingerprint=(
                f"{model_id}:{root}:{int(quantization)}:"
                f"mflux-{_vendor_version()}:{te_variant}"
            ),
            prompt=prompt,
            negative_prompt=negative_prompt,
            clip_skip=2,
            te_signature=[":".join(str(part) for part in item) for item in lora_key],
            extra={
                "guidance": float(guidance or 0.0),
                "te_variant": str(te_variant),
                "width": int(width),
                "height": int(height),
                "compute_precision": str(compute_precision or "default"),
                "refs": [[str(path), int(mtime_ns), int(size)] for path, mtime_ns, size in ref_files],
                "vl_width": int(vl_width),
                "vl_height": int(vl_height),
            },
        )
    except Exception:
        return None


def clear_staged_prompt_cache(keep_model_id: str | None = None) -> int:
    """Drop cached prompt embeddings, except those of ``keep_model_id``; returns the count dropped."""
    doomed = [k for k in _STAGED_PROMPT_CACHE if keep_model_id is None or k[0] != str(keep_model_id)]
    for key in doomed:
        _STAGED_PROMPT_CACHE.pop(key, None)
    return len(doomed)


# Krea's production recipe pays two LoRA applications plus a quantized DiT
# reload for every prompt in the staged lifecycle. Keep that single DiT alive
# across prompts when LoRA adapters are active; text encoder and VAE remain
# stage-evicted, so the resident footprint stays far below the monolithic path.
_STAGED_TRANSFORMER_CACHE: OrderedDict[tuple, tuple[nn.Module, int]] = OrderedDict()
_STAGED_TRANSFORMER_WATCHDOG = None


def cancel_staged_transformer_watchdog() -> None:
    global _STAGED_TRANSFORMER_WATCHDOG
    if _STAGED_TRANSFORMER_WATCHDOG is not None:
        _STAGED_TRANSFORMER_WATCHDOG.cancel()
        _STAGED_TRANSFORMER_WATCHDOG = None


def arm_staged_transformer_watchdog(idle_s: int) -> None:
    global _STAGED_TRANSFORMER_WATCHDOG
    cancel_staged_transformer_watchdog()
    if int(idle_s) <= 0 or not _STAGED_TRANSFORMER_CACHE:
        return

    def _release():
        global _STAGED_TRANSFORMER_WATCHDOG
        clear_staged_transformer_cache()
        _STAGED_TRANSFORMER_WATCHDOG = None

    timer = threading.Timer(int(idle_s), _release)
    timer.daemon = True
    _STAGED_TRANSFORMER_WATCHDOG = timer
    timer.start()


def _lora_file_signature(path: str) -> tuple:
    try:
        resolved = str(Path(path).expanduser().resolve())
        stat = Path(resolved).stat()
        return (resolved, stat.st_size, stat.st_mtime_ns)
    except Exception:
        return (str(path), None, None)


def _transformer_cache_key(adapter) -> tuple:
    loras = tuple(
        (*_lora_file_signature(path), float(scale))
        for path, scale in zip(adapter.lora_paths, adapter.lora_scales)
    )
    return (
        str(adapter.model_id),
        str(adapter.root),
        int(adapter.quantization),
        loras,
        str(getattr(adapter, "compute_precision", "default") or "default"),
    )


def clear_staged_transformer_cache(keep_model_id: str | None = None) -> int:
    cancel_staged_transformer_watchdog()
    doomed = [
        key for key in _STAGED_TRANSFORMER_CACHE
        if keep_model_id is None or key[0] != str(keep_model_id)
    ]
    for key in doomed:
        _STAGED_TRANSFORMER_CACHE.pop(key, None)
    if doomed:
        _release_cache()
    return len(doomed)


def _get_krea_transformer(adapter) -> tuple[nn.Module | None, bool]:
    cancel_staged_transformer_watchdog()
    if not adapter.loras:
        doomed = [key for key in _STAGED_TRANSFORMER_CACHE if key[0] == str(adapter.model_id)]
        for key in doomed:
            _STAGED_TRANSFORMER_CACHE.pop(key, None)
        if doomed:
            _release_cache()
        return None, False
    key = _transformer_cache_key(adapter)
    cached = _STAGED_TRANSFORMER_CACHE.get(key)
    if cached is not None:
        _STAGED_TRANSFORMER_CACHE.move_to_end(key)
        transformer, bits = cached
        adapter.bits = bits
        return transformer, True

    clear_staged_transformer_cache()

    from mflux.models.krea2.model.krea2_transformer.transformer import Krea2Transformer
    from mflux.models.krea2.weights.krea2_lora_mapping import Krea2LoRAMapping

    adapter._phase("loading_transformer", "Stage 2/3: loading Krea 2 DiT")
    transformer = Krea2Transformer(**(getattr(adapter.model_config, "transformer_overrides", None) or {}))
    bits = _load_one(adapter.definition, "transformer", adapter.root, adapter.quantization, transformer) or adapter.bits
    adapter.bits = bits
    adapter._apply_transformer_lora(transformer, Krea2LoRAMapping.get_mapping())
    adapter._apply_compute_precision(transformer)
    _STAGED_TRANSFORMER_CACHE[key] = (transformer, int(bits))
    return transformer, False


def _ideogram46_dit_cache_allowed() -> bool:
    if _host_unified_memory_gb() < 30.0:
        return False
    if os.environ.get("DIFFUSIONBEAR_IDEOGRAM46_REFERENCE_FP8_WEIGHTS"):
        return False
    if os.environ.get("DIFFUSIONBEAR_DISABLE_IDEOGRAM46_DIT_CACHE") == "1":
        return False
    return True


def _get_ideogram46_transformer(adapter) -> tuple[nn.Module | None, bool]:
    cancel_staged_transformer_watchdog()
    if not _ideogram46_dit_cache_allowed():
        doomed = [key for key in _STAGED_TRANSFORMER_CACHE if key[0] == str(adapter.model_id)]
        for key in doomed:
            _STAGED_TRANSFORMER_CACHE.pop(key, None)
        if doomed:
            _release_cache()
        return None, False
    key = _transformer_cache_key(adapter)
    cached = _STAGED_TRANSFORMER_CACHE.get(key)
    if cached is not None:
        _STAGED_TRANSFORMER_CACHE.move_to_end(key)
        transformer, bits = cached
        adapter.bits = bits
        return transformer, True
    clear_staged_transformer_cache()
    return None, False


def _put_ideogram46_transformer(adapter, conditional: nn.Module, bits: int) -> None:
    if not _ideogram46_dit_cache_allowed():
        return
    key = _transformer_cache_key(adapter)
    doomed = [existing_key for existing_key in _STAGED_TRANSFORMER_CACHE if existing_key != key]
    for existing_key in doomed:
        _STAGED_TRANSFORMER_CACHE.pop(existing_key, None)
    if doomed:
        _release_cache()
    _STAGED_TRANSFORMER_CACHE[key] = (conditional, int(bits))
    _STAGED_TRANSFORMER_CACHE.move_to_end(key)


_COMPILE_DISABLED_DEPTH = 0


@contextmanager
def _compile_disabled():
    # mflux's predict closures capture the freshly loaded transformer, so once
    # mx.compile traces them the weights become graph constants that MLX keeps
    # after every Python reference is gone: ~2 GB of FLUX.2 DiT stayed active
    # after each staged run and the next run peaked 2 GB higher. A staged run
    # rebuilds the transformer anyway, so the compiled graph is never reused.
    global _COMPILE_DISABLED_DEPTH
    if os.environ.get("DIFFUSIONBEAR_STAGED_COMPILE") == "1" or os.environ.get("MLX_DISABLE_COMPILE"):
        yield
        return
    _COMPILE_DISABLED_DEPTH += 1
    if _COMPILE_DISABLED_DEPTH == 1:
        mx.disable_compile()
    try:
        yield
    finally:
        _COMPILE_DISABLED_DEPTH -= 1
        if _COMPILE_DISABLED_DEPTH == 0:
            mx.enable_compile()


@contextmanager
def _stateless_compile_scope():
    """Temporarily re-enable mx.compile for pure weight-free tensor functions."""
    if _COMPILE_DISABLED_DEPTH <= 0 or os.environ.get("MLX_DISABLE_COMPILE"):
        yield
        return
    mx.enable_compile()
    try:
        yield
    finally:
        mx.disable_compile()


@mx.compile
def _compiled_ideo46_euler_step(z: mx.array, pos_v: mx.array, dt: float) -> mx.array:
    return z + pos_v * dt


@mx.compile
def _compiled_ideo46_anchored_step(
    z: mx.array,
    pos_v: mx.array,
    ref_init_z: mx.array,
    anchor_weights: mx.array,
    one_minus_t: float,
    inv_denom: float,
    dt: float,
) -> mx.array:
    x0_pred = z + one_minus_t * pos_v
    x0_blended = x0_pred * (1.0 - anchor_weights) + ref_init_z * anchor_weights
    v_eff = (x0_blended - z) * inv_denom
    return z + v_eff * dt


_IDEO46_LATENT_SHIFT_2X2: mx.array | None = None
_IDEO46_LATENT_SCALE_2X2: mx.array | None = None


def _get_ideogram46_latent_norm_2x2() -> tuple[mx.array, mx.array]:
    global _IDEO46_LATENT_SHIFT_2X2, _IDEO46_LATENT_SCALE_2X2
    if _IDEO46_LATENT_SHIFT_2X2 is None or _IDEO46_LATENT_SCALE_2X2 is None:
        import numpy as np
        from mflux.models.ideogram4.latent_creator.ideogram4_latent_creator import Ideogram4LatentCreator

        shift2 = np.array(Ideogram4LatentCreator.LATENT_SHIFT, dtype=np.float32).reshape(2, 2, 32)
        scale2 = np.array(Ideogram4LatentCreator.LATENT_SCALE, dtype=np.float32).reshape(2, 2, 32)
        shift_arr = mx.array(shift2.transpose(2, 0, 1).reshape(1, 32, 1, 2, 1, 2), dtype=mx.float32)
        scale_arr = mx.array(scale2.transpose(2, 0, 1).reshape(1, 32, 1, 2, 1, 2), dtype=mx.float32)
        mx.eval(shift_arr, scale_arr)
        _IDEO46_LATENT_SHIFT_2X2 = shift_arr
        _IDEO46_LATENT_SCALE_2X2 = scale_arr
    return _IDEO46_LATENT_SHIFT_2X2, _IDEO46_LATENT_SCALE_2X2
# Encoded reference images keyed by file identity and encode arguments, so a
# re-roll of the same edit skips Stage 1/4 (reference VAE load + encode).
_REFERENCE_CACHE: OrderedDict[tuple, dict[str, Any]] = OrderedDict()
_REFERENCE_CACHE_MAX = 4


def _host_unified_memory_gb() -> float:
    try:
        import hardware_limits

        total_gb = float(hardware_limits.memory_profile().get("total_gb") or 0.0)
        if total_gb > 0.0:
            return total_gb
    except Exception:
        pass
    try:
        total_bytes = int(os.sysconf("SC_PHYS_PAGES")) * int(os.sysconf("SC_PAGE_SIZE"))
        if total_bytes > 0:
            return total_bytes / (1 << 30)
    except Exception:
        pass
    return 16.0


def _staged_embeds_to_numpy(embeddings: dict[str, Any], bits: int) -> dict[str, Any] | None:
    """Serialize staged embeddings dict losslessly (preserving bfloat16) for PromptEmbeddingCache."""
    try:
        import json
        import numpy as np

        payload: dict[str, Any] = {}
        entries: dict[str, Any] = {}
        for k, v in embeddings.items():
            if v is None:
                entries[k] = None
            elif isinstance(v, mx.array):
                mx.eval(v)
                raw = mx.contiguous(v).view(mx.uint8)
                mx.eval(raw)
                payload[f"t_{k}"] = np.ascontiguousarray(np.asarray(raw))
                entries[k] = {
                    "dtype": str(v.dtype).rsplit(".", 1)[-1],
                    "shape": [int(n) for n in v.shape],
                }
            else:
                return None
        meta = {"bits": int(bits), "entries": entries}
        payload["meta"] = np.frombuffer(
            json.dumps(meta, separators=(",", ":")).encode("utf-8"), dtype=np.uint8
        )
        return payload
    except Exception:
        return None


def _staged_embeds_from_numpy(data: dict[str, Any]) -> tuple[dict[str, Any], int] | None:
    """Rebuild staged embeddings dict and bits from PromptEmbeddingCache."""
    try:
        import json
        import numpy as np

        meta = json.loads(bytes(np.asarray(data["meta"], dtype=np.uint8)).decode("utf-8"))
        bits = int(meta["bits"])
        out: dict[str, Any] = {}
        for k, info in meta["entries"].items():
            if info is None:
                out[k] = None
            else:
                dtype = getattr(mx, str(info["dtype"]).rsplit(".", 1)[-1])
                raw = np.asarray(data[f"t_{k}"], dtype=np.uint8)
                shape = tuple(int(n) for n in info["shape"])
                out[k] = mx.array(raw).view(dtype).reshape(shape)
        return out, bits
    except Exception:
        return None


def supports_staged(
    model_id: str,
    *,
    variant: str = "standard",
    ref_paths: list[str] | None = None,
    image_strength: float | None = None,
) -> bool:
    """True for txt2img, and for reference models with their 4-stage lifecycle."""
    if variant == "controlnet":
        return False
    if model_id not in _STAGE_MODELS:
        return False
    # mflux >= 0.23 loads Qwen-Image-2.1 packs through its own normalizer; the
    # per-component staged loader predates it and scrambles those weights (measured
    # 2026-11: mosaic garbage at 2 and 4 steps). The Qwen subprocess is the proven
    # path on 0.23, so staged stays off for the qwen21 family there.
    if model_id.startswith("qwen-image-2.1") and _mflux_at_least(0, 23):
        return False
    if ref_paths:
        return model_id in _REFERENCE_MODELS
    return variant == "standard"


def _vendor_version() -> str:
    try:
        from importlib.metadata import version

        return version("mflux")
    except Exception:
        return "unknown"


def _mflux_at_least(major: int, minor: int) -> bool:
    try:
        parts = _vendor_version().split(".")
        return (int(parts[0]), int(parts[1])) >= (major, minor)
    except Exception:
        return False


def should_use_staged_default(
    model_id: str,
    *,
    variant: str = "standard",
    width: int = 1024,
    height: int = 1024,
    has_refs: bool = False,
    ref_paths: list[str] | None = None,
) -> bool:
    """Smart tiered staging default for 16 GB Apple Silicon.

    Compact models (FLUX.2 Klein 4B, FLUX.3 Klein) without reference images at
    <= 1024x1024 stay on the warm resident pipeline so consecutive runs pay 0.0s
    reload. Heavy models (FLUX.1 Schnell 12B + T5-XXL, Krea 2, FLUX.2 Klein 9B,
    Z-Image Turbo, Qwen-Image 2.1 / Edit), reference edits, and > 1 MP outputs
    use staged eviction to avoid 16 GB swap/OOM.
    """
    eff_refs = ref_paths if ref_paths is not None else (["__ref__"] if has_refs else None)
    if not supports_staged(model_id, variant=variant, ref_paths=eff_refs):
        return False
    if model_id in _COMPACT_RESIDENT_MODELS and not has_refs and not ref_paths and (width * height) <= (1024 * 1024):
        return False
    return True


def _release_cache() -> None:
    gc.collect()
    try:
        mx.clear_cache()
    except Exception:
        pass


def _stage_memory() -> dict[str, float]:
    """MLX peak/active/cache and process footprint in MiB; resets the MLX peak."""
    from engine_metrics import footprint_mb, observe_mlx_peak

    mib = 1024 * 1024
    out: dict[str, float] = {}
    for key, name in (("mlx_peak_mb", "get_peak_memory"), ("mlx_active_mb", "get_active_memory"),
                      ("mlx_cache_mb", "get_cache_memory")):
        fn = getattr(mx, name, None)
        if fn is not None:
            try:
                value = fn()
                if key == "mlx_peak_mb":
                    observe_mlx_peak(value)
                out[key] = round(value / mib, 1)
            except Exception:
                pass
    footprint = footprint_mb()
    if footprint is not None:
        out["footprint_mb"] = round(footprint, 1)
    try:
        mx.reset_peak_memory()
    except Exception:
        pass
    return out


def apply_mlx_cache_limit() -> int | None:
    """Cap the MLX buffer cache per engine_memory policy; returns the previous cap."""
    from engine_memory import mlx_cache_limit_bytes

    limit = mlx_cache_limit_bytes()
    setter = getattr(mx, "set_cache_limit", None)
    if setter is None:
        return None
    if limit is None:
        import hardware_limits

        hardware_limits.apply_metal_cache_limit()
        return None
    try:
        return setter(limit)
    except Exception:
        return None


def restore_mlx_cache_limit(previous: int | None) -> None:
    setter = getattr(mx, "set_cache_limit", None)
    if previous is None or setter is None:
        return
    try:
        setter(previous)
    except Exception:
        pass


def _reference_cache_key(adapter, model_id, ref_paths, width, height, image_strength, seed, steps) -> tuple | None:
    files = []
    for path in ref_paths:
        try:
            resolved = Path(path).expanduser().resolve()
            stat = resolved.stat()
        except OSError:
            return None
        files.append((str(resolved), stat.st_mtime_ns, stat.st_size))
    noise_args = () if getattr(adapter, "reference_encode_is_deterministic", False) else (
        image_strength, int(seed), int(steps), getattr(adapter, "sampler_name", None),
    )
    ideogram46_args = (
        os.environ.get("DIFFUSIONBEAR_IDEOGRAM46_REFERENCE_PATCH_ORDER", "rowmajor"),
        os.environ.get("DIFFUSIONBEAR_IDEOGRAM46_REFERENCE_MROPE_MODE", "qwen"),
        os.environ.get("DIFFUSIONBEAR_IDEOGRAM46_ALLOW_LATENT_INIT", ""),
        os.environ.get("DIFFUSIONBEAR_IDEOGRAM46_REFERENCE_INIT_STRENGTH", ""),
        os.environ.get("DIFFUSIONBEAR_IDEOGRAM46_REFERENCE_INIT_SCHEDULE", "rescaled"),
        float(image_strength) if image_strength is not None else None,
        getattr(adapter, "reference_init_source_path", ""),
        bool(getattr(adapter, "reference_edit_mask_path", "")),
    ) if model_id == "ideogram-4.6-dev-fp8" else ()
    return (
        str(model_id), str(getattr(adapter, "root", "")), int(getattr(adapter, "quantization", 0) or 0),
        tuple(files), int(width), int(height), noise_args, ideogram46_args,
    )


def _eval(*arrays: mx.array) -> None:
    live = [a for a in arrays if a is not None]
    if live:
        mx.eval(*live)


def _tiling_for(width: int, height: int) -> TilingConfig | None:
    # Match the app's 16 GB policy: tile only when the decode is large enough to
    # matter. 512x768 fits without tiling.
    if width * height <= 512 * 768:
        return None
    return TilingConfig(
        vae_decode_tiles_per_dim=2,
        vae_decode_tile_size=512,
        vae_decode_overlap=8,
    )


def _get_component(definition, name: str):
    for component in definition.get_components():
        if component.name == name:
            return component
    raise KeyError(f"mflux weight definition has no component {name!r}")


def _infer_stored_quantization(component_weights, group_size: int = 64) -> int | None:
    """Bit width of a pre-quantized component, read from packed weight/scales shapes.

    A packed weight is ``input_dims * bits / 32`` wide and its scales are
    ``input_dims / group_size`` wide, so ``bits = 32 * w / (s * group_size)``.
    The most common width wins; mflux's WeightApplier still structures each
    layer at its own stored width.
    """
    from mlx.utils import tree_flatten

    try:
        shapes = {str(key): getattr(value, "shape", None) for key, value in tree_flatten(component_weights)}
    except Exception:
        return None
    widths: Counter[int] = Counter()
    for key, scales_shape in shapes.items():
        if not key.endswith(".scales") or not scales_shape:
            continue
        weight_shape = shapes.get(key[: -len(".scales")] + ".weight")
        if not weight_shape or not scales_shape[-1] or not group_size:
            continue
        bits = weight_shape[-1] * 32 / (scales_shape[-1] * group_size)
        if bits in (2, 3, 4, 5, 6, 8):
            widths[int(bits)] += 1
    if widths:
        return widths.most_common(1)[0][0]
    if any(key.endswith(".scales") or ".scales." in key for key in shapes):
        return 4
    return None


def _apply_loaded(definition, name: str, loaded: LoadedWeights, quantize: int, model: nn.Module):
    component_weights = loaded.components.get(name)
    if component_weights is None:
        raise RuntimeError(f"no {name} weights in the loaded component set")
    # HF conversions often omit mflux's quantization_level metadata but still
    # carry packed q4 weights + scales. Without this, WeightApplier tries to
    # quantize uint32 packed tensors and raises "Only real floating types...".
    if loaded.meta_data.quantization_level is None:
        inferred = _infer_stored_quantization(
            component_weights, int(getattr(definition, "quantization_group_size", 64) or 64)
        )
        if inferred is not None:
            loaded.meta_data.quantization_level = inferred
    one = LoadedWeights(components={name: component_weights}, meta_data=loaded.meta_data)
    return WeightApplier.apply_and_quantize(
        weights=one,
        models={name: model},
        quantize_arg=quantize,
        weight_definition=definition,
    )


def _load_one(definition, name: str, root: Path, quantize: int, model: nn.Module):
    """Load exactly one mflux component into ``model`` and return the bit width."""
    component = _get_component(definition, name)
    loaded = WeightLoader.load_single_local(component=component, root_path=root)
    if getattr(definition, "__name__", "") == "Qwen21WeightDefinition":
        from mflux.models.qwen21.qwen21_initializer import Qwen21Initializer

        if hasattr(Qwen21Initializer, "_rebuild_quantized_layers"):
            # mflux <= 0.20 fork only; >= 0.23 handles these packs natively and
            # staged qwen is disabled in supports_staged() anyway.
            Qwen21Initializer._rebuild_quantized_layers(model, loaded.components[name])
    return _apply_loaded(definition, name, loaded, quantize, model)


# Tokenizers are a few MB of host memory but took 0.5-0.85 s to rebuild per prompt.
_TOKENIZER_CACHE: OrderedDict[tuple, Any] = OrderedDict()
_TOKENIZER_CACHE_MAX = 2


def _tokenizer_fingerprint(root: Path) -> tuple:
    # A repair rewrites tokenizer files in place; the mtimes make that a cache miss.
    stamps = []
    for path in sorted(Path(root).glob("tokenizer*/*")):
        try:
            stamps.append((path.relative_to(root).as_posix(), path.stat().st_mtime_ns))
        except OSError:
            pass
    return tuple(stamps)


def _load_tokenizers(definition, root: Path):
    from mflux.models.common.tokenizer import TokenizerLoader

    key = (
        str(root),
        getattr(definition, "__name__", None) or type(definition).__name__,
        _tokenizer_fingerprint(root),
    )
    cached = _TOKENIZER_CACHE.get(key)
    if cached is not None:
        _TOKENIZER_CACHE.move_to_end(key)
        return cached
    tokenizers = TokenizerLoader.load_all(definitions=definition.get_tokenizers(), model_path=str(root))
    _TOKENIZER_CACHE[key] = tokenizers
    while len(_TOKENIZER_CACHE) > _TOKENIZER_CACHE_MAX:
        _TOKENIZER_CACHE.popitem(last=False)
    return tokenizers


def clear_reference_cache() -> None:
    _REFERENCE_CACHE.clear()


@dataclass
class StageResult:
    image: Image.Image
    model_config: ModelConfig
    quantization: int
    seed: int
    prompt: str
    steps: int
    guidance: float
    negative_prompt: str
    width: int
    height: int
    lora_paths: list[str]
    lora_scales: list[float]
    load_time: float
    inference_time: float
    stage_times: dict[str, float] = field(default_factory=dict)
    stage_memory: dict[str, dict[str, float]] = field(default_factory=dict)
    compute_precision: str = "default"
    reference_input_count: int = 0
    reference_token_count: int = 0


def _resolve_compute_precision(value: str | None) -> tuple[Any, str]:
    """Resolve a requested compute precision string into (mx.Dtype | None, label)."""
    if value is None:
        return None, "default"
    normalized = str(value).strip().lower()
    if normalized in ("", "auto", "default"):
        return None, "default"
    if normalized == "float16":
        return mx.float16, "float16"
    if normalized == "bfloat16":
        return mx.bfloat16, "bfloat16"
    raise ValueError(f"unsupported compute_precision: {value!r}")


def _enable_strip_vae_decode(vae) -> None:
    """Use seamless row-strip decoding (low_memory) when the VAE supports it."""
    if vae is not None and hasattr(vae, "decode_mode"):
        try:
            from mflux.models.common.vae.block_decoder import VAEBlockDecoder

            vae.decode_mode = VAEBlockDecoder.LOW_MEMORY
        except Exception:
            pass


class _Adapter:
    definition = None
    loras_affect_text_encoder = True
    model_config: ModelConfig

    def __init__(self, model_id: str, model_path: str | Path, quantization: int,
                 loras: list[dict] | None, phase_cb: Callable | None = None,
                 progress_cb: Callable | None = None, cancel_check: Callable | None = None):
        self.model_id = model_id
        self.root = Path(model_path).expanduser().resolve()
        if not self.root.is_dir():
            raise FileNotFoundError(f"staged mflux needs a local model directory: {self.root}")
        self.quantization = int(quantization)
        self.loras = list(loras or [])
        self.phase_cb = phase_cb
        self.progress_cb = progress_cb
        self.cancel_check = cancel_check
        self.lora_paths = [str(item["path"]) for item in self.loras]
        self.lora_scales = [float(item.get("scale", 1.0)) for item in self.loras]
        self.fast_vae = False
        self.mossfet_vae = False
        self.compute_precision = "default"
        self.compute_precision_dtype = None

    def _phase(self, name: str, detail: str) -> None:
        if self.phase_cb is not None:
            try:
                self.phase_cb(name, detail)
            except Exception:
                pass

    def _check_cancel(self) -> None:
        if self.cancel_check is not None:
            self.cancel_check()

    def _step(self, t: int) -> None:
        self._check_cancel()
        if self.progress_cb is not None:
            self.progress_cb(int(t))

    def _init_liteca_state(self, model_id: str, steps: int, *, sampler: str | None = None, has_refs: bool = False):
        """Return a ResidualCacheState when LiteCa is enabled and eligible, else None."""
        if not getattr(self, "liteca_enabled", False):
            return None
        import liteca

        preset = liteca.resolve_preset(model_id, steps, sampler=sampler, has_refs=has_refs)
        if preset is None:
            return None
        return liteca.ResidualCacheState(steps, preset.warmup, preset.interval)

    @staticmethod
    def _liteca_eval_step(lc_state, step_key: int, out_shape: tuple[int, ...], compute_fn: Callable[[], mx.array], out_dtype):
        """Evaluate compute_fn on anchor steps and extrapolate cached residuals on skipped steps."""
        if lc_state is None:
            return compute_fn()
        lc_step, lc_branch = lc_state.next_step_for_key(step_key)
        if not lc_state.is_anchor(lc_step):
            cached = lc_state.extrapolate(lc_branch, lc_step, out_shape)
            if cached is not None:
                return cached.astype(out_dtype)
        out = compute_fn()
        lc_state.record(lc_branch, lc_step, out.astype(mx.float32))
        return out

    def _apply_transformer_lora(
        self,
        transformer: nn.Module,
        mapping,
        weight_transform: Callable[[dict, dict[str, dict]], dict] | None = None,
    ) -> None:
        if not self.loras:
            return
        from mflux.models.common.lora.mapping.lora_loader import LoRALoader

        LoRALoader.load_and_apply_lora(
            lora_mapping=mapping,
            transformer=transformer,
            lora_paths=self.lora_paths,
            lora_scales=self.lora_scales,
            bake_lora=False,
            weight_transform=weight_transform,
        )
        mx.eval(transformer.parameters())

    def _apply_compute_precision(self, transformer: nn.Module) -> None:
        dtype = getattr(self, "compute_precision_dtype", None)
        if dtype is None or not hasattr(transformer, "apply_compute_precision"):
            return
        from mflux.models.common.compute_precision import ComputePrecision

        if dtype not in ComputePrecision.CHOICES.values():
            return
        transformer.apply_compute_precision(ComputePrecision(dtype))

    def encode_references(self, ref_paths: list[str], width: int, height: int,
                          image_strength: float | None, seed: int, steps: int) -> dict[str, Any]:
        return {}

    def encode(self, prompt: str, negative_prompt: str, guidance: float) -> dict[str, Any]:
        raise NotImplementedError

    def denoise(self, prompt: str, negative_prompt: str, width: int, height: int,
                steps: int, guidance: float, seed: int, embeddings: dict[str, Any],
                reference: dict[str, Any] | None = None) -> dict[str, Any]:
        raise NotImplementedError

    def decode(self, latents: mx.array, width: int, height: int, meta: dict[str, Any]) -> Image.Image:
        raise NotImplementedError


def _decode_with_taef(variant: str, nchw_latents: mx.array) -> Image.Image | None:
    """Fast TAEF mini-VAE decode when ``fast_vae`` is enabled; returns None on fallback."""
    try:
        from generator import _get_taef_decoder

        dec = _get_taef_decoder(variant)
        nhwc = mx.transpose(nchw_latents, (0, 2, 3, 1))
        decoded_nhwc = dec.decode(nhwc)
        decoded = mx.transpose(decoded_nhwc, (0, 3, 1, 2)) * 2.0 - 1.0
        mx.eval(decoded)
        return ImageUtil.to_pil(decoded)
    except Exception:
        return None


def _install_rope_hook(model_id: str, extra_hook: str | None = None) -> None:
    """Install compiled RoPE/sampler hooks from generator when available."""
    try:
        import generator

        if extra_hook == "krea2":
            generator._install_krea_sampler_scalar_cache()
            generator._install_krea_euler_a_trailing()
        elif extra_hook == "flux3":
            generator._install_flux3_compiled_scheduler_step()
        generator._install_rope_cache(model_id)
    except Exception:
        pass


_QWEN3VL_MROPE_PATCHED = False


def _install_qwen3vl_mlx_mrope() -> None:
    """Replace Qwen3VL NumPy interleaved mrope with pure-MLX ops (avoids np.array guard sync)."""
    global _QWEN3VL_MROPE_PATCHED
    if _QWEN3VL_MROPE_PATCHED:
        return
    try:
        from mflux.models.common_models.qwen3_vl.qwen3_vl_rope import Qwen3VLRotaryEmbedding

        @staticmethod
        def _mlx_interleaved_mrope(freqs: mx.array, mrope_section: list[int]) -> mx.array:
            idx = mx.arange(freqs.shape[-1])
            out = freqs[0]
            for dim, offset in enumerate((1, 2), start=1):
                length = int(mrope_section[dim]) * 3
                mask = (idx < length) & ((idx % 3) == offset)
                out = mx.where(mask, freqs[dim], out)
            return out

        Qwen3VLRotaryEmbedding._apply_interleaved_mrope = _mlx_interleaved_mrope
        _QWEN3VL_MROPE_PATCHED = True
    except Exception:
        pass


def _mlx_quantized_dir(path: Path) -> bool:
    index = path / "model.safetensors.index.json"
    if not index.is_file():
        return False
    try:
        import json
        weight_map = json.loads(index.read_text("utf-8")).get("weight_map") or {}
        return any(str(key).endswith(".scales") for key in weight_map)
    except Exception:
        return False


def _load_mlx_shards(path: Path) -> dict:
    import json
    index = path / "model.safetensors.index.json"
    shards = []
    if index.is_file():
        try:
            shards = sorted(set((json.loads(index.read_text("utf-8")).get("weight_map") or {}).values()))
        except Exception:
            shards = []
    if not shards:
        shards = [p.name for p in sorted(path.glob("*.safetensors"))]
    weights = {}
    root = path.resolve()
    for name in shards:
        # The index JSON is downloaded, untrusted metadata: a weight_map value
        # must never escape the model directory (absolute path, ".." segments
        # or symlink), otherwise mx.load reads arbitrary files outside it.
        # Same guard as moss_mlx/loader.py._shards and mlx_sdxl_engine.py.
        candidate = (path / str(name)).resolve()
        if not candidate.is_relative_to(root):
            raise ValueError(f"refusing shard path outside model directory: {name!r}")
        weights.update(mx.load(str(candidate)))
    return weights


class Flux2Adapter(_Adapter):
    reference_encode_is_deterministic = True
    loras_affect_text_encoder = False

    def __init__(self, model_id: str, model_path, quantization, loras, phase_cb=None):
        from mflux.models.flux2.weights.flux2_weight_definition import Flux2KleinWeightDefinition

        super().__init__(model_id, model_path, quantization, loras, phase_cb)
        self.definition = Flux2KleinWeightDefinition
        self.model_config = (
            ModelConfig.flux2_klein_9b() if model_id.endswith("-9b")
            else ModelConfig.flux2_klein_4b()
        )
        self.bits = quantization

    def encode(self, prompt: str, negative_prompt: str, guidance: float) -> dict[str, Any]:
        from mflux.models.flux2.model.flux2_text_encoder.qwen3_text_encoder import Qwen3TextEncoder
        from mflux.models.flux2.model.flux2_text_encoder.prompt_encoder import Flux2PromptEncoder

        self._phase("loading_text_encoder", "Stage 1/3: loading FLUX.2 text encoder")
        t0 = time.perf_counter()
        use_small_te = False
        if self.model_id == "flux2-klein-9b":
            try:
                import flux2_small_te

                use_small_te = flux2_small_te.is_enabled_and_installed()
            except Exception:
                use_small_te = False
        if use_small_te:
            import flux2_small_te

            encoder = flux2_small_te.load_local_pruned_q4_encoder()
        else:
            encoder = Qwen3TextEncoder(**(getattr(self.model_config, "text_encoder_overrides", None) or {}))
            self.bits = _load_one(self.definition, "text_encoder", self.root, self.quantization, encoder) or self.quantization
        tokenizers = _load_tokenizers(self.definition, self.root)
        tokenizer = tokenizers["qwen3"]

        self._phase("encoding", "Stage 1/3: encoding prompt")
        prompt_embeds, text_ids = Flux2PromptEncoder.encode_prompt(
            prompt=prompt,
            tokenizer=tokenizer,
            text_encoder=encoder,
            num_images_per_prompt=1,
            max_sequence_length=512,
            text_encoder_out_layers=(9, 18, 27),
        )
        negative_embeds = None
        negative_ids = None
        if guidance is not None and guidance > 1.0:
            negative_embeds, negative_ids = Flux2PromptEncoder.encode_prompt(
                prompt=negative_prompt or " ",
                tokenizer=tokenizer,
                text_encoder=encoder,
                num_images_per_prompt=1,
                max_sequence_length=512,
                text_encoder_out_layers=(9, 18, 27),
            )
        _eval(prompt_embeds, text_ids, negative_embeds, negative_ids)
        load_time = time.perf_counter() - t0
        del encoder, tokenizer, tokenizers
        self._phase("evicting_text_encoder", "Stage 1/3: evicting text encoder")
        _release_cache()
        return {
            "prompt_embeds": prompt_embeds,
            "text_ids": text_ids,
            "negative_prompt_embeds": negative_embeds,
            "negative_text_ids": negative_ids,
            "load_time": load_time,
        }

    def encode_references(self, ref_paths, width, height, image_strength, seed, steps):
        from mflux.models.flux2.model.flux2_vae.vae import Flux2VAE
        from mflux.models.flux2.variants.edit.flux2_klein_edit_helpers import _Flux2KleinEditHelpers

        self._phase("loading_reference_vae", "Stage 1/4: loading FLUX.2 VAE for reference")
        t0 = time.perf_counter()
        vae = Flux2VAE()
        self.bits = _load_one(self.definition, "vae", self.root, self.quantization, vae) or self.bits
        image_latents, image_latent_ids = _Flux2KleinEditHelpers.prepare_reference_image_conditioning(
            vae=vae,
            tiling_config=_tiling_for(width, height),
            image_paths=ref_paths,
            batch_size=1,
        )
        _eval(image_latents, image_latent_ids)
        load_time = time.perf_counter() - t0
        # Kept for decode (stage 4): reloading it cost a second full VAE read.
        self._vae = vae
        del vae
        _release_cache()
        return {
            "image_latents": image_latents,
            "image_latent_ids": image_latent_ids,
            "load_time": load_time,
        }

    def denoise(self, prompt, negative_prompt, width, height, steps, guidance, seed, embeddings, reference=None):
        from mflux.models.flux2.latent_creator.flux2_latent_creator import Flux2LatentCreator
        from mflux.models.flux2.model.flux2_transformer.flux2_kv_cache import Flux2KVCache
        from mflux.models.flux2.model.flux2_transformer.transformer import Flux2Transformer
        from mflux.models.flux2.variants.edit.flux2_klein_edit import Flux2KleinEdit
        from mflux.models.flux2.variants.edit.flux2_klein_edit_helpers import _Flux2KleinEditHelpers
        from mflux.models.flux2.variants.txt2img.flux2_klein import Flux2Klein
        from mflux.models.flux2.weights.flux2_lora_mapping import Flux2LoRAMapping

        self._phase("loading_transformer", "Stage 2/3: loading FLUX.2 DiT")
        _install_rope_hook(self.model_id)
        transformer = Flux2Transformer(**(getattr(self.model_config, "transformer_overrides", None) or {}))
        self.bits = _load_one(self.definition, "transformer", self.root, self.quantization, transformer) or self.bits
        self._apply_transformer_lora(transformer, Flux2LoRAMapping.get_mapping())
        self._apply_compute_precision(transformer)
        config = Config(
            model_config=self.model_config,
            num_inference_steps=steps,
            height=height,
            width=width,
            guidance=guidance,
            scheduler=self.sampler_name or "flow_match_euler_discrete",
        )
        use_reference = bool(reference and reference.get("image_latents") is not None)
        if use_reference:
            latents, latent_ids, latent_height, latent_width = _Flux2KleinEditHelpers.prepare_generation_latents(
                seed=seed, height=height, width=width,
            )
            image_latents = reference["image_latents"]
            image_latent_ids = reference["image_latent_ids"]
            cache_enabled = (
                bool(getattr(self, "use_kv_cache", True))
                and bool(self.model_config.supports_kv_cache)
                and image_latents.shape[1] > 0
            )
            kv_cache = None
            negative_kv_cache = None
            if cache_enabled:
                kv_cache = Flux2KVCache(
                    num_double_layers=len(transformer.transformer_blocks),
                    num_single_layers=len(transformer.single_transformer_blocks),
                )
                if embeddings.get("negative_prompt_embeds") is not None:
                    negative_kv_cache = Flux2KVCache(
                        num_double_layers=len(transformer.transformer_blocks),
                        num_single_layers=len(transformer.single_transformer_blocks),
                    )
            predict = Flux2KleinEdit._predict(None, transformer)
            cached_predict = Flux2KleinEdit._cached_predict(None, transformer) if cache_enabled else None
            lc_state = self._init_liteca_state(self.model_id, steps, sampler=self.sampler_name, has_refs=True)
            self._phase("generating", f"Stage 3/4: denoising {steps} steps with reference")
            for step_idx, t in enumerate(config.time_steps):
                self._check_cancel()
                if cache_enabled and step_idx == 0:
                    Flux2KleinEdit._configure_kv_caches(
                        kv_cache=kv_cache, negative_kv_cache=negative_kv_cache,
                        mode="extract", num_ref_tokens=image_latents.shape[1],
                    )
                    def _run_flux2_ref():
                        return predict(
                            latents=latents, image_latents=image_latents, latent_ids=latent_ids,
                            image_latent_ids=image_latent_ids,
                            prompt_embeds=embeddings["prompt_embeds"], text_ids=embeddings["text_ids"],
                            negative_prompt_embeds=embeddings.get("negative_prompt_embeds"),
                            negative_text_ids=embeddings.get("negative_text_ids"),
                            guidance=guidance, timestep=config.scheduler.timesteps[t],
                            kv_cache=kv_cache, negative_kv_cache=negative_kv_cache,
                        )
                elif cache_enabled:
                    Flux2KleinEdit._configure_kv_caches(
                        kv_cache=kv_cache, negative_kv_cache=negative_kv_cache,
                        mode="cached", num_ref_tokens=image_latents.shape[1],
                    )
                    def _run_flux2_ref():
                        return cached_predict(
                            latents=latents, latent_ids=latent_ids,
                            prompt_embeds=embeddings["prompt_embeds"], text_ids=embeddings["text_ids"],
                            negative_prompt_embeds=embeddings.get("negative_prompt_embeds"),
                            negative_text_ids=embeddings.get("negative_text_ids"),
                            guidance=guidance, timestep=config.scheduler.timesteps[t],
                            kv_cache=kv_cache, negative_kv_cache=negative_kv_cache,
                        )
                else:
                    def _run_flux2_ref():
                        return predict(
                            latents=latents, image_latents=image_latents, latent_ids=latent_ids,
                            image_latent_ids=image_latent_ids,
                            prompt_embeds=embeddings["prompt_embeds"], text_ids=embeddings["text_ids"],
                            negative_prompt_embeds=embeddings.get("negative_prompt_embeds"),
                            negative_text_ids=embeddings.get("negative_text_ids"),
                            guidance=guidance, timestep=config.scheduler.timesteps[t],
                        )
                noise = self._liteca_eval_step(lc_state, step_idx, tuple(latents.shape), _run_flux2_ref, latents.dtype)
                latents = config.scheduler.step(
                    noise=noise, timestep=t, latents=latents, sigmas=config.scheduler.sigmas,
                )
                mx.eval(latents)
                self._step(int(t))
            del kv_cache, negative_kv_cache, cached_predict, predict
            phase_label = "Stage 3/4: evicting FLUX.2 DiT"
        else:
            latents, latent_ids, latent_height, latent_width = Flux2LatentCreator.prepare_packed_latents(
                seed=seed, height=height, width=width, batch_size=1,
            )
            # mflux reads transformer.model_config off M1/M2 but never sets it.
            transformer.model_config = self.model_config
            predict = Flux2Klein._predict(transformer)
            lc_state = self._init_liteca_state(self.model_id, steps, sampler=self.sampler_name, has_refs=False)
            self._phase("generating", f"Stage 2/3: denoising {steps} steps")
            for t in config.time_steps:
                self._check_cancel()
                noise = self._liteca_eval_step(
                    lc_state,
                    int(t),
                    tuple(latents.shape),
                    lambda: predict(
                        latents=latents,
                        latent_ids=latent_ids,
                        prompt_embeds=embeddings["prompt_embeds"],
                        text_ids=embeddings["text_ids"],
                        negative_prompt_embeds=embeddings.get("negative_prompt_embeds"),
                        negative_text_ids=embeddings.get("negative_text_ids"),
                        guidance=guidance,
                        timestep=config.scheduler.timesteps[t],
                    ),
                    latents.dtype,
                )
                latents = config.scheduler.step(
                    noise=noise, timestep=t, latents=latents, sigmas=config.scheduler.sigmas,
                )
                mx.eval(latents)
                self._step(int(t))
            del predict
            phase_label = "Stage 2/3: evicting FLUX.2 DiT"
        _eval(latents)
        del transformer, config
        self._phase("evicting_transformer", phase_label)
        _release_cache()
        return {
            "latents": latents,
            "latent_ids": latent_ids,
            "latent_height": latent_height,
            "latent_width": latent_width,
        }

    def decode(self, latents, width, height, meta):
        from mflux.models.flux2.model.flux2_vae.vae import Flux2VAE

        self._phase("loading_vae", "Stage 3/3: loading FLUX.2 VAE")
        packed = latents.reshape(
            latents.shape[0], meta["latent_height"], meta["latent_width"], latents.shape[-1],
        ).transpose(0, 3, 1, 2)
        image = None
        if getattr(self, "fast_vae", False):
            image = _decode_with_taef("taef2", Flux2VAE._unpatchify_latents(packed))
        vae = getattr(self, "_vae", None)
        self._vae = None
        if image is None:
            if getattr(self, "mossfet_vae", False):
                import mossfet_vae

                self._phase("loading_vae", "Stage 3/3: loading MOSSFET v2 Enhanced VAE")
                vae = mossfet_vae.load_mossfet_vae(phase_cb=self.phase_cb)
            elif vae is None:
                vae = Flux2VAE()
                self.bits = _load_one(self.definition, "vae", self.root, self.quantization, vae) or self.bits
            _enable_strip_vae_decode(vae)
            decoded = vae.decode_packed_latents(packed, tiling_config=_tiling_for(width, height))
            mx.eval(decoded)
            image = ImageUtil.to_pil(decoded)
            del decoded
        del vae, packed, latents
        self._phase("evicting_vae", "Stage 3/3: evicting FLUX.2 VAE")
        _release_cache()
        return image

    sampler_name = None


class Krea2Adapter(_Adapter):
    loras_affect_text_encoder = False

    def __init__(self, model_id, model_path, quantization, loras, phase_cb=None):
        from mflux.models.krea2.weights.krea2_weight_definition import Krea2WeightDefinition

        super().__init__(model_id, model_path, quantization, loras, phase_cb)
        self.definition = Krea2WeightDefinition
        self.model_config = ModelConfig.krea2()
        self.bits = quantization
        self.sampler_name = None

    def encode(self, prompt, negative_prompt, guidance):
        from mflux.models.krea2.model.krea2_text_encoder.prompt_encoder import Krea2PromptEncoder
        from mflux.models.krea2.model.krea2_text_encoder.text_encoder import Krea2TextEncoder

        self._phase("loading_text_encoder", "Stage 1/3: loading Krea 2 text encoder")
        t0 = time.perf_counter()
        encoder = Krea2TextEncoder()
        te_dir = self.root / "text_encoder"
        if _mlx_quantized_dir(te_dir):
            # The Ouinche full pack ships the encoder already MLX-quantized with
            # metadata format=mlx, not mflux's quantization_level key. WeightApplier
            # cannot see that metadata and would try to quantize uint32 weights.
            self.bits = 4
            nn.quantize(encoder, bits=4, group_size=64)
            raw = _load_mlx_shards(te_dir)
            from mflux.models.krea2.weights.krea2_weight_definition import Krea2WeightDefinition
            stripped = {}
            for key, value in raw.items():
                mapped = Krea2WeightDefinition.strip_te_prefix(key)
                if mapped is not None:
                    stripped[mapped] = value
            encoder.load_weights(list(stripped.items()))
            mx.eval(encoder.parameters())
        else:
            self.bits = _load_one(
                self.definition, "text_encoder", self.root, self.quantization, encoder,
            ) or self.quantization
        tokenizers = _load_tokenizers(self.definition, self.root)
        tokenizer = tokenizers["qwen3vl"]
        embeds, neg_embeds = Krea2PromptEncoder.encode_prompt_pair(
            prompt=prompt,
            negative_prompt=negative_prompt,
            guidance=guidance,
            tokenizer=tokenizer,
            text_encoder=encoder,
            prompt_cache={},
        )
        _eval(embeds, neg_embeds)
        load_time = time.perf_counter() - t0
        del encoder, tokenizer, tokenizers
        self._phase("evicting_text_encoder", "Stage 1/3: evicting Krea 2 text encoder")
        _release_cache()
        return {"prompt_embeds": embeds, "negative_prompt_embeds": neg_embeds, "load_time": load_time}

    def encode_references(self, ref_paths, width, height, image_strength, seed, steps):
        from mflux.models.common.latent_creator.latent_creator import LatentCreator
        from mflux.models.krea2.latent_creator.krea2_latent_creator import Krea2LatentCreator
        from mflux.models.krea2.variants.txt2img.krea2 import Krea2
        from mflux.models.qwen.model.qwen_vae.qwen_vae import QwenVAE

        self._phase("loading_reference_vae", "Stage 1/4: loading Krea 2 VAE for reference")
        t0 = time.perf_counter()
        vae = QwenVAE()
        self.bits = _load_one(self.definition, "vae", self.root, self.quantization, vae) or self.bits
        config = Config(
            model_config=self.model_config,
            num_inference_steps=steps,
            height=height,
            width=width,
            guidance=1.0,
            image_path=ref_paths[0],
            image_strength=image_strength if image_strength is not None else 1.0,
            scheduler=Krea2._resolve_scheduler(self.sampler_name),
        )
        encoded = LatentCreator.encode_image(
            vae=vae, image_path=ref_paths[0], height=height, width=width,
            tiling_config=_tiling_for(width, height),
        )
        clean = Krea2LatentCreator.pack_latents(encoded, height, width)
        noise = Krea2LatentCreator.create_noise(seed, height, width)
        sigma = config.scheduler.sigmas[config.init_time_step]
        latents = LatentCreator.add_noise_by_interpolation(clean=clean, noise=noise, sigma=sigma)
        _eval(latents)
        load_time = time.perf_counter() - t0
        del vae, encoded, clean, noise
        self._phase("evicting_reference_vae", "Stage 1/4: evicting Krea 2 VAE")
        _release_cache()
        return {"latents": latents, "load_time": load_time}

    def denoise(self, prompt, negative_prompt, width, height, steps, guidance, seed, embeddings, reference=None):
        from mflux.models.krea2.latent_creator.krea2_latent_creator import Krea2LatentCreator
        from mflux.models.krea2.model.krea2_sampler import Krea2Sampler
        from mflux.models.krea2.model.krea2_transformer.transformer import Krea2Transformer
        from mflux.models.krea2.variants.txt2img.krea2 import Krea2
        from mflux.models.krea2.weights.krea2_lora_mapping import Krea2LoRAMapping

        _install_rope_hook("krea2-turbo", extra_hook="krea2")
        if reference:
            # Reference/edit generations already keep encoded image latents alive;
            # retain the strict eviction lifecycle there rather than adding a warm DiT.
            clear_staged_transformer_cache()
            transformer, cache_hit = None, False
        else:
            transformer, cache_hit = _get_krea_transformer(self)
        if transformer is None:
            self._phase("loading_transformer", "Stage 2/3: loading Krea 2 DiT")
            transformer = Krea2Transformer(**(getattr(self.model_config, "transformer_overrides", None) or {}))
            self.bits = _load_one(self.definition, "transformer", self.root, self.quantization, transformer) or self.bits
            self._apply_transformer_lora(transformer, Krea2LoRAMapping.get_mapping())
            self._apply_compute_precision(transformer)
        elif cache_hit:
            self._phase("reusing_transformer", "Stage 2/3: reusing cached Krea 2 DiT")
        scheduler_name = Krea2._resolve_scheduler(self.sampler_name)
        config = Config(
            model_config=self.model_config,
            num_inference_steps=steps,
            height=height,
            width=width,
            guidance=guidance,
            scheduler=scheduler_name,
        )
        sigmas = config.scheduler.sigmas
        latents = reference["latents"] if reference and reference.get("latents") is not None else Krea2LatentCreator.create_noise(seed, height, width)
        stepper = Krea2Sampler.make_stepper(scheduler_name, sigmas, seed)
        predict = Krea2._predict(
            transformer, embeddings["prompt_embeds"], embeddings.get("negative_prompt_embeds"), guidance,
        )
        self._phase("generating", f"Stage 2/3: denoising {steps} steps")
        for t in config.time_steps:
            self._check_cancel()
            ts = sigmas[t].reshape(1)
            v = predict(latents=latents, timestep=ts)
            with _stateless_compile_scope():
                denoised = None if scheduler_name == "euler" else (latents - sigmas[t] * v)
                latents = stepper.step(t, latents, v, denoised)
            mx.eval(latents)
            self._step(int(t))
        _eval(latents)
        del predict, transformer, stepper, config
        self._phase("evicting_transformer", "Stage 2/3: evicting Krea 2 DiT")
        _release_cache()
        return {"latents": latents}

    def decode(self, latents, width, height, meta):
        from mflux.models.common.vae.vae_util import VAEUtil
        from mflux.models.qwen.model.qwen_vae.qwen_vae import QwenVAE

        self._phase("loading_vae", "Stage 3/3: loading Krea 2 VAE")
        image = _decode_with_taef("krea2", latents) if getattr(self, "fast_vae", False) else None
        if image is None:
            vae = QwenVAE()
            self.bits = _load_one(self.definition, "vae", self.root, self.quantization, vae) or self.bits
            decoded = VAEUtil.decode(vae=vae, latent=latents, tiling_config=_tiling_for(width, height))
            mx.eval(decoded)
            image = ImageUtil.to_pil(decoded)
            del vae, decoded
        del latents
        self._phase("evicting_vae", "Stage 3/3: evicting Krea 2 VAE")
        _release_cache()
        return image


class Flux1Adapter(_Adapter):
    loras_affect_text_encoder = False

    def __init__(self, model_id, model_path, quantization, loras, phase_cb=None):
        from mflux.models.flux.weights.flux_weight_definition import FluxWeightDefinition

        super().__init__(model_id, model_path, quantization, loras, phase_cb)
        self.definition = FluxWeightDefinition
        self.model_config = ModelConfig.schnell()
        self.bits = quantization
        self.sampler_name = None

    def encode(self, prompt, negative_prompt, guidance):
        from mflux.models.flux.model.flux_text_encoder.clip_encoder.clip_encoder import CLIPEncoder
        from mflux.models.flux.model.flux_text_encoder.prompt_encoder import PromptEncoder
        from mflux.models.flux.model.flux_text_encoder.t5_encoder.t5_encoder import T5Encoder

        self._phase("loading_text_encoder", "Stage 1/3: loading FLUX.1 T5 + CLIP")
        t0 = time.perf_counter()
        t5 = T5Encoder()
        clip = CLIPEncoder()
        self.bits = _load_one(self.definition, "t5_encoder", self.root, self.quantization, t5) or self.quantization
        self.bits = _load_one(self.definition, "clip_encoder", self.root, self.quantization, clip) or self.bits
        tok = _load_tokenizers(self.definition, self.root)
        embeds, pooled = PromptEncoder.encode_prompt(
            prompt=prompt,
            prompt_cache={},
            t5_tokenizer=tok["t5"],
            clip_tokenizer=tok["clip"],
            t5_text_encoder=t5,
            clip_text_encoder=clip,
        )
        _eval(embeds, pooled)
        load_time = time.perf_counter() - t0
        del t5, clip, tok
        self._phase("evicting_text_encoder", "Stage 1/3: evicting FLUX.1 text encoders")
        _release_cache()
        return {"prompt_embeds": embeds, "pooled_prompt_embeds": pooled, "load_time": load_time}

    def encode_references(self, ref_paths, width, height, image_strength, seed, steps):
        from mflux.models.common.latent_creator.latent_creator import Img2Img, LatentCreator
        from mflux.models.flux.latent_creator.flux_latent_creator import FluxLatentCreator
        from mflux.models.flux.model.flux_vae.vae import VAE

        self._phase("loading_reference_vae", "Stage 1/4: loading FLUX.1 VAE for reference")
        t0 = time.perf_counter()
        vae = VAE()
        self.bits = _load_one(self.definition, "vae", self.root, self.quantization, vae) or self.bits
        config = Config(
            model_config=self.model_config,
            num_inference_steps=steps,
            height=height,
            width=width,
            guidance=1.0,
            image_path=ref_paths[0],
            image_strength=image_strength if image_strength is not None else 0.6,
            scheduler=self.sampler_name or "linear",
        )
        latents = LatentCreator.create_for_txt2img_or_img2img(
            seed=seed,
            width=width,
            height=height,
            img2img=Img2Img(
                vae=vae,
                latent_creator=FluxLatentCreator,
                image_path=config.image_path,
                sigmas=config.scheduler.sigmas,
                init_time_step=config.init_time_step,
            ),
        )
        _eval(latents)
        load_time = time.perf_counter() - t0
        del vae
        self._phase("evicting_reference_vae", "Stage 1/4: evicting FLUX.1 VAE")
        _release_cache()
        return {"latents": latents, "load_time": load_time}

    def denoise(self, prompt, negative_prompt, width, height, steps, guidance, seed, embeddings, reference=None):
        from mflux.models.flux.latent_creator.flux_latent_creator import FluxLatentCreator
        from mflux.models.flux.model.flux_transformer.transformer import Transformer
        from mflux.models.flux.weights.flux_lora_mapping import FluxLoRAMapping

        self._phase("loading_transformer", "Stage 2/3: loading FLUX.1 DiT")
        transformer = Transformer(model_config=self.model_config)
        self.bits = _load_one(self.definition, "transformer", self.root, self.quantization, transformer) or self.bits
        self._apply_transformer_lora(transformer, FluxLoRAMapping.get_mapping())
        self._apply_compute_precision(transformer)
        config = Config(
            model_config=self.model_config,
            num_inference_steps=steps,
            height=height,
            width=width,
            guidance=guidance,
            scheduler=self.sampler_name or "linear",
        )
        latents = reference["latents"] if reference and reference.get("latents") is not None else FluxLatentCreator.create_noise(seed, height, width)
        self._phase("generating", f"Stage 2/3: denoising {steps} steps")
        for t in config.time_steps:
            self._check_cancel()
            latents = config.scheduler.scale_model_input(latents, t)
            noise = transformer(
                t=t,
                config=config,
                hidden_states=latents,
                prompt_embeds=embeddings["prompt_embeds"],
                pooled_prompt_embeds=embeddings["pooled_prompt_embeds"],
            )
            latents = config.scheduler.step(noise=noise, timestep=t, latents=latents)
            mx.eval(latents)
            self._step(int(t))
        _eval(latents)
        del transformer, config
        self._phase("evicting_transformer", "Stage 2/3: evicting FLUX.1 DiT")
        _release_cache()
        return {"latents": latents}

    def decode(self, latents, width, height, meta):
        from mflux.models.common.vae.vae_util import VAEUtil
        from mflux.models.flux.latent_creator.flux_latent_creator import FluxLatentCreator
        from mflux.models.flux.model.flux_vae.vae import VAE

        self._phase("loading_vae", "Stage 3/3: loading FLUX.1 VAE")
        unpacked = FluxLatentCreator.unpack_latents(latents, height, width)
        image = _decode_with_taef("taef1", unpacked) if getattr(self, "fast_vae", False) else None
        if image is None:
            vae = VAE()
            self.bits = _load_one(self.definition, "vae", self.root, self.quantization, vae) or self.bits
            _enable_strip_vae_decode(vae)
            decoded = VAEUtil.decode(vae=vae, latent=unpacked, tiling_config=_tiling_for(width, height))
            mx.eval(decoded)
            image = ImageUtil.to_pil(decoded)
            del vae, decoded
        del unpacked, latents
        self._phase("evicting_vae", "Stage 3/3: evicting FLUX.1 VAE")
        _release_cache()
        return image


class Flux3Adapter(_Adapter):
    reference_encode_is_deterministic = True
    loras_affect_text_encoder = False

    def __init__(self, model_id, model_path, quantization, loras, phase_cb=None):
        from mflux.models.flux3.flux3_initializer import Flux3Initializer

        super().__init__(model_id, model_path, quantization, loras, phase_cb)
        self.model_config = ModelConfig.flux3_image_klein()
        self.definition = Flux3Initializer.weight_definition(self.model_config)
        self.bits = quantization
        self.sampler_name = None

    def encode(self, prompt, negative_prompt, guidance):
        from mflux.models.flux2.model.flux2_text_encoder.qwen3_text_encoder import Qwen3TextEncoder
        from mflux.models.flux3.model.flux3_text_encoder.prompt_encoder import Flux3PromptEncoder

        self._phase("loading_text_encoder", "Stage 1/3: loading FLUX.3 text encoder")
        t0 = time.perf_counter()
        encoder = Qwen3TextEncoder(**self.model_config.text_encoder_overrides)
        self.bits = _load_one(self.definition, "text_encoder", self.root, self.quantization, encoder) or self.quantization
        tok = _load_tokenizers(self.definition, self.root)["qwen3_vl"]
        text_tokens, text_ids = Flux3PromptEncoder.encode_prompt(prompt=prompt, tokenizer=tok, text_encoder=encoder)
        uncond_tokens = uncond_ids = None
        if not self.model_config.transformer_overrides.get("flow_map", True):
            uncond_tokens, uncond_ids = Flux3PromptEncoder.encode_prompt(prompt="", tokenizer=tok, text_encoder=encoder)
        _eval(text_tokens, text_ids, uncond_tokens, uncond_ids)
        load_time = time.perf_counter() - t0
        del encoder, tok
        self._phase("evicting_text_encoder", "Stage 1/3: evicting FLUX.3 text encoder")
        _release_cache()
        return {
            "text_tokens": text_tokens,
            "text_ids": text_ids,
            "uncond_tokens": uncond_tokens,
            "uncond_ids": uncond_ids,
            "load_time": load_time,
        }

    def encode_references(self, ref_paths, width, height, image_strength, seed, steps):
        from PIL import Image
        from mflux.models.flux2.model.flux2_vae.vae import Flux2VAE
        from mflux.models.flux3.latent_creator.flux3_latent_creator import Flux3LatentCreator
        from mflux.models.flux3.latent_creator.flux3_reference_images import Flux3ReferenceImages

        self._phase("loading_reference_vae", "Stage 1/4: loading FLUX.3 VAE for reference")
        t0 = time.perf_counter()
        vae = Flux2VAE()
        self.bits = _load_one(self.definition, "vae", self.root, self.quantization, vae) or self.bits
        images = [Image.open(path).convert("RGB") for path in ref_paths]
        references, _box = Flux3ReferenceImages.prepare(images)
        tokens, ids = [], []
        for index, reference_image in enumerate(references):
            image = mx.array(Flux3ReferenceImages.to_array(reference_image))
            encoded = Flux3LatentCreator.encode_tokens(
                vae, image, tiling_config=_tiling_for(width, height),
            )
            h, w = Flux3LatentCreator.latent_shape(reference_image.height, reference_image.width)
            tokens.append(encoded.astype(mx.bfloat16))
            ids.append(Flux3LatentCreator.prepare_ids(h, w, layer=-(1 + index)))
        cond_tokens = mx.concatenate(tokens, axis=1)
        cond_ids = mx.concatenate(ids, axis=0)
        _eval(cond_tokens, cond_ids)
        load_time = time.perf_counter() - t0
        del vae, images, references
        self._phase("evicting_reference_vae", "Stage 1/4: evicting FLUX.3 VAE")
        _release_cache()
        return {"cond_tokens": cond_tokens, "cond_ids": cond_ids, "load_time": load_time}

    def denoise(self, prompt, negative_prompt, width, height, steps, guidance, seed, embeddings, reference=None):
        from mflux.models.flux3.latent_creator.flux3_latent_creator import Flux3LatentCreator
        from mflux.models.flux3.model.flux3_scheduler.flux3_flow_map_scheduler import Flux3FlowMapScheduler
        from mflux.models.flux3.model.flux3_transformer.flux3_transformer import Flux3Transformer
        from mflux.models.flux3.variants.flux3_klein_core import _Flux3KleinCore

        self._phase("loading_transformer", "Stage 2/3: loading FLUX.3 DiT")
        _install_rope_hook("flux3-klein", extra_hook="flux3")
        transformer = Flux3Transformer(**self.model_config.transformer_overrides)
        self.bits = _load_one(self.definition, "transformer", self.root, self.quantization, transformer) or self.bits
        self._apply_compute_precision(transformer)
        config = Config(
            model_config=self.model_config,
            num_inference_steps=steps,
            height=height,
            width=width,
            guidance=guidance,
        )
        h, w = Flux3LatentCreator.latent_shape(height, width)
        latents = Flux3LatentCreator.create_noise(seed, height, width)
        latent_ids = Flux3LatentCreator.prepare_ids(h, w)
        scheduler = Flux3FlowMapScheduler(num_inference_steps=config.num_inference_steps)
        predict = _Flux3KleinCore._predict(transformer)
        flow_map = transformer.flow_map
        lc_state = self._init_liteca_state("flux3-klein", steps, sampler=self.sampler_name, has_refs=bool(reference))
        self._phase("generating", f"Stage 2/3: denoising {steps} steps")
        for t in config.time_steps:
            self._check_cancel()
            velocity = self._liteca_eval_step(
                lc_state,
                int(t),
                tuple(latents.shape),
                lambda: predict(
                    latents=latents,
                    latent_ids=latent_ids,
                    text_tokens=embeddings["text_tokens"],
                    text_ids=embeddings["text_ids"],
                    uncond_tokens=embeddings.get("uncond_tokens"),
                    uncond_ids=embeddings.get("uncond_ids"),
                    cond_tokens=reference.get("cond_tokens") if reference else None,
                    cond_ids=reference.get("cond_ids") if reference else None,
                    guidance=guidance,
                    timestep=scheduler.timesteps[t:t + 1],
                    target_timestep=scheduler.timesteps[t + 1:t + 2] if flow_map else None,
                ),
                latents.dtype,
            )
            with _stateless_compile_scope():
                latents = scheduler.step(latents=latents, velocity=velocity, step=t)
            mx.eval(latents)
            self._step(int(t))
        _eval(latents)
        del predict, transformer, scheduler, config
        self._phase("evicting_transformer", "Stage 2/3: evicting FLUX.3 DiT")
        _release_cache()
        return {"latents": latents, "latent_height": h, "latent_width": w}

    def decode(self, latents, width, height, meta):
        from mflux.models.flux2.model.flux2_vae.vae import Flux2VAE
        from mflux.models.flux3.latent_creator.flux3_latent_creator import Flux3LatentCreator

        if getattr(self, "mossfet_vae", False):
            import mossfet_vae

            self._phase("loading_vae", "Stage 3/3: loading MOSSFET v2 Enhanced VAE")
            vae = mossfet_vae.load_mossfet_vae(phase_cb=self.phase_cb)
        else:
            self._phase("loading_vae", "Stage 3/3: loading FLUX.3 VAE")
            vae = Flux2VAE()
            self.bits = _load_one(self.definition, "vae", self.root, self.quantization, vae) or self.bits
        _enable_strip_vae_decode(vae)
        decoded = Flux3LatentCreator.decode_tokens(
            vae, latents, meta["latent_height"], meta["latent_width"],
            tiling_config=_tiling_for(width, height),
        )
        mx.eval(decoded)
        image = ImageUtil.to_pil(decoded)
        del vae, decoded, latents
        self._phase("evicting_vae", "Stage 3/3: evicting FLUX.3 VAE")
        _release_cache()
        return image


class ZImageAdapter(_Adapter):
    loras_affect_text_encoder = False

    def __init__(self, model_id, model_path, quantization, loras, phase_cb=None):
        from mflux.models.z_image.weights.z_image_weight_definition import ZImageWeightDefinition

        super().__init__(model_id, model_path, quantization, loras, phase_cb)
        self.definition = ZImageWeightDefinition
        self.model_config = ModelConfig.z_image_turbo()
        self.bits = quantization
        self.sampler_name = None

    def encode(self, prompt, negative_prompt, guidance):
        from mflux.models.z_image.model.z_image_text_encoder.prompt_encoder import PromptEncoder
        from mflux.models.z_image.model.z_image_text_encoder.text_encoder import TextEncoder

        self._phase("loading_text_encoder", "Stage 1/3: loading Z-Image text encoder")
        t0 = time.perf_counter()
        encoder = TextEncoder()
        self.bits = _load_one(self.definition, "text_encoder", self.root, self.quantization, encoder) or self.quantization
        tok = _load_tokenizers(self.definition, self.root)["z_image"]
        text_encodings = PromptEncoder.encode_prompt(prompt=prompt, tokenizer=tok, text_encoder=encoder)
        negative_encodings = None
        if guidance is not None and guidance > 1.0:
            negative_encodings = PromptEncoder.encode_prompt(
                prompt=negative_prompt or " ", tokenizer=tok, text_encoder=encoder,
            )
        _eval(text_encodings, negative_encodings)
        load_time = time.perf_counter() - t0
        del encoder, tok
        self._phase("evicting_text_encoder", "Stage 1/3: evicting Z-Image text encoder")
        _release_cache()
        return {
            "text_encodings": text_encodings,
            "negative_encodings": negative_encodings,
            "load_time": load_time,
        }

    def encode_references(self, ref_paths, width, height, image_strength, seed, steps):
        from mflux.models.common.latent_creator.latent_creator import Img2Img, LatentCreator
        from mflux.models.z_image.latent_creator.z_image_latent_creator import ZImageLatentCreator
        from mflux.models.z_image.model.z_image_vae.vae import VAE

        self._phase("loading_reference_vae", "Stage 1/4: loading Z-Image VAE for reference")
        t0 = time.perf_counter()
        vae = VAE()
        self.bits = _load_one(self.definition, "vae", self.root, self.quantization, vae) or self.bits
        config = Config(
            model_config=self.model_config,
            num_inference_steps=steps,
            height=height,
            width=width,
            guidance=1.0,
            image_path=ref_paths[0],
            image_strength=image_strength if image_strength is not None else 0.6,
            scheduler=self.sampler_name or "linear",
        )
        latents = LatentCreator.create_for_txt2img_or_img2img(
            seed=seed,
            width=width,
            height=height,
            img2img=Img2Img(
                vae=vae,
                latent_creator=ZImageLatentCreator,
                image_path=config.image_path,
                sigmas=config.scheduler.sigmas,
                init_time_step=config.init_time_step,
                tiling_config=_tiling_for(width, height),
            ),
        )
        _eval(latents)
        load_time = time.perf_counter() - t0
        del vae
        self._phase("evicting_reference_vae", "Stage 1/4: evicting Z-Image VAE")
        _release_cache()
        return {"latents": latents, "load_time": load_time}

    def denoise(self, prompt, negative_prompt, width, height, steps, guidance, seed, embeddings, reference=None):
        from mflux.models.z_image.latent_creator.z_image_latent_creator import ZImageLatentCreator
        from mflux.models.z_image.model.z_image_transformer.transformer import ZImageTransformer
        from mflux.models.z_image.variants.z_image import ZImage
        from mflux.models.z_image.weights.z_image_lora_mapping import ZImageLoRAMapping

        self._phase("loading_transformer", "Stage 2/3: loading Z-Image DiT")
        _install_rope_hook("z-image-turbo")
        transformer = ZImageTransformer()
        self.bits = _load_one(self.definition, "transformer", self.root, self.quantization, transformer) or self.bits
        self._apply_transformer_lora(transformer, ZImageLoRAMapping.get_mapping())
        self._apply_compute_precision(transformer)
        config = Config(
            model_config=self.model_config,
            num_inference_steps=steps,
            height=height,
            width=width,
            guidance=guidance,
            scheduler=self.sampler_name or "linear",
        )
        latents = reference["latents"] if reference and reference.get("latents") is not None else ZImageLatentCreator.create_noise(seed, height, width)
        predict = ZImage._predict(transformer)
        one_minus_sigmas = 1.0 - config.scheduler.sigmas
        mx.eval(one_minus_sigmas)
        self._phase("generating", f"Stage 2/3: denoising {steps} steps")
        for t in config.time_steps:
            self._check_cancel()
            timestep = one_minus_sigmas[t].reshape((1,))
            noise = predict(
                latents=latents,
                timestep=timestep,
                sigmas=config.scheduler.sigmas,
                text_encodings=embeddings["text_encodings"],
                negative_encodings=embeddings.get("negative_encodings"),
                guidance=config.guidance,
            )
            latents = config.scheduler.step(noise=noise, timestep=t, latents=latents)
            mx.eval(latents)
            self._step(int(t))
        _eval(latents)
        del predict, transformer, config
        self._phase("evicting_transformer", "Stage 2/3: evicting Z-Image DiT")
        _release_cache()
        return {"latents": latents}

    def decode(self, latents, width, height, meta):
        from mflux.models.common.vae.vae_util import VAEUtil
        from mflux.models.z_image.latent_creator.z_image_latent_creator import ZImageLatentCreator
        from mflux.models.z_image.model.z_image_vae.vae import VAE

        self._phase("loading_vae", "Stage 3/3: loading Z-Image VAE")
        unpacked = ZImageLatentCreator.unpack_latents(latents, height, width)
        image = _decode_with_taef("taef1", unpacked) if getattr(self, "fast_vae", False) else None
        if image is None:
            vae = VAE()
            self.bits = _load_one(self.definition, "vae", self.root, self.quantization, vae) or self.bits
            _enable_strip_vae_decode(vae)
            decoded = VAEUtil.decode(vae=vae, latent=unpacked, tiling_config=_tiling_for(width, height))
            mx.eval(decoded)
            image = ImageUtil.to_pil(decoded)
            del vae, decoded
        del unpacked, latents
        self._phase("evicting_vae", "Stage 3/3: evicting Z-Image VAE")
        _release_cache()
        return image




class ErnieImageAdapter(_Adapter):
    """Three-stage (txt2img) / four-stage (img2img) lifecycle for ERNIE-Image Turbo.

    Mistral-3 3B text encoder, 8B 36-layer single-stream DiT, and Flux2VAE
    (128-row LOW_MEMORY strip decode) are each loaded, evaluated, and evicted
    in sequence so peak unified memory stays comfortably inside 16 GB Macs.
    """

    loras_affect_text_encoder = False

    def __init__(self, model_id, model_path, quantization, loras, phase_cb=None):
        import json
        from mflux.models.ernie_image.weights.ernie_weight_definition import ErnieWeightDefinition

        super().__init__(model_id, model_path, quantization, loras, phase_cb)
        self.definition = ErnieWeightDefinition
        is_base = False
        cfg_file = self.root / "mflux_model_config.json"
        if cfg_file.is_file():
            try:
                cfg_meta = json.loads(cfg_file.read_text(encoding="utf-8"))
                name_str = str(cfg_meta.get("model_name") or cfg_meta.get("base_model") or "")
                if "ernie-image" in name_str.lower() and "turbo" not in name_str.lower():
                    is_base = True
            except Exception:
                pass
        self.model_config = ModelConfig.ernie_image() if is_base else ModelConfig.ernie_image_turbo()
        self.bits = quantization
        self.sampler_name = None

    def encode_references(self, ref_paths, width, height, image_strength, seed, steps):
        from mflux.models.common.latent_creator.latent_creator import LatentCreator
        from mflux.models.ernie_image.latent_creator import ErnieLatentCreator
        from mflux.models.flux2.model.flux2_vae.vae import Flux2VAE

        self._phase("loading_reference_vae", "Stage 1/4: loading ERNIE-Image VAE for img2img")
        t0 = time.perf_counter()
        vae = Flux2VAE()
        _enable_strip_vae_decode(vae)
        self.bits = _load_one(self.definition, "vae", self.root, self.quantization, vae) or self.bits
        eff_strength = float(image_strength if image_strength is not None else 0.6)
        config = Config(
            model_config=self.model_config,
            num_inference_steps=steps,
            height=height,
            width=width,
            guidance=1.0,
            image_path=ref_paths[0],
            image_strength=eff_strength,
            scheduler=self.sampler_name or "linear",
        )
        pure_noise = ErnieLatentCreator.create_noise(seed, config.height, config.width)
        encoded = LatentCreator.encode_image(
            vae=vae,
            image_path=config.image_path,
            height=config.height,
            width=config.width,
            tiling_config=_tiling_for(width, height),
        )
        clean_latents = ErnieLatentCreator.pack_latents(encoded, height=config.height, width=config.width)
        clean_latents = ErnieLatentCreator.bn_normalize_latents(clean_latents, vae=vae)
        sigma = config.scheduler.sigmas[config.init_time_step]
        latents = LatentCreator.add_noise_by_interpolation(clean=clean_latents, noise=pure_noise, sigma=sigma)
        _eval(latents)
        load_time = time.perf_counter() - t0
        del vae, encoded, clean_latents, pure_noise
        self._phase("evicting_reference_vae", "Stage 1/4: evicting ERNIE-Image VAE")
        _release_cache()
        return {
            "latents": latents,
            "image_path": str(ref_paths[0]),
            "image_strength": eff_strength,
            "load_time": load_time,
        }

    def encode(self, prompt, negative_prompt, guidance):
        from mflux.models.ernie_image.model.ernie_text_encoder.prompt_encoder import ErniePromptEncoder
        from mflux.models.ernie_image.model.ernie_text_encoder.text_encoder import ErnieMistralTextEncoder

        self._phase("loading_text_encoder", "Stage 1/3: loading ERNIE-Image Mistral text encoder")
        t0 = time.perf_counter()
        encoder = ErnieMistralTextEncoder()
        self.bits = _load_one(self.definition, "text_encoder", self.root, self.quantization, encoder) or self.quantization
        tok = _load_tokenizers(self.definition, self.root)["ernie"]
        eff_guidance = float(guidance if guidance is not None else 1.0)
        if eff_guidance <= 1.0:
            prompts = [prompt]
        else:
            neg = negative_prompt if (negative_prompt and negative_prompt.strip()) else " "
            prompts = [neg, prompt]
        text_bth, text_lens = ErniePromptEncoder.build_text_batch(
            prompts=prompts,
            tokenizer=tok,
            text_encoder=encoder,
        )
        _eval(text_bth, text_lens)
        load_time = time.perf_counter() - t0
        del encoder, tok
        self._phase("evicting_text_encoder", "Stage 1/3: evicting ERNIE-Image text encoder")
        _release_cache()
        return {
            "text_bth": text_bth,
            "text_lens": text_lens,
            "load_time": load_time,
        }

    def denoise(self, prompt, negative_prompt, width, height, steps, guidance, seed, embeddings, reference=None):
        from mflux.models.ernie_image.latent_creator import ErnieLatentCreator
        from mflux.models.ernie_image.model.ernie_transformer.transformer import ErnieTransformer
        from mflux.models.ernie_image.weights.ernie_lora_mapping import ErnieLoRAMapping

        self._phase("loading_transformer", "Stage 2/3: loading ERNIE-Image 8B DiT")
        transformer = ErnieTransformer(**(self.model_config.transformer_overrides or {}))
        self.bits = _load_one(self.definition, "transformer", self.root, self.quantization, transformer) or self.bits
        self._apply_transformer_lora(transformer, ErnieLoRAMapping.get_mapping())
        self._apply_compute_precision(transformer)
        eff_guidance = float(guidance if guidance is not None else 1.0)
        has_ref = bool(reference and reference.get("latents") is not None)
        config = Config(
            model_config=self.model_config,
            num_inference_steps=steps,
            height=height,
            width=width,
            guidance=eff_guidance,
            image_path=reference.get("image_path") if has_ref else None,
            image_strength=reference.get("image_strength") if has_ref else None,
            scheduler=self.sampler_name or "linear",
        )
        latents = reference["latents"] if has_ref else ErnieLatentCreator.create_noise(seed, config.height, config.width)
        text_bth = embeddings["text_bth"]
        text_lens = embeddings["text_lens"]
        h_lat, w_lat = latents.shape[-2:]
        cos, sin, attn_mask = transformer.get_pos_encoding(
            B=text_bth.shape[0],
            H=h_lat,
            W=w_lat,
            T=text_bth.shape[1],
            text_lens=text_lens,
        )
        mx.eval(cos, sin, attn_mask)
        self._phase("generating", f"Stage 2/3: denoising {steps} steps")
        for t in config.time_steps:
            self._check_cancel()
            sigma_t = config.scheduler.sigmas[t].reshape((1,))
            timestep = sigma_t * 1000
            if text_bth.shape[0] == 1:
                noise = transformer(
                    hidden_states=latents,
                    timestep=mx.broadcast_to(timestep, (1,)),
                    text_bth=text_bth,
                    text_lens=text_lens,
                    cos=cos,
                    sin=sin,
                    attn_mask=attn_mask,
                )
            else:
                latent_input = mx.concatenate([latents, latents], axis=0)
                pred = transformer(
                    hidden_states=latent_input,
                    timestep=mx.broadcast_to(timestep, (2,)),
                    text_bth=text_bth,
                    text_lens=text_lens,
                    cos=cos,
                    sin=sin,
                    attn_mask=attn_mask,
                )
                pred_uncond, pred_cond = pred[:1], pred[1:]
                noise = pred_uncond + config.guidance * (pred_cond - pred_uncond)
            latents = config.scheduler.step(noise=noise, timestep=t, latents=latents)
            mx.eval(latents)
            self._step(int(t))
        _eval(latents)
        del transformer, cos, sin, attn_mask, config
        self._phase("evicting_transformer", "Stage 2/3: evicting ERNIE-Image 8B DiT")
        _release_cache()
        return {"latents": latents}

    def decode(self, latents, width, height, meta):
        from mflux.models.flux2.model.flux2_vae.vae import Flux2VAE

        self._phase("loading_vae", "Stage 3/3: loading ERNIE-Image Flux2VAE (strip decode)")
        vae = Flux2VAE()
        self.bits = _load_one(self.definition, "vae", self.root, self.quantization, vae) or self.bits
        _enable_strip_vae_decode(vae)
        # Flux2VAE's LOW_MEMORY 128-row strip decoder uses full-image GroupNorm stats
        # (~1.6 GB peak, 45-51 dB PSNR); tile-based tiling_config shifts colours.
        decoded = vae.decode_packed_latents(latents, tiling_config=None)
        mx.eval(decoded)
        image = ImageUtil.to_pil(decoded)
        del vae, decoded, latents
        self._phase("evicting_vae", "Stage 3/3: evicting ERNIE-Image VAE")
        _release_cache()
        return image


class QwenEditAdapter(_Adapter):
    reference_encode_is_deterministic = True
    # encode()/denoise() read these, so a reference cache hit must restore them.
    reference_state_attrs = ("_ref_paths", "_vl_width", "_vl_height", "_cond_h", "_cond_w", "_num_images")
    loras_affect_text_encoder = False

    def __init__(self, model_id, model_path, quantization, loras, phase_cb=None):
        from mflux.models.qwen.weights.qwen_weight_definition import QwenWeightDefinition

        super().__init__(model_id, model_path, quantization, loras, phase_cb)
        self.definition = QwenWeightDefinition
        self.model_config = ModelConfig.qwen_image_edit()
        self.bits = quantization
        self.sampler_name = None
        self._ref_paths = []
        self._vl_width = None
        self._vl_height = None
        self._cond_h = None
        self._cond_w = None
        self._num_images = 1
        self.use_kv_cache = False

    def encode_references(self, ref_paths, width, height, image_strength, seed, steps):
        from mflux.models.qwen.model.qwen_vae.qwen_vae import QwenVAE
        from mflux.models.qwen.variants.edit.qwen_edit_util import QwenEditUtil
        from mflux.utils.image_util import ImageUtil

        self._ref_paths = list(ref_paths)
        image = ImageUtil.load_image(self._ref_paths[0]).convert("RGB")
        ratio = image.width / image.height
        vl_width = round(math.sqrt(384 * 384 * ratio) / 32) * 32
        vl_height = round((math.sqrt(384 * 384 * ratio) / ratio) / 32) * 32
        self._vl_width, self._vl_height = int(vl_width), int(vl_height)

        self._phase("loading_reference_vae", "Stage 1/4: loading Qwen-Image-Edit VAE")
        t0 = time.perf_counter()
        vae = QwenVAE()
        self.bits = _load_one(self.definition, "vae", self.root, self.quantization, vae) or self.bits
        image_latents, qwen_image_ids, cond_h, cond_w, num_images = QwenEditUtil.create_image_conditioning_latents(
            vae=vae,
            width=width,
            height=height,
            image_paths=self._ref_paths,
            tiling_config=_tiling_for(width, height),
        )
        self._cond_h, self._cond_w, self._num_images = cond_h, cond_w, num_images
        _eval(image_latents, qwen_image_ids)
        load_time = time.perf_counter() - t0
        del vae
        self._phase("evicting_reference_vae", "Stage 1/4: evicting Qwen-Image-Edit VAE")
        _release_cache()
        return {
            "image_latents": image_latents,
            "qwen_image_ids": qwen_image_ids,
            "cond_h": cond_h,
            "cond_w": cond_w,
            "num_images": num_images,
            "load_time": load_time,
        }

    def encode(self, prompt, negative_prompt, guidance):
        from mflux.models.qwen.model.qwen_text_encoder.qwen_text_encoder import QwenTextEncoder
        from mflux.models.qwen.model.qwen_text_encoder.qwen_vision_language_encoder import QwenVisionLanguageEncoder
        from mflux.models.qwen.model.qwen_text_encoder.qwen_vision_transformer import VisionTransformer
        from mflux.models.qwen.tokenizer.qwen_vision_language_processor import QwenVisionLanguageProcessor
        from mflux.models.qwen.tokenizer.qwen_vision_language_tokenizer import QwenVisionLanguageTokenizer

        self._phase("loading_text_encoder", "Stage 2/4: loading Qwen-Image-Edit VLM encoder")
        t0 = time.perf_counter()
        encoder = QwenTextEncoder()
        encoder.encoder.visual = VisionTransformer()
        self.bits = _load_one(self.definition, "text_encoder", self.root, self.quantization, encoder) or self.quantization
        base_tok = _load_tokenizers(self.definition, self.root)["qwen"]
        vl_tok = QwenVisionLanguageTokenizer(
            processor=QwenVisionLanguageProcessor(tokenizer=base_tok.tokenizer),
            max_length=1024,
            use_picture_prefix=False,
        )
        vl_encoder = QwenVisionLanguageEncoder(encoder=encoder.encoder)
        ids, mask, pixels, grid = vl_tok.tokenize_with_image(
            prompt, self._ref_paths, vl_width=self._vl_width, vl_height=self._vl_height,
        )
        hidden = vl_encoder(
            input_ids=ids, attention_mask=mask, pixel_values=pixels, image_grid_thw=grid,
        )
        prompt_embeds = hidden[0].astype(mx.float16)
        prompt_mask = hidden[1].astype(mx.float16)
        negative_embeds = negative_mask = None
        if guidance is not None and guidance > 1.0 and negative_prompt:
            nids, nmask, npix, ngrid = vl_tok.tokenize_with_image(
                negative_prompt, self._ref_paths, vl_width=self._vl_width, vl_height=self._vl_height,
            )
            nhidden = vl_encoder(
                input_ids=nids, attention_mask=nmask, pixel_values=npix, image_grid_thw=ngrid,
            )
            negative_embeds = nhidden[0].astype(mx.float16)
            negative_mask = nhidden[1].astype(mx.float16)
        _eval(prompt_embeds, prompt_mask, negative_embeds, negative_mask)
        load_time = time.perf_counter() - t0
        del encoder, vl_encoder, base_tok, vl_tok
        self._phase("evicting_text_encoder", "Stage 2/4: evicting Qwen-Image-Edit VLM encoder")
        _release_cache()
        return {
            "prompt_embeds": prompt_embeds,
            "prompt_mask": prompt_mask,
            "negative_prompt_embeds": negative_embeds,
            "negative_prompt_mask": negative_mask,
            "load_time": load_time,
        }

    def denoise(self, prompt, negative_prompt, width, height, steps, guidance, seed, embeddings, reference=None):
        from mflux.models.qwen.latent_creator.qwen_latent_creator import QwenLatentCreator
        from mflux.models.qwen.model.qwen_transformer.qwen_transformer import QwenTransformer
        from mflux.models.qwen.variants.txt2img.qwen_image import QwenImage
        from mflux.models.qwen.weights.qwen_lora_mapping import QwenLoRAMapping

        self._phase("loading_transformer", "Stage 3/4: loading Qwen-Image-Edit DiT")
        transformer = QwenTransformer()
        self.bits = _load_one(self.definition, "transformer", self.root, self.quantization, transformer) or self.bits
        self._apply_transformer_lora(transformer, QwenLoRAMapping.get_mapping())
        self._apply_compute_precision(transformer)
        config = Config(
            model_config=self.model_config,
            num_inference_steps=steps,
            height=height,
            width=width,
            guidance=guidance,
            image_path=self._ref_paths[0] if self._ref_paths else None,
            scheduler=self.sampler_name or "linear",
        )
        latents = QwenLatentCreator.create_noise(seed=seed, width=width, height=height)
        image_latents = reference["image_latents"]
        qwen_image_ids = reference["qwen_image_ids"]
        cond_h, cond_w = reference["cond_h"], reference["cond_w"]
        num_images = reference["num_images"]
        cond_grid = (1, cond_h, cond_w)
        if num_images > 1:
            cond_grid = [(1, cond_h, cond_w) for _ in range(num_images)]
        lc_state = self._init_liteca_state(
            self.model_id, len(config.scheduler.timesteps), sampler=self.sampler_name, has_refs=True,
        )
        self._phase("generating", f"Stage 3/4: denoising {steps} steps with reference")
        for t in range(len(config.scheduler.timesteps)):
            self._check_cancel()
            hidden_states = mx.concatenate([latents, image_latents], axis=1)
            def _run_qwen_edit():
                n = transformer(
                    t=t,
                    config=config,
                    hidden_states=hidden_states,
                    encoder_hidden_states=embeddings["prompt_embeds"],
                    encoder_hidden_states_mask=embeddings["prompt_mask"],
                    qwen_image_ids=qwen_image_ids,
                    cond_image_grid=cond_grid,
                )[:, : latents.shape[1]]
                if config.guidance > 1.0 and embeddings.get("negative_prompt_embeds") is not None:
                    mx.eval(n)
                    n_neg = transformer(
                        t=t,
                        config=config,
                        hidden_states=hidden_states,
                        encoder_hidden_states=embeddings["negative_prompt_embeds"],
                        encoder_hidden_states_mask=embeddings["negative_prompt_mask"],
                        qwen_image_ids=qwen_image_ids,
                        cond_image_grid=cond_grid,
                    )[:, : latents.shape[1]]
                    n = QwenImage.compute_guided_noise(n, n_neg, config.guidance)
                return n
            noise = self._liteca_eval_step(lc_state, t, tuple(latents.shape), _run_qwen_edit, latents.dtype)
            latents = config.scheduler.step(noise=noise, timestep=t, latents=latents)
            mx.eval(latents)
            self._step(int(t))
        _eval(latents)
        del transformer, config
        self._phase("evicting_transformer", "Stage 3/4: evicting Qwen-Image-Edit DiT")
        _release_cache()
        return {"latents": latents}

    def decode(self, latents, width, height, meta):
        from mflux.models.common.vae.vae_util import VAEUtil
        from mflux.models.qwen.latent_creator.qwen_latent_creator import QwenLatentCreator
        from mflux.models.qwen.model.qwen_vae.qwen_vae import QwenVAE

        self._phase("loading_vae", "Stage 4/4: loading Qwen-Image-Edit VAE")
        vae = QwenVAE()
        self.bits = _load_one(self.definition, "vae", self.root, self.quantization, vae) or self.bits
        unpacked = QwenLatentCreator.unpack_latents(latents=latents, height=height, width=width)
        decoded = VAEUtil.decode(vae=vae, latent=unpacked, tiling_config=_tiling_for(width, height))
        mx.eval(decoded)
        image = ImageUtil.to_pil(decoded)
        del vae, decoded, unpacked, latents
        self._phase("evicting_vae", "Stage 4/4: evicting Qwen-Image-Edit VAE")
        _release_cache()
        return image


class Ideogram4Adapter(_Adapter):
    """Three-stage lifecycle for the dual-transformer Ideogram 4 checkpoint.

    Qwen3-VL is resident only while the caption is encoded. Both DiT branches are
    then loaded for CFG denoising, and only the Flux2 VAE is resident for decode.
    """

    caption_warnings = True
    loras_affect_text_encoder = False
    supports_loras = False

    def __init__(self, model_id: str, model_path, quantization, loras, phase_cb=None):
        from mflux.models.ideogram4.weights import Ideogram4WeightDefinition

        super().__init__(model_id, model_path, quantization, loras, phase_cb)
        if self.loras and not self.supports_loras:
            raise ValueError("Ideogram 4 staged generation does not support LoRAs yet")
        self.definition = Ideogram4WeightDefinition
        self.model_config = ModelConfig.ideogram4_fp8()
        self.bits = quantization

    def encode(self, prompt: str, negative_prompt: str, guidance: float) -> dict[str, Any]:
        from mflux.models.ideogram4.ideogram4_initializer import Ideogram4Initializer
        from mflux.models.ideogram4.model.ideogram4_text_encoder import Ideogram4PromptEncoder, Qwen3TextEncoder

        del negative_prompt, guidance  # Ideogram 4 uses an image-only unconditional branch.
        self._phase("loading_text_encoder", "Stage 1/3: loading Ideogram Qwen3-VL text encoder")
        t0 = time.perf_counter()
        resolved_prompt = Ideogram4PromptEncoder.resolve_prompt(
            prompt,
            strict_caption_validation=False,
            warn_on_caption_issues=self.caption_warnings,
        )
        tokenizers = _load_tokenizers(self.definition, self.root)
        tokenizer = tokenizers["ideogram4"]
        width_height = getattr(self, "_pending_size", (1024, 1024))
        width, height = width_height
        inputs = Ideogram4PromptEncoder.build_inputs(
            tokenizer,
            [resolved_prompt],
            height=height,
            width=width,
            reference_grids=getattr(self, "_pending_reference_grids", None),
            # qwen is the upstream-aligned default and best for recolors/complex scenes.
            # Use raw for object removals (qwen copy-prior blocks them) or vivid recolors
            # of dark objects. See docs/ideogram4/ideogram.md.
            reference_spatial_mode=os.environ.get("DIFFUSIONBEAR_IDEOGRAM46_REFERENCE_MROPE_MODE", "qwen"),
        )
        encoder = Qwen3TextEncoder(**Ideogram4Initializer._text_encoder_kwargs(self.root / "text_encoder"))
        self.bits = _load_one(self.definition, "text_encoder", self.root, self.quantization, encoder) or self.quantization

        self._phase("encoding", "Stage 1/3: encoding Ideogram caption")
        prompt_cache = {}
        llm_features = Ideogram4PromptEncoder.encode_prompt(
            prompt=resolved_prompt,
            width=width,
            height=height,
            inputs=inputs,
            text_encoder=encoder,
            prompt_cache=prompt_cache,
        )
        negative_inputs = Ideogram4PromptEncoder.negative_inputs(inputs, llm_features)
        # The unconditional branch consumes a large all-zero image feature tensor
        # (~872 MB at 1024x1024). Keep only its shape in the prompt cache and
        # materialize it inside the denoise stage, never on disk or across runs.
        negative_inputs["llm_features_shape"] = tuple(int(v) for v in negative_inputs.pop("llm_features").shape)
        in_channels = Ideogram4Initializer._transformer_config(self.root / "transformer").in_channels
        text_z_padding = mx.zeros(
            (1, int(inputs["max_text_tokens"]), in_channels),
            dtype=mx.float32,
        )
        _eval(llm_features, text_z_padding)
        load_time = time.perf_counter() - t0
        del encoder, tokenizer, tokenizers, prompt_cache
        self._phase("evicting_text_encoder", "Stage 1/3: evicting Ideogram text encoder")
        _release_cache()
        return {
            "resolved_prompt": resolved_prompt,
            "inputs": inputs,
            "llm_features": llm_features,
            "negative_inputs": negative_inputs,
            "text_z_padding": text_z_padding,
            "load_time": load_time,
        }

    @staticmethod
    def _preset_for(steps: int, guidance: float):
        from mflux.models.ideogram4.model.ideogram4_scheduler import Ideogram4Scheduler

        official = {12: "V4_TURBO_12", 20: "V4_DEFAULT_20", 48: "V4_QUALITY_48"}.get(int(steps))
        if official and abs(float(guidance) - 7.0) <= 1e-9:
            return Ideogram4Scheduler.get_preset(official)
        return Ideogram4Scheduler.get_preset("V4_DEFAULT_20")

    def denoise(self, prompt, negative_prompt, width, height, steps, guidance, seed, embeddings, reference=None):
        from mflux.models.ideogram4.ideogram4_initializer import Ideogram4Initializer
        from mflux.models.ideogram4.latent_creator import Ideogram4LatentCreator
        from mflux.models.ideogram4.model.ideogram4_scheduler import Ideogram4Scheduler
        from mflux.models.ideogram4.model.ideogram4_transformer import Ideogram4Transformer
        from mflux.models.ideogram4.variants.txt2img.ideogram4 import Ideogram4

        del prompt, negative_prompt, reference
        self._phase("loading_transformer", "Stage 2/3: loading Ideogram dual DiT")
        conditional = Ideogram4Transformer(
            Ideogram4Initializer._transformer_config(self.root / "transformer")
        )
        self.bits = _load_one(self.definition, "conditional_transformer", self.root, self.quantization, conditional) or self.bits
        unconditional = Ideogram4Transformer(
            Ideogram4Initializer._transformer_config(self.root / "unconditional_transformer")
        )
        bits_uncond = _load_one(self.definition, "unconditional_transformer", self.root, self.quantization, unconditional)
        if bits_uncond:
            self.bits = bits_uncond

        preset = self._preset_for(steps, guidance)
        if int(steps) == preset.num_steps and abs(float(guidance) - 7.0) <= 1e-9:
            guidance_values = preset.guidance_schedule
        else:
            guidance_values = (float(guidance),) * int(steps)
        inputs = embeddings["inputs"]
        llm_features = embeddings["llm_features"]
        negative_inputs = dict(embeddings["negative_inputs"])
        negative_inputs["llm_features"] = mx.zeros(
            tuple(negative_inputs.pop("llm_features_shape")),
            dtype=llm_features.dtype,
        )
        text_z_padding = embeddings["text_z_padding"]
        z = Ideogram4LatentCreator.create_noise(
            seed=seed,
            width=width,
            height=height,
            latent_dim=conditional.config.in_channels,
        )
        t_values, s_values = Ideogram4Scheduler.make_timesteps(
            num_steps=int(steps),
            height=height,
            width=width,
            mu=preset.mu,
            std=preset.std,
        )
        predict_conditional = Ideogram4._predict_conditional(conditional)
        predict_unconditional = Ideogram4._predict_unconditional(unconditional)
        self._phase("generating", f"Stage 2/3: denoising {steps} Ideogram steps")
        num_steps = int(steps)
        for step_index in range(num_steps):
            self._check_cancel()
            schedule_index = num_steps - 1 - step_index
            t = mx.full((1,), float(t_values[schedule_index]), dtype=mx.float32)
            pos_v = predict_conditional(
                z=z,
                t=t,
                text_z_padding=text_z_padding,
                llm_features=llm_features,
                inputs=inputs,
            )
            guidance_value = float(guidance_values[schedule_index])
            if abs(guidance_value - 1.0) < 1e-6:
                v = pos_v
            else:
                neg_v = predict_unconditional(z=z, t=t, negative_inputs=negative_inputs)
                v = guidance_value * pos_v + (1.0 - guidance_value) * neg_v
            z = z + v * (float(s_values[schedule_index]) - float(t_values[schedule_index]))
            mx.eval(z)
            self._step(step_index)
        del predict_conditional, predict_unconditional, conditional, unconditional
        del inputs, llm_features, negative_inputs, text_z_padding
        self._phase("evicting_transformer", "Stage 2/3: evicting Ideogram dual DiT")
        _release_cache()
        return {"latents": z}

    def decode(self, latents, width, height, meta):
        from mflux.models.common.vae.block_decoder import VAEBlockDecoder
        from mflux.models.common.vae.vae_util import VAEUtil
        from mflux.models.flux2.model.flux2_vae.vae import Flux2VAE
        from mflux.models.ideogram4.latent_creator import Ideogram4LatentCreator

        del meta
        if getattr(self, "mossfet_vae", False):
            import mossfet_vae

            self._phase("loading_vae", "Stage 3/3: loading MOSSFET v2 Enhanced VAE")
            vae = mossfet_vae.load_mossfet_vae(phase_cb=self.phase_cb)
        else:
            self._phase("loading_vae", "Stage 3/3: loading Ideogram Flux2 VAE")
            vae = Flux2VAE()
            vae.decode_mode = VAEBlockDecoder.LOW_MEMORY
            self.bits = _load_one(self.definition, "vae", self.root, self.quantization, vae) or self.bits
        unpacked = Ideogram4LatentCreator.unpack_latents(latents, height=height, width=width)
        decoded = VAEUtil.decode(vae=vae, latent=unpacked, tiling_config=None)
        mx.eval(decoded)
        image = ImageUtil.to_pil(decoded)
        del vae, decoded, unpacked, latents
        self._phase("evicting_vae", "Stage 3/3: evicting Ideogram VAE")
        _release_cache()
        return image


def _convert_unquantized_fp8_linears(module) -> int:
    """Convert Fp8Linear modules holding unquantized float weights into nn.Linear.

    Mixed-precision Q4 Ideogram 4.6 checkpoints store sensitive boundary and
    modulation layers in bfloat16/float16 instead of 4-bit uint32 or FP8 uint8.
    The skeleton instantiates them as Fp8Linear (which always invokes mx.from_fp8
    and requires weight_scale); replacing those loaded float modules with plain
    nn.Linear leaves both legacy Q4 (QuantizedLinear) and native FP8 (uint8)
    layers completely untouched.
    """
    from mlx import nn as mx_nn
    from mflux.models.ideogram4.model.ideogram4_transformer.fp8_linear import Fp8Linear

    children = getattr(module, "children", None)
    if not callable(children):
        return 0
    converted = 0
    for name, child in list(children().items()):
        if isinstance(child, Fp8Linear):
            weight = getattr(child, "weight", None)
            if (
                weight is not None
                and getattr(weight, "dtype", None) != mx.uint8
                and int(getattr(weight, "size", 0)) > 0
            ):
                lin = mx_nn.Linear(
                    int(child.in_features),
                    int(child.out_features),
                    bias=child.bias is not None,
                )
                lin.weight = weight
                if child.bias is not None:
                    lin.bias = child.bias
                setattr(module, name, lin)
                converted += 1
        elif isinstance(child, list):
            for item in child:
                if isinstance(item, mx_nn.Module):
                    converted += _convert_unquantized_fp8_linears(item)
        elif isinstance(child, mx_nn.Module):
            converted += _convert_unquantized_fp8_linears(child)
    return converted


def _ideogram46_reference_untiled_max_pixels() -> int:
    # Stage 1 reference encoding runs alone with DiT & text encoder evicted, so
    # >= 16 GB Apple Silicon can encode up to 1536x1536 untiled (avoiding tile
    # GroupNorm color shifts); lower-memory hosts keep the 1024x1024 cap.
    return (1536 * 1536) if _host_unified_memory_gb() >= 15.5 else (1024 * 1024)


class Ideogram46Adapter(Ideogram4Adapter):
    """Three-stage lifecycle for guidance-free single-transformer Ideogram 4.6."""

    caption_warnings = False
    supports_loras = True

    def __init__(self, model_id: str, model_path, quantization, loras, phase_cb=None):
        from mflux.models.ideogram4.weights import Ideogram46WeightDefinition

        super().__init__(model_id, model_path, quantization, loras, phase_cb)
        self.definition = Ideogram46WeightDefinition
        self.model_config = ModelConfig.ideogram46_dev_fp8()


    reference_encode_is_deterministic = True
    reference_state_attrs = ("_pending_reference_grids",)

    @staticmethod
    def _reference_dims(width: int, height: int) -> tuple[int, int]:
        # Ideogram reference tokens are 4x4 patches over the VAE's 8x reduction,
        # so every reference side is a multiple of 32 pixels. Upstream caps each
        # reference at 4096x4096 pixels in total but does not impose the output
        # pipeline's 256-pixel minimum or 6:1 aspect limit on references.
        from ideogram46_geometry import snap_size

        return snap_size((int(width), int(height)))

    @staticmethod
    def _patchify4(latents: mx.array) -> mx.array:
        batch, channels, height, width = latents.shape
        order = os.environ.get("DIFFUSIONBEAR_IDEOGRAM46_REFERENCE_PATCH_ORDER", "rowmajor")
        if order == "nested2x2":
            latents = latents.reshape(batch, channels, height // 4, 2, 2, width // 4, 2, 2)
            # Treat each 4x4 reference patch as a 2x2 grid of the model's native
            # 2x2 latent patches: (super_y, super_x, inner_y, inner_x, channel).
            latents = latents.transpose(0, 3, 6, 4, 7, 1, 2, 5)
        elif order == "rowmajor":
            latents = latents.reshape(batch, channels, height // 4, 4, width // 4, 4)
            # Token channels are flattened as (patch_y, patch_x, channel), the same
            # order Ideogram uses for its 2x2 output tokens.
            latents = latents.transpose(0, 3, 5, 1, 2, 4)
        else:
            raise ValueError(f"unknown Ideogram 4.6 reference patch order: {order}")
        return latents.reshape(batch, channels * 16, height // 4, width // 4)

    @staticmethod
    def _normalize_latents2x2(latents: mx.array) -> mx.array:
        batch, channels, height, width = latents.shape
        if channels != 32:
            raise ValueError(f"expected 32 Ideogram VAE channels, got {channels}")
        if height % 2 == 0 and width % 2 == 0:
            shift_c, scale_c = _get_ideogram46_latent_norm_2x2()
            x = latents.astype(mx.float32).reshape(batch, channels, height // 2, 2, width // 2, 2)
            return ((x - shift_c) / scale_c).reshape(batch, channels, height, width)

        import numpy as np
        from mflux.models.ideogram4.latent_creator.ideogram4_latent_creator import Ideogram4LatentCreator

        shift2 = np.array(Ideogram4LatentCreator.LATENT_SHIFT, dtype=np.float32).reshape(2, 2, 32)
        scale2 = np.array(Ideogram4LatentCreator.LATENT_SCALE, dtype=np.float32).reshape(2, 2, 32)
        ys = np.arange(height, dtype=np.int64)[:, None] % 2
        xs = np.arange(width, dtype=np.int64)[None, :] % 2
        # Normalization belongs to each latent position/channel, before any 4x4
        # token flattening, so both reference patch-order experiments receive the
        # same values and differ only in token channel order.
        shift = shift2[ys, xs, :].transpose(2, 0, 1)[None, :, :, :]
        scale = scale2[ys, xs, :].transpose(2, 0, 1)[None, :, :, :]
        return (latents.astype(mx.float32) - mx.array(shift)) / mx.array(scale)

    @staticmethod
    def _pack_output_latents2x2(latents: mx.array) -> mx.array:
        batch, channels, height, width = latents.shape
        latents = latents.reshape(batch, channels, height // 2, 2, width // 2, 2)
        # Match the output token order used by Ideogram4LatentCreator.unpack_latents:
        # (patch_y, patch_x, channel), then row-major token position.
        latents = latents.transpose(0, 3, 5, 1, 2, 4)
        latents = latents.reshape(batch, channels * 4, height // 2, width // 2)
        return latents.reshape(batch, channels * 4, (height // 2) * (width // 2)).transpose(0, 2, 1)

    def encode_references(self, ref_paths, width, height, image_strength, seed, steps):
        from PIL import Image
        from mflux.models.common.vae.vae_util import VAEUtil
        from mflux.models.flux2.model.flux2_vae.vae import Flux2VAE
        from mflux.utils.image_util import ImageUtil

        del seed, steps
        self._phase("loading_reference_vae", "Stage 1/4: loading Ideogram 4.6 VAE for references")
        t0 = time.perf_counter()
        vae = Flux2VAE()
        self.bits = _load_one(self.definition, "vae", self.root, self.quantization, vae) or self.bits
        from ideogram46_geometry import check_token_budget

        images = [ImageUtil.load_image(path).convert("RGB") for path in ref_paths]
        snapped_sizes = check_token_budget([image.size for image in images])
        packed = []
        grids = []
        sizes = []
        total_tokens = 0
        first_normed_latents = None
        first_ref_dims = None
        untiled_max_pixels = _ideogram46_reference_untiled_max_pixels()
        for index, (image, (rw, rh)) in enumerate(zip(images, snapped_sizes)):
            needs_resize = (rw, rh) != image.size
            if needs_resize:
                image = image.resize((rw, rh), Image.Resampling.BICUBIC)
            tiling_config = TilingConfig() if (rw * rh) > untiled_max_pixels else None
            encoded = VAEUtil.encode(vae=vae, image=ImageUtil.to_array(image), tiling_config=tiling_config)
            if encoded.ndim == 5:
                encoded = encoded[:, :, 0, :, :]
            encoded = self._normalize_latents2x2(encoded)
            if index == 0 and not needs_resize:
                first_normed_latents = encoded
                first_ref_dims = (rw, rh)
            encoded = self._patchify4(encoded)
            tokens = encoded.reshape(1, encoded.shape[1], encoded.shape[2] * encoded.shape[3]).transpose(0, 2, 1)
            packed.append(tokens.astype(mx.float32))
            grid = (index + 1, int(encoded.shape[2]), int(encoded.shape[3]))
            grids.append(grid)
            sizes.append((rw, rh))
            total_tokens += int(tokens.shape[1])
        if total_tokens > 20480:
            raise ValueError(f"Ideogram 4.6 references use {total_tokens} tokens, above the 20480 limit")

        reference_init_latents = None
        reference_init_strength = None
        init_strength_raw = os.environ.get("DIFFUSIONBEAR_IDEOGRAM46_REFERENCE_INIT_STRENGTH", "").strip()
        spatial_init_opt_in = bool(
            os.environ.get("DIFFUSIONBEAR_IDEOGRAM46_REFERENCE_INIT_INSIDE_STRENGTH", "").strip()
            or os.environ.get("DIFFUSIONBEAR_IDEOGRAM46_REFERENCE_INIT_OUTSIDE_STRENGTH", "").strip()
        )
        allow_latent_init = os.environ.get("DIFFUSIONBEAR_IDEOGRAM46_ALLOW_LATENT_INIT", "").strip().lower() in (
            "1",
            "true",
            "yes",
            "on",
        )
        has_edit_mask = bool(getattr(self, "reference_edit_mask_path", ""))
        pure_noise_default = (
            not has_edit_mask
            and not init_strength_raw
            and not spatial_init_opt_in
            and (
                not allow_latent_init
                or image_strength is None
                or float(image_strength) >= 0.999
            )
        )
        init_requested = bool(ref_paths) and not pure_noise_default and (
            has_edit_mask or bool(init_strength_raw) or spatial_init_opt_in or (allow_latent_init and image_strength is not None)
        )
        if init_requested and ref_paths:
            try:
                raw_strength = init_strength_raw or (image_strength if image_strength is not None else 1.0)
                reference_init_strength = float(raw_strength)
            except (TypeError, ValueError) as exc:
                raise ValueError("Ideogram 4.6 reference init strength must be numeric") from exc
            if not 0 < reference_init_strength <= 1:
                raise ValueError("DIFFUSIONBEAR_IDEOGRAM46_REFERENCE_INIT_STRENGTH must be in the interval (0, 1]")
            init_source_path = getattr(self, "reference_init_source_path", "") or ref_paths[0]
            resolved_init = Path(init_source_path).expanduser().resolve()
            resolved_ref0 = Path(ref_paths[0]).expanduser().resolve()
            if (
                first_normed_latents is not None
                and resolved_init == resolved_ref0
                and first_ref_dims == (int(width), int(height))
            ):
                reference_init_latents = self._pack_output_latents2x2(first_normed_latents).astype(mx.float32)
            else:
                init_image = ImageUtil.load_image(init_source_path).convert("RGB")
                if init_image.size != (int(width), int(height)):
                    init_image = init_image.resize((int(width), int(height)), Image.Resampling.LANCZOS)
                init_tiling = TilingConfig() if (int(width) * int(height)) > untiled_max_pixels else None
                init_encoded = VAEUtil.encode(vae=vae, image=ImageUtil.to_array(init_image), tiling_config=init_tiling)
                if init_encoded.ndim == 5:
                    init_encoded = init_encoded[:, :, 0, :, :]
                init_encoded = self._normalize_latents2x2(init_encoded)
                reference_init_latents = self._pack_output_latents2x2(init_encoded).astype(mx.float32)

        reference_latents = mx.concatenate(packed, axis=1) if packed else None
        eval_tensors = [reference_latents] if reference_latents is not None else []
        if reference_init_latents is not None:
            eval_tensors.append(reference_init_latents)
        if eval_tensors:
            _eval(*eval_tensors)
        load_time = time.perf_counter() - t0
        del vae, packed, first_normed_latents
        self._phase("evicting_reference_vae", "Stage 1/4: evicting Ideogram 4.6 reference VAE")
        _release_cache()
        self._pending_reference_grids = grids
        return {
            "reference_latents": reference_latents,
            "reference_grids": grids,
            "reference_sizes": sizes,
            "reference_init_latents": reference_init_latents,
            "reference_init_strength": reference_init_strength,
            "load_time": load_time,
        }

    def denoise(self, prompt, negative_prompt, width, height, steps, guidance, seed, embeddings, reference=None):
        from mflux.models.ideogram4.ideogram4_initializer import Ideogram4Initializer
        from mflux.models.ideogram4.latent_creator import Ideogram4LatentCreator
        from mflux.models.ideogram4.model.ideogram4_scheduler import Ideogram4Scheduler
        from mflux.models.ideogram4.model.ideogram4_transformer import Ideogram4Transformer
        from mflux.models.ideogram4.variants.txt2img.ideogram46 import Ideogram46
        from mflux.models.ideogram4.weights.ideogram4_lora_fusion import normalize_ideogram_lora
        from mflux.models.ideogram4.weights.ideogram4_lora_mapping import Ideogram4LoRAMapping

        del prompt, negative_prompt, guidance
        cache_allowed = _ideogram46_dit_cache_allowed()
        if cache_allowed:
            conditional, cache_hit = _get_ideogram46_transformer(self)
        else:
            conditional, cache_hit = None, False
        if conditional is None:
            self._phase("loading_transformer", "Stage 2/3: loading Ideogram 4.6 DiT")
            conditional = Ideogram4Transformer(Ideogram4Initializer._transformer_config(self.root / "transformer"))
            self.bits = _load_one(self.definition, "conditional_transformer", self.root, self.quantization, conditional) or self.bits
            converted_bf16 = _convert_unquantized_fp8_linears(conditional)
            if converted_bf16:
                print(f"[ideogram46] converted {converted_bf16} unquantized mixed-precision Fp8Linear layers -> nn.Linear", flush=True)
            reference_fp8_path = os.environ.get("DIFFUSIONBEAR_IDEOGRAM46_REFERENCE_FP8_WEIGHTS", "")
            if reference_fp8_path:
                from mlx import nn as mx_nn
                from mflux.models.common.weights.loading.safetensors_reader import SafetensorsReader
                from mflux.models.ideogram4.model.ideogram4_transformer.fp8_linear import Fp8Linear

                reference_tensors = SafetensorsReader.read_file(reference_fp8_path)
                restored = []
                eval_tensors = []

                def install_fp8_linear(parent, attr: str, prefix: str, in_features: int, out_features: int) -> None:
                    required = (prefix + ".weight", prefix + ".weight_scale", prefix + ".bias")
                    if not all(key in reference_tensors for key in required):
                        return
                    module = Fp8Linear(int(in_features), int(out_features), bias=True)
                    module.weight = reference_tensors[prefix + ".weight"]
                    module.weight_scale = reference_tensors[prefix + ".weight_scale"]
                    module.bias = reference_tensors[prefix + ".bias"].astype(ModelConfig.precision)
                    setattr(parent, attr, module)
                    restored.append(prefix)
                    eval_tensors.extend((module.weight, module.weight_scale, module.bias))

                install_fp8_linear(
                    conditional, "input_proj", "input_proj", conditional.config.in_channels, conditional.config.emb_dim
                )
                install_fp8_linear(
                    conditional, "ref_latent_proj", "ref_latent_proj", conditional.config.ref_in_channels, conditional.config.emb_dim
                )
                install_fp8_linear(
                    conditional, "llm_cond_proj", "llm_cond_proj", conditional.config.llm_features_dim, conditional.config.emb_dim
                )
                install_fp8_linear(
                    conditional, "adaln_proj", "adaln_proj", conditional.config.emb_dim, conditional.config.adanln_dim
                )
                install_fp8_linear(
                    conditional.t_embedding, "mlp_in", "t_embedding.mlp_in", conditional.config.emb_dim, conditional.config.emb_dim
                )
                install_fp8_linear(
                    conditional.t_embedding, "mlp_out", "t_embedding.mlp_out", conditional.config.emb_dim, conditional.config.emb_dim
                )
                for layer_index, layer in enumerate(conditional.layers):
                    install_fp8_linear(
                        layer,
                        "adaln_modulation",
                        f"layers.{layer_index}.adaln_modulation",
                        conditional.config.adanln_dim,
                        4 * conditional.config.emb_dim,
                    )
                install_fp8_linear(
                    conditional.final_layer, "linear", "final_layer.linear", conditional.config.emb_dim, conditional.config.in_channels
                )
                install_fp8_linear(
                    conditional.final_layer,
                    "adaln_modulation",
                    "final_layer.adaln_modulation",
                    conditional.config.adanln_dim,
                    conditional.config.emb_dim,
                )
                for attr in ("embed_image_indicator", "reference_latent_indicator"):
                    key = attr + ".weight"
                    if key not in reference_tensors:
                        continue
                    embedding = mx_nn.Embedding(2, int(conditional.config.emb_dim))
                    embedding.weight = reference_tensors[key].astype(ModelConfig.precision)
                    setattr(conditional, attr, embedding)
                    restored.append(attr)
                    eval_tensors.append(embedding.weight)
                if not restored:
                    raise ValueError(f"{reference_fp8_path} does not contain any supported Ideogram 4.6 boundary tensors")
                print("[ideogram46] experimental FP8/BF16 boundary restore: " + ", ".join(restored), flush=True)
                mx.eval(*eval_tensors)
            self._apply_transformer_lora(
                conditional,
                Ideogram4LoRAMapping.get_mapping(),
                weight_transform=normalize_ideogram_lora,
            )
            self._apply_compute_precision(conditional)
            if cache_allowed:
                _put_ideogram46_transformer(self, conditional, int(self.bits or self.quantization))
        elif cache_hit:
            self._phase("reusing_transformer", "Stage 2/3: reusing cached Ideogram 4.6 DiT")
        inputs = dict(embeddings["inputs"])
        llm_features = embeddings["llm_features"]
        text_z_padding = embeddings["text_z_padding"]
        if not embeddings.get("llm_features_projected"):
            raw_llm_features = llm_features
            llm_features = conditional.project_llm_features(
                llm_features, inputs["indicator"], ModelConfig.precision, text_len=int(inputs["max_text_tokens"])
            )
            mx.eval(llm_features)
            embeddings["llm_features"] = llm_features
            embeddings["llm_features_projected"] = True
            cache_key = embeddings.get("_staged_cache_key")
            cached_entry = _STAGED_PROMPT_CACHE.get(cache_key) if cache_key is not None else None
            if cached_entry is not None:
                cached_embeds, cached_bits = cached_entry
                cached_embeds["llm_features"] = llm_features
                cached_embeds["llm_features_projected"] = True
                _STAGED_PROMPT_CACHE[cache_key] = (cached_embeds, cached_bits)
            del raw_llm_features
        prompt_strength_raw = os.environ.get("DIFFUSIONBEAR_IDEOGRAM46_PROMPT_STRENGTH", "1").strip() or "1"
        try:
            prompt_strength = float(prompt_strength_raw)
        except ValueError as exc:
            raise ValueError("DIFFUSIONBEAR_IDEOGRAM46_PROMPT_STRENGTH must be numeric") from exc
        if not 0 < prompt_strength <= 1:
            raise ValueError("DIFFUSIONBEAR_IDEOGRAM46_PROMPT_STRENGTH must be in the interval (0, 1]")
        if prompt_strength != 1.0:
            llm_features = (llm_features * prompt_strength).astype(llm_features.dtype)
            mx.eval(llm_features)
        inputs["attention_mask"] = (
            Ideogram4Transformer.build_attention_mask(inputs["segment_ids"]) if inputs.get("has_padding") else None
        )
        reference_projected = False
        reference_arg = (reference or {}).get("reference_latents")
        if reference_arg is not None and int(inputs.get("num_reference_tokens", 0)):
            projected_reference = conditional.project_reference_latents(reference_arg)
            zeros_text = mx.zeros((1, int(inputs["max_text_tokens"]), projected_reference.shape[-1]), dtype=projected_reference.dtype)
            zeros_image = mx.zeros((1, int(inputs["num_image_tokens"]), projected_reference.shape[-1]), dtype=projected_reference.dtype)
            reference_arg = mx.concatenate([zeros_text, projected_reference, zeros_image], axis=1)
            reference_projected = True
        # Materialize step-invariant tensors once; otherwise MLX's lazy graph can
        # rebuild the projections/mask inside every denoise closure call.
        invariant_tensors = [llm_features]
        if inputs["attention_mask"] is not None:
            invariant_tensors.append(inputs["attention_mask"])
        if reference_projected:
            invariant_tensors.append(reference_arg)
        mx.eval(*invariant_tensors)
        z = Ideogram4LatentCreator.create_noise(seed=seed, width=width, height=height, latent_dim=conditional.config.in_channels)
        base_noise = z
        scheduler_mode = os.environ.get("DIFFUSIONBEAR_IDEOGRAM46_SCHEDULER_MODE", "official46-logit").strip().lower()
        if scheduler_mode in ("official-inverted-linear", "official-inverted", "inverted-linear", "inverted"):
            scheduler_mode = "official-inverted-linear"
            t_values, s_values = Ideogram4Scheduler.make_ideogram46_inverted_timesteps(num_steps=int(steps))
        elif scheduler_mode in ("official", "flowmatch", "flow_match", "direct-sigma"):
            scheduler_mode = "official"
            t_values, s_values = Ideogram4Scheduler.make_ideogram46_timesteps(num_steps=int(steps))
        elif scheduler_mode in ("official46-logit", "official-logit", "v46-logit", "v46-turbo-logit"):
            scheduler_mode = "official46-logit"
            t_values, s_values = Ideogram4Scheduler.make_timesteps(
                num_steps=int(steps),
                height=height,
                width=width,
                mu=1.25,
                std=2.25,
                alpha=0.25,
            )
        elif scheduler_mode in ("legacy", "logitnormal", "logit_normal"):
            scheduler_mode = "legacy"
            t_values, s_values = Ideogram4Scheduler.make_timesteps(
                num_steps=int(steps), height=height, width=width, mu=0.5, std=1.75,
            )
        else:
            raise ValueError(f"unknown Ideogram 4.6 scheduler mode: {scheduler_mode}")
        reference_init_latents = (reference or {}).get("reference_init_latents")
        reference_init_strength = (reference or {}).get("reference_init_strength")
        ref_init_z = reference_init_latents.astype(z.dtype) if reference_init_latents is not None else None
        num_steps = int(steps)
        schedule_pairs = [
            (float(t_values[schedule_index]), float(s_values[schedule_index]))
            for schedule_index in range(num_steps - 1, -1, -1)
        ]
        effective_steps = len(schedule_pairs)
        init_inside_raw = os.environ.get("DIFFUSIONBEAR_IDEOGRAM46_REFERENCE_INIT_INSIDE_STRENGTH", "").strip()
        init_outside_raw = os.environ.get("DIFFUSIONBEAR_IDEOGRAM46_REFERENCE_INIT_OUTSIDE_STRENGTH", "").strip()
        spatial_init_active = bool(init_inside_raw or init_outside_raw)
        if (
            reference_init_latents is not None
            and reference_init_strength is not None
            and (spatial_init_active or float(reference_init_strength) < 0.999)
        ):
            if tuple(reference_init_latents.shape) != tuple(z.shape):
                raise ValueError(f"reference init latent shape {reference_init_latents.shape} does not match noise shape {z.shape}")
            schedule_init_strength = float(reference_init_strength)
            if spatial_init_active:
                inside_strength = float(init_inside_raw) if init_inside_raw else float(reference_init_strength)
                outside_strength = float(init_outside_raw) if init_outside_raw else float(reference_init_strength)
                schedule_init_strength = float(
                    os.environ.get(
                        "DIFFUSIONBEAR_IDEOGRAM46_REFERENCE_INIT_SCHEDULE_STRENGTH",
                        str(inside_strength),
                    )
                    or inside_strength
                )
                if not 0 < inside_strength <= 1 or not 0 <= outside_strength <= 1:
                    raise ValueError("Ideogram 4.6 spatial reference init strengths require inside in (0, 1] and outside in [0, 1]")
            if not 0 < schedule_init_strength <= 1:
                raise ValueError("Ideogram 4.6 reference init strength must be in the interval (0, 1]")

            # Denoise strength S means that the sampler starts at flow time
            # t0 = 1-S: t=0 is pure noise and t=1 is the clean reference.  The
            # logit-normal input is a probability quantile, not a flow time, so
            # invert the resolution-shifted schedule instead of feeding S to it
            # directly (the previous rescaled mode badly over-noised mid strengths).
            requested_start_time = min(max(1.0 - float(schedule_init_strength), 1e-5), 1.0 - 1e-5)
            init_schedule_mode = os.environ.get("DIFFUSIONBEAR_IDEOGRAM46_REFERENCE_INIT_SCHEDULE", "rescaled").strip().lower()

            import numpy as np

            def _linear_pairs(start_time: float):
                times = np.linspace(float(start_time), 1.0, num_steps + 1, dtype=np.float32)
                return [(float(times[index]), float(times[index + 1])) for index in range(num_steps)]

            def _compressed_logit_pairs(schedule, start_time: float):
                def flow_time(quantile: float) -> float:
                    return float(schedule(1.0 - float(quantile)))

                lo, hi = 0.0, 1.0
                for _ in range(64):
                    mid = (lo + hi) * 0.5
                    if flow_time(mid) < float(start_time):
                        lo = mid
                    else:
                        hi = mid
                q_start = (lo + hi) * 0.5
                pairs = []
                for index in range(num_steps):
                    q0 = q_start + (1.0 - q_start) * index / num_steps
                    q1 = q_start + (1.0 - q_start) * (index + 1) / num_steps
                    pairs.append((flow_time(q0), flow_time(q1)))
                pairs[0] = (float(start_time), pairs[0][1])
                return pairs

            if init_schedule_mode in ("rescaled", "rescaled-schedule"):
                if scheduler_mode == "official46-logit":
                    schedule = Ideogram4Scheduler._get_schedule_for_resolution(
                        (height, width), known_mean=1.25, std=2.25, alpha=0.25
                    )
                    schedule_pairs = _compressed_logit_pairs(schedule, requested_start_time)
                elif scheduler_mode == "legacy":
                    schedule = Ideogram4Scheduler._get_schedule_for_resolution(
                        (height, width), known_mean=0.5, std=1.75, alpha=0.5
                    )
                    schedule_pairs = _compressed_logit_pairs(schedule, requested_start_time)
                else:
                    schedule_pairs = _linear_pairs(requested_start_time)
            elif init_schedule_mode == "rescaled-linear-t":
                schedule_pairs = _linear_pairs(requested_start_time)
            elif init_schedule_mode == "truncated":
                candidates = [
                    index for index, (t_value, _s_value) in enumerate(schedule_pairs)
                    if float(t_value) >= requested_start_time
                ]
                start_index = candidates[0] if candidates else len(schedule_pairs) - 1
                schedule_pairs = schedule_pairs[start_index:]
            else:
                raise ValueError(f"unknown Ideogram 4.6 reference init schedule mode: {init_schedule_mode}")
            effective_steps = len(schedule_pairs)

            t_init = float(schedule_pairs[0][0])
            if spatial_init_active:
                spatial_mask_path = os.environ.get("DIFFUSIONBEAR_IDEOGRAM46_REFERENCE_INIT_MASK", "").strip()
                if not spatial_mask_path:
                    spatial_mask_path = getattr(self, "reference_edit_mask_path", "") or ""
                if not spatial_mask_path:
                    raise ValueError("Ideogram 4.6 spatial reference init requires a reference edit mask")
                import numpy as np
                from PIL import Image

                grid_w = int(width) // 16
                grid_h = int(height) // 16
                spatial_mask_image = Image.open(spatial_mask_path).convert("L")
                if spatial_mask_image.size != (int(width), int(height)):
                    spatial_mask_image = spatial_mask_image.resize((int(width), int(height)), Image.Resampling.LANCZOS)
                spatial_mask_image = spatial_mask_image.resize((grid_w, grid_h), Image.Resampling.BOX)
                spatial_mask_np = np.asarray(spatial_mask_image, dtype=np.float32).reshape(-1) / 255.0
                expected_tokens = int(z.shape[1])
                if spatial_mask_np.shape[0] != expected_tokens:
                    raise ValueError(f"Ideogram 4.6 spatial reference init mask has {spatial_mask_np.shape[0]} tokens, expected {expected_tokens}")
                edit_fraction = mx.array(spatial_mask_np.reshape(1, expected_tokens, 1), dtype=z.dtype)
                inside_reference_weight = 1.0 - inside_strength
                outside_reference_weight = 1.0 - outside_strength
                reference_weights = outside_reference_weight * (1.0 - edit_fraction) + inside_reference_weight * edit_fraction
                z = (1.0 - reference_weights) * z + reference_weights * ref_init_z
            else:
                z = (1.0 - t_init) * z + t_init * ref_init_z
            mx.eval(z)
        predict_conditional = Ideogram46._predict_conditional(conditional)
        reference_timestep_mode = os.environ.get("DIFFUSIONBEAR_IDEOGRAM46_REFERENCE_TIMESTEP_MODE", "").strip().lower()
        if not reference_timestep_mode:
            legacy_clean = os.environ.get("DIFFUSIONBEAR_IDEOGRAM46_REFERENCE_CLEAN_TIMESTEP", "").lower() in ("1", "true", "yes", "on")
            reference_timestep_mode = "sigma1" if legacy_clean else "scalar"
        if reference_timestep_mode in ("0", "clean", "sigma0"):
            reference_timestep_mode = "sigma0"
        elif reference_timestep_mode in ("1", "sigma1"):
            reference_timestep_mode = "sigma1"
        elif reference_timestep_mode in ("scalar", "current"):
            reference_timestep_mode = "scalar"
        else:
            raise ValueError(f"unknown Ideogram 4.6 reference timestep mode: {reference_timestep_mode}")
        reference_mask = inputs.get("reference_mask") if reference_arg is not None else None
        reference_timestep_value = None
        if reference_timestep_mode != "scalar" and reference_mask is not None:
            reference_timestep_value = 0.0 if reference_timestep_mode == "sigma0" else 1.0
        reference_scale_start_raw = os.environ.get("DIFFUSIONBEAR_IDEOGRAM46_REFERENCE_EMBED_SCALE_START", "").strip()
        reference_scale_end_raw = os.environ.get("DIFFUSIONBEAR_IDEOGRAM46_REFERENCE_EMBED_SCALE_END", "").strip()
        reference_scale_cutoff_raw = os.environ.get("DIFFUSIONBEAR_IDEOGRAM46_REFERENCE_EMBED_SCALE_CUTOFF", "").strip()
        reference_scale_cutoff = float(reference_scale_cutoff_raw) if reference_scale_cutoff_raw else None
        if reference_scale_cutoff is not None and not 0 <= reference_scale_cutoff <= 1:
            raise ValueError("DIFFUSIONBEAR_IDEOGRAM46_REFERENCE_EMBED_SCALE_CUTOFF must be in the interval [0, 1]")
        reference_scale_dynamic = bool(reference_scale_start_raw or reference_scale_end_raw or reference_scale_cutoff_raw)
        if reference_scale_dynamic:
            reference_scale_start = float(reference_scale_start_raw or 1.0)
            reference_scale_end = float(reference_scale_end_raw or reference_scale_start)
        else:
            reference_scale_start = reference_scale_end = float(os.environ.get("DIFFUSIONBEAR_IDEOGRAM46_REFERENCE_EMBED_SCALE", "1.0") or 1.0)
        if not 0 <= reference_scale_start <= 1 or not 0 <= reference_scale_end <= 1:
            raise ValueError("Ideogram 4.6 reference embedding scales must be in the interval [0, 1]")

        latent_anchor_mask = None
        static_anchor_weights = None
        latent_anchor_outside_default = "1" if getattr(self, "reference_edit_mask_path", "") else "0"
        latent_anchor_outside = os.environ.get("DIFFUSIONBEAR_IDEOGRAM46_REFERENCE_LATENT_ANCHOR_OUTSIDE", latent_anchor_outside_default).lower() in ("1", "true", "yes", "on")
        outside_strength = 1.0 if latent_anchor_outside else 0.0
        latent_anchor_enabled = latent_anchor_outside
        latent_edit_start_raw = os.environ.get("DIFFUSIONBEAR_IDEOGRAM46_REFERENCE_LATENT_ANCHOR_EDIT_START", "").strip()
        latent_edit_end_raw = os.environ.get("DIFFUSIONBEAR_IDEOGRAM46_REFERENCE_LATENT_ANCHOR_EDIT_END", "").strip()
        latent_edit_cutoff_raw = os.environ.get("DIFFUSIONBEAR_IDEOGRAM46_REFERENCE_LATENT_ANCHOR_EDIT_CUTOFF", "").strip()
        latent_edit_anchor_dynamic = bool(latent_edit_start_raw or latent_edit_end_raw or latent_edit_cutoff_raw)
        if latent_edit_anchor_dynamic:
            latent_edit_start = float(latent_edit_start_raw or 1.0)
            latent_edit_end = float(latent_edit_end_raw or 0.0)
            latent_edit_cutoff = float(latent_edit_cutoff_raw) if latent_edit_cutoff_raw else None
            if not 0 <= latent_edit_start <= 1 or not 0 <= latent_edit_end <= 1:
                raise ValueError("Ideogram 4.6 latent edit anchor strengths must be in the interval [0, 1]")
            if latent_edit_cutoff is not None and not 0 <= latent_edit_cutoff <= 1:
                raise ValueError("DIFFUSIONBEAR_IDEOGRAM46_REFERENCE_LATENT_ANCHOR_EDIT_CUTOFF must be in the interval [0, 1]")
            latent_anchor_enabled = True
        else:
            latent_edit_start = latent_edit_end = 0.0
            latent_edit_cutoff = None
        if latent_anchor_enabled:
            if reference_init_latents is None:
                raise ValueError("Ideogram 4.6 latent outside anchoring requires reference init latents")
            anchor_mask_path = os.environ.get("DIFFUSIONBEAR_IDEOGRAM46_REFERENCE_LATENT_ANCHOR_MASK", "").strip()
            if not anchor_mask_path:
                anchor_mask_path = getattr(self, "reference_edit_mask_path", "") or ""
            if not anchor_mask_path:
                raise ValueError("Ideogram 4.6 latent outside anchoring requires a reference edit mask")
            import numpy as np
            from PIL import Image, ImageFilter

            grid_w = int(width) // 16
            grid_h = int(height) // 16
            anchor_mask_image = Image.open(anchor_mask_path).convert("L")
            if anchor_mask_image.size != (int(width), int(height)):
                anchor_mask_image = anchor_mask_image.resize((int(width), int(height)), Image.Resampling.LANCZOS)
            dilate_px_raw = os.environ.get("DIFFUSIONBEAR_IDEOGRAM46_REFERENCE_LATENT_ANCHOR_MASK_DILATE_PX", "0").strip()
            dilate_px = int(dilate_px_raw or 0)
            if dilate_px > 0:
                anchor_mask_image = anchor_mask_image.filter(ImageFilter.MaxFilter(2 * dilate_px + 1))
            anchor_mask_image = anchor_mask_image.resize((grid_w, grid_h), Image.Resampling.BOX)
            mask_np = np.asarray(anchor_mask_image, dtype=np.float32).reshape(-1) / 255.0
            # GEMINI_FIXED: convert any 16x16 token touching the mask perimeter (m > 0.05)
            # into fully editable (m = 1.0) by default so fractional boundary tokens
            # cannot anchor the outer sleeve edge back to the black reference coat.
            mask_ceil = os.environ.get("DIFFUSIONBEAR_IDEOGRAM46_REFERENCE_LATENT_ANCHOR_MASK_CEIL", "1").lower() in ("1", "true", "yes", "on")
            if mask_ceil:
                mask_np = (mask_np > 0.05).astype(np.float32)
            expected_tokens = int(z.shape[1])
            if mask_np.shape[0] != expected_tokens:
                raise ValueError(f"Ideogram 4.6 latent anchor mask has {mask_np.shape[0]} tokens, expected {expected_tokens}")
            # API painted masks are white=edit.  The blend weight below is the
            # editable fraction of each output token; outside tokens are reset to
            # the correspondingly noised reference latent after every Euler step.
            latent_anchor_mask = mx.array(mask_np.reshape(1, expected_tokens, 1), dtype=z.dtype)
            eval_anchor = [latent_anchor_mask, base_noise, ref_init_z]
            if not latent_edit_anchor_dynamic:
                static_anchor_weights = (1.0 - latent_anchor_mask) * outside_strength
                eval_anchor.append(static_anchor_weights)
            mx.eval(*eval_anchor)

        self._liteca_state = self._init_liteca_state(
            "ideogram-4.6-dev-fp8", effective_steps, has_refs=bool(reference_arg is not None),
        )
        self._phase("generating", f"Stage 2/3: denoising {effective_steps} Ideogram 4.6 steps")
        try:
          for step_index, (t_value, next_t) in enumerate(schedule_pairs):
            self._check_cancel()
            t = mx.full((1,), t_value, dtype=mx.float32)
            step_reference_arg = reference_arg
            progress = step_index / max(int(effective_steps) - 1, 1)
            if step_reference_arg is not None:
                if reference_scale_cutoff is not None:
                    reference_scale = reference_scale_start if progress < reference_scale_cutoff else reference_scale_end
                else:
                    reference_scale = reference_scale_start + (reference_scale_end - reference_scale_start) * progress
                if reference_scale != 1.0:
                    step_reference_arg = step_reference_arg * reference_scale
            # LiteCa loop-level hook (2026-12-17): skip non-anchor steps by
            # extrapolating the cached velocity, keyed on the ascending step_index.
            lc_state = getattr(self, "_liteca_state", None)
            lc_fc = None
            lc_step, lc_branch = step_index, 0
            if lc_state is not None:
                lc_step, lc_branch = lc_state.next_step_for_key(step_index)
                if not lc_state.is_anchor(lc_step):
                    lc_fc = lc_state.extrapolate(lc_branch, lc_step, tuple(z.shape))
            if lc_fc is None:
                pos_v = predict_conditional(
                    z=z, t=t, text_z_padding=text_z_padding, llm_features=llm_features, inputs=inputs,
                    reference_latents=step_reference_arg,
                    reference_projected=reference_projected,
                    reference_timestep=reference_timestep_value,
                )
                if lc_state is not None:
                    lc_state.record(lc_branch, lc_step, pos_v.astype(mx.float32))
            else:
                pos_v = lc_fc.astype(z.dtype)
            if latent_anchor_mask is not None:
                # GEMINI_FIXED: canonical ComfyUI noise-mask blending in x0 (clean)
                # prediction space rather than overwriting z each step, avoiding
                # exponential (1-w)^K collapse on fractional collar/edge tokens while
                # staying exact on binary outside tokens (z = (1-next_t)*eps + next_t*ref).
                if latent_edit_anchor_dynamic:
                    if latent_edit_cutoff is not None:
                        edit_anchor_strength = latent_edit_start if progress < latent_edit_cutoff else latent_edit_end
                    else:
                        edit_anchor_strength = latent_edit_start + (latent_edit_end - latent_edit_start) * progress
                    anchor_weights = (
                        latent_anchor_mask * edit_anchor_strength
                        + (1.0 - latent_anchor_mask) * outside_strength
                    )
                else:
                    anchor_weights = static_anchor_weights
                one_minus_t = 1.0 - float(t_value)
                inv_denom = 1.0 / max(one_minus_t, 1e-5)
                dt = float(next_t) - float(t_value)
                with _stateless_compile_scope():
                    z = _compiled_ideo46_anchored_step(
                        z,
                        pos_v,
                        ref_init_z,
                        anchor_weights,
                        mx.array(one_minus_t, dtype=z.dtype),
                        mx.array(inv_denom, dtype=z.dtype),
                        mx.array(dt, dtype=z.dtype),
                    )
            else:
                dt = float(next_t) - float(t_value)
                with _stateless_compile_scope():
                    z = _compiled_ideo46_euler_step(z, pos_v, mx.array(dt, dtype=z.dtype))
            mx.eval(z)
            self._step(step_index)
        finally:
            self._liteca_state = None
            if cache_allowed and _STAGED_TRANSFORMER_CACHE:
                arm_staged_transformer_watchdog(int(os.environ.get("MFLUX_IDLE_KILL_S", "300") or 300))
        del predict_conditional, conditional, inputs, llm_features, text_z_padding
        if not cache_allowed:
            self._phase("evicting_transformer", "Stage 2/3: evicting Ideogram 4.6 DiT")
        _release_cache()
        return {"latents": z}


def _make_adapter(
    model_id,
    model_path,
    quantization,
    loras,
    phase_cb,
    progress_cb=None,
    cancel_check=None,
    compute_precision: str | None = None,
):
    if model_id == "flux1-schnell":
        adapter = Flux1Adapter(model_id, model_path, quantization, loras, phase_cb)
    elif model_id in ("flux2-klein-4b", "flux2-klein-9b"):
        adapter = Flux2Adapter(model_id, model_path, quantization, loras, phase_cb)
    elif model_id == "flux3-klein":
        adapter = Flux3Adapter(model_id, model_path, quantization, loras, phase_cb)
    elif model_id == "krea2-turbo":
        adapter = Krea2Adapter(model_id, model_path, quantization, loras, phase_cb)
    elif model_id == "qwen-image-edit":
        adapter = QwenEditAdapter(model_id, model_path, quantization, loras, phase_cb)
    elif model_id == "z-image-turbo":
        adapter = ZImageAdapter(model_id, model_path, quantization, loras, phase_cb)
    elif model_id == "ernie-image-turbo":
        adapter = ErnieImageAdapter(model_id, model_path, quantization, loras, phase_cb)
    elif model_id == "ideogram-4-fp8":
        adapter = Ideogram4Adapter(model_id, model_path, quantization, loras, phase_cb)
    elif model_id == "ideogram-4.6-dev-fp8":
        adapter = Ideogram46Adapter(model_id, model_path, quantization, loras, phase_cb)
    else:
        raise ValueError(f"no staged mflux adapter for {model_id}")
    dtype, precision_label = _resolve_compute_precision(compute_precision)
    if dtype is not None and model_id == "ideogram-4-fp8":
        print(f"[staged_mflux] compute precision {precision_label} is not used by {model_id}; using native precision", flush=True)
        dtype, precision_label = None, "default"
    adapter.compute_precision_dtype = dtype
    adapter.compute_precision = precision_label
    adapter.progress_cb = progress_cb
    adapter.cancel_check = cancel_check
    return adapter


def _apply_ideogram46_precision_composite(
    image: Image.Image,
    reference_path: str | Path,
    composite_mask_path: str | Path,
    *,
    width: int,
    height: int,
    feather: float = 0,
    mask_marks_edit_region: bool = False,
) -> Image.Image:
    from PIL import ImageFilter, ImageOps

    reference_image = ImageUtil.load_image(str(reference_path)).convert("RGB")
    if reference_image.size != (int(width), int(height)):
        reference_image = reference_image.resize((int(width), int(height)), Image.Resampling.LANCZOS)
    mask_image = Image.open(composite_mask_path).convert("L")
    if mask_image.size != (int(width), int(height)):
        mask_image = mask_image.resize((int(width), int(height)), Image.Resampling.LANCZOS)
    # User-painted masks follow the app-wide editing convention: white is the
    # region to regenerate. Diagnostic masks use white as the keep region.
    keep_mask = ImageOps.invert(mask_image) if mask_marks_edit_region else mask_image
    if feather > 0:
        keep_mask = keep_mask.filter(ImageFilter.GaussianBlur(float(feather)))
    return Image.composite(reference_image, image.convert("RGB"), keep_mask)


def _apply_ideogram46_edge_cleanup(
    image: Image.Image,
    mask_path: str | Path,
    *,
    width: int,
    height: int,
    blackhat_px: int = 5,
    threshold: float = 0.015,
    outer_px: int = 4,
    inner_px: int = 3,
    inpaint_radius: int = 3,
    strength: float = 1.0,
) -> Image.Image:
    import cv2
    import numpy as np

    mask_image = Image.open(mask_path).convert("L")
    if mask_image.size != (int(width), int(height)):
        mask_image = mask_image.resize((int(width), int(height)), Image.Resampling.LANCZOS)
    edit_mask = (np.asarray(mask_image) >= 128).astype(np.uint8)
    outer_kernel = np.ones((2 * int(outer_px) + 1, 2 * int(outer_px) + 1), dtype=np.uint8)
    inner_kernel = np.ones((2 * int(inner_px) + 1, 2 * int(inner_px) + 1), dtype=np.uint8)
    boundary = (cv2.dilate(edit_mask, outer_kernel) - cv2.erode(edit_mask, inner_kernel)).astype(bool)

    rgb = np.asarray(image.convert("RGB"))
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    luminance = lab[:, :, 0].astype(np.float32) / 255.0
    kernel_size = max(3, int(blackhat_px) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    blackhat = cv2.morphologyEx(luminance, cv2.MORPH_BLACKHAT, kernel)
    line_mask = ((blackhat > float(threshold)) & boundary).astype(np.uint8) * 255
    if not np.any(line_mask):
        return image.convert("RGB")
    line_mask = cv2.dilate(line_mask, np.ones((3, 3), dtype=np.uint8))
    inpainted = cv2.inpaint(rgb, line_mask, float(inpaint_radius), cv2.INPAINT_TELEA).astype(np.float32)
    alpha = cv2.GaussianBlur(line_mask.astype(np.float32) / 255.0, (0, 0), 0.55)[..., None]
    alpha *= max(0.0, min(float(strength), 1.0))
    result = rgb.astype(np.float32) * (1.0 - alpha) + inpainted * alpha
    return Image.fromarray(np.clip(result, 0, 255).round().astype(np.uint8), mode="RGB")


def _apply_ideogram46_diff_snapback(
    image: Image.Image,
    reference_path: str | Path,
    *,
    width: int,
    height: int,
    change_threshold: float = 15.0,
    blur: float = 8.0,
    feather: float = 60.0,
    protect_radius: int = 0,
    mode: str = "upstream",
    component_count: int = 1,
    shade_match: bool = True,
    mask_path: str | Path | None = None,
    change_reference_path: str | Path | None = None,
) -> Image.Image:
    """Restore pixels the edit did not change from the first reference.

    The default mode follows upstream mflux 0.25 bit-for-bit, including its
    intermediate uint8 quantization in Lab space and final truncating uint8
    conversion. Components/protect-radius remain DiffusionBear extensions.
    Optional ``mask_path`` forces painted white edit pixels to stay inside the
    changed core even when diff < ``change_threshold``; optional
    ``change_reference_path`` decouples diff detection from pixel restoration.
    """
    import cv2
    import numpy as np

    reference_image = ImageUtil.load_image(str(reference_path)).convert("RGB")
    if reference_image.size != (int(width), int(height)):
        reference_image = reference_image.resize((int(width), int(height)), Image.Resampling.LANCZOS)
    generated = np.asarray(image.convert("RGB"), dtype=np.float32)
    reference = np.asarray(reference_image, dtype=np.float32)
    if generated.shape != reference.shape:
        raise ValueError(f"snapback shape mismatch: generated {generated.shape}, reference {reference.shape}")

    if change_reference_path is not None:
        change_ref_image = ImageUtil.load_image(str(change_reference_path)).convert("RGB")
        if change_ref_image.size != (int(width), int(height)):
            change_ref_image = change_ref_image.resize((int(width), int(height)), Image.Resampling.LANCZOS)
        change_reference = np.asarray(change_ref_image, dtype=np.float32)
    else:
        change_reference = reference

    diff = np.abs(generated - change_reference).mean(-1)
    if float(blur) > 0:
        diff = cv2.GaussianBlur(diff, (0, 0), float(blur))
    changed = (diff >= float(change_threshold)).astype(np.uint8)

    if mask_path is not None:
        mask_image = Image.open(mask_path).convert("L")
        if mask_image.size != (int(width), int(height)):
            mask_image = mask_image.resize((int(width), int(height)), Image.Resampling.LANCZOS)
        changed = np.maximum(changed, (np.asarray(mask_image) > 127).astype(np.uint8))

    if str(mode).strip().lower() == "components":
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        changed = cv2.morphologyEx(changed, cv2.MORPH_CLOSE, kernel)
        count, labels, stats, _ = cv2.connectedComponentsWithStats(changed, 8)
        if count > 1:
            largest = max(int(component_count), 1)
            component_order = np.argsort(stats[1:, cv2.CC_STAT_AREA])[::-1] + 1
            selected = np.zeros_like(changed)
            for component_index in component_order[:largest]:
                selected[labels == component_index] = 1
            changed = selected

    if int(protect_radius) > 0:
        radius = int(protect_radius)
        protect_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (radius * 2 + 1, radius * 2 + 1))
        changed = cv2.dilate(changed, protect_kernel)

    if float(feather) > 0:
        outside = (1 - changed).astype(np.uint8)
        distance = cv2.distanceTransform(outside, cv2.DIST_L2, 5)
        alpha = np.clip(1.0 - distance / float(feather), 0.0, 1.0)
        alpha = alpha * alpha * (3.0 - 2.0 * alpha)
    else:
        alpha = changed.astype(np.float32)

    if shade_match and changed.any():
        kernel_size = 2 * max(int(round(float(feather))), 1) + 1
        ring = cv2.dilate(
            changed,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size)),
        ).astype(bool) & ~changed.astype(bool)
        if ring.sum() > 50:
            generated_lab = cv2.cvtColor(generated.astype(np.uint8).astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)
            reference_lab = cv2.cvtColor(reference.astype(np.uint8).astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)
            for channel in range(3):
                generated_lab[..., channel] += float(
                    reference_lab[..., channel][ring].mean() - generated_lab[..., channel][ring].mean()
                )
            rgb = cv2.cvtColor(generated_lab, cv2.COLOR_LAB2RGB)
            generated = np.asarray((rgb.clip(0, 1) * 255).round().astype(np.uint8), dtype=np.float32)

    result = reference * (1.0 - alpha[..., None]) + generated * alpha[..., None]
    return Image.fromarray(result.clip(0, 255).astype(np.uint8), mode="RGB")


def _ideogram46_apply_auto_output_size(image: Image.Image, reference_path: str | Path) -> tuple[Image.Image, tuple[int, int]]:
    """Resize an auto-sized edit output back to the native first-reference size."""
    reference_size = ImageUtil.load_image(str(reference_path)).convert("RGB").size
    if image.size != reference_size:
        image = image.resize(reference_size, Image.Resampling.BICUBIC)
    return image, reference_size


def _private_ideogram46_scratch_dir(subdir: str) -> Path:
    import app_settings

    out_dir = Path(app_settings.DATA_DIR) / ".tmp" / subdir
    out_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    return out_dir


def _prune_scratch_dir(out_dir: Path, max_files: int = 64) -> None:
    try:
        entries = []
        for path in out_dir.glob("*.png"):
            if path.name.startswith("."):
                continue
            try:
                entries.append((path.stat().st_mtime, path))
            except OSError:
                continue
        if len(entries) <= max_files:
            return
        entries.sort(key=lambda item: item[0])
        for _mtime, old_path in entries[: len(entries) - max_files]:
            try:
                old_path.unlink(missing_ok=True)
            except OSError:
                pass
    except OSError:
        pass


def _ideogram46_mask_reference_path(mask_path: str | Path, width: int, height: int) -> str:
    """Create the binary mask reference expected by Ideogram's precise-edit input.

    DiffusionBear painted masks use white=edit/black=keep, while Ideogram 4.6
    precise-edit documents black=edit/white=keep. The mask is therefore inverted
    and binarized before being passed as an additional reference image.
    """
    from PIL import ImageOps

    source = Path(mask_path).expanduser().resolve()
    raw = source.read_bytes()
    digest = hashlib.sha256(raw + f":{int(width)}x{int(height)}".encode("ascii")).hexdigest()[:24]
    out_dir = _private_ideogram46_scratch_dir("ideogram46-maskrefs")
    out_path = out_dir / f"{digest}.png"
    if out_path.exists():
        return str(out_path)
    mask_image = Image.open(source).convert("L")
    if mask_image.size != (int(width), int(height)):
        mask_image = mask_image.resize((int(width), int(height)), Image.Resampling.LANCZOS)
    edit_mask = mask_image.point(lambda px: 255 if px >= 128 else 0)
    official_mask = ImageOps.invert(edit_mask)
    tmp_path = out_path.with_name(f".{out_path.name}.{uuid.uuid4().hex[:8]}.tmp.png")
    try:
        official_mask.save(tmp_path, format="PNG", optimize=True)
        tmp_path.replace(out_path)
    finally:
        tmp_path.unlink(missing_ok=True)
    _prune_scratch_dir(out_dir)
    return str(out_path)


def _ideogram46_erased_reference_path(reference_path: str | Path, mask_path: str | Path, width: int, height: int, mode: str) -> str:
    """Create a diagnostic conditioning reference with the user edit region removed or recolored."""
    mode = str(mode or "").strip().lower()
    if mode not in ("gray", "inpaint", "tint"):
        raise ValueError(f"unknown Ideogram 4.6 reference erase mode: {mode}")
    source = Path(reference_path).expanduser().resolve()
    mask_source = Path(mask_path).expanduser().resolve()
    tint_hex = os.environ.get("DIFFUSIONBEAR_IDEOGRAM46_REFERENCE_ERASE_TINT", "#d9dee7").strip()
    tone_key = os.environ.get("DIFFUSIONBEAR_IDEOGRAM46_REFERENCE_ERASE_TONE", "structure").strip().lower() or "structure"
    blur_key = os.environ.get("DIFFUSIONBEAR_IDEOGRAM46_REFERENCE_ERASE_BLUR", "1.0").strip() or "1.0"
    tone_floor_key = os.environ.get("DIFFUSIONBEAR_IDEOGRAM46_REFERENCE_ERASE_TONE_FLOOR", "0.55").strip() or "0.55"
    tone_range_key = os.environ.get("DIFFUSIONBEAR_IDEOGRAM46_REFERENCE_ERASE_TONE_RANGE", "0.65").strip() or "0.65"
    edge_blend_key = os.environ.get("DIFFUSIONBEAR_IDEOGRAM46_REFERENCE_ERASE_EDGE_BLEND", "1").strip() or "1"
    soft_edge_key = os.environ.get("DIFFUSIONBEAR_IDEOGRAM46_REFERENCE_ERASE_SOFT_EDGE_RADIUS", "0").strip() or "0"
    boundary_lift_key = os.environ.get("DIFFUSIONBEAR_IDEOGRAM46_REFERENCE_ERASE_SOFT_EDGE_BOUNDARY_LIFT", "0").strip() or "0"
    darkline_close_key = os.environ.get("DIFFUSIONBEAR_IDEOGRAM46_REFERENCE_ERASE_DARKLINE_CLOSE_PX", "0").strip() or "0"
    decontaminate_key = os.environ.get("DIFFUSIONBEAR_IDEOGRAM46_REFERENCE_ERASE_DECONTAMINATE_PX", "3").strip() or "3"
    digest_payload = source.read_bytes() + mask_source.read_bytes() + f":{mode}:{tint_hex}:{tone_key}:{blur_key}:{tone_floor_key}:{tone_range_key}:{edge_blend_key}:{soft_edge_key}:{boundary_lift_key}:{darkline_close_key}:{decontaminate_key}:{int(width)}x{int(height)}".encode("ascii")
    digest = hashlib.sha256(digest_payload).hexdigest()[:24]
    out_dir = _private_ideogram46_scratch_dir("ideogram46-erasedrefs")
    out_path = out_dir / f"{digest}.png"
    if out_path.exists():
        return str(out_path)

    image = ImageUtil.load_image(str(source)).convert("RGB")
    if image.size != (int(width), int(height)):
        image = image.resize((int(width), int(height)), Image.Resampling.LANCZOS)
    mask_image = Image.open(mask_source).convert("L")
    if mask_image.size != (int(width), int(height)):
        mask_image = mask_image.resize((int(width), int(height)), Image.Resampling.LANCZOS)
    edit_mask = mask_image.point(lambda px: 255 if px >= 128 else 0)
    soft_edge_radius = float(os.environ.get("DIFFUSIONBEAR_IDEOGRAM46_REFERENCE_ERASE_SOFT_EDGE_RADIUS", "0") or 0)
    mask_alpha_image = mask_image
    if soft_edge_radius > 0:
        mask_alpha_image = mask_alpha_image.filter(ImageFilter.GaussianBlur(float(soft_edge_radius)))

    if mode == "gray":
        erased = image.copy()
        erased.paste((128, 128, 128), (0, 0, int(width), int(height)), edit_mask)
    elif mode == "tint":
        import numpy as np

        if not tint_hex.startswith("#") or len(tint_hex) != 7:
            raise ValueError("DIFFUSIONBEAR_IDEOGRAM46_REFERENCE_ERASE_TINT must use #RRGGBB")
        try:
            target = np.array([int(tint_hex[index:index + 2], 16) for index in (1, 3, 5)], dtype=np.float32) / 255.0
        except ValueError as exc:
            raise ValueError("DIFFUSIONBEAR_IDEOGRAM46_REFERENCE_ERASE_TINT must use #RRGGBB") from exc
        rgb = np.asarray(image, dtype=np.float32) / 255.0
        mask_np = np.asarray(edit_mask) >= 128
        luminance = rgb @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
        selected = luminance[mask_np]
        if selected.size == 0:
            raise ValueError("Ideogram 4.6 tint reference preprocessing received an empty edit mask")
        lo, hi = np.percentile(selected, (3.0, 97.0))
        if hi - lo < 0.01:
            lo = max(0.0, float(selected.min()) - 0.005)
            hi = min(1.0, float(selected.max()) + 0.005)
        tone_mode = os.environ.get("DIFFUSIONBEAR_IDEOGRAM46_REFERENCE_ERASE_TONE", "structure").strip().lower() or "structure"
        highlight = None
        if tone_mode in ("structure", "metallic", "liquidmetal", "bright", "opaque"):
            # Black cloth/sculptural objects often have most of their geometry in
            # the deepest few percent of luminance.  A log lift preserves those
            # large-scale folds/edges much better than a linear percentile stretch,
            # while a small masked blur keeps fiber noise from becoming the copied
            # target texture.
            blur_radius = float(os.environ.get("DIFFUSIONBEAR_IDEOGRAM46_REFERENCE_ERASE_BLUR", "1.0") or 1.0)
            work = luminance.copy()
            work[~mask_np] = float(selected.mean())
            if tone_mode == "liquidmetal":
                try:
                    import cv2
                    work = cv2.bilateralFilter(work.astype(np.float32), 7, 0.035, 2.2)
                except Exception:
                    blur_img = Image.fromarray((work * 255.0).round().astype(np.uint8), mode="L")
                    work = np.asarray(blur_img.filter(ImageFilter.GaussianBlur(1.2)), dtype=np.float32) / 255.0
            else:
                darkline_close_px = int(float(os.environ.get("DIFFUSIONBEAR_IDEOGRAM46_REFERENCE_ERASE_DARKLINE_CLOSE_PX", "0") or 0))
                if darkline_close_px > 0:
                    try:
                        import cv2
                        kernel = np.ones((darkline_close_px, darkline_close_px), dtype=np.uint8)
                        work = cv2.morphologyEx(work.astype(np.float32), cv2.MORPH_CLOSE, kernel)
                    except Exception:
                        pass
                if blur_radius > 0:
                    blur_img = Image.fromarray((work * 255.0).round().astype(np.uint8), mode="L")
                    work = np.asarray(blur_img.filter(ImageFilter.GaussianBlur(float(blur_radius))), dtype=np.float32) / 255.0
            log_lum = np.log1p(60.0 * work) / math.log(61.0)
            log_selected = log_lum[mask_np]
            lo, hi = np.percentile(log_selected, (1.0, 99.0))
            if tone_mode == "liquidmetal":
                normalized = np.clip((log_lum - lo) / max(hi - lo, 1e-5), 0.0, 1.0) ** 0.66
                contrast = 1.0 / (1.0 + np.exp(-7.0 * (normalized - 0.40)))
                shaped = 0.20 + 1.24 * contrast
                highlight = np.clip((normalized - 0.70) / 0.30, 0.0, 1.0) ** 2 * 0.28
            else:
                normalized = np.clip((log_lum - lo) / max(hi - lo, 1e-5), 0.0, 1.0) ** 0.7
                if tone_mode == "metallic":
                    contrast = 1.0 / (1.0 + np.exp(-7.0 * (normalized - 0.43)))
                    shaped = 0.08 + 1.65 * contrast
                    highlight = np.clip((normalized - 0.72) / 0.28, 0.0, 1.0) ** 2 * 0.35
                elif tone_mode in ("bright", "opaque"):
                    tone_floor = float(os.environ.get("DIFFUSIONBEAR_IDEOGRAM46_REFERENCE_ERASE_TONE_FLOOR", "0.55") or 0.55)
                    tone_range = float(os.environ.get("DIFFUSIONBEAR_IDEOGRAM46_REFERENCE_ERASE_TONE_RANGE", "0.65") or 0.65)
                    shaped = tone_floor + tone_range * normalized
                else:
                    shaped = 0.25 + 0.95 * normalized
        elif tone_mode == "percentile":
            normalized = np.clip((luminance - lo) / max(hi - lo, 1e-5), 0.0, 1.0)
            shaped = 0.45 + 0.65 * normalized
        else:
            raise ValueError(f"unknown Ideogram 4.6 reference erase tone mode: {tone_mode}")
        tinted = target.reshape(1, 1, 3) * shaped[..., None]
        if highlight is not None:
            white_mix = 0.78 if tone_mode == "liquidmetal" else 0.75
            highlight_color = np.clip(target.reshape(1, 1, 3) * (1.0 - white_mix) + white_mix, 0.0, 1.0)
            tinted = tinted * (1.0 - highlight[..., None]) + highlight_color * highlight[..., None]
        tinted = np.clip(tinted, 0.0, 1.0)
        result = rgb.copy()
        if soft_edge_radius > 0:
            alpha = np.asarray(mask_alpha_image, dtype=np.float32)[..., None] / 255.0
            result = rgb * (1.0 - alpha) + tinted * alpha
            boundary_lift = float(os.environ.get("DIFFUSIONBEAR_IDEOGRAM46_REFERENCE_ERASE_SOFT_EDGE_BOUNDARY_LIFT", "0") or 0)
            if boundary_lift > 0:
                result = result + boundary_lift * alpha * (1.0 - alpha) * tinted
        else:
            result[mask_np] = tinted[mask_np]
        # GEMINI_FIXED: physical outer-ring color decontamination (unpremultiply)
        # removes antialiased dark-coat fringes on the 1-3px outside the mask
        # without dilating the mask or bloating/halo-ing adjacent skin/background.
        decontaminate_px = int(float(decontaminate_key or 0))
        if decontaminate_px > 0:
            try:
                import cv2

                mask_u8 = mask_np.astype(np.uint8)
                k = cv2.getStructuringElement(
                    cv2.MORPH_ELLIPSE, (2 * decontaminate_px + 1, 2 * decontaminate_px + 1)
                )
                dilated_u8 = cv2.dilate(mask_u8, k)
                outer_ring = (dilated_u8 > 0) & (~mask_np)
                strict_bg = dilated_u8 == 0
                if bool(outer_ring.any()) and bool(strict_bg.any()):
                    _, bg_labels = cv2.distanceTransformWithLabels(
                        (~strict_bg).astype(np.uint8), cv2.DIST_L2, 3, labelType=cv2.DIST_LABEL_PIXEL
                    )
                    ys_bg, xs_bg = np.where(strict_bg)
                    bg_est = rgb[ys_bg[bg_labels - 1], xs_bg[bg_labels - 1]]

                    _, in_labels = cv2.distanceTransformWithLabels(
                        (~mask_np).astype(np.uint8), cv2.DIST_L2, 3, labelType=cv2.DIST_LABEL_PIXEL
                    )
                    ys_in, xs_in = np.where(mask_np)
                    tinted_near = tinted[ys_in[in_labels - 1], xs_in[in_labels - 1]]

                    luma_w = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
                    lum_rgb = rgb @ luma_w
                    lum_bg = bg_est @ luma_w
                    lum_tin = tinted_near @ luma_w
                    dark_ref = float(np.percentile(selected, 5.0))
                    fringe = outer_ring & (lum_tin > dark_ref + 0.08) & (lum_rgb < lum_bg - 0.025)
                    if bool(fringe.any()):
                        gamma = np.clip(
                            (lum_bg[fringe] - lum_rgb[fringe]) / np.maximum(lum_bg[fringe] - dark_ref, 0.06),
                            0.0,
                            1.0,
                        )[..., None]
                        result[fringe] = gamma * tinted_near[fringe] + (1.0 - gamma) * bg_est[fringe]
            except Exception:
                pass
        edge_blend_env = os.environ.get("DIFFUSIONBEAR_IDEOGRAM46_REFERENCE_ERASE_EDGE_BLEND")
        if edge_blend_env is None and decontaminate_px > 0:
            edge_blend = False
        else:
            edge_blend = (edge_blend_env or "1").lower() in ("1", "true", "yes", "on")
        if edge_blend:
            # The darkest pixels of a dark garment are often just anti-aliased
            # boundary coverage, not deep shadow. Copying their luminance makes
            # dotted black necklaces/edges in the recolored reference. Blend a
            # narrow inside/outside boundary band so those pixels become a
            # physically plausible mixture of the new cloth and the surrounding
            # skin, hair, wall, or floor.
            try:
                import cv2
                mask_u8 = mask_np.astype(np.uint8)
                kernel = np.ones((5, 5), dtype=np.uint8)
                band = (cv2.dilate(mask_u8, kernel) - cv2.erode(mask_u8, kernel)).astype(np.float32)[..., None]
                if float(band.max()) > 0.0:
                    blurred = cv2.GaussianBlur(result.astype(np.float32), (0, 0), 1.0)
                    result = result * (1.0 - band) + blurred * band
            except Exception:
                pass
        erased = Image.fromarray((np.clip(result, 0.0, 1.0) * 255.0).round().astype(np.uint8), mode="RGB")
    else:
        try:
            import cv2
            import numpy as np
        except Exception as exc:
            raise ValueError("DIFFUSIONBEAR_IDEOGRAM46_REFERENCE_ERASE_MODE=inpaint requires cv2") from exc
        rgb = np.asarray(image)
        mask_np = np.asarray(edit_mask)
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        inpainted = cv2.inpaint(bgr, mask_np, 5, cv2.INPAINT_TELEA)
        erased = Image.fromarray(cv2.cvtColor(inpainted, cv2.COLOR_BGR2RGB))

    tmp_path = out_path.with_name(f".{out_path.name}.{uuid.uuid4().hex[:8]}.tmp.png")
    try:
        erased.save(tmp_path, format="PNG", optimize=True)
        tmp_path.replace(out_path)
    finally:
        tmp_path.unlink(missing_ok=True)
    _prune_scratch_dir(out_dir)
    return str(out_path)


def generate_staged(
    *,
    model_id: str,
    model_path: str | Path,
    prompt: str,
    width: int,
    height: int,
    steps: int,
    guidance: float,
    seed: int,
    quantization: int = 4,
    loras: list[dict] | None = None,
    negative_prompt: str = "",
    sampler: str | None = None,
    ref_paths: list[str] | None = None,
    image_strength: float | None = None,
    use_kv_cache: bool = True,
    fast_vae: bool = False,
    mossfet_vae: bool = False,
    compute_precision: str | None = None,
    liteca_enabled: bool = False,
    reference_edit_mask_path: str | Path | None = None,
    reference_auto_size: bool = False,
    phase_cb: Callable | None = None,
    progress_cb: Callable | None = None,
    cancel_check: Callable | None = None,
) -> StageResult:
    """Run one staged generation; Krea's LoRA-adapted DiT may stay warm across calls."""
    if model_id == "krea2-turbo":
        clear_staged_transformer_cache(keep_model_id="krea2-turbo")
    elif model_id == "ideogram-4.6-dev-fp8" and _ideogram46_dit_cache_allowed():
        clear_staged_transformer_cache(keep_model_id="ideogram-4.6-dev-fp8")
    else:
        # Do not let a cached DiT occupy unified memory while another staged model is active.
        clear_staged_transformer_cache()
    adapter = _make_adapter(
        model_id,
        model_path,
        quantization,
        loras,
        phase_cb,
        progress_cb,
        cancel_check,
        compute_precision=compute_precision,
    )
    adapter.progress_cb = progress_cb
    adapter.cancel_check = cancel_check
    adapter.sampler_name = sampler
    adapter.use_kv_cache = bool(use_kv_cache)
    adapter.fast_vae = bool(fast_vae)
    import mossfet_vae as _mossfet_vae_mod

    adapter.mossfet_vae = _mossfet_vae_mod.should_use_mossfet_vae(
        bool(mossfet_vae), has_refs=bool(ref_paths)
    )
    adapter.liteca_enabled = bool(liteca_enabled)
    adapter.reference_edit_mask_path = str(reference_edit_mask_path) if reference_edit_mask_path else ""

    composite_reference_paths = list(ref_paths or [])
    adapter.reference_init_source_path = ""
    erase_mode = ""
    if model_id == "ideogram-4.6-dev-fp8" and ref_paths and reference_edit_mask_path:
        erase_mode = os.environ.get("DIFFUSIONBEAR_IDEOGRAM46_REFERENCE_ERASE_MODE", "").strip().lower()
        if erase_mode:
            adapter.reference_init_source_path = str(ref_paths[0])
            erase_mask_path = os.environ.get("DIFFUSIONBEAR_IDEOGRAM46_REFERENCE_ERASE_MASK", "").strip() or reference_edit_mask_path
            erased_reference_path = _ideogram46_erased_reference_path(ref_paths[0], erase_mask_path, width, height, erase_mode)
            if erase_mode == "tint":
                # Tint normally makes the useful structural initialization image:
                # it keeps geometry but removes the source colour anchor.  The
                # original remains available as a control because exact geometry
                # can matter more than colour anchoring in some edits.
                init_source_mode = os.environ.get("DIFFUSIONBEAR_IDEOGRAM46_REFERENCE_INIT_SOURCE", "erased").strip().lower() or "erased"
                if init_source_mode in ("erased", "tint", "auto"):
                    adapter.reference_init_source_path = erased_reference_path
                elif init_source_mode in ("original", "reference"):
                    adapter.reference_init_source_path = str(ref_paths[0])
                else:
                    raise ValueError(f"unknown Ideogram 4.6 reference init source: {init_source_mode}")
            keep_original = os.environ.get("DIFFUSIONBEAR_IDEOGRAM46_REFERENCE_ERASE_KEEP_ORIGINAL", "0").lower() in ("1", "true", "yes", "on")
            if keep_original:
                ref_paths = [
                    ref_paths[0],
                    erased_reference_path,
                    *ref_paths[1:],
                ]
            else:
                ref_paths = [
                    erased_reference_path,
                    *ref_paths[1:],
                ]
    if (
        model_id == "ideogram-4.6-dev-fp8"
        and ref_paths
        and reference_edit_mask_path
        and os.environ.get("DIFFUSIONBEAR_IDEOGRAM46_MASK_AS_REFERENCE", "0").lower() not in ("0", "false", "no", "off")
    ):
        mask_reference = _ideogram46_mask_reference_path(reference_edit_mask_path, width, height)
        ref_paths = [*ref_paths, mask_reference]

    stage_times: dict[str, float] = {}
    stage_memory: dict[str, dict[str, float]] = {}
    reference = None
    reference_input_count = 0
    reference_token_count = 0
    prev_cache_limit = apply_mlx_cache_limit()
    try:
        from engine_metrics import begin_mlx_peak_run

        begin_mlx_peak_run()
        mx.reset_peak_memory()
    except Exception:
        pass

    def _check_cancel():
        if cancel_check is not None:
            cancel_check()

    try:
        _check_cancel()
        if ref_paths:
            ref_key = _reference_cache_key(
                adapter, model_id, ref_paths, width, height, image_strength, seed, steps,
            )
            cached_ref = _REFERENCE_CACHE.get(ref_key) if ref_key is not None else None
            if cached_ref is not None:
                _REFERENCE_CACHE.move_to_end(ref_key)
                reference = dict(cached_ref["reference"])
                reference_input_count = len(ref_paths)
                reference_token_count = int(reference.get("reference_latents").shape[1]) if reference.get("reference_latents") is not None else 0
                print(f"[ideogram46] cached {reference_input_count} reference inputs / {reference_token_count} tokens", flush=True)
                for attr, value in cached_ref["state"].items():
                    setattr(adapter, attr, list(value) if isinstance(value, list) else value)
                stage_times["reference_vae"] = 0.0
                reference_load = 0.0
            else:
                t0 = time.perf_counter()
                reference = adapter.encode_references(
                    ref_paths, width, height, image_strength, seed, steps,
                )
                reference_input_count = len(ref_paths)
                reference_token_count = int(reference.get("reference_latents").shape[1]) if reference.get("reference_latents") is not None else 0
                print(f"[ideogram46] encoded {reference_input_count} reference inputs / {reference_token_count} tokens", flush=True)
                stage_times["reference_vae"] = time.perf_counter() - t0
                reference_load = float(reference.pop("load_time", stage_times["reference_vae"]))
                if ref_key is not None:
                    _REFERENCE_CACHE[ref_key] = {
                        "reference": dict(reference),
                        "state": {
                            attr: getattr(adapter, attr)
                            for attr in getattr(adapter, "reference_state_attrs", ())
                        },
                    }
                    max_refs = 1 if _host_unified_memory_gb() < 32 else _REFERENCE_CACHE_MAX
                    while len(_REFERENCE_CACHE) > max_refs:
                        _REFERENCE_CACHE.popitem(last=False)
                stage_memory["reference_vae"] = _stage_memory()
        else:
            reference_load = 0.0

        use_cache = isinstance(adapter, _Adapter)
        uses_vlm_refs = bool(ref_paths) and model_id in ("qwen-image-edit", "ideogram-4.6-dev-fp8")
        cache_key = None
        qwenedit_ref_files = None
        if use_cache:
            lora_key = (
                tuple((*_lora_file_signature(p), float(s)) for p, s in zip(adapter.lora_paths, adapter.lora_scales))
                if adapter.loras_affect_text_encoder or model_id == "ideogram-4.6-dev-fp8" else ()
            )
            ref_key: tuple | None = ()
            if uses_vlm_refs:
                ref_files = []
                for p in ref_paths:
                    try:
                        resolved = Path(p).expanduser().resolve()
                        stat = resolved.stat()
                    except OSError:
                        ref_key = None
                        break
                    ref_files.append((str(resolved), stat.st_mtime_ns, stat.st_size))
                if ref_key is not None:
                    ref_key = tuple(ref_files)
                    if model_id == "qwen-image-edit":
                        # Reuse the exact stat snapshot the RAM key was built from,
                        # so the disk identity can never diverge from the RAM one.
                        qwenedit_ref_files = tuple(ref_files)
            if ref_key is not None:
                reference_experiment_key = (
                    os.environ.get("DIFFUSIONBEAR_IDEOGRAM46_REFERENCE_PATCH_ORDER", "rowmajor"),
                    os.environ.get("DIFFUSIONBEAR_IDEOGRAM46_REFERENCE_MROPE_MODE", "qwen"),
                    os.environ.get("DIFFUSIONBEAR_IDEOGRAM46_REFERENCE_CLEAN_TIMESTEP", ""),
                    os.environ.get("DIFFUSIONBEAR_IDEOGRAM46_REFERENCE_PROMPT_TRIM", "0"),
                    os.environ.get("DIFFUSIONBEAR_IDEOGRAM46_PROMPT_STRENGTH", "1"),
                ) if model_id == "ideogram-4.6-dev-fp8" else ()
                size_dependent = uses_vlm_refs or model_id in ("ideogram-4-fp8", "ideogram-4.6-dev-fp8")
                size_key = (int(width), int(height)) if size_dependent else ()
                te_variant = "full"
                if model_id == "flux2-klein-9b":
                    try:
                        import flux2_small_te

                        if flux2_small_te.is_enabled_and_installed():
                            te_variant = "small9b"
                    except Exception:
                        pass
                cache_key = (
                    str(model_id),
                    str(adapter.root),
                    int(quantization),
                    str(prompt),
                    str(negative_prompt or ""),
                    float(guidance or 0.0),
                    lora_key,
                    ref_key,
                    reference_experiment_key,
                    size_key,
                    te_variant,
                    str(getattr(adapter, "compute_precision", "default") or "default"),
                    os.environ.get("DIFFUSIONBEAR_IDEOGRAM46_REFERENCE_FP8_WEIGHTS", "").strip(),
                )

        cached_entry = _STAGED_PROMPT_CACHE.get(cache_key) if cache_key is not None else None
        if cached_entry is not None:
            _STAGED_PROMPT_CACHE.move_to_end(cache_key)
            cached_embeds, cached_bits = cached_entry
            embeddings = dict(cached_embeds)
            adapter.bits = cached_bits
            stage_times["text_encoder"] = 0.0
            load_time = reference_load
        else:
            disk_cache = None
            disk_key = None
            disk_hit = None
            # Qwen-Image-Edit is the one VLM-reference model whose prompt
            # embeddings are numerically safe to persist: they are a pure
            # function of the keyed conditioning inputs, and the reference
            # stage has already restored the adapter state encode() reads.
            # Ideogram 4.6 keeps bypassing the disk cache as before.
            qwenedit_ref_disk = uses_vlm_refs and model_id == "qwen-image-edit"
            if (
                cache_key is not None
                and (not uses_vlm_refs or qwenedit_ref_disk)
                and model_id not in ("ideogram-4-fp8", "ideogram-4.6-dev-fp8")
            ):
                try:
                    from prompt_embedding_cache import PromptEmbeddingCache

                    disk_cache = PromptEmbeddingCache()
                    if not disk_cache.disabled:
                        if qwenedit_ref_disk:
                            disk_key = _qwenedit_ref_disk_key(
                                disk_cache,
                                model_id=model_id,
                                root=adapter.root,
                                quantization=quantization,
                                prompt=prompt,
                                negative_prompt=negative_prompt or "",
                                guidance=guidance,
                                lora_key=lora_key,
                                ref_files=qwenedit_ref_files,
                                width=width,
                                height=height,
                                te_variant=te_variant,
                                compute_precision=getattr(adapter, "compute_precision", "default"),
                                vl_width=getattr(adapter, "_vl_width", None),
                                vl_height=getattr(adapter, "_vl_height", None),
                            )
                        else:
                            disk_key = disk_cache.key(
                                engine="staged_mflux",
                                model_fingerprint=f"{model_id}:{adapter.root}:{int(quantization)}:mflux-{_vendor_version()}:{te_variant}",
                                prompt=prompt,
                                negative_prompt=negative_prompt or "",
                                clip_skip=2,
                                te_signature=[":".join(str(part) for part in item) for item in lora_key],
                                extra={"guidance": float(guidance or 0.0), "te_variant": te_variant},
                            )
                        if disk_key is not None:
                            raw_disk = disk_cache.get(disk_key)
                            if raw_disk is not None:
                                disk_hit = _staged_embeds_from_numpy(raw_disk)
                except Exception:
                    disk_hit = None

            if disk_hit is not None:
                disk_embeds, disk_bits = disk_hit
                embeddings = dict(disk_embeds)
                adapter.bits = disk_bits
                stage_times["text_encoder"] = 0.0
                load_time = reference_load
                _staged_cache_put(cache_key, embeddings, disk_bits)
            else:
                _check_cancel()
                t0 = time.perf_counter()
                adapter._pending_size = (int(width), int(height))
                embeddings = adapter.encode(prompt, negative_prompt, guidance)
                stage_times["text_encoder"] = time.perf_counter() - t0
                stage_memory["text_encoder"] = _stage_memory()
                te_load = float(embeddings.pop("load_time", stage_times["text_encoder"]))
                load_time = reference_load + te_load
                bits_used = int(getattr(adapter, "bits", quantization) or quantization)
                if cache_key is not None:
                    _staged_cache_put(cache_key, embeddings, bits_used)
                    if disk_cache is not None and disk_key is not None:
                        np_payload = _staged_embeds_to_numpy(embeddings, bits_used)
                        if np_payload is not None:
                            disk_cache.put(disk_key, np_payload)

        if cache_key is not None and model_id == "ideogram-4.6-dev-fp8":
            embeddings["_staged_cache_key"] = cache_key

        _check_cancel()
        t0 = time.perf_counter()
        with _compile_disabled():
            latents = adapter.denoise(
                prompt, negative_prompt, width, height, steps, guidance, seed, embeddings,
                reference=reference,
            )
        stage_times["denoise"] = time.perf_counter() - t0
        stage_memory["denoise"] = _stage_memory()
        del embeddings, reference
        _release_cache()

        _check_cancel()
        t0 = time.perf_counter()
        image = adapter.decode(latents["latents"], width, height, latents)
        stage_times["vae"] = time.perf_counter() - t0
        stage_memory["vae"] = _stage_memory()

        first_reference_size = None
        if model_id == "ideogram-4.6-dev-fp8" and ref_paths:
            first_reference_path = composite_reference_paths[0] if composite_reference_paths else ref_paths[0]
            if reference_auto_size:
                image, first_reference_size = _ideogram46_apply_auto_output_size(image, first_reference_path)
                width, height = image.size
            else:
                first_reference_size = ImageUtil.load_image(str(first_reference_path)).convert("RGB").size

        composite_mask_path = os.environ.get("DIFFUSIONBEAR_IDEOGRAM46_REFERENCE_COMPOSITE_MASK", "")
        composite_env = os.environ.get("DIFFUSIONBEAR_IDEOGRAM46_REFERENCE_COMPOSITE", "").strip().lower()
        # Painted-mask edits composite by default: the diffused content is kept
        # inside the painted region and the reference is restored bit-exact
        # everywhere else.  This is required for edits to survive at all — the
        # diff snapback below otherwise restores the reference inside the edit
        # zone too, silently erasing weak-to-moderate edits.  Opt out with an
        # explicit DIFFUSIONBEAR_IDEOGRAM46_REFERENCE_COMPOSITE=0.
        painted_mask_default = bool(reference_edit_mask_path) and composite_env not in ("0", "false", "no", "off")
        composite_enabled = (
            bool(composite_mask_path.strip())
            or composite_env in ("1", "true", "yes", "on")
            or painted_mask_default
        )
        mask_marks_edit_region = False
        if composite_enabled and model_id == "ideogram-4.6-dev-fp8" and ref_paths and reference_edit_mask_path and not composite_mask_path.strip():
            composite_mask_path = str(reference_edit_mask_path)
            mask_marks_edit_region = True
        if model_id == "ideogram-4.6-dev-fp8" and ref_paths and composite_mask_path:
            try:
                default_feather = "4" if mask_marks_edit_region else "0"
                feather = float(os.environ.get("DIFFUSIONBEAR_IDEOGRAM46_REFERENCE_COMPOSITE_FEATHER", default_feather) or 0)
                image = _apply_ideogram46_precision_composite(
                    image,
                    composite_reference_paths[0] if composite_reference_paths else ref_paths[0],
                    composite_mask_path,
                    width=width,
                    height=height,
                    feather=feather,
                    mask_marks_edit_region=mask_marks_edit_region,
                )
            except Exception as exc:
                raise RuntimeError(f"failed Ideogram 4.6 reference composite mask {composite_mask_path}: {exc}") from exc
        elif (
            model_id == "ideogram-4.6-dev-fp8"
            and ref_paths
            and not reference_edit_mask_path
            and first_reference_size is not None
            and image.size == first_reference_size
            and os.environ.get("DIFFUSIONBEAR_IDEOGRAM46_SNAPBACK", "1").strip().lower() not in ("0", "false", "no", "off")
        ):
            try:
                change_threshold = float(os.environ.get("DIFFUSIONBEAR_IDEOGRAM46_SNAPBACK_CHANGE_THRESHOLD", "15") or 15)
                snapback_feather = float(os.environ.get("DIFFUSIONBEAR_IDEOGRAM46_SNAPBACK_FEATHER", "60") or 60)
                protect_radius = int(float(os.environ.get("DIFFUSIONBEAR_IDEOGRAM46_SNAPBACK_PROTECT_RADIUS", "0") or 0))
                snapback_mode = os.environ.get("DIFFUSIONBEAR_IDEOGRAM46_SNAPBACK_MODE", "upstream")
                component_count = int(float(os.environ.get("DIFFUSIONBEAR_IDEOGRAM46_SNAPBACK_COMPONENTS", "1") or 1))
                image = _apply_ideogram46_diff_snapback(
                    image,
                    composite_reference_paths[0] if composite_reference_paths else ref_paths[0],
                    width=width,
                    height=height,
                    change_threshold=change_threshold,
                    blur=float(os.environ.get("DIFFUSIONBEAR_IDEOGRAM46_SNAPBACK_BLUR", "8") or 8),
                    feather=snapback_feather,
                    protect_radius=protect_radius,
                    mode=snapback_mode,
                    component_count=component_count,
                )
            except Exception as exc:
                raise RuntimeError(f"failed Ideogram 4.6 diff snapback: {exc}") from exc
        if (
            model_id == "ideogram-4.6-dev-fp8"
            and ref_paths
            and reference_edit_mask_path
            and os.environ.get("DIFFUSIONBEAR_IDEOGRAM46_REFERENCE_EDGE_CLEANUP", "0").lower() in ("1", "true", "yes", "on")
        ):
            try:
                image = _apply_ideogram46_edge_cleanup(
                    image,
                    reference_edit_mask_path,
                    width=width,
                    height=height,
                    blackhat_px=int(float(os.environ.get("DIFFUSIONBEAR_IDEOGRAM46_REFERENCE_EDGE_CLEANUP_BLACKHAT_PX", "5") or 5)),
                    threshold=float(os.environ.get("DIFFUSIONBEAR_IDEOGRAM46_REFERENCE_EDGE_CLEANUP_THRESHOLD", "0.015") or 0.015),
                    outer_px=int(float(os.environ.get("DIFFUSIONBEAR_IDEOGRAM46_REFERENCE_EDGE_CLEANUP_OUTER_PX", "4") or 4)),
                    inner_px=int(float(os.environ.get("DIFFUSIONBEAR_IDEOGRAM46_REFERENCE_EDGE_CLEANUP_INNER_PX", "3") or 3)),
                    inpaint_radius=int(float(os.environ.get("DIFFUSIONBEAR_IDEOGRAM46_REFERENCE_EDGE_CLEANUP_INPAINT_RADIUS", "3") or 3)),
                    strength=float(os.environ.get("DIFFUSIONBEAR_IDEOGRAM46_REFERENCE_EDGE_CLEANUP_STRENGTH", "1.0") or 1.0),
                )
            except Exception as exc:
                raise RuntimeError(f"failed Ideogram 4.6 reference edge cleanup: {exc}") from exc
    except BaseException:
        _release_cache()
        raise
    finally:
        restore_mlx_cache_limit(prev_cache_limit)

    return StageResult(
        image=image,
        model_config=adapter.model_config,
        quantization=int(adapter.bits or quantization),
        seed=seed,
        prompt=prompt,
        steps=steps,
        guidance=guidance,
        negative_prompt=negative_prompt,
        width=width,
        height=height,
        lora_paths=adapter.lora_paths,
        lora_scales=adapter.lora_scales,
        load_time=load_time,
        inference_time=sum(
            value for key, value in stage_times.items()
            if key in ("reference_vae", "denoise", "vae")
        ),
        stage_times=stage_times,
        stage_memory=stage_memory,
        compute_precision=getattr(adapter, "compute_precision", "default"),
        reference_input_count=reference_input_count,
        reference_token_count=reference_token_count,
    )


def to_generated_image(result: StageResult) -> GeneratedImage:
    """Convert the stage result into mflux's GeneratedImage contract."""
    generated = GeneratedImage(
        image=result.image,
        model_config=result.model_config,
        seed=result.seed,
        prompt=result.prompt,
        steps=result.steps,
        guidance=result.guidance,
        precision=getattr(ModelConfig, "precision", mx.bfloat16),
        quantization=result.quantization,
        generation_time=result.inference_time,
        lora_paths=result.lora_paths,
        lora_scales=result.lora_scales,
        height=result.height,
        width=result.width,
        negative_prompt=result.negative_prompt,
    )
    generated.load_time = result.load_time
    generated.inference_time = result.inference_time
    generated.stage_times = result.stage_times
    generated.stage_memory = result.stage_memory
    generated.compute_precision = getattr(result, "compute_precision", "default")
    generated.reference_input_count = int(getattr(result, "reference_input_count", 0) or 0)
    generated.reference_token_count = int(getattr(result, "reference_token_count", 0) or 0)
    return generated
