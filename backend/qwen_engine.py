"""Per-job subprocess engine for Qwen-Image 2.1 (mflux/MLX).

Spawns one fresh, isolated interpreter per generation so the long-lived API worker's
process-global state can never corrupt denoising (fresh processes are provably clean).
Speaks JSON-lines on stdout: progress/phase updates and one final result dict.
"""
import contextlib
import copy
import gc
import hashlib
import inspect
import json
import math
import os
import re
import signal
import sys
import tempfile
import time
from dataclasses import replace
from pathlib import Path

import torch_guard
torch_guard.install()

from engine_metrics import EngineMetrics, mlx_memory_snapshot
from engine_memory import TE_EVICT_MIN_PIXELS, te_residency, vae_tiling
from prompt_embedding_cache import PromptEmbeddingCache
from qwen_prompt import normalize_qwen_prompt, wrap_qwen_transparent_prompt

# Patch Qwen21WeightDefinition to handle single-file text_encoder layouts.
#
# Two community layouts ship one `text_encoder/model.safetensors` where the stock
# definition expects a sharded set plus an index:
#   * Sawfwair/Qwen-Image-2.1-Turbo-MLX-Mixed-4bit  -- single file, no index at all
#   * mlx-community/Qwen-Image-2.1-MLX-4bit        -- single file PLUS an index.json
#                                                      that names that same one file
# Both are `loading_mode="single"`. Everything else must fall through untouched so mflux
# raises its own FileNotFoundError naming the missing path.
#
# INVARIANT: this selector never returns None. The stock text_encoder definition has no
# variant_selector at all, so an `... if orig_selector else None` fallback returns None
# for every non-single layout, and mflux's weight_loader then dereferences that None --
# surfacing as the opaque "AttributeError: 'NoneType' object has no attribute
# 'download_url'". Returning the untouched base component instead lets mflux report the
# real problem.
try:
    from mflux.models.qwen21.weights.qwen21_weight_definition import Qwen21WeightDefinition

    _QWEN_ORIG_GET_COMPONENTS = Qwen21WeightDefinition.get_components

    def _is_single_file_index(index_json_path: Path) -> bool:
        """True when index.json maps every tensor to the one model.safetensors."""
        try:
            weight_map = json.loads(index_json_path.read_text()).get("weight_map") or {}
            if not isinstance(weight_map, dict):
                return False
            files = set(weight_map.values())
            return len(files) == 1 and "model.safetensors" in files
        # This predicate must never raise: its whole contract is "True only when the
        # index PROVES a single-file layout", and an index that cannot be read as
        # proof is simply not proof. Catch exactly the ways that read can fail:
        #   OSError              -- missing, unreadable, permission-denied, truncated file
        #   json.JSONDecodeError -- invalid JSON
        #   ValueError           -- UnicodeDecodeError (its subclass) on binary garbage
        #   AttributeError       -- valid JSON that is not an object, e.g. `[1,2,3]`
        #   TypeError            -- an object whose "weight_map" is not usable as a dict
        # A bare `except Exception` here also swallows real bugs, and the cost is a
        # silent fall-through to the sharded path followed by an unrelated and far
        # less actionable mflux error much later. Anything outside this list must
        # surface at the call site instead.
        except (OSError, json.JSONDecodeError, AttributeError, TypeError, ValueError):
            return False

    def _patched_get_components(_orig=_QWEN_ORIG_GET_COMPONENTS):
        components = _orig()
        for c in components:
            if c.name != "text_encoder":
                continue

            def _te_variant_selector(root_path, _base=c, _orig_selector=c.variant_selector):
                te_path = root_path / _base.hf_subdir
                single_file = te_path / "model.safetensors"
                index_json = te_path / "model.safetensors.index.json"
                if single_file.is_file() and (
                    not index_json.is_file() or _is_single_file_index(index_json)
                ):
                    # replace(), not a hand-built ComponentDefinition: the latter silently
                    # drops precision / skip_quantization / key_transform / weight_files.
                    return replace(_base, loading_mode="single")
                return _orig_selector(root_path) if _orig_selector else _base

            c.variant_selector = _te_variant_selector
            break
        return components

    Qwen21WeightDefinition.get_components = staticmethod(_patched_get_components)
except Exception as _e:
    # stderr, not stdout: stdout is the JSON-lines transport and the parent discards
    # anything that is not valid JSON there.
    sys.stderr.write(f"[qwen_engine] Qwen21WeightDefinition patch failed: {_e}\n")

import hardware_limits
import mlx.core as mx
from mflux.models.common.config.model_config import ModelConfig
from mflux.models.common.vae.tiling_config import TilingConfig
from mflux.models.qwen21.variants.txt2img.qwen_image_21 import QwenImage21
from mflux.models.qwen21.model.qwen21_scheduler import Qwen21TurboScheduler

MODEL = "mlx-community/Qwen-Image-2.1-mflux-q4"
QWEN_SCHEDULERS = {"linear": "linear", "euler": "flow_match_euler_discrete"}
_MAX_PROMPT_BYTES = 128 * (1 << 10)
_CACHE_LIMIT_BYTES = hardware_limits.metal_cache_limit_bytes()
_ENGINE_LOCK_HANDLE = None
# Last request's instrumentation, kept for tests and diagnostics. The response
# contract is unchanged: it is not written into the JSON result line.
_LAST_METRICS = None


def _schedule_host_values(scheduler) -> dict[str, list[float]]:
    """Return a scheduler's timesteps and sigmas as host Python floats.

    The vendored Qwen denoise loop indexes ``config.scheduler.sigmas[t]`` and
    ``config.scheduler.timesteps`` directly. Both are MLX arrays, so every
    scalar read is a lazy graph node. The wrapper cannot inject a different
    scheduler into ``generate_image`` -- that whole loop, including its single
    ``mx.eval(latents)`` per step, belongs to mflux -- so this helper exists for
    the wrapper-owned paths (diagnostics and tests) that need the schedule:
    they copy it to the host exactly once instead of touching MLX per step.

    Each series is evaluated at most once and flattened to ``list[float]``.
    Missing attributes are omitted, so a fake or partial scheduler is fine.
    """
    host: dict[str, list[float]] = {}
    for name in ("timesteps", "sigmas"):
        values = getattr(scheduler, name, None)
        if values is None:
            continue
        try:
            mx.eval(values)
        except (TypeError, ValueError):
            pass
        tolist = getattr(values, "tolist", None)
        if callable(tolist):
            flat = tolist()
        else:
            flat = list(values)
        if not isinstance(flat, (list, tuple)):
            flat = [flat]
        host[name] = [float(v) for v in flat]
    return host


def _engine_lock_path() -> Path:
    configured = os.environ.get("DIFFUSIONBEAR_QWEN_LOCK", "").strip()
    if configured:
        return Path(configured).expanduser()
    return Path(tempfile.gettempdir()) / "diffusionbear-qwen-engine.lock"


def _acquire_engine_lock(path):
    """Take an exclusive, non-blocking process lock for one Qwen engine.

    The lock is released by the OS when the process dies, so a crash cannot
    leave a stale lock behind. A second engine (another backend, a benchmark
    script, or a stray manual run) is refused instead of stacking 9-10 GB of
    weights on top of the first.
    """
    import fcntl

    lock_path = Path(path).expanduser()
    try:
        lock_path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        handle = open(lock_path, "a+b")
    except OSError as exc:
        return None, f"cannot open Qwen engine lock {lock_path}: {exc}"
    try:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        handle.close()
        return None, f"another Qwen-Image engine is already running (lock {lock_path})"
    except OSError as exc:
        handle.close()
        return None, f"cannot acquire Qwen engine lock {lock_path}: {exc}"
    try:
        handle.seek(0)
        handle.truncate()
        handle.write(str(os.getpid()).encode("ascii"))
        handle.flush()
    except OSError:
        pass
    return handle, None


def _release_engine_lock(handle):
    if handle is None:
        return
    import fcntl

    try:
        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
    except OSError:
        pass
    try:
        handle.close()
    except OSError:
        pass


def _should_evict_text_encoder(width: int, height: int, is_controlnet: bool = False) -> bool:
    """Whether this request frees the text encoder before the denoise loop.

    512x768 is the comfortable 16 GB path; keep the encoder warm there. On a
    host below 30 GB unified memory, 768x768 and up are where swap appears, so
    the resolution policy frees the ~4.8 GB encoder. On larger hosts the
    engine_memory tier table keeps the encoder resident instead
    (30-64 GB up to 1 MP, 64 GB and up at every size): a resident encoder
    removes the surgical reload every warm hit would otherwise pay, and
    ``_get_pipeline``'s reload path stays as the fallback for the tiers that
    still evict. ``DIFFUSIONBEAR_QWEN_TE_RESIDENCY`` is an OFF lever only
    ("evict"/"0" forces the legacy rule for A/B); no environment value can
    force residency below the 30 GB floor.

    ControlNet is deliberately outside the tier policy: its warm path has no
    surgical reload (``_get_controlnet_pipeline`` full-rebuilds by design), so
    its decision stays resolution-only, byte-for-byte as before the tiers.
    """
    if is_controlnet:
        return width * height >= TE_EVICT_MIN_PIXELS
    return te_residency("qwen", width, height) == "evict"


def _release_text_encoder(pipe) -> bool:
    """Drop the Qwen text encoder before denoising.

    The prompt (and negative prompt) are already encoded, so nothing reads the
    encoder during the loop. The cached pipeline is marked as incomplete; the
    next request rebuilds it instead of dereferencing a missing module.
    """
    encoder = getattr(pipe, "text_encoder", None)
    if encoder is None:
        return False
    pipe.text_encoder = None
    pipe._qwen_te_evicted = True
    del encoder
    gc.collect()
    try:
        mx.clear_cache()
    except Exception:
        pass
    return True


def _reload_text_encoder_surgical(pipe, model_path: str, quantization: int) -> bool:
    """Rebuild only the text encoder of a resident qwen21 txt2img pipeline.

    The full-cache invalidation after eviction rebuilds transformer and VAE too;
    here they stay resident and only the encoder's weights are re-read, mirroring
    the text_encoder component branch of Qwen21Initializer.load_components.
    Returns False when the pipeline shape is unsupported so the caller falls
    back to a full rebuild.
    """
    if type(pipe).__name__ != "QwenImage21":
        return False
    if getattr(pipe, "small_text_encoder", False) or getattr(pipe, "ssd_stream", False):
        return False
    try:
        from mlx.utils import tree_flatten, tree_unflatten

        from mflux.models.common.weights.loading.weight_applier import WeightApplier
        from mflux.models.common.weights.loading.weight_loader import WeightLoader
        from mflux.models.qwen21.model.qwen21_text_encoder.qwen21_text_encoder import Qwen21TextEncoder
        from mflux.models.qwen21.qwen21_initializer import Qwen21Initializer
        from mflux.models.qwen21.weights.qwen21_weight_definition import Qwen21WeightDefinition

        component = next(c for c in Qwen21WeightDefinition.get_components() if c.name == "text_encoder")
        module = Qwen21TextEncoder()
        weights = WeightLoader.load_single_local(component, Path(model_path))
        supplied = dict(tree_flatten(weights.components[component.name]))
        if component.precision is not None:
            supplied = Qwen21Initializer._widen_floats(supplied, component.precision)
            weights.components[component.name] = tree_unflatten(list(supplied.items()))
        supplied = Qwen21Initializer._normalize_text_encoder_weights(supplied, module)
        weights.components[component.name] = tree_unflatten(list(supplied.items()))
        WeightApplier.apply_and_quantize(
            weights=weights,
            models={"text_encoder": module},
            quantize_arg=quantization,
            weight_definition=Qwen21WeightDefinition,
        )
        pipe.text_encoder = module
        pipe._qwen_te_evicted = False
        return True
    except Exception as exc:
        print(f"[qwen_engine] surgical text encoder reload failed, full rebuild: {exc}", file=sys.stderr, flush=True)
        return False


def _apply_cache_limit():
    # Re-read per job: Settings > Metal memory can change while the daemon lives.
    hardware_limits.apply_metal_cache_limit()
    try:
        mx.clear_cache()
    except Exception:
        pass


def install_np_eval_guard() -> bool:
    """Evaluate MLX arrays in Python scope before numpy converts them.

    np.array() on an UNEVALUATED mlx array forces evaluation inside numpy's C
    buffer-protocol callback, where a Metal failure (e.g. OOM) escapes pybind11
    as std::terminate and kills the whole engine process instead of raising.
    mx.eval() in Python scope raises the same failure as a catchable
    RuntimeError. This installs that rule on EVERY np.array() call in engine
    scope -- the fixed call sites (vae_tiler, image_util._to_numpy) cover what
    is known; this covers what is not yet known. Same guard generator.py has
    carried since the 2026-10-02 crash, adapted: the engine's stdout is the
    JSON-lines transport, so the diagnostic goes to stderr, and installation
    is idempotent so a re-exec never stacks wrappers.
    """
    import traceback

    import numpy as np

    if getattr(np.array, "_dbx_eval_guard_installed", False):
        return False
    try:
        import mlx.core as _mx
    except Exception:
        return False
    _orig = np.array

    def _guard(obj, *args, **kwargs):
        if type(obj).__module__.split(".")[0] == "mlx":
            _mx.eval(obj)
            print(
                "[qwen_engine] mlx->numpy conversion:\n"
                + "".join(traceback.format_stack()[-8:]),
                file=sys.stderr,
                flush=True,
            )
        return _orig(obj, *args, **kwargs)

    _guard._dbx_eval_guard_installed = True
    np.array = _guard
    return True

# (model_path, quantization, is_edit, model_signature) -> (pipeline, load_time).
# The engine used to spawn one interpreter per generation, so this was rebuilt
# every single time: 2.1-2.9s of weight load measured on every Qwen job in the
# gallery history, never 0.0. The weights are a pure function of
# (model_path, quantization) - Qwen-Image 2.1 has no LoRA support at all - so a
# warm daemon can hand the same module to every subsequent request.
#
# The model signature matters: re-downloading or repairing processor/ in place
# leaves an old, broken pipeline in this dict otherwise. A warm daemon then
# keeps rendering the old texture while every file on disk is correct.
_PIPELINE_CACHE: dict = {}


def _mflux_version() -> str:
    try:
        from importlib.metadata import version

        return version("mflux")
    except Exception:
        return "unknown"


def _qwen_model_signature(model_path) -> tuple:
    """Cheap content identity for a Qwen checkout.

    Re-downloads and tokenizer repairs replace files at the same paths, so the
    path alone cannot invalidate a warm pipeline. Size + mtime_ns is enough to
    notice a replacement without hashing multi-GB shards on every request.
    """
    root = Path(model_path)
    parts: list[tuple] = []
    for rel in ("model_index.json", "scheduler/scheduler_config.json", "processor/tokenizer.json"):
        path = root / rel
        try:
            st = path.stat()
            parts.append((rel, st.st_size, st.st_mtime_ns))
        except OSError:
            parts.append((rel, None, None))
    for sub in ("text_encoder", "transformer", "vae"):
        folder = root / sub
        try:
            files = sorted(folder.glob("*.safetensors"))
        except OSError:
            continue
        for path in files:
            try:
                st = path.stat()
                parts.append((f"{sub}/{path.name}", st.st_size, st.st_mtime_ns))
            except OSError:
                continue
    return tuple(parts)


def _resolve_compute_precision(value: str | None):
    if value is None:
        return None, "default"
    if str(value).strip().lower() == "float16":
        return mx.float16, "float16"
    return None, "default"


def _resolve_qwen_step_cache_ratio(steps: int, is_edit: bool, is_controlnet: bool) -> float | None:
    """Enable StepCache residual forecasting on long non-turbo Qwen 2.1 runs (>= 16 steps).

    8-step runs skip 0 steps under 0.25 (+4% overhead), whereas 25-40 step runs save
    31.6-34.4% wall time at SSIM >= 0.981.
    """
    if is_edit or is_controlnet or int(steps) < 16:
        return None
    return 0.25


_NATIVE_EDIT_PROBE_CACHE: dict[str, bool] = {}


def _qwen21_supports_native_edit(model_path) -> bool:
    """Return True when a Qwen-Image 2.1 snapshot includes VLM vision weights."""
    key = str(model_path)
    cached = _NATIVE_EDIT_PROBE_CACHE.get(key)
    if cached is not None:
        return cached
    result = False
    try:
        te_dir = Path(model_path) / "text_encoder"
        cfg_path = te_dir / "config.json"
        if cfg_path.is_file():
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            if isinstance(cfg, dict) and "vision_config" in cfg:
                idx_files = sorted(te_dir.glob("*.index.json"))
                keys = []
                if idx_files:
                    wm = json.loads(idx_files[0].read_text(encoding="utf-8")).get("weight_map") or {}
                    keys = list(wm.keys())
                else:
                    st_files = sorted(te_dir.glob("*.safetensors"))
                    if st_files:
                        from safetensors import safe_open

                        with safe_open(str(st_files[0]), framework="numpy") as f:
                            keys = list(f.keys())
                result = any("visual" in k or "vision" in k for k in keys)
    except Exception:
        result = False
    _NATIVE_EDIT_PROBE_CACHE[key] = result
    return result


def _get_pipeline(
    model_path,
    quantization,
    is_edit=False,
    phase_cb=False,
    compute_precision=None,
    ssd_stream: bool = False,
    use_qwen21_edit: bool = False,
):
    precision_dtype, precision_label = _resolve_compute_precision(compute_precision)
    use_ssd_stream = bool(ssd_stream) and not bool(is_edit) and not bool(use_qwen21_edit)
    model_signature = _qwen_model_signature(model_path)
    key = (
        str(model_path),
        int(quantization),
        bool(is_edit),
        bool(use_qwen21_edit),
        model_signature,
        "default" if is_edit else precision_label,
        bool(use_ssd_stream),
    )
    _apply_cache_limit()
    hit = _PIPELINE_CACHE.get(key)
    if hit is not None:
        if getattr(hit[0], "_qwen_te_evicted", False):
            t_reload = time.time()
            if _reload_text_encoder_surgical(hit[0], str(model_path), int(quantization)):
                return hit[0], round(time.time() - t_reload, 2)
            _PIPELINE_CACHE.clear()
            hit = None
            try:
                mx.clear_cache()
            except Exception:
                pass
        else:
            return hit[0], 0.0

    # A miss after a redownload/repair must release the old weights BEFORE the
    # new pipeline allocates. Building first would hold two ~9GB Qwen packs at
    # once and OOM the 16GB machine, turning a repair into a crash.
    if _PIPELINE_CACHE:
        _PIPELINE_CACHE.clear()
        gc.collect()
        try:
            mx.clear_cache()
        except Exception:
            pass

    if phase_cb:
        label = (
            "Qwen-Image Edit"
            if is_edit
            else ("Qwen-Image-2.1 Edit (KV Cache)" if use_qwen21_edit else "Qwen-Image-2.1")
        )
        emit({"phase": "loading_model", "detail": f"Loading {label} 4-bit pipeline into unified memory..."})

    t0 = time.time()
    try:
        import generator
        generator._ensure_qwen_model_complete(
            model_path, "qwen-image-edit" if is_edit else None
        )
    except Exception:
        pass
    try:
        if is_edit:
            from mflux.models.qwen.variants.edit.qwen_image_edit import QwenImageEdit
            pipe = QwenImageEdit(quantize=quantization, model_path=str(model_path))
        elif use_qwen21_edit:
            from mflux.models.qwen21.variants.edit.qwen_image_21_edit import QwenImage21Edit

            kwargs = {"compute_precision": precision_dtype} if precision_dtype is not None else {}
            pipe = QwenImage21Edit(
                quantize=quantization,
                model_path=str(model_path),
                **kwargs,
            )
        else:
            kwargs = {"compute_precision": precision_dtype} if precision_dtype is not None else {}
            if use_ssd_stream:
                kwargs["ssd_stream"] = True
            pipe = QwenImage21(
                quantize=None if use_ssd_stream else quantization,
                model_path=str(model_path),
                **kwargs,
            )
    except Exception as exc:
        # Name the model, the resolved path, and what is actually on disk. mflux's own
        # failure ("'NoneType' object has no attribute 'download_url'") says none of that,
        # which is why this cost a whole debugging session once already.
        te_dir = Path(model_path) / "text_encoder"
        try:
            present = ", ".join(sorted(p.name for p in te_dir.iterdir())) or "<empty>"
        except OSError:
            present = "<text_encoder/ unreadable>"
        tag = "Qwen-Image Edit" if is_edit else "Qwen-Image 2.1"
        raise RuntimeError(
            f"{tag} weight load failed: {type(exc).__name__}: {exc} | "
            f"model_path={model_path} quantize={quantization} | "
            f"text_encoder/ contains: {present}"
        ) from exc
    if hasattr(pipe, "prompt_cache"):
        inner = pipe.prompt_cache
        if not isinstance(inner, _BoundedPromptCache):
            inner = _BoundedPromptCache(inner)
        # The memory layer bounds one request's worth of embeddings; the disk
        # layer carries the same values across engine processes. Assigned here,
        # after the pipeline is built, so a warm pipeline keeps its wrapper.
        pipe.prompt_cache = _DiskBoundedPromptCache(inner)
        pipe._qwen_prompt_fingerprint = {
            "path": str(model_path),
            "quantization": int(quantization),
            "is_edit": bool(is_edit),
            "files": model_signature,
            # embeddings are vendor-version-specific (mflux 0.20 -> 0.23 changed the
            # Qwen TE path and stale cached embeddings produced garbage images)
            "mflux_version": _mflux_version(),
        }
    _apply_cache_limit()
    load_time = round(time.time() - t0, 2)
    _PIPELINE_CACHE.clear()
    _PIPELINE_CACHE[key] = (pipe, load_time)
    return pipe, load_time


def _get_controlnet_pipeline(
    model_path,
    quantization,
    allow_downloads: bool = False,
    phase_cb=False,
    compute_precision=None,
):
    """Qwen-Image-2.1-Turbo + the Fun ControlNet-Union branch (mflux 0.24).

    Same components as the txt2img turbo pack plus controlnet/ beside the
    checkpoint; the branch is pre-quantized q4 and must match the base's bits.
    Cached under its own key so a plain turbo request never evicts it silently.
    """
    precision_dtype, precision_label = _resolve_compute_precision(compute_precision)
    model_signature = _qwen_model_signature(model_path)
    key = (
        str(model_path),
        int(quantization),
        "controlnet",
        model_signature,
        precision_label,
    )
    hit = _PIPELINE_CACHE.get(key)
    if hit is not None:
        if getattr(hit[0], "_qwen_te_evicted", False):
            _PIPELINE_CACHE.clear()
            hit = None
            try:
                mx.clear_cache()
            except Exception:
                pass
        else:
            return hit[0], 0.0

    # Same as _get_pipeline: release the old weights BEFORE the new pipeline
    # allocates, or a switch between turbo and turbo+controlnet holds two
    # ~10 GB packs at once and OOMs the 16 GB machine.
    if _PIPELINE_CACHE:
        _PIPELINE_CACHE.clear()
        gc.collect()
        try:
            mx.clear_cache()
        except Exception:
            pass

    if phase_cb:
        emit({
            "phase": "loading_model",
            "detail": "Loading Qwen-Image-2.1 Turbo + ControlNet-Union branch (q4) into unified memory...",
        })

    t0 = time.time()
    try:
        import generator
        generator._ensure_qwen_model_complete(
            model_path, "qwen-image-2.1-turbo", allow_downloads=allow_downloads
        )
        generator._ensure_qwen_controlnet_branch(
            model_path,
            allow_downloads=allow_downloads,
            phase_cb=(lambda ph, d: emit({"phase": ph, "detail": d})) if phase_cb else None,
        )
    except Exception as exc:
        raise RuntimeError(
            f"Qwen-Image-2.1-Turbo ControlNet setup failed: {type(exc).__name__}: {exc} | model_path={model_path}"
        ) from exc
    try:
        from mflux.models.common.config.model_config import ModelConfig
        from mflux.models.qwen21.variants.controlnet.qwen_image_21_controlnet import QwenImage21Controlnet

        cn_kwargs = {"compute_precision": precision_dtype} if precision_dtype is not None else {}
        pipe = QwenImage21Controlnet(
            quantize=quantization,
            model_path=str(model_path),
            model_config=ModelConfig.qwen_image_21_turbo_controlnet_union(),
            lora_paths=None,
            lora_scales=None,
            bake_lora=False,  # LoRAs are applied post-hoc by _apply_qwen_loras
            **cn_kwargs,
        )
    except Exception as exc:
        te_dir = Path(model_path) / "text_encoder"
        try:
            present = ", ".join(sorted(p.name for p in te_dir.iterdir())) or "<empty>"
        except OSError:
            present = "<text_encoder/ unreadable>"
        cn_dir = Path(model_path) / "controlnet"
        try:
            cn_present = ", ".join(sorted(p.name for p in cn_dir.iterdir())) or "<empty>"
        except OSError:
            cn_present = "<controlnet/ unreadable>"
        raise RuntimeError(
            f"Qwen-Image-2.1-Turbo ControlNet weight load failed: {type(exc).__name__}: {exc} | "
            f"model_path={model_path} quantize={quantization} | "
            f"text_encoder/ contains: {present} | controlnet/ contains: {cn_present}"
        ) from exc
    if hasattr(pipe, "prompt_cache"):
        inner = pipe.prompt_cache
        if not isinstance(inner, _BoundedPromptCache):
            inner = _BoundedPromptCache(inner)
        pipe.prompt_cache = _DiskBoundedPromptCache(inner)
        pipe._qwen_prompt_fingerprint = {
            "path": str(model_path),
            "quantization": int(quantization),
            "is_edit": False,
            "controlnet": True,
            "files": model_signature,
            "mflux_version": _mflux_version(),
        }
    _apply_cache_limit()
    load_time = round(time.time() - t0, 2)
    _PIPELINE_CACHE.clear()
    _PIPELINE_CACHE[key] = (pipe, load_time)
    return pipe, load_time


def _qwen_model_config_for_request(
    model_id: str,
    *,
    is_edit: bool = False,
    is_controlnet: bool = False,
    dmd2: bool = False,
):
    """Select the checkpoint identity mflux uses for guards and sigma scheduling."""
    if is_controlnet:
        return ModelConfig.qwen_image_21_turbo_controlnet_union()
    if model_id == "qwen-image-2.1-turbo":
        # This must win over the base DMD2 branch: Turbo is a different distilled
        # checkpoint with no CFG and its own fixed sigma nodes.
        return ModelConfig.qwen_image_21_turbo()
    if dmd2:
        base_cfg = ModelConfig.qwen_image_edit() if is_edit else ModelConfig.qwen_image_21()
        cfg = copy.copy(base_cfg)
        cfg.requires_sigma_shift = False
        return cfg
    return ModelConfig.qwen_image_edit() if is_edit else ModelConfig.qwen_image_21()


def _serve() -> int:
    """Read one JSON request per stdin line, write one JSON result per stdout line.

    Mirrors mlx_sdxl_engine's --serve mode and the parent's existing JSON-lines
    plumbing (_start_json_reader / _read_engine_message), so the parent can hold
    the process open between generations instead of paying a fresh interpreter
    plus a fresh weight load for each one.
    """
    def _handle_signal(signum, frame):
        raise KeyboardInterrupt

    for signum in (signal.SIGINT, signal.SIGTERM):
        try:
            signal.signal(signum, _handle_signal)
        except (ValueError, OSError):
            pass

    # Same orphan rule as mlx_sdxl_engine: only armed with --parent-pid, which the
    # backend always passes; hand-launched engines are unaffected.
    try:
        from engine_watchdog import arm_orphan_exit, parent_pid_from_argv

        _expected_parent = parent_pid_from_argv(sys.argv[1:])
    except Exception:
        _expected_parent = None
    if _expected_parent is not None:
        arm_orphan_exit(_expected_parent)

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except Exception as e:
            emit({"error": f"bad request: {e}"})
            continue
        if not isinstance(req, dict) or req.get("shutdown"):
            break
        try:
            _run(req, keep_alive=True)
        except KeyboardInterrupt:
            break
        except Exception as e:
            emit({"error": f"{type(e).__name__}: {e}"})
        gc.collect()
    _PIPELINE_CACHE.clear()
    try:
        mx.clear_cache()
    except Exception:
        pass
    return 0


def _wired_budget(requested=None):
    if requested is not None:
        try:
            return max(0, int(requested))
        except (TypeError, ValueError):
            pass
    try:
        d = mx.device_info()
        cap = d.get("max_recommended_working_set_size") or d.get("recommended_max_working_set_size") or 0
        mem = d.get("memory_size", 0)
        if mem > 0:
            budget = min(int(mem * 0.68), 9 * (1 << 30))
            if cap > 0:
                budget = min(budget, cap)
            return budget
    except Exception:
        pass
    return 9 * (1 << 30)


def emit(obj):
    sys.stdout.write(json.dumps(obj) + "\n")
    sys.stdout.flush()


def _dump_env_if_requested():
    path = os.environ.get("QWEN_ENGINE_DUMP_ENV")
    if not path:
        return
    try:
        with open(path, "w") as f:
            f.write(json.dumps({k: str(v) for k, v in sorted(os.environ.items())}, indent=1))
    except Exception:
        pass


def _fingerprint(name, arr):
    try:
        import numpy as np
        mx.eval(arr)
        dt = None
        if getattr(arr, "dtype", None) is not None:
            dt = str(arr.dtype)
        if dt and dt.endswith("16"):
            arr = arr.astype(mx.float32)
        a = np.asarray(arr).reshape(-1)
        emit({"diag": name, "shape": list(getattr(arr, "shape", [])),
              "mean": float(a.mean()), "std": float(a.std()),
              "l1": float(np.abs(a).mean()),
              "min": float(a.min()), "max": float(a.max()),
              "first12": [float(x) for x in a[:12]]})
    except Exception as e:
        emit({"diag": name, "error": str(e)})


def _run_diagnostics(pipe, prompt, seed, height, width, steps, scheduler, eff_guidance):
    """QWEN_ENGINE_DIAG probe: fingerprint every intermediate the pipeline builds.

    Opt-in, and deliberately scoped so its tensors die with this call rather than
    staying resident across the render that follows.
    """
    from mflux.models.common.config.config import Config as _Config
    from mflux.models.common.config import ModelConfig as _MC
    from mflux.models.qwen21.latent_creator.qwen21_latent_creator import Qwen21LatentCreator as _LC
    from mflux.models.qwen21.model.qwen21_text_encoder.qwen21_prompt_encoder import Qwen21PromptEncoder as _PE

    te = pipe.text_encoder
    tok = pipe.tokenizers["qwen21"]
    ids = mx.array(tok.tokenize(prompt).input_ids).reshape(1, -1)
    tok_emb = te.embed_tokens(ids.astype(mx.int32))
    mx.eval(tok_emb)
    _fingerprint("tok_emb_for_tokens", tok_emb)

    lat = _LC.create_noise(seed, height, width).astype(_MC.precision)
    mx.eval(lat)
    _fingerprint("noise", lat)

    emb, msk = _PE.encode_prompt(
        prompt=prompt,
        prompt_cache=pipe.prompt_cache,
        tokenizer=tok,
        text_encoder=te,
    )
    mx.eval(emb, msk)
    _fingerprint("text_embeds", emb)
    _fingerprint("text_mask", msk.astype(mx.float32))

    cfg = _Config(
        width=width, height=height, guidance=eff_guidance,
        scheduler=scheduler, image_path=None, image_strength=None,
        model_config=pipe.model_config, num_inference_steps=steps,
    )
    emit({"diag": "schedule", **_schedule_host_values(cfg.scheduler)})
    t0 = next(iter(cfg.time_steps))
    out = pipe.transformer(
        t=t0, config=cfg,
        hidden_states=cfg.scheduler.scale_model_input(lat, t0),
        encoder_hidden_states=emb, encoder_hidden_states_mask=msk,
    )
    mx.eval(out)
    _fingerprint("transformer_first_step_out", out)
    del out, emb, msk, lat, tok_emb, ids
    mx.clear_cache()


def _value_bytes(value) -> int:
    nbytes = getattr(value, "nbytes", None)
    if isinstance(nbytes, int):
        return nbytes
    if isinstance(value, dict):
        return sum(_value_bytes(v) for v in value.values())
    if isinstance(value, (list, tuple)):
        return sum(_value_bytes(v) for v in value)
    return 0


class _BoundedPromptCache(dict):
    def __init__(self, initial=None):
        super().__init__(initial or {})
        self._trim()

    def __setitem__(self, key, value):
        super().__setitem__(key, value)
        self._trim()

    def _trim(self):
        total = sum(_value_bytes(v) for v in self.values())
        while self and (len(self) > 8 or total > 128 * (1 << 20)):
            key = next(iter(self))
            total -= _value_bytes(self.pop(key))


def _prompt_value_to_numpy(value):
    """Encode an MLX prompt-cache value as a safetensors-friendly dict.

    numpy has no bfloat16 buffer format, and the Qwen text encoder runs in
    bf16. Storing raw bytes plus a dtype/shape description in a small JSON
    tensor keeps the exact dtype (and avoids a lossy float32 round trip) while
    still going through the shared numpy safetensors store.
    """
    if isinstance(value, mx.array):
        arrays = [value]
        kind = "array"
    elif isinstance(value, (tuple, list)):
        arrays = list(value)
        kind = "tuple" if isinstance(value, tuple) else "list"
    else:
        return None
    if not arrays or not all(isinstance(item, mx.array) for item in arrays):
        return None
    import numpy as np

    payload = {}
    meta = {"kind": kind, "items": []}
    for index, array in enumerate(arrays):
        mx.eval(array)
        raw = mx.contiguous(array).view(mx.uint8)
        mx.eval(raw)
        payload[f"item{index}"] = np.ascontiguousarray(np.asarray(raw))
        meta["items"].append(
            {"dtype": str(array.dtype), "shape": [int(n) for n in array.shape]}
        )
    payload["meta"] = np.frombuffer(
        json.dumps(meta, separators=(",", ":")).encode("utf-8"), dtype=np.uint8
    )
    return payload


def _prompt_value_from_numpy(data):
    """Rebuild the cached MLX value; ``None`` for anything unreadable."""
    import numpy as np

    try:
        meta = json.loads(
            np.asarray(data["meta"], dtype=np.uint8).tobytes().decode("utf-8")
        )
        items = []
        for index, info in enumerate(meta["items"]):
            dtype = getattr(mx, str(info["dtype"]).rsplit(".", 1)[-1])
            raw = np.asarray(data[f"item{index}"], dtype=np.uint8)
            shape = tuple(int(n) for n in info["shape"])
            items.append(mx.array(raw).view(dtype).reshape(shape))
        kind = meta.get("kind")
        if kind == "array":
            return items[0]
        if kind == "tuple":
            return tuple(items)
        return items
    except Exception:
        return None


def _reference_signature(paths) -> list:
    """Content identity of the reference images, independent of the prompt."""
    signature = []
    for path in paths or []:
        path = Path(path)
        try:
            stat = path.stat()
            digest = hashlib.sha256()
            with open(path, "rb") as handle:
                for chunk in iter(lambda: handle.read(1 << 20), b""):
                    digest.update(chunk)
            signature.append([str(path), int(stat.st_size), digest.hexdigest()])
        except OSError:
            signature.append([str(path), None, None])
    return signature


class _DiskBoundedPromptCache:
    """Dict-like prompt cache that survives the engine process.

    mflux only uses membership, indexing and assignment on ``prompt_cache``.
    The in-memory ``_BoundedPromptCache`` stays in front for the current
    request; misses fall through to the shared safetensors store. The disk key
    hashes model path/fingerprint, prompt, reference-image signature and
    LoRA/DMD identity; the prompt text is a hash preimage only and never a
    filename. Only text-encoder embeddings/masks are stored -- never latents.

    Every failure path degrades to a memory-only cache: a corrupt file, a
    disabled cache or a read-only store must never break generation.
    """

    engine = "qwen21"

    def __init__(self, initial=None, store=None):
        self._inner = (
            initial
            if isinstance(initial, _BoundedPromptCache)
            else _BoundedPromptCache(initial)
        )
        self._store = store if store is not None else PromptEmbeddingCache()
        self._model_fingerprint = None
        self._reference = []
        self._lora = []
        self._dmd2 = False
        self._context_tag = self._tag()

    def _tag(self) -> str:
        try:
            return json.dumps(
                [self._model_fingerprint, self._reference, self._lora, self._dmd2],
                sort_keys=True,
                default=str,
            )
        except Exception:
            return repr(
                (self._model_fingerprint, self._reference, self._lora, self._dmd2)
            )

    def update_context(
        self,
        model_fingerprint=None,
        reference=None,
        lora=None,
        dmd2=None,
    ) -> None:
        """Set the per-request cache identity; drop memory when it changes."""
        if model_fingerprint is not None:
            self._model_fingerprint = model_fingerprint
        if reference is not None:
            self._reference = reference
        if lora is not None:
            self._lora = lora
        if dmd2 is not None:
            self._dmd2 = bool(dmd2)
        tag = self._tag()
        if tag != self._context_tag:
            self._context_tag = tag
            self._inner.clear()

    def _disk_key(self, prompt):
        try:
            return PromptEmbeddingCache.key(
                self.engine,
                self._model_fingerprint,
                prompt,
                clip_skip=0,
                extra={
                    "reference": self._reference,
                    "lora": self._lora,
                    "dmd2": self._dmd2,
                },
            )
        except Exception:
            return None

    def _load(self, prompt):
        key = self._disk_key(prompt)
        if key is None:
            return None
        try:
            data = self._store.get(key)
        except Exception:
            return None
        if not data:
            return None
        value = _prompt_value_from_numpy(data)
        if value is None:
            return None
        try:
            self._inner[prompt] = value
        except Exception:
            return None
        return value

    def __contains__(self, prompt):
        if dict.__contains__(self._inner, prompt):
            return True
        return self._load(prompt) is not None

    def __getitem__(self, prompt):
        try:
            return self._inner[prompt]
        except KeyError:
            value = self._load(prompt)
            if value is None:
                raise KeyError(prompt) from None
            return value

    def __setitem__(self, prompt, value):
        self._inner[prompt] = value
        key = self._disk_key(prompt)
        if key is None:
            return
        try:
            payload = _prompt_value_to_numpy(value)
        except Exception:
            return
        if payload is not None:
            try:
                self._store.put(key, payload)
            except Exception:
                return

    def __delitem__(self, prompt):
        del self._inner[prompt]

    def __iter__(self):
        return iter(self._inner)

    def __len__(self):
        return len(self._inner)

    def get(self, prompt, default=None):
        try:
            return self[prompt]
        except Exception:
            return default

    def pop(self, prompt, *args):
        return self._inner.pop(prompt, *args)

    def setdefault(self, prompt, default=None):
        if prompt not in self:
            self[prompt] = default
            return default
        return self[prompt]

    def update(self, other=(), **kwargs):
        for key, value in dict(other, **kwargs).items():
            self[key] = value

    def keys(self):
        return self._inner.keys()

    def values(self):
        return self._inner.values()

    def items(self):
        return self._inner.items()

    def clear(self):
        # Memory only: the disk layer is the whole point of this wrapper, and
        # the sanitizer calls clear() after every request.
        self._inner.clear()


class _StepCB:
    """Callback adapter for mflux's denoise loop.

    The loop itself -- ``scale_model_input``, the transformer call, the
    scheduler step and the single ``mx.eval(latents)`` after every step -- lives
    in the vendored ``QwenImage21.generate_image`` / ``QwenImageEdit``. The
    wrapper owns none of it, so ``call_in_loop`` must add no scalar read
    (``.item()``, ``float(mx.array)``) and no eval: doing so would add a second
    host/device synchronization to every step. The timestamps recorded here
    only split the vendor pipeline into conditioning, denoise and decode for
    ``EngineMetrics``.
    """

    def __init__(self, phase_cb=None, pipe=None, release_text_encoder=False):
        self._phase_cb = phase_cb
        self._pipe = pipe
        self._release_text_encoder = release_text_encoder
        self.loop_started_at = None
        self.loop_ended_at = None

    def call_before_loop(self, **kwargs):
        if self._release_text_encoder and self._pipe is not None:
            _release_text_encoder(self._pipe)
        try:
            mx.clear_cache()
        except Exception:
            pass
        self.loop_started_at = time.perf_counter()
        if self._phase_cb:
            self._phase_cb("compiling", "Compiling Metal graph & encoding prompt...")

    def call_in_loop(self, t, **kwargs):
        emit({"progress": {"step": t + 1}})
        if self._phase_cb:
            self._phase_cb("generating", f"Denoising step {t + 1}...")

    def call_after_loop(self, latents=None, **kwargs):
        if latents is not None:
            try:
                mx.eval(latents)
            except Exception:
                pass
        gc.collect()
        try:
            mx.clear_cache()
        except Exception:
            pass
        self.loop_ended_at = time.perf_counter()
        if self._phase_cb:
            self._phase_cb("saving", "Decoding VAE latents & saving image...")


def _add_phase(metrics, name: str, seconds: float) -> None:
    metrics.phases[name] = metrics.phases.get(name, 0.0) + max(0.0, seconds)


def main() -> int:
    global _ENGINE_LOCK_HANDLE
    _dump_env_if_requested()
    install_np_eval_guard()
    lock, lock_error = _acquire_engine_lock(_engine_lock_path())
    if lock_error:
        emit({"error": lock_error})
        sys.stderr.write(f"[qwen_engine] {lock_error}\n")
        return 3
    _ENGINE_LOCK_HANDLE = lock
    try:
        if "--serve" in sys.argv[1:]:
            return _serve()
        try:
            raw = sys.argv[1]
            if raw.lstrip().startswith("{"):
                req = json.loads(raw)
            else:
                req = json.loads(Path(raw).read_text())
        except Exception as e:
            emit({"error": f"bad request: {e}"})
            return 2
        return _run(req)
    finally:
        _release_engine_lock(lock)
        _ENGINE_LOCK_HANDLE = None


def _is_dmd2_lora_entry(item: dict) -> bool:
    if not isinstance(item, dict):
        return False
    haystack = f"{item.get('name') or ''} {item.get('path') or ''}".lower()
    return "dmd2" in haystack or "2step" in haystack or "2-step" in haystack or "2_step" in haystack


def _unwrap_lora_linear(mod):
    while True:
        if hasattr(mod, "linear"):
            mod = mod.linear
        elif hasattr(mod, "loras") and getattr(mod, "loras"):
            mod = mod.loras[0].linear
        else:
            break
    return mod


def _iter_qwen_lora_slots(transformer):
    blocks = getattr(transformer, "transformer_blocks", None) or []
    for block in blocks:
        attn = getattr(block, "attn", None)
        if attn is not None:
            for attr in ("to_q", "to_k", "to_v"):
                if hasattr(attn, attr):
                    yield attn, attr, None
            to_out = getattr(attn, "to_out", None)
            if isinstance(to_out, list) and to_out:
                yield to_out, None, 0
        img_mlp = getattr(block, "img_mlp", None)
        if img_mlp is not None:
            for attr in ("proj", "out", "gate_layer"):
                if hasattr(img_mlp, attr):
                    yield img_mlp, attr, None


def _strip_qwen_loras(transformer) -> None:
    for holder, attr, idx in _iter_qwen_lora_slots(transformer):
        cur = holder[idx] if idx is not None else getattr(holder, attr)
        base = _unwrap_lora_linear(cur)
        if base is not cur:
            if idx is not None:
                holder[idx] = base
            else:
                setattr(holder, attr, base)


def _cast_qwen_lora_weights(transformer, dtype) -> None:
    for holder, attr, idx in _iter_qwen_lora_slots(transformer):
        cur = holder[idx] if idx is not None else getattr(holder, attr)
        candidates = [cur]
        if hasattr(cur, "loras") and getattr(cur, "loras"):
            candidates.extend(cur.loras)
        for mod in candidates:
            for w_attr in ("lora_A", "lora_B"):
                layer = getattr(mod, w_attr, None)
                if layer is not None and hasattr(layer, "weight") and layer.weight.dtype != dtype:
                    layer.weight = layer.weight.astype(dtype)


def _apply_qwen_loras(pipe, raw_loras: list, phase_cb=None) -> list[dict]:
    normalized: list[dict] = []
    for item in raw_loras or []:
        if not isinstance(item, dict):
            raise ValueError("invalid Qwen LoRA entry: expected an object")
        p_str = str(item.get("path") or "").strip()
        if not p_str:
            raise ValueError("invalid Qwen LoRA entry: missing path")
        p = Path(p_str).expanduser()
        if not p.is_file():
            raise FileNotFoundError(f"Qwen LoRA file not found: {p}")
        scale = float(item.get("scale", 1.0))
        if not math.isfinite(scale):
            raise ValueError("LoRA scale must be finite")
        entry = {"path": str(p), "scale": scale}
        if item.get("name"):
            entry["name"] = str(item["name"])
        normalized.append(entry)

    lora_sig = tuple((it["path"], round(float(it["scale"]), 4)) for it in normalized)
    if getattr(pipe, "_applied_lora_sig", ()) == lora_sig:
        return normalized

    _strip_qwen_loras(pipe.transformer)
    if normalized:
        if phase_cb is not None:
            phase_cb("loading_lora", Path(normalized[0]["path"]).name)
        from mflux.models.common.lora.mapping.lora_loader import LoRALoader
        from lora_compat import _load_qwen_mapping

        with contextlib.redirect_stdout(sys.stderr):
            LoRALoader.load_and_apply_lora(
                lora_mapping=_load_qwen_mapping().get_mapping(),
                transformer=pipe.transformer,
                lora_paths=[it["path"] for it in normalized],
                lora_scales=[it["scale"] for it in normalized],
                role="target",
                bake_lora=False,
            )
        _cast_qwen_lora_weights(pipe.transformer, ModelConfig.precision)
        mx.eval(pipe.transformer.parameters())

    if hasattr(pipe.transformer, "_step_fn"):
        pipe.transformer._step_fn = None
    pipe._applied_lora_sig = lora_sig
    return normalized


def _reset_per_request_hooks(pipe, is_edit: bool = False) -> None:
    """Reset per-request hooks in warm-daemon mode while keeping LoRAs, compiled VAE, and prompt cache."""
    if pipe is None:
        return
    try:
        pipe.tiling_config = None
    except Exception:
        pass
    try:
        # A ControlNet pipeline keeps the turbo-controlnet config when warm;
        # resetting it to the plain 2.1 config would break the next controlnet run.
        if getattr(pipe, "controlnet", None) is not None:
            pipe.model_config = ModelConfig.qwen_image_21_turbo_controlnet_union()
        else:
            pipe.model_config = (
                ModelConfig.qwen_image_edit() if is_edit else ModelConfig.qwen_image_21()
            )
    except Exception:
        pass
    try:
        pipe.callbacks.in_loop = []
        pipe.callbacks.before_loop = []
        pipe.callbacks.after_loop = []
    except Exception:
        pass


def _sanitize_pipeline_state(pipe, is_edit: bool = False) -> None:
    """Remove every per-request mutation before the next warm-daemon request.

    A cached pipeline is only safe when request state cannot leak. The old
    fast-VAE branch compiled ``vae.decoder`` in place, LoRAs stayed attached,
    prompt embeddings stayed cached and tiling/callbacks stayed configured.
    Each is reset here; a failed request is sanitized too, because the parent
    only kills the daemon after this function returns.
    """
    if pipe is None:
        return
    try:
        raw_decoder = getattr(pipe, "_qwen_raw_decoder", None)
        if raw_decoder is not None:
            pipe.vae.decoder = raw_decoder
    except Exception:
        pass
    try:
        pipe.tiling_config = None
    except Exception:
        pass
    try:
        if getattr(pipe, "controlnet", None) is not None:
            pipe.model_config = ModelConfig.qwen_image_21_turbo_controlnet_union()
        else:
            pipe.model_config = (
                ModelConfig.qwen_image_edit() if is_edit else ModelConfig.qwen_image_21()
            )
    except Exception:
        pass
    try:
        _strip_qwen_loras(pipe.transformer)
    except Exception:
        pass
    try:
        pipe._applied_lora_sig = ()
    except Exception:
        pass
    try:
        pipe.prompt_cache.clear()
    except Exception:
        pass
    try:
        pipe.callbacks.in_loop = []
        pipe.callbacks.before_loop = []
        pipe.callbacks.after_loop = []
    except Exception:
        pass


def _make_rgba_vae_decode(pipe):
    """Build an RGBA-preserving ``vae.decode`` replacement for Qwen-Image 2.1.

    Mirrors mflux's ``Qwen21VAE.decode`` but keeps channel 4 (alpha) instead of
    the stock ``[:, :3]`` slice. The 1x1 ``post_quant_conv`` MUST go through
    ``VAEOperations.conv(..., text_mode=True)`` — that helper transposes
    NCHW -> NHWC around the conv and back. Calling ``post_quant_conv``
    directly on the NCHW latent tile crashes in the tiled decoder with
    ``[conv] input (1,64,32,32) vs weight (64,1,1,64)`` (reproduced 2026-11-19
    on every transparent Qwen run, any resolution).
    """
    from mflux.models.qwen21.model.qwen21_vae.blocks import VAEOperations

    vae = pipe.vae

    def _decode_rgba(latents):
        if latents.shape[-3] == 1 and latents.ndim == 5:
            latents = latents[:, :, 0, :, :]
        latents_mean = mx.array(vae.LATENTS_MEAN).reshape(1, vae.latent_channels, 1, 1)
        latents_std = mx.array(vae.LATENTS_STD).reshape(1, vae.latent_channels, 1, 1)
        latents = latents * latents_std + latents_mean
        latents = VAEOperations.conv(vae.post_quant_conv, latents, True)
        return vae.decoder(latents)

    return _decode_rgba


def _run(req: dict, keep_alive: bool = False) -> int:
    hardware_limits.apply_metal_cache_limit()
    global _LAST_METRICS
    succeeded = False
    try:
        prompt = str(req.get("prompt") or "")
        if not prompt.strip():
            raise ValueError("prompt is required")
        if len(prompt.encode("utf-8")) > _MAX_PROMPT_BYTES:
            raise ValueError("prompt exceeds the 128 KiB limit")
        if not req.get("dest"):
            raise ValueError("dest is required")
        width = int(req["width"])
        height = int(req["height"])
        steps = int(req["steps"])
        if width < 128 or height < 128 or width > 2048 or height > 2048 or width % 16 or height % 16:
            raise ValueError("Qwen width and height must be multiples of 16 within 128-2048")
        # Pixel ceiling removed 2026-10-23: 1024x1024 completed in 1446s at 25 steps
        # on the 16GB M1 (tiled VAE decode), no OOM.
        if steps < 1 or steps > 50:
            raise ValueError("Qwen-Image 2.1 steps must be between 1 and 50 on this machine")
        raw_loras = req.get("loras") or []
        if not isinstance(raw_loras, list):
            raise ValueError("loras must be a list")
        dmd2 = bool(req.get("dmd2")) or any(_is_dmd2_lora_entry(it) for it in raw_loras)
        model_id = str(req.get("model_id") or "")
        is_turbo = model_id == "qwen-image-2.1-turbo"
        negative = str(req.get("negative_prompt") or "")
        if len(negative.encode("utf-8")) > _MAX_PROMPT_BYTES:
            raise ValueError("negative prompt exceeds the 128 KiB limit")
        guidance = req.get("guidance")
        eff_guidance = 1.0 if guidance is None else float(guidance)
        if not math.isfinite(eff_guidance) or eff_guidance < 0:
            raise ValueError("guidance must be a finite non-negative number")
        if negative and eff_guidance <= 1.0 and not is_turbo and not (dmd2 and steps <= 2):
            eff_guidance = 3.0
        sampler_label = str(req.get("sampler") or "linear").lower()
        if dmd2 and steps <= 2:
            sampler_label = "linear"
        if sampler_label not in QWEN_SCHEDULERS:
            raise ValueError(f"unsupported Qwen sampler: {sampler_label}")
        scheduler = QWEN_SCHEDULERS[sampler_label]
        seed = req.get("seed")
        if seed is None:
            seed = int(time.time())
        is_edit = (
            bool(req.get("is_edit"))
            or model_id == "qwen-image-edit"
            or ("edit" in model_id.lower() and "qwen-image-2.1" not in model_id.lower())
        )
        refs = [Path(p) for p in (req.get("ref_paths") or []) if p]
        if is_edit:
            if not refs:
                raise ValueError("Qwen-Image Edit requires at least one reference image (up to 3)")
            if len(refs) > 3:
                raise ValueError("Qwen-Image Edit accepts at most three reference images")
            image_strength = None
        else:
            max_refs = 3 if _qwen21_supports_native_edit(req.get("model_path") or MODEL) else 1
            if len(refs) > max_refs:
                limit_word = "one reference image" if max_refs == 1 else f"{max_refs} reference images"
                raise ValueError(f"Qwen-Image 2.1 accepts at most {limit_word}")
            image_strength = req.get("image_strength")
            if image_strength is not None and not 0.0 < float(image_strength) <= 1.0:
                raise ValueError("image_strength must be in the interval (0, 1]")
            if refs and image_strength is None:
                image_strength = 0.6
            elif image_strength is not None:
                image_strength = float(image_strength)
        controlnet_image_path = req.get("controlnet_image_path")
        is_controlnet = bool(controlnet_image_path)
        controlnet_strength = req.get("controlnet_strength")
        if is_controlnet:
            if is_edit or "turbo" not in model_id.lower():
                raise ValueError("ControlNet is only wired for qwen-image-2.1-turbo")
            if refs:
                raise ValueError("a ControlNet control image replaces the reference image")
            if not Path(str(controlnet_image_path)).is_file():
                raise ValueError(f"controlnet_image_path does not exist: {controlnet_image_path}")
            controlnet_strength = 1.0 if controlnet_strength is None else float(controlnet_strength)
            if not math.isfinite(controlnet_strength) or not 0.0 < controlnet_strength <= 1.0:
                raise ValueError("controlnet_strength must be in the interval (0, 1]")
            # Turbo runs without CFG on its fixed sigma nodes (Qwen21TurboScheduler
            # .check_generate rejects guidance != 1), so the ControlNet path pins it.
            eff_guidance = 1.0
            negative = ""
        else:
            controlnet_strength = None
        if is_turbo and not is_controlnet:
            # Fail before the multi-GB load, not after mflux constructs the pipeline.
            if eff_guidance != 1.0:
                raise ValueError("Qwen-Image-2.1-Turbo runs without CFG; guidance must be 1.0")
            if negative:
                raise ValueError("Qwen-Image-2.1-Turbo does not support negative prompts")
            if sampler_label != "linear":
                raise ValueError("Qwen-Image-2.1-Turbo requires its fixed 'linear' sigma schedule")
        quantization = int(req.get("quantization", 4))
        if quantization != 4:
            raise ValueError("Qwen-Image 2.1 supports only 4-bit quantization")
    except (KeyError, TypeError, ValueError) as e:
        emit({"error": f"invalid request: {e}"})
        return 2

    set_limit = getattr(mx, "set_wired_limit", None) or mx.metal.set_wired_limit
    req_wired = req.get("wired_limit_bytes")
    # On 16GB Macs, pinning Qwen to ~10.88GB wires all weights and leaves insufficient
    # headroom for the heavy 1152-channel VAE decoder. Unbounded (0) allows pageable activations.
    target_limit = 0 if (req_wired is None or int(req_wired) >= 9 * (1 << 30)) else _wired_budget(req_wired)
    prev_wired = set_limit(target_limit)

    pipe = None

    def phase(ph, detail=""):
        emit({"phase": ph, "detail": detail})

    def _handle_signal(signum, frame):
        raise KeyboardInterrupt

    old_handlers = {}
    for signum in (signal.SIGINT, signal.SIGTERM):
        try:
            old_handlers[signum] = signal.signal(signum, _handle_signal)
        except (ValueError, OSError):
            pass

    try:
        model_path = req.get("model_path") or MODEL
        metrics = EngineMetrics(engine="qwen", model=Path(model_path).name)
        _LAST_METRICS = metrics
        try:
            mx.reset_peak_memory()
        except Exception:
            pass
        use_qwen21_edit = (
            (not is_edit)
            and (not is_controlnet)
            and bool(refs)
            and _qwen21_supports_native_edit(model_path)
        )
        with metrics.phase("load"):
            if is_controlnet:
                pipe, load_time = _get_controlnet_pipeline(
                    model_path, quantization,
                    allow_downloads=bool(req.get("allow_downloads")),
                    phase_cb=bool(req.get("phase_cb")),
                    compute_precision=req.get("compute_precision"),
                )
            else:
                pipe, load_time = _get_pipeline(
                    model_path, quantization, is_edit=is_edit,
                    phase_cb=bool(req.get("phase_cb")),
                    compute_precision=req.get("compute_precision"),
                    ssd_stream=bool(req.get("ssd_stream")),
                    use_qwen21_edit=use_qwen21_edit,
                )
        # Conditioning starts here because LoRA application and prompt
        # normalisation are wrapper-owned. The actual text-encoder forward pass
        # happens inside the vendor pipeline, before its before_loop callback;
        # that callback timestamp closes this phase.
        conditioning_started = time.perf_counter()
        applied_loras = _apply_qwen_loras(
            pipe,
            raw_loras,
            phase_cb=(lambda ph, d: phase(ph, d)) if req.get("phase_cb") else None,
        )
        # Tag the prompt cache with everything that can change the embeddings.
        # The text encoder does not see LoRAs in Qwen-Image 2.1, but keying on
        # them is required by the cache contract and costs only a hash.
        prompt_cache = getattr(pipe, "prompt_cache", None)
        if hasattr(prompt_cache, "update_context"):
            fingerprint = getattr(pipe, "_qwen_prompt_fingerprint", None)
            if fingerprint is None:
                fingerprint = {
                    "path": str(model_path),
                    "quantization": int(quantization),
                    "is_edit": bool(is_edit),
                    "controlnet": bool(is_controlnet),
                    "files": _qwen_model_signature(model_path),
                    "mflux_version": _mflux_version(),
                }
            prompt_cache.update_context(
                model_fingerprint=fingerprint,
                reference=_reference_signature(refs),
                lora=[
                    [it["path"], round(float(it["scale"]), 4)]
                    for it in applied_loras
                ],
                dmd2=bool(dmd2),
            )
        pipe.model_config = _qwen_model_config_for_request(
            model_id,
            is_edit=is_edit,
            is_controlnet=is_controlnet,
            dmd2=dmd2,
        )
        actual_scheduler = Qwen21TurboScheduler.for_model(pipe.model_config, scheduler)

        # The control image is VAE-encoded at the output size, same as a reference.
        # Qwen-Image 2.1 decodes natively in row strips (strips=True, seamless and
        # ~1.6 GB peak), so only Qwen-Image Edit uses 2x2 decode tiling.
        needs_tiling = bool(refs) or is_controlnet or vae_tiling("qwen", width, height)
        if is_edit and needs_tiling:
            pipe.tiling_config = TilingConfig(
                vae_decode_tiles_per_dim=2,
                vae_decode_tile_size=512,
                vae_decode_overlap=8,
                vae_encode_tiled=bool(refs),
                vae_encode_tile_size=512,
                vae_encode_tile_overlap=64,
            )
        elif (not is_edit) and (bool(refs) or is_controlnet):
            pipe.tiling_config = TilingConfig(
                vae_decode_tiles_per_dim=1,
                vae_encode_tiled=True,
                vae_encode_tile_size=512,
                vae_encode_tile_overlap=64,
            )
        else:
            pipe.tiling_config = None

        # Qwen-Image 2.1 has no TAESD/TAEF. The old branch compiled the decoder
        # with mx.compile(); it measured no benefit (50.68s vs 50.84s on the
        # reproducible 512x768 DMD2 case) and mutated the cached pipeline in
        # place. It also ignored the model registry's supports_fast_vae=False.
        # Keep the raw decoder and only undo a compile left by an older request.
        raw_decoder = getattr(pipe, "_qwen_raw_decoder", None)
        if raw_decoder is not None:
            pipe.vae.decoder = raw_decoder

        if os.environ.get("QWEN_ENGINE_DIAG"):
            # Its own function scope on purpose: this holds a full first-step transformer
            # output plus embeddings. Inline in _run they stay referenced until _run
            # returns, i.e. across the entire real generation -- on the 16 GB machine
            # that is the documented OOM. Returning frees them and clears the cache.
            _run_diagnostics(pipe, prompt, seed, height, width, steps, scheduler, eff_guidance)

        release_te = req.get("release_text_encoder")
        if release_te is None:
            # ControlNet stays on the resolution-only rule (see
            # _should_evict_text_encoder); everything else follows the
            # host-RAM tier policy.
            release_te = _should_evict_text_encoder(width, height, is_controlnet=is_controlnet)
        step_cb = _StepCB(
            phase_cb=(lambda ph, d: phase(ph, d)) if req.get("phase_cb") else None,
            pipe=pipe,
            release_text_encoder=bool(release_te),
        )
        pipe.callbacks.in_loop = [step_cb]
        pipe.callbacks.before_loop = [step_cb]
        pipe.callbacks.after_loop = [step_cb]

        t1 = time.time()
        transparent = bool(req.get("transparent", False)) and not is_edit
        normalized_prompt = normalize_qwen_prompt(prompt)
        if transparent:
            normalized_prompt = wrap_qwen_transparent_prompt(normalized_prompt)
        normalized_negative = normalize_qwen_prompt(negative) if negative else None
        orig_vae_decode = getattr(pipe.vae, "decode", None) if (transparent and hasattr(pipe.vae, "LATENTS_MEAN")) else None
        if orig_vae_decode is not None:
            # mflux's Qwen21VAE.decode() drops channel 4 (decoded[:, :3, :, :]),
            # even though Qwen-Image 2.1's 4-channel VAE natively decodes RGBA.
            pipe.vae.decode = _make_rgba_vae_decode(pipe)
        gen_started = time.perf_counter()
        from contextlib import nullcontext
        import liteca

        liteca_preset = (
            liteca.resolve_preset(
                model_id or ("qwen-image-edit" if is_edit else "qwen-image-2.1"),
                steps,
                sampler=scheduler,
                has_refs=bool(refs),
                is_dmd2=bool(req.get("dmd2")),
                speed_tier=req.get("liteca_speed_tier"),
            )
            if req.get("liteca_enabled") and not is_controlnet
            else None
        )
        if liteca_preset is not None:
            liteca_ctx = (
                liteca.patch_qwen_edit_transformer(pipe, steps, liteca_preset)
                if is_edit
                else liteca.patch_qwen21_transformer(pipe, steps, liteca_preset)
            )
        else:
            liteca_ctx = nullcontext()
        liteca_ctx.__enter__()
        try:
            if is_controlnet:
                # No scheduler argument: the variant fixes the turbo schedule
                # ("linear" -> the checkpoint's saved sigma nodes).
                out = pipe.generate_image(
                    seed=seed,
                    prompt=normalized_prompt,
                    controlnet_image_path=str(controlnet_image_path),
                    controlnet_strength=controlnet_strength,
                    num_inference_steps=steps,
                    height=height,
                    width=width,
                    guidance=1.0,
                    negative_prompt=None,
                )
            elif is_edit:
                out = pipe.generate_image(
                    seed=seed,
                    prompt=normalized_prompt,
                    image_paths=[str(p) for p in refs],
                    num_inference_steps=steps,
                    height=height,
                    width=width,
                    guidance=eff_guidance,
                    negative_prompt=normalized_negative,
                    scheduler=scheduler,
                )
            elif use_qwen21_edit:
                edit_scheduler = scheduler if scheduler in ("linear", "viggle_turbo") else "linear"
                out = pipe.generate_image(
                    seed=seed,
                    prompt=normalized_prompt,
                    image_paths=[str(p) for p in refs],
                    num_inference_steps=steps,
                    height=height,
                    width=width,
                    guidance=eff_guidance,
                    negative_prompt=(normalized_negative or "") if eff_guidance > 1.0 else None,
                    use_kv_cache=True,
                    scheduler=edit_scheduler,
                )
            elif refs:
                from mflux.models.common.latent_creator.latent_creator import LatentCreator
                from mflux.utils.image_util import ImageUtil
                from PIL import Image, ImageOps

                orig_add_noise = LatentCreator.add_noise_by_interpolation
                orig_scale = ImageUtil.scale_to_dimensions
                # The API/UI field is reference strength: 1.0 means "keep the scan".
                # mflux's img2img sigma is noise strength, so invert it. Passing it
                # through unchanged made a high reference setting erase the reference.
                ref_strength = float(image_strength) if image_strength is not None else 0.6
                target_sigma = max(0.0, min(1.0, 1.0 - ref_strength))

                def _blend_with_strength(clean, noise, sigma):
                    eff_sigma = target_sigma if (sigma == 1.0 or sigma is None) else sigma
                    return (1.0 - eff_sigma) * clean + eff_sigma * noise

                def _fit_reference(image, target_width, target_height):
                    # mflux resizes the reference to the exact output size, which
                    # stretches it when the aspect ratios differ. Cover-crop keeps
                    # the geometry and fills the latent grid.
                    ref_mode = "RGBA" if (transparent and image.mode in ("RGBA", "LA", "PA")) else "RGB"
                    return ImageOps.fit(
                        image.convert(ref_mode),
                        (target_width, target_height),
                        method=Image.Resampling.LANCZOS,
                    )

                LatentCreator.add_noise_by_interpolation = _blend_with_strength
                ImageUtil.scale_to_dimensions = staticmethod(_fit_reference)
                try:
                    out = pipe.generate_image(
                        seed=seed,
                        prompt=normalized_prompt,
                        num_inference_steps=steps,
                        height=height,
                        width=width,
                        guidance=eff_guidance,
                        image_path=refs[0],
                        image_strength=None,
                        negative_prompt=normalized_negative,
                        scheduler=scheduler,
                        **(
                            {"step_cache_ratio": step_cache_ratio}
                            if liteca_preset is None
                            and (step_cache_ratio := _resolve_qwen_step_cache_ratio(steps, is_edit, is_controlnet)) is not None
                            and "step_cache_ratio" in inspect.signature(pipe.generate_image).parameters
                            else {}
                        ),
                    )
                finally:
                    LatentCreator.add_noise_by_interpolation = orig_add_noise
                    ImageUtil.scale_to_dimensions = orig_scale
            else:
                out = pipe.generate_image(
                    seed=seed,
                    prompt=normalized_prompt,
                    num_inference_steps=steps,
                    height=height,
                    width=width,
                    guidance=eff_guidance,
                    image_path=None,
                    image_strength=None,
                    negative_prompt=normalized_negative,
                    scheduler=scheduler,
                    **(
                        {"step_cache_ratio": step_cache_ratio}
                        if liteca_preset is None
                        and (step_cache_ratio := _resolve_qwen_step_cache_ratio(steps, is_edit, is_controlnet)) is not None
                        and "step_cache_ratio" in inspect.signature(pipe.generate_image).parameters
                        else {}
                    ),
                )
        finally:
            liteca_ctx.__exit__(None, None, None)
            if transparent and orig_vae_decode is not None:
                pipe.vae.decode = orig_vae_decode
        gen_finished = time.perf_counter()
        # The vendor pipeline owns the loop. Its callbacks bracket the true
        # boundaries: before_loop fires after latent creation and prompt
        # encoding, after_loop fires after the last step and before VAE decode.
        # If a variant ever fails to fire a callback, the whole generate call
        # is attributed to denoise rather than inventing a split.
        loop_started = step_cb.loop_started_at or gen_started
        loop_ended = step_cb.loop_ended_at or gen_finished
        _add_phase(metrics, "conditioning", loop_started - conditioning_started)
        _add_phase(metrics, "denoise", loop_ended - loop_started)
        _add_phase(metrics, "decode", gen_finished - loop_ended)
        infer_time = round(time.time() - t1, 2)
        dest = Path(req["dest"])
        dest.parent.mkdir(parents=True, exist_ok=True)
        with metrics.phase("save"):
            try:
                out.image.save(dest)
            except Exception:
                try:
                    dest.unlink()
                except OSError:
                    pass
                raise
        snap = metrics.snapshot()
        emit({
            "generation_time": infer_time,
            "load_time": round(load_time, 2),
            "steps": steps,
            "sampler": sampler_label,
            "scheduler": actual_scheduler,
            "scheduler_requested": scheduler,
            "guidance": eff_guidance,
            "guidance_requested": None if guidance is None else float(guidance),
            "width": width,
            "height": height,
            "quantization": quantization,
            "model_path": str(model_path),
            "tiled_vae": bool(pipe.tiling_config and getattr(pipe.tiling_config, "vae_decode_tiles_per_dim", 1) > 1),
            "vae_mode": "strips" if not is_edit else ("tiled" if pipe.tiling_config else "untiled"),
            "loras": applied_loras,
            "dmd2": bool(dmd2),
            "controlnet": bool(is_controlnet),
            "controlnet_strength": controlnet_strength if is_controlnet else None,
            "memory_peaks": {
                "peak_rss_mb": snap.get("peak_rss_mb"),
                "peak_footprint_mb": snap.get("peak_footprint_mb"),
                **mlx_memory_snapshot(),
            },
        })
        succeeded = True
        return 0
    except (Exception, KeyboardInterrupt) as e:
        try:
            import traceback
            traceback.print_exc(file=sys.stderr)
        except Exception:
            pass
        emit({"error": f"{type(e).__name__}: {e}"})
        return 1
    finally:
        for signum, handler in old_handlers.items():
            try:
                signal.signal(signum, handler)
            except (ValueError, OSError):
                pass
        if keep_alive and succeeded:
            _reset_per_request_hooks(pipe, is_edit=is_edit)
        else:
            _sanitize_pipeline_state(pipe, is_edit=is_edit)
        if not keep_alive:
            # One-shot mode: give every byte back before the process exits.
            if pipe is not None:
                try:
                    pipe.prompt_cache.clear()
                except Exception:
                    pass
            pipe = None
            _PIPELINE_CACHE.clear()
            gc.collect()
            try:
                mx.clear_cache()
            except Exception:
                pass
        else:
            # Warm daemon: the weights stay, but the per-request scratch (text-encoder
            # activations, denoise graph, VAE decode buffers) must be released or the
            # next, smaller request OOMs on top of the previous request's peak.
            try:
                del out
            except Exception:
                pass
            gc.collect()
            try:
                mx.clear_cache()
            except Exception:
                pass
        try:
            set_limit(prev_wired)
        except Exception:
            pass


if __name__ == "__main__":
    sys.exit(main())
