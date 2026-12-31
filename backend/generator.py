import atexit
import collections
import contextlib
import copy
import functools
import gc
import hashlib
import json
import math
import os
import queue
import re
import shutil
import select
import signal
import subprocess
import sys
import tempfile
import traceback
import threading
import time
import uuid
import zipfile
from pathlib import Path

import engine_metrics
import torch_guard
torch_guard.install()

from collections import deque, OrderedDict
from PIL import Image

from image_meta import (
    _artist_fallback,
    atomic_write_json,
    save_image_with_metadata,
    extract_image_metadata,
    strip_macos_quarantine as _strip_macos_quarantine,
)
from samplers_store import (
    custom_ids_for_engine,
    ensure_mflux_registered,
    is_custom as sampler_is_custom,
)
from upscale import upscale_image, thumbnail_path
from sdxl_layout import sdxl_layout_report
from fibo2_layout import fibo2_layout_report, is_fibo2_engine
from engines.daemon_pid import (
    cleanup_stale_daemon as _cleanup_stale_daemon_pid,
    read_pid as _read_daemon_pid,
    remove_pid as _remove_daemon_pid,
    write_pid as _write_daemon_pid,
)
from ideogram_layout import ideogram_layout_report
from qwen_prompt import normalize_qwen_prompt

import app_settings
import engine_memory
import hardware_limits
import mini_vae_assets
import mflux_adapter
from dimension_validation import validate_dimensions
from model_cache import DerivedArtifactCache
from prompt_embedding_cache import PromptEmbeddingCache

# The Qwen21 text_encoder layout patch lives in qwen_engine.py ONLY.
#
# It used to be duplicated here as well, and that was a bug factory: generate() returns
# for both Qwen models before ever reaching _get_pipeline, so the copy in this file was
# unreachable, and it silently drifted out of date (it lacked the index.json-naming-a-
# single-file case, and returned None for every other layout -- the same defect that
# produced "AttributeError: 'NoneType' object has no attribute 'download_url'").
# Two copies of a load-bearing monkey-patch with no test asserting they agree is exactly
# how that happened. Qwen generation runs in a separate interpreter, so this process
# never needs it.

# Anti-SIGABRT Safety Patch for mflux ImageUtil:
# By default, mflux calls np.array(images) on an un-evaluated MLX array.
# If an allocation/Metal failure occurs during eval_impl inside Python's C buffer protocol
# (getbufferproc), the unhandled C++ exception causes std::terminate() -> SIGABRT (Abort trap 6).
# Forcing mx.eval(images) in Python scope before calling np.array(images) ensures any Metal error
# is raised as a standard, catchable Python RuntimeError.
try:
    import mlx.core as mx
    import numpy as np
    import mflux.utils.image_util as _mflux_img_util

    _orig_mflux_to_numpy = _mflux_img_util.ImageUtil._to_numpy
    _raw_np_array = np.array

    @staticmethod
    def _safe_mflux_to_numpy(images: mx.array) -> np.ndarray:
        if len(images.shape) == 5:
            images = mx.squeeze(images, axis=2)
        images = mx.transpose(images, (0, 2, 3, 1))
        images = mx.array.astype(images, mx.float32)
        mx.eval(images)
        return _raw_np_array(images)

    _mflux_img_util.ImageUtil._to_numpy = _safe_mflux_to_numpy
except Exception as _patch_err:
    print(f"[generator] WARN failed to patch ImageUtil._to_numpy: {_patch_err}", flush=True)

# Second layer, added after the 2026-10-02 abort.
#
# The patch above only protects ImageUtil._to_numpy, and the backend still died with
# SIGABRT. The crash report is unambiguous about the mechanism:
#
#   mlx::core::eval_impl -> mlx::core::array::eval -> _PyManagedBuffer_FromObject
#     -> numpy PyArray_FromAny -> numpy array_array
#
# i.e. numpy pulled the buffer protocol off an MLX array. pybind11's exception
# translator only wraps Python->C calls, so a Metal error raised inside a C callback
# that numpy invokes escapes it entirely and hits std::terminate() -> abort(). Asking
# for 40GB directly demonstrates both halves of this, in a subprocess:
#
#   mx.eval(x) in Python scope -> RuntimeError (catchable)
#   np.array(x) un-evaluated    -> SIGABRT (process gone)
#
# so the fix is to make sure eval happens in Python scope first. Measured independently,
# and the distinction is the whole point: it is not a heuristic.
#
# This wrapper applies that rule to EVERY np.array() call in the process rather than one
# known call site, because the 2026-10-02 crash proves the offending call site is not
# ImageUtil._to_numpy and we have not identified it yet. It also prints the caller's
# stack when it fires, so the first real occurrence names the culprit instead of
# leaving us guessing again.
try:
    import mlx.core as _mx_for_np_guard

    _orig_np_array = np.array

    def _np_array_eval_guard(obj, *args, **kwargs):
        if type(obj).__module__.split(".")[0] == "mlx":
            # Force evaluation in Python scope while we can still catch the error.
            _mx_for_np_guard.eval(obj)
            print(
                "[generator] mlx->numpy conversion outside ImageUtil._to_numpy:\n"
                + "".join(traceback.format_stack()[-8:]),
                flush=True,
            )
        return _orig_np_array(obj, *args, **kwargs)

    np.array = _np_array_eval_guard
except Exception as _guard_err:
    print(f"[generator] WARN np.array eval guard not installed: {_guard_err}", flush=True)

try:
    from mflux.models.krea2 import Krea2
    _orig_krea2_decode = Krea2._decode_latents

    def _safe_krea2_decode(self, *args, **kwargs):
        import mlx.core as _mx
        _mx.clear_cache()
        decoded = _orig_krea2_decode(self, *args, **kwargs)
        _mx.eval(decoded)
        _mx.clear_cache()
        return decoded

    Krea2._decode_latents = _safe_krea2_decode
except Exception:
    pass

# Guard mflux's MetadataReader.read_exif_metadata against non-bytes EXIF
# UserComment values (e.g. tuple returned by piexif on gallery PNGs), which
# otherwise raise AttributeError after Flux1Controlnet has already finished
# decoding the image.
try:
    from mflux.utils.metadata_reader import MetadataReader as _MfluxMetadataReader

    _orig_read_exif_metadata = _MfluxMetadataReader.read_exif_metadata

    @staticmethod
    def _safe_read_exif_metadata(image_path):
        try:
            return _orig_read_exif_metadata(image_path)
        except (AttributeError, TypeError, ValueError):
            return None

    _MfluxMetadataReader.read_exif_metadata = _safe_read_exif_metadata
except Exception:
    pass

# TeaCache integration (mlx-teacache) - optional step-skipping for FLUX/Krea/Z-Image
try:
    from mlx_teacache.api import apply_teacache
    _TEACACHE_AVAILABLE = True
except Exception as _teacache_err:
    apply_teacache = None
    _TEACACHE_AVAILABLE = False
    print(f"[generator] TeaCache not available: {_teacache_err}", flush=True)

DATA_DIR = app_settings.DATA_DIR
ASSET_DIR = app_settings.ASSET_DIR
ROOT = Path(__file__).resolve().parent.parent
GENERATED_DIR = DATA_DIR / "generated"
GENERATED_DIR.mkdir(parents=True, exist_ok=True)

# ----------------------------------------------------------------------
# Tokenizer Resolution & Zero-Duplication Qwen/FLUX.3 Support
# ----------------------------------------------------------------------
# Qwen-Image, FLUX.2 Klein and FLUX.3 Klein all use Qwen-derived tokenizers,
# but those tokenizers are not interchangeable. FLUX.3's text encoder expects
# the Qwen3-VL tokenizer files shipped in its own model repository; substituting
# a lookalike Qwen tokenizer leaves the prompt encoding wrong and can produce
# black images. In many MLX/HF model distributions tokenizer files live in
# 'text_encoder/', 'processor/', or repository root '.', while mflux hardcodes
# hf_subdir='tokenizer' with narrow or absent fallbacks.
#
# We patch Flux2KleinWeightDefinition.get_tokenizers (and QwenWeightDefinition.get_tokenizers)
# to supply fallback_subdirs=["text_encoder", "processor", "."]. Additionally,
# TokenizerLoader._resolve_fallback_path is extended with a strictly family-aware
# cross-model fallback: tokenizer sharing is allowed only when the tokenizer.json
# layout and chat-template contract match the target model family.

def is_tokenizer_sibling(filename: str) -> bool:
    """Check if a file in an HF repo is a single-tokenizer configuration or vocabulary file."""
    fn = filename.lower().replace("\\", "/")
    # Secondary tokenizer directories (e.g. T5/CLIP tokenizer_2 on Anima and FLUX.1)
    # must NEVER be skipped or conflated with the shared Qwen tokenizer.
    if fn.startswith("tokenizer_2/"):
        return False
    base = Path(filename).name.lower()
    tok_bases = (
        "tokenizer.json",
        "tokenizer_config.json",
        "vocab.json",
        "merges.txt",
        "chat_template.json",
        "chat_template.jinja",
        "added_tokens.json",
        "special_tokens_map.json",
    )
    if "/" not in fn and base in tok_bases:
        return True
    if fn.startswith("tokenizer/"):
        return True
    if fn.startswith("processor/") and any(k in base for k in ("tokenizer", "vocab", "merges", "chat_template")):
        return True
    if fn.startswith("text_encoder/") and any(k in base for k in ("tokenizer", "vocab", "merges", "chat_template")):
        return True
    return False


def is_qwen_flux_tokenizer_model(model_id: str, minfo: dict | None = None, repo: str | None = None) -> bool:
    """Check if model uses the shared single Qwen2/Qwen3 tokenizer (FLUX.2, FLUX.3, Qwen-Image)."""
    minfo = minfo or {}
    ecosystem = str(minfo.get("ecosystem", "")).strip().lower()
    family = str(minfo.get("family", "")).strip().lower()
    mid = str(model_id or "").strip().lower()
    # "mflux" (the mflux-community org, *-mflux-q4 repo names) is the runtime, not the
    # FLUX family: Anima/DreamLite repos there ship their own Qwen3 + T5 tokenizers.
    r = str(repo or "").strip().lower().replace("mflux", "")

    # Families with their own incompatible or multi-tokenizer setups (Anima: Qwen3-0.6B + T5;
    # FLUX.1: CLIP + T5; MOSS: Qwen3.5) never share the Qwen tokenizer.
    excluded = ("anima", "flux1", "flux-1", "flux.1", "moss", "krea", "dreamlite", "sdxl", "fibo2", "rmbg")
    if (
        family in ("anima", "flux1", "moss", "krea", "dreamlite", "sdxl", "fibo2", "rmbg")
        or any(ex in ecosystem for ex in excluded)
        or any(ex in mid for ex in excluded)
        or any(ex in r for ex in excluded)
    ):
        return False

    return (
        mid in (
            "flux2-klein-4b",
            "flux2-klein-9b",
            "flux3-klein",
            "qwen-image-2.1",
            "qwen-image-2.1-turbo",
            "qwen-image-edit",
        )
        or family in ("flux2", "flux3", "qwen")
        or ecosystem in ("flux.2", "flux.3", "qwen", "qwen-image", "qwen-image 2.1")
        or any(tok in mid for tok in ("flux2", "flux-2", "flux.2", "flux3", "flux-3", "flux.3", "qwen-image"))
        or any(tok in r for tok in ("flux2", "flux-2", "flux.2", "flux3", "flux-3", "flux.3", "qwen-image"))
    )


QWEN_IMAGE_TOKENIZER_FAMILY = "qwen-image"
FLUX2_QWEN3_TOKENIZER_FAMILY = "flux2-qwen3"
FLUX3_QWEN3VL_TOKENIZER_FAMILY = "flux3-qwen3vl"


def qwen_flux_tokenizer_family_for_model(model_id: str, minfo: dict | None = None, repo: str | None = None) -> str | None:
    """Return the tokenizer contract required by a Qwen/FLUX model."""
    if not is_qwen_flux_tokenizer_model(model_id, minfo, repo):
        return None
    minfo = minfo or {}
    haystack = " ".join(
        str(part or "").lower()
        for part in (model_id, minfo.get("family"), minfo.get("ecosystem"), repo)
    )
    if any(tok in haystack for tok in ("flux3", "flux-3", "flux.3")):
        return FLUX3_QWEN3VL_TOKENIZER_FAMILY
    if any(tok in haystack for tok in ("flux2", "flux-2", "flux.2")):
        return FLUX2_QWEN3_TOKENIZER_FAMILY
    return QWEN_IMAGE_TOKENIZER_FAMILY


def qwen_flux_model_requires_reference_image_tokens(model_id: str, minfo: dict | None = None, repo: str | None = None) -> bool:
    """Whether this model's tokenizer must contain <|image_pad|> for reference images."""
    minfo = minfo or {}
    haystack = " ".join(
        str(part or "").lower().replace("_", "-")
        for part in (model_id, minfo.get("family"), minfo.get("ecosystem"), repo)
    )
    return "qwen-image-edit" in haystack


def _tokenizer_dir_matches_contract(path: Path, family: str, require_reference_image_tokens: bool = False) -> bool:
    if qwen_flux_tokenizer_family(path) != family:
        return False
    return not require_reference_image_tokens or _tokenizer_json_has_vision_tokens(path)


def _read_tokenizer_chat_template(path: Path) -> str:
    """Read a HF chat template from the three places model repos use."""
    try:
        jinja = path / "chat_template.jinja"
        if jinja.is_file():
            return jinja.read_text(encoding="utf-8", errors="replace")
    except OSError:
        pass
    try:
        chat_json = path / "chat_template.json"
        if chat_json.is_file():
            data = json.loads(chat_json.read_text(encoding="utf-8", errors="replace"))
            if isinstance(data, str):
                return data
            if isinstance(data, dict):
                value = data.get("chat_template") or data.get("template")
                if isinstance(value, str):
                    return value
    except Exception:
        pass
    try:
        cfg_file = path / "tokenizer_config.json"
        if cfg_file.is_file():
            cfg = json.loads(cfg_file.read_text(encoding="utf-8", errors="replace"))
            value = cfg.get("chat_template")
            if isinstance(value, str):
                return value
    except Exception:
        pass
    return ""


_TOKENIZER_JSON_LAYOUT_CACHE: dict[str, tuple[int, int, bool | None]] = {}


def _tokenizer_json_flux3_layout_state(path: Path) -> bool | None:
    """Detect the Qwen3-VL tokenizer.json serialization used by FLUX.3.

    Qwen-Image/FLUX.2 and FLUX.3 carry nearly identical vocabularies, but their
    tokenizer.json files are not interchangeable: FLUX.3 stores merges as
    strings and disables ByteLevel trim/regex post-processing, while the older
    Qwen tokenizer stores merges as pairs and enables them. Chat templates alone
    cannot distinguish them because Qwen-Image and FLUX.3 ship the same vision
    ChatML template.
    """
    tok_file = path / "tokenizer.json"
    try:
        stat = tok_file.stat()
    except OSError:
        return None
    key = str(tok_file.resolve()) if tok_file.exists() else str(tok_file)
    cached = _TOKENIZER_JSON_LAYOUT_CACHE.get(key)
    stamp = (stat.st_size, int(stat.st_mtime_ns))
    if cached and cached[:2] == stamp:
        return cached[2]
    try:
        with open(tok_file, "r", encoding="utf-8") as f:
            data = json.load(f)
        merges = (data.get("model") or {}).get("merges") or []
        first_merge = merges[0] if merges else None
        decoder = data.get("decoder") or {}
        result = isinstance(first_merge, str) or (
            decoder.get("type") == "ByteLevel"
            and decoder.get("trim_offsets") is False
            and decoder.get("use_regex") is False
        )
    except Exception:
        result = None
    _TOKENIZER_JSON_LAYOUT_CACHE[key] = (stat.st_size, int(stat.st_mtime_ns), result)
    return result


def _read_tokenizer_config(path: Path) -> dict:
    try:
        cfg_file = path / "tokenizer_config.json"
        if cfg_file.is_file():
            data = json.loads(cfg_file.read_text(encoding="utf-8", errors="replace"))
            return data if isinstance(data, dict) else {}
    except Exception:
        pass
    return {}


def _tokenizer_json_has_vision_tokens(path: Path) -> bool:
    try:
        with open(path / "tokenizer.json", "r", encoding="utf-8") as f:
            data = json.load(f)
        tokens = set((data.get("model") or {}).get("vocab") or {})
        tokens.update(
            str(tok.get("content") or "")
            for tok in (data.get("added_tokens") or [])
            if isinstance(tok, dict)
        )
        return "<|vision_start|>" in tokens and "<|image_pad|>" in tokens
    except Exception:
        return False


def qwen_flux_tokenizer_family(path: Path | None) -> str | None:
    """Classify the tokenizer contract actually present in a directory.

    The base vocabularies are close enough that file names alone cannot tell
    these tokenizers apart. FLUX.3 is identified by its Qwen3-VL tokenizer
    contract: compact tokenizer.json serialization, vision ChatML template, and
    generation-side special-token metadata. Among the legacy tokenizers,
    FLUX.2 has a thinking-aware text template, while Qwen-Image ships a
    vision-capable or legacy Qwen processor template. Reference-image edit
    pipelines additionally require the vision special tokens; that capability is
    checked separately because the generic Qwen2 text fallback is still valid
    for text-only Qwen-Image prompts.
    """
    if not _is_valid_qwen_tokenizer_dir(path):
        return None
    flux3_layout = _tokenizer_json_flux3_layout_state(path)
    if flux3_layout is None:
        return None
    template = _read_tokenizer_chat_template(path)
    cfg = _read_tokenizer_config(path)
    has_vision_template = bool(template) and any(
        marker in template for marker in ("<|vision_start|>", "<|image_pad|>", "image_count", "video_count")
    )
    if has_vision_template:
        # The generic Qwen2 fallback uses the same compact tokenizer.json
        # layout as FLUX.3, so layout alone is not a family signal. The shipped
        # FLUX.3 tokenizer is identified by the combination of that layout,
        # the vision ChatML template, and its Qwen3-VL generation-side metadata
        # (`eos_token=<|im_end|>`, added tokens, 262144-token context). Qwen-Image
        # packs have the vision template but use the legacy layout and/or the
        # stripped processor config, so they stay in the Qwen-Image family.
        added_tokens = cfg.get("added_tokens_decoder")
        if (
            flux3_layout
            and cfg.get("eos_token") == "<|im_end|>"
            and isinstance(added_tokens, dict)
            and bool(added_tokens)
            and int(cfg.get("model_max_length") or 0) >= 262144
        ):
            return FLUX3_QWEN3VL_TOKENIZER_FAMILY
        return QWEN_IMAGE_TOKENIZER_FAMILY
    if template and "enable_thinking" in template and "<think>" in template:
        return FLUX2_QWEN3_TOKENIZER_FAMILY
    return QWEN_IMAGE_TOKENIZER_FAMILY


def _is_qwen_image_tokenizer_dir(path: Path | None) -> bool:
    return qwen_flux_tokenizer_family(path) == QWEN_IMAGE_TOKENIZER_FAMILY


def _is_valid_qwen_tokenizer_dir(path: Path | None) -> bool:
    if not path or not path.is_dir():
        return False
    names = {path.name.lower()}
    try:
        names.add(path.resolve().name.lower())
    except OSError:
        pass
    # A MOSS text-encoder checkout (qwen3_5-te-q8g64) also contains a Qwen
    # tokenizer_config.json, but its vocabulary is not Qwen-Image 2.1's. It was
    # picked as a "shared tokenizer" and symlinked into processor/tokenizer;
    # the pipeline then encoded prompts with the wrong vocabulary and rendered
    # the flat weave texture. Never treat another engine's TE as a tokenizer.
    if any(("qwen3_5-te" in name or "te-q8" in name or "moss" in name) for name in names):
        return False
    cfg_file = path / "tokenizer_config.json"
    tok_file = path / "tokenizer.json"
    if not cfg_file.is_file() or not tok_file.is_file():
        return False
    try:
        if tok_file.stat().st_size < 1_000_000:
            return False
        with open(cfg_file, "r", encoding="utf-8") as f:
            cfg = json.load(f)
        tok_cls = str(cfg.get("tokenizer_class", "")).lower()
        return "qwen" in tok_cls
    except Exception:
        return False


def _find_local_qwen_tokenizer_path(
    exclude_dir: Path | None = None,
    required_family: str | None = None,
    require_reference_image_tokens: bool = False,
) -> Path | None:
    """Find a usable Qwen tokenizer directory across installed models with zero duplication."""
    models_dir = ASSET_DIR / "models"
    resolved_exclude = None
    if exclude_dir:
        try:
            resolved_exclude = Path(exclude_dir).resolve()
        except Exception:
            pass

    def _is_excluded(p: Path) -> bool:
        if resolved_exclude is None:
            return False
        try:
            res_p = p.resolve()
            return res_p == resolved_exclude or res_p.is_relative_to(resolved_exclude)
        except Exception:
            return False

    def _is_usable_tokenizer(p: Path) -> bool:
        if not _is_valid_qwen_tokenizer_dir(p):
            return False
        if required_family is not None and qwen_flux_tokenizer_family(p) != required_family:
            return False
        return not require_reference_image_tokens or _tokenizer_json_has_vision_tokens(p)

    if models_dir.is_dir():
        priority_dirs = [
            models_dir / "tokenizers" / "qwen-image-2.1" / "processor",
            models_dir / "tokenizers" / "qwen2",
            models_dir / "Qwen-Image-2.1-mflux-q4" / "processor",
            models_dir / "Qwen-Image-2.1-mflux-q4" / "tokenizer",
            models_dir / KREA2_INSTALL_DIR_NAME / "tokenizer",
            models_dir / KREA2_LEGACY_DIR_NAME / "tokenizer",
            models_dir / "flux3-klein" / "text_encoder",
            models_dir / "flux2-klein-4b" / "text_encoder",
            models_dir / "flux2-klein-9b" / "text_encoder",
        ]
        for p in priority_dirs:
            if not _is_excluded(p) and _is_usable_tokenizer(p):
                return p

        try:
            for cfg in models_dir.glob("**/tokenizer_config.json"):
                parent = cfg.parent
                if not _is_excluded(parent) and _is_usable_tokenizer(parent):
                    return parent
        except Exception:
            pass

    hf_hub = Path.home() / ".cache" / "huggingface" / "hub"
    if hf_hub.is_dir():
        try:
            for cfg in hf_hub.glob("**/tokenizer_config.json"):
                parent = cfg.parent
                if not _is_excluded(parent) and _is_usable_tokenizer(parent):
                    return parent
        except Exception:
            pass

    return None


def download_and_register_qwen_tokenizer(target_dir: Path | str | None = None,
                                         allow_downloads: bool = True) -> Path:
    """Install Qwen-Image 2.1's own processor, then link it into a model checkout.

    The generic Qwen/Qwen2-7B tokenizer is only a last-resort offline fallback.
    The MOSS qwen3_5-te-q8g64 checkout must never be used: it exposes a Qwen
    tokenizer_config.json but a different vocabulary, which made clean Qwen
    installs render a flat texture. Downloading the model repo's tiny
    processor/ directory (three files) is both correct and cheap.
    """
    import hf_service

    token = hf_service.get_hf_token()
    root = ASSET_DIR / "models" / "tokenizers" / "qwen-image-2.1"
    reg_dir = root / "processor"
    if allow_downloads and not _is_qwen_image_tokenizer_dir(reg_dir):
        try:
            from huggingface_hub import snapshot_download

            root.mkdir(parents=True, exist_ok=True, mode=0o755)
            snapshot_download(
                repo_id="mlx-community/Qwen-Image-2.1-mflux-q4",
                allow_patterns=["processor/*"],
                local_dir=str(root),
                token=token,
            )
        except Exception as exc:
            print(f"[generator] WARN Qwen-Image processor download failed: {exc}", flush=True)
        reg_dir = root / "processor"

    # Offline fallback only. This tokenizer is close enough for Qwen-Image
    # text (verified token-for-token on the abstract-sculpture prompt), but
    # the model's own processor remains the preferred source.
    if not _is_qwen_image_tokenizer_dir(reg_dir):
        reg_dir = ASSET_DIR / "models" / "tokenizers" / "qwen2"
        reg_dir.mkdir(parents=True, exist_ok=True, mode=0o755)
        cfg_file = reg_dir / "tokenizer_config.json"
        if not allow_downloads and not _is_qwen_image_tokenizer_dir(reg_dir):
            # Without consent only a complete cached tokenizer may be linked.
            return reg_dir
        if not cfg_file.is_file():
            from huggingface_hub import hf_hub_download

            for f in ("tokenizer_config.json", "tokenizer.json", "vocab.json", "merges.txt"):
                hf_hub_download(
                    repo_id="Qwen/Qwen2-7B",
                    filename=f,
                    local_dir=str(reg_dir),
                    token=token,
                )

    if target_dir:
        try:
            td = Path(target_dir).resolve()
            if td.is_dir():
                for name in ("tokenizer", "processor"):
                    target = td / name
                    # Replace a dangling or wrong symlink (the MOSS TE case).
                    # Never delete a real directory: it may be the user's own
                    # processor, and the integrity check will report it.
                    if target.is_symlink() and not _is_qwen_image_tokenizer_dir(target):
                        target.unlink()
                    if not (target.exists() or target.is_symlink()):
                        try:
                            target.symlink_to(reg_dir)
                        except OSError:
                            pass
        except Exception:
            pass

    return reg_dir


def _materialize_encoder_link_as_dir(link: Path) -> None:
    """Replace a text_encoder symlink with a real dir of per-file links.

    Tokenizer repair must never download through a shared encoder symlink (that
    would overwrite the donor), but deleting the link outright would disconnect
    the donor's encoder weights. Preserve every non-tokenizer entry as an
    individual symlink, then let the tokenizer download create fresh local
    tokenizer files beside them.
    """
    source = link.resolve()
    entries = list(source.iterdir()) if source.is_dir() else []
    link.unlink()
    link.mkdir()
    for entry in entries:
        if is_tokenizer_sibling(entry.name):
            continue
        target = link / entry.name
        if target.exists() or target.is_symlink():
            continue
        target.symlink_to(entry)


def _download_qwen_flux_tokenizer_files(repo: str, target_dir: Path, family: str) -> None:
    """Download only the tokenizer files required for a model family."""
    import hf_service
    from huggingface_hub import snapshot_download

    repo_id = hf_service._valid_repo_id(repo or "")
    if repo_id is None:
        raise ValueError(f"no Hugging Face repository is known for this {family} model")
    if family == FLUX3_QWEN3VL_TOKENIZER_FAMILY:
        patterns = [
            "text_encoder/tokenizer*",
            "text_encoder/vocab.json",
            "text_encoder/merges.txt",
            "text_encoder/chat_template.json",
            "text_encoder/chat_template.jinja",
            "tokenizer/**",
            "tokenizer.json",
            "tokenizer_config.json",
            "vocab.json",
            "merges.txt",
            "chat_template.json",
            "chat_template.jinja",
        ]
    elif family == FLUX2_QWEN3_TOKENIZER_FAMILY:
        patterns = [
            "tokenizer/**",
            "added_tokens.json",
            "chat_template.jinja",
            "tokenizer.json",
            "tokenizer_config.json",
            "vocab.json",
            "merges.txt",
        ]
    else:
        patterns = [
            "processor/**",
            "tokenizer/**",
            "tokenizer.json",
            "tokenizer_config.json",
            "vocab.json",
            "merges.txt",
        ]
    # Never download through a legacy tokenizer symlink: that would overwrite the
    # foreign shared tokenizer it points to instead of repairing this checkout.
    # A text_encoder symlink needs care because the same directory may also be
    # the model's encoder-weight link; materialize those weights as per-file
    # links before replacing only the tokenizer files.
    for dirname in ("text_encoder", "tokenizer", "processor"):
        candidate = target_dir / dirname
        try:
            if candidate.is_symlink():
                if dirname == "text_encoder":
                    _materialize_encoder_link_as_dir(candidate)
                else:
                    candidate.unlink()
        except OSError as err:
            raise ValueError(f"could not detach shared {dirname} symlink before tokenizer repair: {err}") from err
    snapshot_download(
        repo_id=repo_id,
        allow_patterns=patterns,
        local_dir=str(target_dir),
        token=hf_service.get_hf_token(),
    )


def _tokenizer_candidate_dirs(lp: Path, family: str) -> list[Path]:
    if family == FLUX3_QWEN3VL_TOKENIZER_FAMILY:
        return [lp / "text_encoder", lp / "tokenizer", lp / "processor", lp]
    if family == FLUX2_QWEN3_TOKENIZER_FAMILY:
        return [lp / "tokenizer", lp / "text_encoder", lp / "processor", lp]
    return [lp / "processor", lp / "tokenizer", lp / "text_encoder", lp]


def _first_compatible_tokenizer_dir(lp: Path, family: str, require_reference_image_tokens: bool = False) -> Path | None:
    for candidate in _tokenizer_candidate_dirs(lp, family):
        if _tokenizer_dir_matches_contract(candidate, family, require_reference_image_tokens):
            return candidate
    return None


def _materialize_qwen_processor_link(lp: Path, source: Path, family: str, require_reference_image_tokens: bool = False) -> None:
    """Expose the same Qwen tokenizer through processor/ when that dir is absent.

    Qwen-Image Edit ships tokenizer/ rather than processor/, but the local
    integrity contract and mflux fallback chain both expect processor/ to be a
    usable tokenizer directory. If processor/ already exists, copy only missing
    tokenizer files into it (it may hold preprocessor config); otherwise use a
    symlink to avoid duplicating the multi-megabyte tokenizer.
    """
    if family != QWEN_IMAGE_TOKENIZER_FAMILY:
        return
    target = lp / "processor"
    try:
        if _tokenizer_dir_matches_contract(target, family, require_reference_image_tokens):
            return
        if target.is_symlink():
            target.unlink()
        if target.is_dir():
            for src in source.iterdir():
                dst = target / src.name
                if src.is_file() and is_tokenizer_sibling(src.name) and not (dst.exists() or dst.is_symlink()):
                    shutil.copy2(src, dst)
            return
        if target.exists():
            return
        if source.resolve() == lp.resolve():
            target.symlink_to(".")
        else:
            target.symlink_to(source)
    except OSError:
        pass


def _expose_compatible_tokenizer(lp: Path, source: Path, family: str, require_reference_image_tokens: bool = False) -> None:
    _materialize_tokenizer_link(lp, source, family, require_reference_image_tokens)
    _materialize_qwen_processor_link(lp, source, family, require_reference_image_tokens)


def _materialize_tokenizer_link(lp: Path, source: Path, family: str, require_reference_image_tokens: bool = False) -> None:
    """Expose a compatible tokenizer through tokenizer/ without copying files."""
    target_tok = lp / "tokenizer"
    try:
        resolved_source = source.resolve()
    except OSError:
        resolved_source = source

    if target_tok.exists() or target_tok.is_symlink():
        if _tokenizer_dir_matches_contract(target_tok, family, require_reference_image_tokens):
            return
        if target_tok.is_symlink():
            try:
                target_tok.unlink()
            except OSError:
                pass
        elif family != FLUX3_QWEN3VL_TOKENIZER_FAMILY or source.name != "text_encoder":
            raise ValueError(
                f"tokenizer/ exists but is not a compatible {family} tokenizer; remove or repair it"
            )

    try:
        target_resolved = target_tok.resolve()
    except OSError:
        target_resolved = target_tok
    if resolved_source == target_resolved:
        return
    if target_tok.exists() or target_tok.is_symlink():
        return
    try:
        if source.parent == lp:
            target_tok.symlink_to(source.name)
        elif source == lp:
            target_tok.symlink_to(".")
        else:
            target_tok.symlink_to(source)
    except OSError:
        pass


def _ensure_flux_tokenizer_available(
    local_path: str | Path | None,
    allow_downloads: bool = False,
    model_id: str | None = None,
    repo: str | None = None,
) -> None:
    """Ensure a model has the tokenizer contract its text encoder expects.

    Qwen-Image, FLUX.2 and FLUX.3 tokenizers look superficially alike but are
    not interchangeable: FLUX.3 in particular requires its official Qwen3-VL
    chat template. A missing or foreign tokenizer must fail loudly here instead
    of reaching generation and producing black images.
    """
    if not local_path:
        return
    try:
        lp = Path(local_path).resolve()
        if not lp.is_dir():
            return

        probe = model_id or lp.name
        family = qwen_flux_tokenizer_family_for_model(probe, repo=repo) or QWEN_IMAGE_TOKENIZER_FAMILY
        require_reference_tokens = qwen_flux_model_requires_reference_image_tokens(probe, repo=repo)
        label = {
            FLUX3_QWEN3VL_TOKENIZER_FAMILY: "FLUX.3 Klein",
            FLUX2_QWEN3_TOKENIZER_FAMILY: "FLUX.2 Klein",
        }.get(family, "Qwen-Image")

        compatible = _first_compatible_tokenizer_dir(lp, family, require_reference_tokens)
        if compatible is not None:
            _expose_compatible_tokenizer(lp, compatible, family, require_reference_tokens)
            return

        # Cross-model sharing is allowed only for an exact tokenizer-contract
        # match. FLUX.3 is deliberately excluded: its downloader must install
        # the tokenizer files shipped by the FLUX.3 repository itself.
        if family != FLUX3_QWEN3VL_TOKENIZER_FAMILY:
            shared = _find_local_qwen_tokenizer_path(
                exclude_dir=lp,
                required_family=family,
                require_reference_image_tokens=require_reference_tokens,
            )
            if shared is not None:
                _expose_compatible_tokenizer(lp, shared, family, require_reference_tokens)
                return

        requirement = {
            FLUX3_QWEN3VL_TOKENIZER_FAMILY: "the official Qwen3-VL tokenizer and chat template from the FLUX.3 repository",
            FLUX2_QWEN3_TOKENIZER_FAMILY: "the Qwen3 chat tokenizer from the FLUX.2 repository",
        }.get(family, "the Qwen-Image processor tokenizer")
        if require_reference_tokens:
            requirement += " with vision special tokens for reference-image editing"
        missing_message = (
            f"{label} tokenizer is missing or incompatible. It requires {requirement}. "
            "Re-download/repair the model from the Models tab, or tick Allow required downloads."
        )
        if not allow_downloads:
            raise ValueError(missing_message)

        try:
            _download_qwen_flux_tokenizer_files(repo or "", lp, family)
        except Exception as dl_err:
            raise ValueError(f"Could not download the compatible {label} tokenizer: {dl_err}") from dl_err

        compatible = _first_compatible_tokenizer_dir(lp, family, require_reference_tokens)
        if compatible is None:
            raise ValueError(missing_message)
        _expose_compatible_tokenizer(lp, compatible, family, require_reference_tokens)
    except ValueError:
        raise
    except Exception as e:
        print(f"[generator] WARN failed to ensure tokenizer for {local_path}: {e}", flush=True)


ANIMA_TOKENIZER_DIRS = ("tokenizer", "tokenizer_2")


def _ensure_anima_tokenizers(local_path: str | Path | None, repo: str, allow_downloads: bool = False) -> None:
    """Restore Anima's own Qwen3 (tokenizer/) and T5 (tokenizer_2/) tokenizers.

    Older downloads skipped both as "shared Qwen tokenizer" files and then
    linked tokenizer/ elsewhere; without tokenizer_2/ every prompt encodes as
    <unk> and the image ignores it. The two directories are a few MB.
    """
    if not local_path:
        return
    lp = Path(local_path).resolve()
    if not lp.is_dir():
        return
    if (lp / "split_files").is_dir():
        # Upstream ComfyUI copy: AnimaInitializer loads tokenizers from the Qwen3/T5 repos.
        return

    def _real_tokenizer(name: str) -> bool:
        d = lp / name
        return not d.is_symlink() and (d / "tokenizer.json").is_file() and (d / "tokenizer_config.json").is_file()

    if all(_real_tokenizer(name) for name in ANIMA_TOKENIZER_DIRS):
        return
    if not allow_downloads:
        raise ValueError(
            "Anima Turbo is missing its tokenizers (older download). Download the model again from the "
            "Models tab, or tick Allow required downloads in Generate → Advanced Settings."
        )
    for name in ANIMA_TOKENIZER_DIRS:
        if (lp / name).is_symlink():
            (lp / name).unlink()
    import hf_service
    from huggingface_hub import snapshot_download

    snapshot_download(
        repo_id=repo,
        allow_patterns=[f"{name}/*" for name in ANIMA_TOKENIZER_DIRS],
        local_dir=str(lp),
        token=hf_service.get_hf_token(),
    )
    if not all(_real_tokenizer(name) for name in ANIMA_TOKENIZER_DIRS):
        raise ValueError(f"Could not restore Anima's tokenizers from {repo}.")


def _krea_default_loras() -> list[dict]:
    paths = [
        ("krea2_turbo_3step_rank_64_lora_comfyui.safetensors", "krea2_turbo_3step_rank_64_lora_comfyui", 1.0),
        ("ideokrea_v1_lora_f16.safetensors", "ideokrea_v1_lora_f16", 0.6),
    ]
    if not all((ASSET_DIR / "lora_files" / filename).is_file() for filename, _, _ in paths):
        return []
    return [
        {
            "path": str(ASSET_DIR / "lora_files" / filename),
            "name": name,
            "scale": scale,
            "base_model": "krea2",
        }
        for filename, name, scale in paths
    ]


_DEFAULT_CHATML_TEMPLATE = (
    "{%- for message in messages -%}"
    "{{- '<|im_start|>' + message.role + '\\n' + message.content + '<|im_end|>\\n' -}}"
    "{%- endfor -%}"
    "{%- if add_generation_prompt -%}"
    "{{- '<|im_start|>assistant\\n' -}}"
    "{%- endif -%}"
)


def _ensure_tokenizer_chat_template(pipeline) -> None:
    """Ensure pipeline tokenizer has a valid chat_template for ChatML models."""
    try:
        tokenizers = []
        if hasattr(pipeline, "tokenizer") and pipeline.tokenizer is not None:
            tokenizers.append(pipeline.tokenizer)
        if hasattr(pipeline, "tokenizers") and isinstance(pipeline.tokenizers, dict):
            tokenizers.extend(pipeline.tokenizers.values())
        for tok in tokenizers:
            hf = getattr(tok, "tokenizer", tok)
            if hasattr(hf, "chat_template") and not getattr(hf, "chat_template", None):
                hf.chat_template = _DEFAULT_CHATML_TEMPLATE
    except Exception:
        pass


_RAW_TOKENIZER_CACHE_MAX = 4
_RAW_TOKENIZER_CACHE: "OrderedDict[tuple, object]" = OrderedDict()
_RAW_TOKENIZER_LOCK = threading.Lock()


def _raw_tokenizer_cache_key(tokenizer_path, tokenizer_class: str, chat_template) -> tuple:
    root = Path(tokenizer_path)
    try:
        root = root.resolve()
    except OSError:
        pass
    stamps = []
    for name in ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt"):
        try:
            st = (root / name).stat()
            stamps.append((name, st.st_size, st.st_mtime_ns))
        except OSError:
            continue
    return (str(root), tokenizer_class, chat_template, tuple(stamps))


try:
    from mflux.models.common.tokenizer.tokenizer_loader import TokenizerLoader
    from mflux.models.flux2.weights.flux2_weight_definition import Flux2KleinWeightDefinition

    # 1. Ensure Flux2KleinWeightDefinition.get_tokenizers supplies fallback_subdirs
    _orig_flux2_get_tokenizers = Flux2KleinWeightDefinition.get_tokenizers

    def _patched_flux2_get_tokenizers():
        defs = _orig_flux2_get_tokenizers()
        for d in defs:
            if d.fallback_subdirs is None:
                d.fallback_subdirs = ["text_encoder", "processor", "."]
            else:
                for candidate in ("text_encoder", "processor", "."):
                    if candidate not in d.fallback_subdirs:
                        d.fallback_subdirs.append(candidate)
        return defs

    Flux2KleinWeightDefinition.get_tokenizers = _patched_flux2_get_tokenizers

    # 2. Also patch QwenWeightDefinition if available
    try:
        from mflux.models.qwen.weights.qwen_weight_definition import QwenWeightDefinition
        _orig_qwen_get_tokenizers = QwenWeightDefinition.get_tokenizers

        def _patched_qwen_get_tokenizers():
            defs = _orig_qwen_get_tokenizers()
            for d in defs:
                if d.fallback_subdirs is None:
                    d.fallback_subdirs = ["processor", "text_encoder", "."]
                else:
                    for candidate in ("processor", "text_encoder", "."):
                        if candidate not in d.fallback_subdirs:
                            d.fallback_subdirs.append(candidate)
            return defs

        QwenWeightDefinition.get_tokenizers = _patched_qwen_get_tokenizers
    except Exception:
        pass

    # 3. Patch TokenizerLoader._resolve_fallback_path to support text_encoder / processor
    # and fallback to any installed local Qwen tokenizer if missing
    _orig_resolve_fallback_path = TokenizerLoader._resolve_fallback_path

    @staticmethod
    def _safe_resolve_fallback_path(
        root_path: Path,
        fallback_subdirs: list[str] | None,
        tokenizer_class: str,
    ) -> Path | None:
        subdirs = list(fallback_subdirs or [])
        for d in ("text_encoder", "processor", "."):
            if d not in subdirs:
                subdirs.append(d)

        res = _orig_resolve_fallback_path(root_path, subdirs, tokenizer_class)
        if res is not None:
            return res

        # Cross-model zero-duplication fallback for Qwen2Tokenizer / Qwen2TokenizerFast.
        # It is strictly family-aware: a lookalike Qwen tokenizer must never be
        # substituted for FLUX.2/FLUX.3 merely because the tokenizer_class matches.
        if tokenizer_class in ("Qwen2Tokenizer", "Qwen2TokenizerFast"):
            required_family = qwen_flux_tokenizer_family_for_model(root_path.name)
            if required_family is not None:
                qwen_path = _find_local_qwen_tokenizer_path(
                    required_family=required_family,
                    require_reference_image_tokens=qwen_flux_model_requires_reference_image_tokens(root_path.name),
                )
                if qwen_path and TokenizerLoader._is_tokenizer_loadable(qwen_path, tokenizer_class):
                    return qwen_path

        return None

    TokenizerLoader._resolve_fallback_path = _safe_resolve_fallback_path

    # 4. Patch TokenizerLoader._load_raw_tokenizer to supply fallback chat_template
    #    and to reuse tokenizers across pipeline reloads: every transformers fast
    #    tokenizer build leaves ~40 MB of native heap behind even once freed, and
    #    mflux builds the Qwen tokenizer twice per load (probe + real), so each
    #    LoRA toggle or model switch grew the footprint by ~85 MB.
    _orig_load_raw_tokenizer = TokenizerLoader._load_raw_tokenizer

    @staticmethod
    def _safe_load_raw_tokenizer(
        tokenizer_path: Path,
        tokenizer_class: str,
        chat_template: str | None = None,
    ):
        key = _raw_tokenizer_cache_key(tokenizer_path, tokenizer_class, chat_template)
        with _RAW_TOKENIZER_LOCK:
            cached = _RAW_TOKENIZER_CACHE.get(key)
            if cached is not None:
                _RAW_TOKENIZER_CACHE.move_to_end(key)
                return cached
        raw_tok = _orig_load_raw_tokenizer(tokenizer_path, tokenizer_class, chat_template)
        if hasattr(raw_tok, "chat_template") and not getattr(raw_tok, "chat_template", None):
            raw_tok.chat_template = _DEFAULT_CHATML_TEMPLATE
        with _RAW_TOKENIZER_LOCK:
            _RAW_TOKENIZER_CACHE[key] = raw_tok
            while len(_RAW_TOKENIZER_CACHE) > _RAW_TOKENIZER_CACHE_MAX:
                _RAW_TOKENIZER_CACHE.popitem(last=False)
        return raw_tok

    TokenizerLoader._load_raw_tokenizer = _safe_load_raw_tokenizer

    # 5. Patch Flux3PromptEncoder to guarantee ChatML template fallback, minimum padding, and non-empty text_ids
    try:
        from mflux.models.flux3.model.flux3_text_encoder.prompt_encoder import Flux3PromptEncoder
        _orig_flux3_tokenize = Flux3PromptEncoder.tokenize

        @staticmethod
        def _safe_flux3_tokenize(prompt: str, tokenizer) -> tuple:
            import math
            import mlx.core as mx
            hf = getattr(tokenizer, "tokenizer", tokenizer)
            if hasattr(hf, "chat_template") and not getattr(hf, "chat_template", None):
                hf.chat_template = _DEFAULT_CHATML_TEMPLATE
            try:
                inp_ids, att_mask = _orig_flux3_tokenize(prompt, tokenizer)
                if inp_ids.ndim == 2 and inp_ids.shape[1] >= getattr(Flux3PromptEncoder, "PAD_MULTIPLE", 80):
                    return inp_ids, att_mask
            except Exception:
                pass
            text = f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"
            cap = getattr(Flux3PromptEncoder, "MAX_LENGTH", 4096)
            pad_mult = getattr(Flux3PromptEncoder, "PAD_MULTIPLE", 80)
            try:
                real = len(hf(text, truncation=True, max_length=cap)["input_ids"])
            except Exception:
                real = pad_mult
            length = max(pad_mult, min(math.ceil(real / pad_mult) * pad_mult, cap))
            tokens = hf(text, return_tensors="np", padding="max_length", truncation=True, max_length=length)
            input_ids = np.asarray(tokens["input_ids"])
            if input_ids.ndim == 0:
                input_ids = input_ids.reshape(1, 1)
            elif input_ids.ndim == 1:
                input_ids = input_ids.reshape(1, -1)
            raw_mask = tokens.get("attention_mask") if isinstance(tokens, dict) else getattr(tokens, "attention_mask", None)
            if raw_mask is not None:
                att_mask = np.asarray(raw_mask)
                if att_mask.ndim == 0:
                    att_mask = att_mask.reshape(1, 1)
                elif att_mask.ndim == 1:
                    att_mask = att_mask.reshape(1, -1)
            else:
                att_mask = np.ones_like(input_ids)
            if input_ids.shape[1] < length:
                raw_pad = getattr(hf, "pad_token_id", 0)
                pad_id = int(raw_pad) if isinstance(raw_pad, (int, np.integer)) else 0
                pad_width = length - input_ids.shape[1]
                input_ids = np.pad(input_ids, ((0, 0), (0, pad_width)), mode="constant", constant_values=pad_id)
                att_mask = np.pad(att_mask, ((0, 0), (0, pad_width)), mode="constant", constant_values=0)
            return mx.array(input_ids), mx.array(att_mask)

        Flux3PromptEncoder.tokenize = _safe_flux3_tokenize

        _orig_prepare_text_ids = Flux3PromptEncoder.prepare_text_ids

        @staticmethod
        def _safe_prepare_text_ids(length: int):
            return _orig_prepare_text_ids(max(1, length))

        Flux3PromptEncoder.prepare_text_ids = _safe_prepare_text_ids

        # 6. Patch Flux3PosEmbed.__call__ against empty ids and broadcasting mismatch
        from mflux.models.flux3.model.flux3_transformer.flux3_pos_embed import Flux3PosEmbed
        _orig_flux3_pos_embed_call = Flux3PosEmbed.__call__

        def _safe_flux3_pos_embed_call(self, ids):
            import mlx.core as mx
            if ids.size == 0 or (hasattr(ids, "shape") and len(ids.shape) > 0 and ids.shape[0] == 0):
                dim_total = sum(d // 2 for d in getattr(self, "axes_dim", (32, 32, 32, 32)))
                return mx.zeros((0, dim_total), dtype=mx.float32), mx.zeros((0, dim_total), dtype=mx.float32)
            return _orig_flux3_pos_embed_call(self, ids)

        Flux3PosEmbed.__call__ = _safe_flux3_pos_embed_call
    except Exception as _f3_tok_err:
        print(f"[generator] WARN failed to patch Flux3 text/pos modules: {_f3_tok_err}", flush=True)
except Exception as _tok_patch_err:
    print(f"[generator] WARN failed to patch TokenizerLoader: {_tok_patch_err}", flush=True)



def cleanup_orphan_artifacts(max_age_seconds: float = 3600.0) -> int:
    cutoff = time.time() - max(0.0, float(max_age_seconds))
    removed = 0
    try:
        for path in list(GENERATED_DIR.glob("*.raw.png")):
            try:
                if path.stat().st_mtime >= cutoff:
                    continue
                path.unlink()
                removed += 1
            except OSError:
                pass

        for path in list(GENERATED_DIR.iterdir()):
            if not path.is_file():
                continue
            if path.suffix.lower() not in (".png", ".jpg", ".jpeg"):
                continue
            if not re.fullmatch(r"[a-f0-9]{32}", path.stem):
                continue
            sidecar = GENERATED_DIR / f"{path.stem}.json"
            if sidecar.exists():
                continue
            # The image write is durable before the sidecar write. A crash in
            # that window used to turn a finished render into an "orphan" this
            # sweep deleted after an hour. Rebuild the sidecar from the image
            # instead; gallery images are never deleted by housekeeping.
            try:
                meta = extract_image_metadata(path)
                # The image id is the filename stem; _load_image_meta rejects a
                # sidecar whose id does not match, so a repaired sidecar must
                # carry it even when the PNG has no embedded generation tags.
                meta["id"] = path.stem
                meta.setdefault("created_at", path.stat().st_mtime)
                atomic_write_json(sidecar, meta)
                continue
            except Exception:
                pass
            try:
                if path.stat().st_mtime >= cutoff:
                    continue
                path.unlink()
                removed += 1
            except OSError:
                pass

        # Interrupted image/JSON/raw writes are never resumed. Sweep their
        # temp and diagnostic siblings too; otherwise they accumulate forever.
        for pattern in ("*.tmp", "*.part*", "*.diaglog"):
            for path in list(GENERATED_DIR.glob(pattern)):
                try:
                    if path.is_file() and path.stat().st_mtime < cutoff:
                        path.unlink()
                        removed += 1
                except OSError:
                    pass
    except OSError:
        pass
    return removed


DEFAULT_MODEL = "mlx-community/flux2-klein-4b-4bit"
DEFAULT_MODEL_ID = "flux2-klein-4b"

# Qwen-Image 2.1 sampler name -> mflux scheduler id. "linear" is mflux's native
# default and renders saturated mono-color subjects correctly; the euler
# empirical-mu scheduler collapses them to magenta/green.
_QWEN_SCHEDULERS = {
    "linear": "linear",
    "euler": "flow_match_euler_discrete",
}
_MAX_PROMPT_BYTES = 128 * (1 << 10)

KREA2_FULL_REPO = "Ouinche/krea2-turbo-mflux-q4-full"
KREA2_INSTALL_DIR_NAME = "krea2-turbo"
KREA2_LEGACY_DIR_NAME = "krea2-turbo-q4"


MODELS = {
    "flux2-klein-4b": {
        "id": "flux2-klein-4b",
        "engine": "mflux",
        "label": "FLUX.2-klein 4B",
        "size_gb": 4.3,
        "repo": "mlx-community/flux2-klein-4b-4bit",
        "civitai_model_id": 2387000,
        "civitai_version_id": 2684089,
        "civitai_model_name": "FLUX.2-klein 4B",
        "civitai_version_name": "4-bit",
        "sha256": "D9055F16B1",
        "ecosystem": "FLUX.2",
        "is_distilled": True,
        "default_steps": 4,
        "default_width": 512,
        "default_height": 768,
        "default_guidance": 1.0,
        "supports_guidance": True,
        "supports_negative": False,
        "supports_loras": True,
        "supports_multi_reference": True,
        "supports_ref": True,
        "max_reference_images": 10,
        "supports_fast_vae": True,
        "lora_format": "FLUX.2",
        "samplers": ["flow_match_euler_discrete", "euler"],
        "default_sampler": "flow_match_euler_discrete",
        "presets": [
            {"id": "draft", "label": "⚡ Fast Draft 512×768 (~56s)", "width": 512, "height": 768, "steps": 4},
            {"id": "fast", "label": "⚡ Fast 768×768 (~90s)", "width": 768, "height": 768, "steps": 4},
            {"id": "quality", "label": "✦ Quality 1024×1024 (~2min)", "width": 1024, "height": 1024, "steps": 4},
        ],
    },
    "flux2-klein-9b": {
        "id": "flux2-klein-9b",
        "engine": "mflux",
        "label": "FLUX.2-klein 9B",
        "size_gb": 8.9,
        "repo": "mlx-community/flux2-klein-9b-4bit",
        "civitai_model_id": 2387000,
        "civitai_version_id": 2684090,
        "civitai_model_name": "FLUX.2-klein 9B",
        "civitai_version_name": "4-bit",
        "ecosystem": "FLUX.2",
        "default_steps": 4,
        "default_width": 512,
        "default_height": 768,
        "is_distilled": True,
        "default_guidance": 1.0,
        "supports_guidance": True,
        "supports_negative": False,
        "supports_loras": True,
        "supports_multi_reference": True,
        "supports_ref": True,
        "max_reference_images": 10,
        "supports_fast_vae": True,
        "lora_format": "FLUX.2",
        "samplers": ["flow_match_euler_discrete", "euler"],
        "default_sampler": "flow_match_euler_discrete",
        "presets": [
            {"id": "draft", "label": "⚡ Fast Draft 512×768 (~110s)", "width": 512, "height": 768, "steps": 4},
            {"id": "fast", "label": "⚡ Fast 768×768", "width": 768, "height": 768, "steps": 4},
            {"id": "quality", "label": "✦ Quality 1024×1024", "width": 1024, "height": 1024, "steps": 4},
        ],
    },
    "flux3-klein": {
        "id": "flux3-klein",
        "engine": "mflux",
        "label": "FLUX.3-klein 5.6B",
        "size_gb": 5.6,
        "repo": "zimageapp/FLUX-3-Klein-MLX-Q4",
        "ecosystem": "FLUX.3",
        # Export manifests name the architecture ("flux-3-image-klein"), not
        # this registry id, and the package ships no root model_index.json --
        # so directory-name heuristics cannot identify an install. These
        # declared names let _auto_bind_unbound_model recover an install that
        # lost its model_paths registration.
        "identity": ["flux-3-image-klein"],
        "is_distilled": True,
        "default_steps": 16,
        "max_steps": 24,
        "default_width": 768,
        "default_height": 512,
        "default_guidance": 1.0,
        "supports_guidance": False,
        "supports_negative": False,
        "supports_loras": False,
        "supports_multi_reference": True,
        "supports_ref": True,
        "max_reference_images": 10,
        "supports_fast_vae": False,
        "supports_bounding_box": True,
        "lora_format": "FLUX.3",
        "samplers": ["flow_match_euler_discrete", "euler"],
        "default_sampler": "flow_match_euler_discrete",
        "presets": [
            {"id": "fast", "label": "⚡ Fast 512×512", "width": 512, "height": 512, "steps": 16},
            {"id": "balanced", "label": "✦ Balanced 768×512", "width": 768, "height": 512, "steps": 16},
            {"id": "quality", "label": "✦ Quality 1024×1024", "width": 1024, "height": 1024, "steps": 16},
        ],
    },
    "moss-image-sft": {
        "id": "moss-image-sft",
        "engine": "moss",
        "label": "MOSS-Image SFT 5B",
        "size_gb": 7.5,
        "repo": "mflux-community/moss-image-sft-mflux-q4",
        # The install task strips the upstream 16.79 GB bf16 text_encoder/ from
        # this repo: the engine's primary encoder is its MLX q8-g64 conversion,
        # downloaded from te_mlx_repo into te_mlx_sibling (a directory NEXT TO
        # the model dir, which _mlx_te_dir auto-detects). The bf16 torch
        # reference encoder therefore no longer ships with fresh installs and
        # MOSS_TE_MLX=off has nothing local to fall back to -- that escape
        # hatch needs the full upstream snapshot instead. File total after the
        # strip: 10.4 GB upstream + 10.0 GB MLX encoder.
        "te_mlx_repo": "Ouinche/moss-image-qwen3.5-te-mlx-q8g64",
        "te_mlx_sibling": "qwen3_5-te-q8g64",
        "ecosystem": "MOSS",
        "is_distilled": False,
        "default_steps": 50,
        "default_width": 1024,
        "default_height": 1024,
        "default_guidance": 3.0,
        "supports_guidance": True,
        "supports_negative": True,
        "supports_loras": True,
        "supports_multi_reference": False,
        "supports_ref": False,
        "max_reference_images": 0,
        "supports_fast_vae": False,
        "supports_bounding_box": True,
        "lora_format": "MOSS",
        "samplers": ["flow_match_euler_discrete", "euler"],
        "default_sampler": "flow_match_euler_discrete",
        "presets": [
            {"id": "dmd4", "label": "⚡ MOSS DMD 4×512×512", "width": 512, "height": 512, "steps": 4},
            {"id": "dmd8", "label": "⚡ MOSS DMD 8×1024×1024", "width": 1024, "height": 1024, "steps": 8},
            {"id": "fast", "label": "⚡ Fast 512×512", "width": 512, "height": 512, "steps": 25},
            {"id": "balanced", "label": "✦ Balanced 1024×1024", "width": 1024, "height": 1024, "steps": 50},
            {"id": "quality", "label": "✦ Quality 1024×1024 (50st)", "width": 1024, "height": 1024, "steps": 50},
        ],
    },
    "moss-image-base": {
        "id": "moss-image-base",
        "engine": "moss",
        "label": "MOSS-Image Base 5B",
        "size_gb": 25.4,
        "repo": "OpenMOSS-Team/MOSS-Image-Base",
        "ecosystem": "MOSS",
        "is_distilled": False,
        "default_steps": 50,
        "default_width": 1024,
        "default_height": 1024,
        "default_guidance": 3.0,
        "supports_guidance": True,
        "supports_negative": True,
        "supports_loras": True,
        "supports_multi_reference": False,
        "supports_ref": False,
        "max_reference_images": 0,
        "supports_fast_vae": False,
        "supports_bounding_box": True,
        "lora_format": "MOSS",
        "samplers": ["flow_match_euler_discrete", "euler"],
        "default_sampler": "flow_match_euler_discrete",
        "presets": [
            {"id": "fast", "label": "⚡ Fast 512×512", "width": 512, "height": 512, "steps": 25},
            {"id": "balanced", "label": "✦ Balanced 1024×1024", "width": 1024, "height": 1024, "steps": 50},
            {"id": "quality", "label": "✦ Quality 1024×1024 (50st)", "width": 1024, "height": 1024, "steps": 50},
        ],
    },
    "kromoss": {
        "id": "kromoss",
        "engine": "moss",
        "label": "Kromoss 5B",
        "size_gb": 14.3,
        "repo": "Ouinche/kromoss-mlx-q4",
        "te_mlx_repo": "Ouinche/moss-image-qwen3.5-te-mlx-q8g64",
        "te_mlx_sibling": "qwen3_5-te-q8g64",
        "ecosystem": "MOSS",
        "is_distilled": False,
        "default_steps": 8,
        "default_width": 1024,
        "default_height": 1024,
        "default_guidance": 1.0,
        "supports_guidance": True,
        "supports_negative": True,
        "supports_loras": True,
        "supports_multi_reference": False,
        "supports_ref": False,
        "max_reference_images": 0,
        "supports_fast_vae": False,
        "supports_bounding_box": True,
        "lora_format": "MOSS",
        "samplers": ["flow_match_euler_discrete", "euler"],
        "default_sampler": "flow_match_euler_discrete",
        "presets": [
            {"id": "dmd8", "label": "⚡ Kromoss DMD 8×1024×1024", "width": 1024, "height": 1024, "steps": 8},
            {"id": "fast", "label": "⚡ Fast 512×512", "width": 512, "height": 512, "steps": 25},
            {"id": "balanced", "label": "✦ Balanced 1024×1024", "width": 1024, "height": 1024, "steps": 50},
            {"id": "quality", "label": "✦ Quality 1024×1024 (50st)", "width": 1024, "height": 1024, "steps": 50},
        ],
    },
    "flux1-schnell": {
        "id": "flux1-schnell",
        "engine": "mflux",
        "label": "FLUX.1-schnell",
        "size_gb": 9.0,
        "repo": "mflux-community/flux-1-schnell-mflux-q4",
        "ecosystem": "FLUX.1",
        "is_distilled": True,
        "default_steps": 4,
        "default_width": 512,
        "default_height": 768,
        "default_guidance": 1.0,
        "supports_guidance": True,
        "supports_negative": False,
        "supports_loras": True,
        "supports_multi_reference": False,
        "supports_ref": True,
        "max_reference_images": 1,
        "supports_controlnet": True,
        "controlnet_repo": "mflux-community/flux-1-schnell-controlnet-canny-mflux-q4",
        "controlnet_mode": "canny",
        "supports_fast_vae": True,
        "lora_format": "FLUX.1",
        "samplers": ["flow_match_euler_discrete", "euler"],
        "default_sampler": "flow_match_euler_discrete",
        "presets": [
            {"id": "draft", "label": "⚡ Fast Draft 512×768", "width": 512, "height": 768, "steps": 4},
            {"id": "fast", "label": "⚡ Fast 768×768", "width": 768, "height": 768, "steps": 4},
            {"id": "quality", "label": "✦ Quality 1024×1024", "width": 1024, "height": 1024, "steps": 4},
        ],
    },
    "juggernaut-xl-lightning": {
        "id": "juggernaut-xl-lightning",
        "label": "Juggernaut XL Lightning (MLX)",
        "size_gb": 12.9,
        "repo": "RunDiffusion/Juggernaut-XL-Lightning",
        "model_dir": ASSET_DIR / "models" / "juggernaut-xl-lightning",
        "engine": "sdxl",
        "civitai_version_id": 357609,
        "civitai_model_id": 133005,
        "civitai_model_name": "Juggernaut XL",
        "civitai_version_name": "V9+RDPhoto2-Lightning_4S",
        "sha256": "357609",
        "ecosystem": "SDXL",
        "default_steps": 6,
        "default_width": 512,
        "default_height": 768,
        "default_guidance": 1.8,
        "supports_guidance": True,
        "supports_negative": True,
        "supports_loras": True,
        "supports_ref": False,
        "max_reference_images": 0,
        "supports_fast_vae": True,
        "samplers": ["dpmpp_singlestep_karras", "dpmpp_sde_karras", "euler_trailing", "dpmpp_2m_karras", "euler_a_substep", "euler_a", "euler", "ddim"],
        "lora_format": "SDXL",
        "is_distilled": True,
        "presets": [
            {"id": "draft", "label": "⚡ Fast Draft 512×768 (~10s)", "width": 512, "height": 768, "steps": 6, "sampler": "dpmpp_singlestep_karras", "guidance": 1.8, "cache_interval": 2},
            {"id": "photo", "label": "✦ Carré 1024×1024 (~70s)", "width": 1024, "height": 1024, "steps": 6, "sampler": "dpmpp_singlestep_karras", "guidance": 1.8, "cache_interval": 1},
            {"id": "portrait", "label": "✦ Portrait 832×1216 (~60s)", "width": 832, "height": 1216, "steps": 6, "sampler": "dpmpp_singlestep_karras", "guidance": 1.8, "cache_interval": 1},
            {"id": "cinematic", "label": "✦ Cinématique 1216×832 (~45s)", "width": 1216, "height": 832, "steps": 6, "sampler": "dpmpp_singlestep_karras", "guidance": 1.8, "cache_interval": 1},
            {"id": "fast", "label": "⚡ Fast 6-step DeepCache 1024×1024", "width": 1024, "height": 1024, "steps": 6, "sampler": "dpmpp_singlestep_karras", "guidance": 1.8, "cache_interval": 2},
        ],
    },
    "realvis-xl-v5-lightning": {
        "id": "realvis-xl-v5-lightning",
        "label": "RealVisXL V5.0 Lightning (MLX)",
        "size_gb": 12.9,
        "repo": "SG161222/RealVisXL_V5.0_Lightning",
        "model_dir": ASSET_DIR / "models" / "realvis-xl-v5-lightning",
        "engine": "sdxl",
        "civitai_version_id": 361593,
        "civitai_model_id": 139562,
        "civitai_model_name": "RealVisXL V5.0",
        "civitai_version_name": "V5.0 Lightning",
        "sha256": "B620C6B8D3",
        "ecosystem": "SDXL",
        "default_steps": 6,
        "default_width": 512,
        "default_height": 768,
        "default_guidance": 1.0,
        "supports_guidance": True,
        "supports_negative": True,
        "supports_loras": True,
        "supports_ref": False,
        "max_reference_images": 0,
        "supports_fast_vae": True,
        "samplers": ["euler_trailing", "dpmpp_2m_karras", "euler_a_substep", "euler_a", "euler", "ddim"],
        "lora_format": "SDXL",
        "is_distilled": True,
        "presets": [
            {"id": "draft", "label": "⚡ Fast Draft 512×768 (~16s)", "width": 512, "height": 768, "steps": 6, "sampler": "euler_trailing", "guidance": 1.0, "cache_interval": 1},
            {"id": "photo", "label": "✦ Carré 1024×1024 (~56s)", "width": 1024, "height": 1024, "steps": 6, "sampler": "euler_trailing", "guidance": 1.0, "cache_interval": 1},
            {"id": "portrait", "label": "✦ Portrait 832×1216 (~1.8min)", "width": 832, "height": 1216, "steps": 6, "sampler": "euler_trailing", "guidance": 1.0, "cache_interval": 1},
        ],
    },
    "realvis-xl-v5": {
        "id": "realvis-xl-v5",
        "label": "RealVisXL V5.0 Standard / Hyper-SD",
        "size_gb": 12.9,
        "repo": "SG161222/RealVisXL_V5.0",
        "model_dir": ASSET_DIR / "models" / "realvis-xl-v5",
        "engine": "sdxl",
        "civitai_version_id": 361592,
        "civitai_model_id": 139562,
        "civitai_model_name": "RealVisXL V5.0",
        "civitai_version_name": "V5.0",
        "sha256": "D7E84FE269",
        "ecosystem": "SDXL",
        "default_steps": 25,
        "default_width": 512,
        "default_height": 768,
        "default_guidance": 4.5,
        "supports_guidance": True,
        "supports_negative": True,
        "supports_loras": True,
        "supports_ref": False,
        "max_reference_images": 0,
        "supports_fast_vae": True,
        "samplers": ["dpmpp_2m_karras", "euler_a", "euler", "euler_trailing", "ddim"],
        "lora_format": "SDXL",
        "is_distilled": False,
        "presets": [
            {"id": "draft", "label": "⚡ Hyper-SD 8-step Draft 512×768 (~45s)", "width": 512, "height": 768, "steps": 8, "sampler": "euler_trailing", "guidance": 5.0, "cache_interval": 1, "loras": [{"path": "Hyper-SDXL-8steps-CFG-lora.safetensors", "scale": 1.0}]},
            {"id": "photo", "label": "✦ Carré 1024×1024 (25 steps)", "width": 1024, "height": 1024, "steps": 25, "sampler": "dpmpp_2m_karras", "guidance": 4.5, "cache_interval": 2},
            {"id": "portrait", "label": "✦ Portrait 832×1216 (25 steps)", "width": 832, "height": 1216, "steps": 25, "sampler": "dpmpp_2m_karras", "guidance": 4.5, "cache_interval": 2},
        ],
    },
    "juggernaut-xi": {
        "id": "juggernaut-xi",
        "label": "Juggernaut XI v11 (MLX)",
        "size_gb": 19.5,
        "repo": "RunDiffusion/Juggernaut-XI-v11",
        "model_dir": ASSET_DIR / "models" / "juggernaut-xi",
        "engine": "sdxl",
        "civitai_version_id": 782002,
        "civitai_model_id": 133005,
        "civitai_model_name": "Juggernaut XL",
        "civitai_version_name": "XI",
        "sha256": "782002",
        "ecosystem": "SDXL",
        "default_steps": 25,
        "default_width": 512,
        "default_height": 768,
        "default_guidance": 4.0,
        "supports_guidance": True,
        "supports_negative": True,
        "supports_loras": True,
        "supports_ref": False,
        "max_reference_images": 0,
        "supports_fast_vae": True,
        "samplers": ["dpmpp_2m_karras", "euler_a_substep", "euler_a", "euler", "euler_trailing", "ddim"],
        "lora_format": "SDXL",
        "is_distilled": False,
        "presets": [
            {"id": "draft", "label": "⚡ Hyper-SD 8-step Draft 512×768 (~49s)", "width": 512, "height": 768, "steps": 8, "sampler": "euler_trailing", "guidance": 5.0, "cache_interval": 1, "loras": [{"path": "Hyper-SDXL-8steps-CFG-lora.safetensors", "scale": 1.0}]},
            {"id": "photo", "label": "✦ Carré 1024×1024 (25 steps)", "width": 1024, "height": 1024, "steps": 25, "sampler": "dpmpp_2m_karras", "guidance": 4.0, "cache_interval": 2},
            {"id": "portrait", "label": "✦ Portrait 832×1216 (25 steps)", "width": 832, "height": 1216, "steps": 25, "sampler": "dpmpp_2m_karras", "guidance": 4.0, "cache_interval": 2},
        ],
    },
    "ideogram-4.6-dev-fp8": {
        "id": "ideogram-4.6-dev-fp8",
        "engine": "mflux",
        "label": "Ideogram 4.6 Dev Q4 8.7B",
        "size_gb": 9.9,
        "repo": "Ouinche/Ideogram-4.6-dev-MLX-4bit",
        "repo_subdir": "image-model-mixed",
        "magic_prompt_subdir": "magic-prompt",
        "magic_prompt_sibling": "ideogram-4.6-magic-prompt-q4",
        "magic_prompt_sibling_size_gb": 5.5,
        "ecosystem": "Ideogram 4",
        "is_distilled": False,
        "diffusers_layout": True,
        "default_steps": 12,
        "conditional_default_steps": {"text_to_image": 12, "reference": 12},
        "max_steps": 48,
        "default_width": 1024,
        "default_height": 1024,
        "default_guidance": 1.0,
        "supports_guidance": False,
        "supports_negative": False,
        "supports_loras": True,
        "lora_format": "Ideogram 4.6",
        "supports_multi_reference": True,
        "supports_ref": True,
        "max_reference_images": 3,
        "supports_fast_vae": False,
        "supports_bounding_box": True,
        "supports_magic_prompt": True,
        "samplers": ["linear"],
        "default_sampler": "linear",
        "max_side": 2048,
        "presets": [
            {"id": "turbo", "label": "⚡ Turbo 1024×1024 (12 steps)", "width": 1024, "height": 1024, "steps": 12},
        ],
    },
    "z-image-turbo": {
        "id": "z-image-turbo",
        "engine": "mflux",
        "label": "Z-Image Turbo 6B",
        "size_gb": 5.5,
        "repo": "filipstrand/Z-Image-Turbo-mflux-4bit",
        "civitai_model_id": 2168935,
        "civitai_version_id": 2442439,
        "civitai_model_name": "Z Image Turbo",
        "civitai_version_name": "Turbo",
        "sha256": "2407613050",
        "ecosystem": "ZImageTurbo",
        "is_distilled": True,
                # 8 -> 6 steps, measured 2026-09-29 on this M1 16GB. 6/8 steps is a
        # 1.30-1.32x saving. Six steps was ALREADY shipped as the "draft" preset
        # at 512x768, so this is not a new quality level there; at 1024x1024 and
        # 1280x720 the side-by-side sheets are near-identical. At 512x768 six
        # steps is mildly smoother on fine texture (PSNR 26.9/27.1 dB, i.e. a
        # different image rather than a degraded one). Revert is this one number.
"default_steps": 6,
        "default_width": 512,
        "default_height": 768,
        "default_guidance": None,
        "supports_guidance": False,
        "supports_negative": False,
        "supports_loras": True,
        "supports_ref": True,
        "max_reference_images": 1,
        "supports_controlnet": True,
        "controlnet_repo": "mflux-community/z-image-turbo-controlnet-union-2-1-mflux-q4",
        "controlnet_mode": "union",
        "supports_fast_vae": True,
        "lora_format": "Z-Image",
        "samplers": ["linear", "flow_match_euler_discrete", "euler"],
        "default_sampler": "linear",
        "presets": [
            {"id": "draft", "label": "⚡ Fast Draft 512×768 (~1.5min)", "width": 512, "height": 768, "steps": 6},
            {"id": "turbo", "label": "✦ Turbo 1024×1024 (~4.9min)", "width": 1024, "height": 1024, "steps": 6},
            {"id": "wide", "label": "✦ Wide HD 1280×720 (~4.9min)", "width": 1280, "height": 720, "steps": 6},
        ],
    },
    "ernie-image-turbo": {
        "id": "ernie-image-turbo",
        "engine": "mflux",
        "label": "ERNIE-Image Turbo 8B",
        "size_gb": 6.6,
        "repo": "mflux-community/ernie-image-turbo-mflux-q4",
        "civitai_model_id": None,
        "ecosystem": "ERNIE-Image",
        "is_distilled": True,
        "default_steps": 8,
        "default_width": 1024,
        "default_height": 1024,
        "default_guidance": 1.0,
        "supports_guidance": False,
        "supports_negative": False,
        "supports_loras": True,
        "lora_format": "ERNIE-Image",
        "supports_ref": True,
        "max_reference_images": 1,
        "supports_fast_vae": False,
        "supports_controlnet": False,
        "samplers": ["linear", "flow_match_euler_discrete", "euler"],
        "default_sampler": "linear",
        "max_side": 2048,
        "presets": [
            {"id": "draft", "label": "⚡ Fast Draft 512×768 (8 steps)", "width": 512, "height": 768, "steps": 8},
            {"id": "turbo", "label": "✦ Turbo Square 1024×1024 (8 steps)", "width": 1024, "height": 1024, "steps": 8},
            {"id": "wide", "label": "✦ Wide 16:9 1024×576 (8 steps)", "width": 1024, "height": 576, "steps": 8},
        ],
    },
    "ming-image-design": {
        "id": "ming-image-design",
        "engine": "ming",
        "label": "Ming Design 0.2 24.9B",
        "size_gb": 20.0,
        "repo": "Ouinche/Ming-Image-0.2-Design-MLX-4bit-experimental",
        "civitai_model_id": None,
        "ecosystem": "MingImage",
        "is_distilled": False,
        "default_steps": 12,
        "default_width": 1024,
        "default_height": 1024,
        "default_guidance": 1.0,
        "supports_guidance": True,
        "supports_negative": False,
        "supports_loras": False,
        "supports_ref": False,
        "supports_transparent": True,
        "supports_fast_vae": False,
        "supports_controlnet": False,
        "samplers": ["flow_match_euler_discrete"],
        "default_sampler": "flow_match_euler_discrete",
        "max_side": 2560,
        "expose_dimension_presets": True,
        "presets": [
            {"id": "design", "label": "⚡ Fast square 1024×1024 (12 steps)", "width": 1024, "height": 1024, "steps": 12, "guidance": 1.0, "size_name_key": "params.size.name.standard"},
            {"id": "standard", "label": "◆ Official 1:1 2048×2048 (12 steps)", "width": 2048, "height": 2048, "steps": 12, "guidance": 1.0, "size_name_key": "params.size.name.large"},
            {"id": "wide", "label": "◆ Official 16:9 2560×1440 (12 steps)", "width": 2560, "height": 1440, "steps": 12, "guidance": 1.0, "size_name_key": "params.size.name.wide"},
            {"id": "classic", "label": "◆ Official 4:3 2432×1824 (12 steps)", "width": 2432, "height": 1824, "steps": 12, "guidance": 1.0, "size_name_key": "params.size.name.photo"},
            {"id": "portrait", "label": "◆ Official 2:3 1664×2496 (12 steps)", "width": 1664, "height": 2496, "steps": 12, "guidance": 1.0, "size_name_key": "params.size.name.social"},
        ],
    },
    "ming-image-design-layer": {
        "id": "ming-image-design-layer",
        "engine": "ming",
        "label": "Ming Design Layer 0.2 24.9B",
        "size_gb": 20.0,
        "repo": "Ouinche/Ming-Image-0.2-Design-Layer-MLX-4bit-experimental",
        "civitai_model_id": None,
        "ecosystem": "MingImage",
        "is_distilled": False,
        "default_steps": 12,
        "default_width": 512,
        "default_height": 512,
        "default_guidance": 2.0,
        "supports_guidance": True,
        "supports_negative": False,
        "supports_loras": False,
        "supports_ref": True,
        "max_reference_images": 1,
        "supports_transparent": False,
        "supports_fast_vae": False,
        "supports_controlnet": False,
        "samplers": ["flow_match_euler_discrete"],
        "default_sampler": "flow_match_euler_discrete",
        "max_side": 1024,
        "task": "layer-decompose",
        "requires_reference": True,
        "presets": [
            {"id": "fast", "label": "⚡ 512×512 detail bucket (16 GB recommended)", "width": 512, "height": 512, "steps": 12, "guidance": 2.0},
        ],
    },
    "jeveration": {
        "id": "jeveration",
        "engine": "jev",
        "label": "Jeveration 4B (one-pass 512px, experimental)",
        "size_gb": 12.4,
        "repo": "Ouinche/Jeveration-MLX",
        "civitai_model_id": None,
        "ecosystem": "Jeveration",
        "is_distilled": False,
        "default_steps": 1,
        "max_steps": 1,
        "default_width": 512,
        "default_height": 512,
        "default_guidance": 1.0,
        "supports_guidance": False,
        "supports_negative": False,
        "supports_loras": False,
        "supports_ref": False,
        "supports_multi_reference": False,
        "supports_transparent": False,
        "supports_fast_vae": False,
        "supports_controlnet": False,
        "supports_bounding_box": False,
        "samplers": ["one_pass"],
        "default_sampler": "one_pass",
        "max_side": 1536,
        "expose_dimension_presets": False,
        "presets": [
            {"id": "square", "label": "◆ 512×512 (native)", "width": 512, "height": 512, "steps": 1, "guidance": 1.0},
            {"id": "portrait", "label": "◆ 512×768", "width": 512, "height": 768, "steps": 1, "guidance": 1.0},
            {"id": "landscape", "label": "◆ 768×512", "width": 768, "height": 512, "steps": 1, "guidance": 1.0},
            {"id": "hd", "label": "◆ 768×768", "width": 768, "height": 768, "steps": 1, "guidance": 1.0},
        ],
    },
    "rd-flow-64": {
        "id": "rd-flow-64",
        "engine": "rdflow",
        "label": "RD Flow 64 (64×64 pixel art, experimental)",
        "size_gb": 7.0,
        "repo": "Ouinche/rd-flow-64-mlx",
        "civitai_model_id": None,
        "ecosystem": "RD Flow 64",
        "is_distilled": False,
        "default_steps": 16,
        "max_steps": 32,
        "default_width": 512,
        "default_height": 512,
        "default_guidance": 4.0,
        "supports_guidance": True,
        "supports_negative": False,
        "supports_loras": False,
        "supports_ref": False,
        "supports_multi_reference": False,
        "supports_transparent": True,
        "supports_fast_vae": False,
        "supports_controlnet": False,
        "supports_bounding_box": False,
        "samplers": ["euler_flow"],
        "default_sampler": "euler_flow",
        "max_side": 1024,
        "expose_dimension_presets": False,
        "presets": [
            {"id": "small", "label": "◆ 256×256 (×4 upscale)", "width": 256, "height": 256, "steps": 16, "guidance": 4.0},
            {"id": "square", "label": "◆ 512×512 (×8 upscale)", "width": 512, "height": 512, "steps": 16, "guidance": 4.0},
            {"id": "hd", "label": "◆ 1024×1024 (×16 upscale)", "width": 1024, "height": 1024, "steps": 16, "guidance": 4.0},
        ],
    },
    "krea2-turbo": {
        "id": "krea2-turbo",
        "engine": "mflux",
        "label": "Krea 2 Turbo 13B",
        "size_gb": 9.4,
        "resident_gb": 10.0,
        "repo": KREA2_FULL_REPO,
        "civitai_model_id": 2726029,
        "civitai_version_id": 3064584,
        "civitai_model_name": "Krea 2 Turbo Official Comfy-Org Checkpoints (Krea2)",
        "civitai_version_name": "krea2_turbo_bf16",
        "sha256": "78BBF8F416",
        "ecosystem": "Krea 2",
        "is_distilled": True,
        "default_steps": 4,
        "default_width": 512,
        "default_height": 768,
        "default_guidance": 1.0,
        "supports_guidance": False,
        "supports_negative": False,
        "supports_loras": True,
        "supports_ref": True,
        "max_reference_images": 1,
        "supports_fast_vae": True,
        "lora_format": "Krea 2",
        "samplers": ["er_sde", "euler", "euler_a_trailing"],
        "default_sampler": "euler_a_trailing",
        # Frozen production recipe (2026-11-06): 4 steps + Euler A Trailing +
        # 3-step distill LoRA + IdeoKrea. 3-step is draft-only; 5/8 added nothing
        # worth the time in the nightshift benchmark.
        "default_loras": _krea_default_loras(),
        # Size caps removed 2026-09-22 (user decision). 16GB M1 note: the 3D
        # causal VAE decode has high activation memory; very large sizes may OOM.
        "presets": [
            {"id": "draft", "label": "⚡ Fast Draft 4-step 512×768 (~3min)", "width": 512, "height": 768, "steps": 4, "sampler": "euler_a_trailing", "guidance": 1.0},
            {"id": "turbo", "label": "✦ 8-step Quality 512×512 (~3.5min)", "width": 512, "height": 512, "steps": 8},
            {"id": "portrait", "label": "✦ Portrait 512×768 8-step (~5.5min)", "width": 512, "height": 768, "steps": 8},
            {"id": "fast", "label": "⚡ Fast 4-step 512×512 (~2.5min)", "width": 512, "height": 512, "steps": 4},
        ],
    },
    "qwen-image-2.1": {
        "id": "qwen-image-2.1",
        "engine": "qwen",
        "label": "Qwen-Image 2.1 (MLX q4, experimental)",
        "size_gb": 8.9,
        "resident_gb": 11.0,
        "repo": "mlx-community/Qwen-Image-2.1-mflux-q4",
        # Must be the mflux pack, NOT mlx-community/Qwen-Image-2.1-MLX-4bit.
        # Measured 2026-10-22, same prompt/seed/512x512/25 steps/guidance 1.0:
        # the MLX-4bit pack renders waxy, grainy skin (median high-frequency noise
        # 16.2 vs 4.5-6.4 for SDXL/FLUX2 at the same size) because it pairs a
        # group-quantized q4 Qwen3-VL text encoder with the transformer; upstream
        # warns that quantizing the TE costs "significant semantic degradation".
        # The mflux pack keeps the TE dense (4.26GB bf16) and renders clean skin.
        # It is also much faster: 12.4s/step vs 85s/step at 512x512, and the whole
        # 8.9GB pack loads in 5.3s. Peak RSS 7.9GB, so 16GB is fine with the
        # engine's unbounded wired limit. Keep the installed dir at
        # models/qwen-image-2.1 so resolve_local_model_path finds it.
        "ecosystem": "Qwen-Image 2.1",
        "default_steps": 25,
        "default_width": 512,
        "default_height": 768,
        "default_guidance": 1.0,
        "supports_guidance": True,
        "supports_negative": True,
        "supports_loras": True,
        "lora_format": "Qwen-Image 2.1",
        "supports_ref": True,
        # The canonical base pack has no VLM vision weights: one reference uses
        # the img2img fallback. Native multi-reference editing belongs to Turbo.
        "supports_multi_reference": False,
        "max_reference_images": 1,
        "supports_fast_vae": False,
        "supports_transparent": True,
        # 2026-09-23: default sampler flipped to "linear". The forced
        # flow_match_euler_discrete (empirical-mu) sampler catastrophically
        # collapses saturated mono-color subjects to magenta/green (same seed &
        # steps as the linear run, verified on a yellow-banana control: linear =
        # clean, euler = 71% magenta) while linear renders them correctly; euler
        # is still offered for scene/landscape looks where it was preferred.
        "samplers": ["linear", "euler"],
        "default_sampler": "linear",
        # Size caps removed 2026-09-22 (user decision). 16GB M1 note: the q4
        # pipeline is ~10.5GB resident; 1024² can OOM in the bf16 VAE decode.
        "presets": [
            {"id": "dmd2_draft", "label": "⚡ DMD2 2-step 512×768", "width": 512, "height": 768, "steps": 2},
            {"id": "dmd2_wide", "label": "⚡ DMD2 2-step 768×768", "width": 768, "height": 768, "steps": 2},
            {"id": "dmd2_landscape", "label": "⚡ DMD2 2-step 768×512", "width": 768, "height": 512, "steps": 2},
            {"id": "draft", "label": "⚡ Fast Draft 512×768 25 steps (~12min)", "width": 512, "height": 768, "steps": 25},
            # No time claims on these two: the measured medians only exist for
            # 512x768, and a test refuses a claim without one. Bench pending a
            # quiet machine - a 25-step run is ~13min, so it is not something to
            # guess at on a loaded one.
            {"id": "wide", "label": "✦ Wide 768×768 25 steps (~12min)", "width": 768, "height": 768, "steps": 25},
            {"id": "landscape", "label": "✦ Landscape 768×512 25 steps (~9min)", "width": 768, "height": 512, "steps": 25},
        ],
    },
    "qwen-image-2.1-turbo": {
        "id": "qwen-image-2.1-turbo",
        "engine": "qwen",
        "label": "Qwen-Image 2.1 Turbo (MLX q4, experimental)",
        "size_gb": 10.0,
        "resident_gb": 11.0,
        "repo": "mflux-community/qwen-image-2-1-turbo-mflux-q4",
        "ecosystem": "Qwen-Image 2.1",
        "is_distilled": True,
        # ControlNet-Union branch (mflux 0.24, QwenImage21Controlnet): a control
        # image + strength in Generate -> Advanced steers the turbo checkpoint.
        # The q4 branch is fetched from the controlnet pack's controlnet/ dir on
        # first use (see _ensure_qwen_controlnet_branch).
        "supports_controlnet": True,
        "controlnet_repo": "mflux-community/qwen-image-2-1-controlnet-union-mflux-q4",
        "default_steps": 8,
        "default_width": 512,
        "default_height": 768,
        "default_guidance": 1.0,
        # Turbo is guidance-distilled: mflux rejects CFG and every scheduler except
        # its fixed linear sigma nodes. Do not offer controls the checkpoint cannot use.
        "supports_guidance": False,
        "supports_negative": False,
        "supports_loras": True,
        "lora_format": "Qwen-Image 2.1",
        "supports_ref": True,
        "supports_multi_reference": True,
        "max_reference_images": 3,
        "supports_fast_vae": False,
        "supports_transparent": True,
        "samplers": ["linear"],
        "default_sampler": "linear",
        # No time estimates here. test_latency_cache.PresetTimeClaimTests requires a
        # preset to quote a time only when it has a measured median at that exact
        # (size, steps), and Turbo has none yet -- the only measurements are 512x768 and
        # 512x512 at 4 steps. These labels were carrying invented ~3-6min figures.
        # Measure each preset at its own size/steps and add them to MEASURED_PRESET_
        # SECONDS in test_latency_cache.py before quoting a time again.
        "presets": [
            {"id": "draft", "label": "⚡ Fast Draft 512×768 8 steps", "width": 512, "height": 768, "steps": 8},
            {"id": "wide", "label": "✦ Wide 768×768 8 steps", "width": 768, "height": 768, "steps": 8},
            {"id": "landscape", "label": "✦ Landscape 768×512 8 steps", "width": 768, "height": 512, "steps": 8},
            {"id": "quality", "label": "✦ Quality 1024×1024 10 steps", "width": 1024, "height": 1024, "steps": 10},
        ],
    },
    "qwen-image-edit": {
        "id": "qwen-image-edit",
        "engine": "qwen",
        "label": "Qwen-Image Edit (MLX q4, experimental)",
        "size_gb": 17.0,
        "resident_gb": 12.0,
        "repo": "mflux-community/qwen-image-edit-mflux-q4",
        "ecosystem": "Qwen-Image",
        "default_steps": 25,
        "default_width": 512,
        "default_height": 768,
        "default_guidance": 4.0,
        "supports_guidance": True,
        "supports_negative": True,
        "supports_loras": False,
        "supports_ref": True,
        "supports_multi_reference": True,
        "max_reference_images": 3,
        "supports_fast_vae": False,
        "samplers": ["linear", "euler"],
        "default_sampler": "linear",
        "presets": [
            {"id": "draft", "label": "⚡ Fast Draft 12-step Edit 512×768", "width": 512, "height": 768, "steps": 12},
            {"id": "standard", "label": "✦ Standard 15-step Edit 512×768", "width": 512, "height": 768, "steps": 15},
            {"id": "quality", "label": "✦ Quality 25-step Edit 512×768", "width": 512, "height": 768, "steps": 25},
            {"id": "square", "label": "✦ Carré 768×768 (20 steps)", "width": 768, "height": 768, "steps": 20},
        ],
    },
    "fibo2-turbo": {
        "id": "fibo2-turbo",
        "engine": "fibo2",
        "label": "FIBO 2.0 Edit Turbo",
        "size_gb": 7.5,
        "resident_gb": 9.0,
        "repo": "Ouinche/FIBO2-Edit-Turbo-MLX-4bit",
        "ecosystem": "FIBO 2.0",
        "is_distilled": True,
        "default_steps": 4,
        "default_width": 512,
        "default_height": 768,
        "default_guidance": 1.0,
        "supports_guidance": False,
        "supports_negative": False,
        "supports_loras": False,
        "supports_multi_reference": True,
        "supports_ref": True,
        "max_reference_images": 4,
        "supports_fast_vae": False,
        "supports_bounding_box": False,
        "lora_format": "FIBO 2.0",
        "samplers": ["flow_match_euler_discrete"],
        "default_sampler": "flow_match_euler_discrete",
        "presets": [
            {"id": "draft", "label": "⚡ Fast Draft 512×768 4 steps", "width": 512, "height": 768, "steps": 4},
            {"id": "square", "label": "✦ Square 768×768 4 steps", "width": 768, "height": 768, "steps": 4},
            {"id": "quality", "label": "✦ Quality 1024×1024 4 steps", "width": 1024, "height": 1024, "steps": 4},
        ],
    },
    "dreamlite-mobile": {
        "id": "dreamlite-mobile",
        "engine": "mflux",
        "label": "DreamLite Mobile 0.39B — Instantané",
        "size_gb": 5.1,
        "resident_gb": 3.0,
        "repo": "carlofkl/DreamLite-mobile",
        # The upstream repo is a diffusers layout (unet/, vae/, text_encoder/)
        # that mflux's DreamLite loader reads as-is.
        "diffusers_layout": True,
        "ecosystem": "DreamLite",
        "is_distilled": True,
        # Mobile is step-distilled to 4 steps and guidance-free
        # (ModelConfig.dreamlite_mobile: supports_guidance=False). Measured
        # 8.25 s at 512x768 / 4 steps (q8) on the 16 GB M1, 2026-11-19 — about
        # 5x faster than FLUX.2-klein 4B, i.e. the "instant" mode for iterating
        # on a prompt. See docs/veille/etude-rebase-mflux-2026-11-19.md.
        "default_steps": 4,
        "default_width": 512,
        "default_height": 768,
        "default_guidance": None,
        "supports_guidance": False,
        "supports_negative": False,
        "supports_loras": False,
        "supports_ref": False,
        "supports_fast_vae": False,  # TAESDXL decode takes whole images; tiling unused
        "samplers": ["flow_match_euler_discrete"],
        "default_sampler": "flow_match_euler_discrete",
        "presets": [
            {"id": "instant", "label": "⚡ Instantané 512×768 4 steps", "width": 512, "height": 768, "steps": 4},
            {"id": "square", "label": "✦ Carré 1024×1024 4 steps", "width": 1024, "height": 1024, "steps": 4},
            {"id": "wide", "label": "✦ Wide 1024×576 4 steps", "width": 1024, "height": 576, "steps": 4},
        ],
    },
    "anima-turbo": {
        "id": "anima-turbo",
        "engine": "mflux",
        "label": "Anima Turbo 2B (anime, q4)",
        "size_gb": 3.1,
        "resident_gb": 5.0,
        "repo": "mflux-community/anima-turbo-mflux-q4",
        "ecosystem": "Anima",
        "is_distilled": True,
        # Turbo is the CFG-1 distilled variant (ModelConfig.anima_turbo).
        # Measured 32.9 s at 4 steps and 58.0 s at 10 steps, 512x768, 16 GB M1
        # (2026-11-19). The repo is already q4: the pipeline is built with
        # quantize=None so the stored q4 is loaded as-is.
        "default_steps": 10,
        "default_width": 512,
        "default_height": 768,
        "default_guidance": 1.0,
        "supports_guidance": False,
        "supports_negative": False,
        "supports_loras": True,
        "lora_format": "Anima",
        "supports_ref": False,
        # Anima decodes with the Wan 2.1 (Qwen) VAE, so Fast VAE reuses Krea 2's taew2.1.
        "supports_fast_vae": True,
        "samplers": ["er_sde", "euler"],
        "default_sampler": "er_sde",
        "presets": [
            {"id": "fast", "label": "⚡ Rapide 512×768 4 steps", "width": 512, "height": 768, "steps": 4},
            {"id": "standard", "label": "✦ Standard 512×768 10 steps", "width": 512, "height": 768, "steps": 10},
            {"id": "quality", "label": "✦ Qualité 1024×1024 10 steps", "width": 1024, "height": 1024, "steps": 10},
        ],
    },
    "moebius-erase": {
        "id": "moebius-erase",
        "engine": "moebius",
        "is_utility": True,
        "label": "Moebius",
        "size_gb": 0.79,
        "repo": "Ouinche/diffusionbear-moebius-erase-fp16",
        "repo_revision": "b51cb99232abff5928e11d9e1bca7b3231af392a",
        "ecosystem": "Moebius",
        "default_steps": 20,
        "max_steps": 20,
        "default_width": 512,
        "default_height": 512,
        "default_guidance": 2.5,
        "supports_guidance": False,
        "supports_negative": False,
        "supports_loras": False,
        "supports_ref": False,
        "supports_fast_vae": False,
        "samplers": ["ddim"],
        "default_sampler": "ddim",
        "max_side": 512,
    },
    "rmbg-3.0": {
        "id": "rmbg-3.0",
        "engine": "fibo2",
        "is_utility": True,
        "label": "Bria RMBG-3.0 (Background Removal)",
        "size_gb": 7.5,
        "resident_gb": 9.0,
        "repo": "Ouinche/RMBG-3.0-MLX-4bit",
        "ecosystem": "FIBO 2.0",
        "is_distilled": True,
        "default_steps": 4,
        "default_width": 512,
        "default_height": 768,
        "default_guidance": 1.0,
        "supports_guidance": False,
        "supports_negative": False,
        "supports_loras": False,
        "supports_multi_reference": False,
        "supports_ref": True,
        "max_reference_images": 1,
        "supports_fast_vae": False,
        "supports_bounding_box": False,
        "lora_format": "FIBO 2.0",
        "samplers": ["flow_match_euler_discrete"],
        "default_sampler": "flow_match_euler_discrete",
        "presets": [
            {"id": "draft", "label": "⚡ Fast 512×768 4 steps", "width": 512, "height": 768, "steps": 4},
        ],
    },
    "unlimited-svg": {
        "id": "unlimited-svg",
        "engine": "usvg",
        "is_utility": True,
        "label": "Unlimited-SVG (image → SVG, experimental)",
        "size_gb": 3.8,
        "resident_gb": 5.5,
        "repo": "Ouinche/Unlimited-SVG-MLX-q8",
        "civitai_model_id": None,
        "ecosystem": "Unlimited-SVG",
        "is_distilled": False,
        "default_steps": 1,
        "max_steps": 1,
        "default_width": 2048,
        "default_height": 2048,
        "default_guidance": 1.0,
        "supports_guidance": False,
        "supports_negative": False,
        "supports_loras": False,
        "supports_multi_reference": False,
        "supports_ref": True,
        "max_reference_images": 1,
        "supports_fast_vae": False,
        "supports_controlnet": False,
        "supports_bounding_box": False,
        "samplers": ["one_pass"],
        "default_sampler": "one_pass",
    },
}


# Conservative per-step costs at the 512x768 reference size. These make the
# hardware-aware 24h batch budget active instead of inert; they are deliberately
# pessimistic, not benchmark claims.
_PER_STEP_SECONDS = {
    "flux2-klein-4b": 1.0,
    "flux2-klein-9b": 1.4,
    "flux3-klein": 1.2,
    "moss-image-sft": 6.0,
    "moss-image-base": 6.0,
    "kromoss": 6.0,
    "flux1-schnell": 1.5,
    "juggernaut-xl-lightning": 2.4,
    "realvis-xl-v5-lightning": 2.4,
    "realvis-xl-v5": 1.7,
    "juggernaut-xi": 1.7,
    "z-image-turbo": 2.0,
    "ernie-image-turbo": 2.5,
    "krea2-turbo": 5.0,
    "qwen-image-2.1": 32.0,
    "qwen-image-2.1-turbo": 20.0,
    "qwen-image-edit": 32.0,
    "fibo2-turbo": 6.0,
    "rmbg-3.0": 6.0,
    # Measured 2026-11-19 on the 16 GB M1 at 512x768 (docs/veille/etude-rebase-mflux-2026-11-19.md):
    # dreamlite-mobile 8.25 s / 4 steps, anima-turbo 58.0 s / 10 steps.
    "dreamlite-mobile": 2.1,
    "anima-turbo": 5.8,
}
# A conservative byte budget protects every built-in from tokenizer truncation.
# Long-but-sane prompts still fit comfortably; the global 128 KiB schema cap is
# no longer the effective limit.
_PROMPT_BYTE_CAPS = {
    model_id: (8192 if str(model.get("engine")) == "sdxl" else 16384)
    for model_id, model in MODELS.items()
}
_MOSSFET_VAE_MODELS = frozenset({
    "moss-image-sft",
    "moss-image-base",
    "kromoss",
    "flux2-klein-4b",
    "flux2-klein-9b",
    "flux3-klein",
    "ideogram-4.6-dev-fp8",
})
for _model_id, _model in MODELS.items():
    _model.setdefault("per_step_seconds", _PER_STEP_SECONDS.get(_model_id, 4.0))
    _model.setdefault("max_prompt_bytes", _PROMPT_BYTE_CAPS.get(_model_id, 16384))
    _model.setdefault("supports_mossfet_vae", _model_id in _MOSSFET_VAE_MODELS)


_LEGACY_MODEL_REPOS: dict[str, tuple[str, ...]] = {
    "moss-image-sft": ("OpenMOSS-Team/MOSS-Image-SFT",),
    "moss-image-base": ("OpenMOSS-Team/MOSS-Image-Base",),
    "kromoss": ("lodestones/Kromoss",),
}

_LEGACY_MODEL_ALIASES = {
    legacy_repo.strip().lower(): canonical_id
    for canonical_id, repos in _LEGACY_MODEL_REPOS.items()
    for legacy_repo in repos
}


def legacy_hf_repos_for_model(model_id: str) -> tuple[str, ...]:
    """Return legacy Hugging Face repo IDs once used by ``model_id``."""
    return _LEGACY_MODEL_REPOS.get(model_id, ())


def get_model_info(model_id: str) -> dict | None:
    if not model_id:
        return None
    if model_id in MODELS:
        return MODELS[model_id]
    alias = _LEGACY_MODEL_ALIASES.get(str(model_id).strip().lower())
    if alias and alias in MODELS:
        return MODELS[alias]
    for m in MODELS.values():
        if m.get("repo") == model_id or m.get("id") == model_id:
            return m
    # Custom registry fall-through: only ids no built-in owns reach here.
    import custom_models

    entries = custom_models.read_custom_models()
    for entry in entries:
        if entry.get("id") == model_id:
            return _translate_custom_entry(entry)
    # Keep legacy sideload IDs resolvable after case drift, but fail closed when
    # two custom spellings would make the lookup ambiguous.
    folded_id = str(model_id).strip().lower()
    matches = [
        entry for entry in entries
        if str(entry.get("id") or "").strip().lower() == folded_id
    ]
    if len(matches) == 1:
        return _translate_custom_entry(matches[0])
    return None


# A translated custom dict starts from a same-variant built-in entry and
# overrides identity, never literals: supports_* flags, defaults and presets
# ride along from the canonical entry, correct per family by construction.
_CUSTOM_CANONICAL_BY_VARIANT = {
    ("flux2", "4b"): "flux2-klein-4b",
    ("flux2", "9b"): "flux2-klein-9b",
    ("qwen", "base"): "qwen-image-2.1",
    ("qwen", "turbo"): "qwen-image-2.1-turbo",
    ("qwen", "edit"): "qwen-image-edit",
}
_CUSTOM_FAMILY_REPRESENTATIVE = {
    "flux1": "flux1-schnell",
    "flux3": "flux3-klein",
    "krea": "krea2-turbo",
    "zit": "z-image-turbo",
    "ernie": "ernie-image-turbo",
    "ming": "ming-image-design",
    "moss": "moss-image-sft",
    "fibo2": "fibo2-turbo",
    "dreamlite": "dreamlite-mobile",
    "anima": "anima-turbo",
    "ideogram": "ideogram-4.6-dev-fp8",
    "jeveration": "jeveration",
    "rdflow": "rd-flow-64",
}

# A custom model must not inherit another model's Civitai identity: these are
# dropped from the canonical copy unless the custom entry supplies its own
# (as `civitai_ids`, stored verbatim under that key).
_CUSTOM_CIVITAI_IDENTITY_KEYS = (
    "civitai_model_id",
    "civitai_version_id",
    "civitai_model_name",
    "civitai_version_name",
    "sha256",
)


def _custom_canonical_id(entry: dict) -> str | None:
    canonical = _CUSTOM_CANONICAL_BY_VARIANT.get((entry.get("family"), entry.get("variant")))
    if canonical is not None:
        return canonical
    if entry.get("family") == "sdxl":
        if entry.get("is_distilled") is True:
            return "juggernaut-xl-lightning"
        # Standard SDXL (Illustrious, etc.) is non-distilled
        return "juggernaut-xi"
    if entry.get("family") == "ideogram":
        # Ideogram 4 and 4.6 share the family but have incompatible transformer
        # layouts and sampling contracts; infer the canonical from the checkpoint.
        local_path = entry.get("local_path")
        if isinstance(local_path, str) and local_path:
            try:
                ok, _why, meta = ideogram_layout_report(Path(local_path).expanduser())
                if ok:
                    return "ideogram-4.6-dev-fp8" if meta.get("ideogram_version") == "4.6" else "ideogram-4-fp8"
            except Exception:
                pass
        hf_repo = str(entry.get("hf_repo") or "").lower()
        if "ideogram-4-fp8" in hf_repo or "ideogram-4-nf4" in hf_repo:
            return "ideogram-4-fp8"
        return "ideogram-4.6-dev-fp8"
    return _CUSTOM_FAMILY_REPRESENTATIVE.get(entry.get("family"))


def _translate_custom_entry(entry: dict) -> dict | None:
    canonical_id = _custom_canonical_id(entry)
    canonical = MODELS.get(canonical_id) if canonical_id else None
    if canonical is None:
        return None
    info = copy.deepcopy(canonical)
    info["id"] = entry["id"]
    info["label"] = entry["label"]
    info["family"] = entry["family"]
    if entry.get("variant") is not None:
        info["variant"] = entry["variant"]
    else:
        info.pop("variant", None)
    if entry.get("local_path") is not None:
        info["local_path"] = entry["local_path"]
    else:
        info.pop("local_path", None)
    # A custom entry owns its directory via local_path: inheriting the
    # canonical model_dir would aim cached-checks, disk usage and uninstall
    # at a built-in's weights.
    info.pop("model_dir", None)
    info["repo"] = entry.get("hf_repo") or None
    if entry.get("hf_repo"):
        info["hf_repo"] = entry["hf_repo"]
    else:
        info.pop("hf_repo", None)
    for key in _CUSTOM_CIVITAI_IDENTITY_KEYS:
        info.pop(key, None)
    if entry.get("civitai_ids") is not None:
        info["civitai_ids"] = entry["civitai_ids"]

    # SDXL custom entries: unless explicitly flagged as distilled, they are
    # standard non-distilled models (e.g. Illustrious) allowing up to 50 steps.
    if entry.get("family") == "sdxl":
        is_distilled = bool(entry.get("is_distilled", False))
        info["is_distilled"] = is_distilled
        if not is_distilled:
            info["default_steps"] = int(entry.get("default_steps") or 25)
            info["default_guidance"] = float(entry.get("default_guidance") or 6.0)
            info["samplers"] = ["euler_a", "dpmpp_2m_karras", "euler", "ddim", "euler_trailing"]
            info["default_sampler"] = "euler_a"
            info["presets"] = [
                {"id": "draft", "label": "⚡ Fast Draft 512×768 (20 steps)", "width": 512, "height": 768, "steps": 20, "sampler": "euler_a", "guidance": 5.0, "cache_interval": 1},
                {"id": "photo", "label": "✦ Carré 1024×1024 (25 steps)", "width": 1024, "height": 1024, "steps": 25, "sampler": "dpmpp_2m_karras", "guidance": 6.0, "cache_interval": 2},
                {"id": "portrait", "label": "✦ Portrait 832×1216 (25 steps)", "width": 832, "height": 1216, "steps": 25, "sampler": "dpmpp_2m_karras", "guidance": 6.0, "cache_interval": 2},
                {"id": "cinematic", "label": "✦ Cinématique 1216×832 (25 steps)", "width": 1216, "height": 832, "steps": 25, "sampler": "dpmpp_2m_karras", "guidance": 6.0, "cache_interval": 2},
            ]
            info.pop("max_steps", None)
    elif "is_distilled" in entry and entry["is_distilled"] is not None:
        info["is_distilled"] = bool(entry["is_distilled"])

    return info

# Fraction of unified memory a wired budget may claim, shared by the generic and
# krea2 paths so the two cannot drift apart again. 0.68 of 16GB is ~10.9GB, which
# leaves room for macOS itself; the effective budget is still the lower of this
# fraction, the configured GB value, and Apple's recommended working set.
_WIRED_MEMORY_FRACTION = 0.68

# Wired memory hint used during generation to keep Metal from swapping.
#
# THE DEFAULT IS NOW DERIVED FROM THE MACHINE, NOT A CONSTANT.
#
# This used to be a hardcoded 9 GB (generic) and 0 (krea2). Those were numbers tuned
# by hand on ONE 16GB M1, stored in settings.json, and carried to every other Mac the
# app ran on. A 9 GB ceiling is far too tight on a 64GB machine and, worse, was actively
# harmful here: krea2 persists a 9 GB pin that predates the 2026-09-29 revert, and the
# Krea 2 text-encoder quantisation pass -- which transiently holds a 7.5GB bf16 copy
# AND its ~1.9GB q4 result -- no longer fits under it, and dies with a Metal
# CommandBuffer OOM during the loading_model phase.
#
# `None` means "auto": derive the budget from the device. Explicit GB values are still
# honoured as deliberate overrides, and 0 still means unbounded.
def _parse_wired_env(name: str) -> float | None:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "" or raw.strip().lower() == "auto":
        return None
    try:
        return float(raw)
    except ValueError:
        print(f"[generator] invalid {name}={raw!r}, deriving from device instead", flush=True)
        return None


# Generic budget: FLUX.2-klein, Z-Image, SDXL and qwen-image-2.1. qwen is in this
# group because its q4 pipeline is ~10.5GB resident and needs the larger allowance; it
# is NOT here because of any measured speedup.
_WIRED_LIMIT_GB = _parse_wired_env("MLX_WIRED_LIMIT_GB")

# krea2 (13B q4). It used to carry a 9 GB pin, justified by an AGENTS.md note claiming
# ~18% faster for identical output. Measured on 2026-09-29 (test/wired_budget/, 6 runs
# per arm, interleaved): the arms are statistically indistinguishable (exact permutation
# p=1.00) while all 12 renders are pixel-identical, so the pin bought nothing.
def _env_wired_gb() -> float | None:
    return _WIRED_LIMIT_GB


def _wired_limit_gb() -> float | None:
    """Configured generic wired limit in GB. None means auto (derive from the device)."""
    v = app_settings.get_setting("memory_wired_limit_gb")
    return float(v) if v is not None else _env_wired_gb()


def _krea_wired_limit_gb() -> float | None:
    """Configured krea2 wired limit in GB. None means auto (derive from the device).

    Read the pin from settings.json itself, not from any note about it: an
    earlier explicit-pin experiment was reverted by changing an env default
    while a stale 9 GB sat in settings.json, so the cap stayed in force long
    after the note said it was gone. (That stale env plumbing,
    MLX_KREA_WIRED_LIMIT_GB, is deleted; this settings key is the only krea
    pin left.)
    """
    v = app_settings.get_setting("memory_krea_wired_limit_gb")
    return float(v) if v is not None else _env_wired_gb()


_device_budget_cache: dict = {}


def _derived_wired_budget_bytes() -> int:
    """Wired budget derived from this Mac, in bytes.

    The lower of a fixed fraction of unified memory and Apple's own recommended working
    set for the device. On a 16GB M1 that is min(16GB x 0.68, 11.84GB) = 10.88GB; the
    same code yields ~43GB on a 64GB Mac, which is the point -- the old 9 GB was a
    hand-tuned constant for one machine and meaningless on any other.

    Cached: the device does not change under us, and this is read on the status path.
    """
    if "bytes" in _device_budget_cache:
        return _device_budget_cache["bytes"]
    value = 0
    try:
        import mlx.core as mx

        dev_info = getattr(mx, "device_info", None) or getattr(getattr(mx, "metal", None), "device_info", None)
        if dev_info:
            d = dev_info() or {}
            cap = d.get("max_recommended_working_set_size") or d.get(
                "recommended_max_working_set_size"
            )
            mem = d.get("memory_size") or 0
            if mem > 0:
                value = int(mem * _WIRED_MEMORY_FRACTION)
                if cap:
                    value = min(value, int(cap))
            elif cap:
                value = int(cap * _WIRED_MEMORY_FRACTION)
    except Exception:
        value = 0
    if value <= 0:
        # No device info: fall back to the historical constant rather than to unbounded.
        value = 9 * (1 << 30)
    _device_budget_cache["bytes"] = value
    return value


def _derived_wired_budget_gb() -> float:
    return round(_derived_wired_budget_bytes() / (1 << 30), 2)


def device_memory_bytes() -> int:
    """Total physical / unified memory of this machine in bytes."""
    if "mem_bytes" in _device_budget_cache:
        return _device_budget_cache["mem_bytes"]
    mem = 0
    try:
        import mlx.core as mx

        dev_info = getattr(mx, "device_info", None) or getattr(getattr(mx, "metal", None), "device_info", None)
        if dev_info:
            d = dev_info() or {}
            mem = d.get("memory_size") or 0
    except Exception:
        pass
    if mem <= 0:
        try:
            import os

            mem = int(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES"))
        except Exception:
            mem = 16 * (1 << 30)
    _device_budget_cache["mem_bytes"] = int(mem)
    return int(mem)


def safe_max_pixels() -> int:
    """Safe maximum total pixels for generation derived from device unified memory.

    A 16 GB Apple Silicon machine safely handles up to 4.19 MP (2048×2048 or 8192×512)
    without triggering Metal single buffer allocation overflows or VAE attention OOMs.
    Scales proportionally on larger machines (e.g. 8.39 MP on 32GB, 16.78 MP on 64GB)
    up to 8192×8192 (67.1 MP).
    """
    profile = hardware_limits.memory_profile()
    return hardware_limits.safe_max_pixels_for_bytes(
        device_memory_bytes(), profile["max_buffer_bytes"]
    )


def safe_max_pixels_for_model(model_info: dict) -> int:
    """Hardware ceiling after reserving this model's resident weights."""
    profile = hardware_limits.memory_profile()
    return hardware_limits.safe_max_pixels_for_model_bytes(
        device_memory_bytes(), model_info, profile["max_buffer_bytes"]
    )


def _resolve_wired_budget(setting_gb: float | None, fallback_gb: int) -> int:
    """Effective wired budget in bytes.

    `setting_gb` is None for auto (derive from the device), 0 for an explicit
    unbounded request, and a positive number for a deliberate pin.
    """
    if setting_gb is None:
        return _derived_wired_budget_bytes()
    if setting_gb <= 0:
        return 0
    return _wired_budget_bytes(int(setting_gb * (1 << 30)), fallback_gb)


def _wired_budget_bytes(limit_gb: float, fallback_gb: int) -> int:
    """Effective wired budget: the lowest of the configured GB, the shared memory
    fraction, and Apple's recommended working set."""
    limit = int(limit_gb)
    if limit <= 0:
        return 0
    try:
        import mlx.core as mx

        dev_info = getattr(mx, "device_info", None) or getattr(mx.metal, "device_info", None)
        if dev_info:
            d = dev_info()
            cap = d.get("max_recommended_working_set_size") or d.get("recommended_max_working_set_size") or 0
            mem = d.get("memory_size", 0)
            if mem > 0:
                budget = int(mem * _WIRED_MEMORY_FRACTION)
                if cap > 0:
                    budget = min(budget, cap)
                return min(limit, budget)
            if cap > 0:
                return min(limit, int(cap * _WIRED_MEMORY_FRACTION))
    except Exception:
        pass
    return min(limit, fallback_gb * (1 << 30))


def _wired_limit_bytes() -> int:
    return _resolve_wired_budget(_wired_limit_gb(), 9)


def _krea_wired_limit_bytes() -> int:
    """Wired budget for krea2 (13B q4) only. Auto (settings None) means UNBOUNDED
    for krea2, not the derived ceiling: since the TE-quantise fix the pipeline sits
    at ~9.6GB, which fits *inside* the derived 10.88GB budget and therefore gets
    fully wired, leaving <1.3GB for text-encoder forward activations — and the
    first encode pass Metal-OOMs (BattlePlan Test D Hop 1, measured
    2026-10-18: crash in krea2 prompt_encoder mx.eval(embeds)). Unbounded, the
    same pipeline rendered fine (and the 2026-09-29 A/B had already shown a pin
    buys nothing: p=1.00, pixel-identical). An explicit positive pin is still
    honoured as a deliberate choice.
    """
    v = _krea_wired_limit_gb()
    if v is None:
        return 0
    return _resolve_wired_budget(v, 9)

hardware_limits.apply_metal_cache_limit()

_lock = threading.RLock()
_model_maintenance_lock = threading.RLock()
_cancel_event = threading.Event()
_pipeline = None
_current_pipeline_key = None
_current_pipeline_model = None
_current_sdxl_model = None
_prompt_cache: OrderedDict[tuple, tuple] = OrderedDict()
_PROMPT_CACHE_LOCK = threading.Lock()
_PROMPT_CACHE_MAX_SIZE = 32
_PROMPT_CACHE_MAX_BYTES = 256 * (1 << 20)

# Disk-backed prompt-embedding cache (survives restarts and pipeline rebuilds).
# The prompt text is a hash preimage only: disk files are SHA-256 names holding
# embedding/mask tensors. The bounded OrderedDict above stays in front.
_PROMPT_CACHE_ENGINE = "mflux"
# Selective 0.25 catch-up changed Z-Image prompt encoding without changing the vendor version.
_PROMPT_CACHE_SCHEMA = "mflux-prompt-v3"

_taef_models: dict = {}

# Quantized Krea 2 text encoder, reused across pipeline rebuilds. See
# _krea_quantized_text_encoder. Held outside the pipeline cache on purpose: the
# pipeline is dropped and rebuilt on every LoRA/step change, the encoder is not.
_krea_te_cache: dict = {}
_krea_te_lock = threading.RLock()
_krea_te_skip_installed = False
_krea_te_skip_bf16 = {"on": False}


def _value_bytes(value) -> int:
    nbytes = getattr(value, "nbytes", None)
    if isinstance(nbytes, int):
        return nbytes
    if isinstance(value, dict):
        return sum(_value_bytes(v) for v in value.values())
    if isinstance(value, (list, tuple)):
        return sum(_value_bytes(v) for v in value)
    return 0


def _trim_prompt_cache():
    # Caller must hold _PROMPT_CACHE_LOCK
    total = sum(_value_bytes(v) for v in _prompt_cache.values())
    while _prompt_cache and (
        len(_prompt_cache) > _PROMPT_CACHE_MAX_SIZE or total > _PROMPT_CACHE_MAX_BYTES
    ):
        _, value = _prompt_cache.popitem(last=False)
        total -= _value_bytes(value)


def _cache_prompt(key, value):
    with _PROMPT_CACHE_LOCK:
        _prompt_cache[key] = value
        _prompt_cache.move_to_end(key)
        _trim_prompt_cache()


def _get_prompt_cache(key):
    with _PROMPT_CACHE_LOCK:
        if key in _prompt_cache:
            _prompt_cache.move_to_end(key)
            return _prompt_cache[key]
        return None


def _clear_prompt_cache(clear_disk: bool = False, model_id: str | None = None):
    """Clear all prompt-cache entries, or only those for one model.

    Pipeline rebuilds pass ``model_id`` so switching between FLUX, Z-Image and
    Krea does not throw away the warm entries of the other models. A missing
    ``model_id`` keeps the historical clear-everything behaviour.
    """
    with _PROMPT_CACHE_LOCK:
        if model_id is None:
            _prompt_cache.clear()
        else:
            stale = [
                key
                for key in list(_prompt_cache)
                if isinstance(key, tuple) and key and key[0] == model_id
            ]
            for key in stale:
                _prompt_cache.pop(key, None)
    if clear_disk:
        _PROMPT_DISK.clear()


def _prompt_cache_len() -> int:
    with _PROMPT_CACHE_LOCK:
        return len(_prompt_cache)


def _prompt_cache_version() -> str:
    # The vendor version is part of the key: embeddings computed by one mflux
    # build are not valid for another (measured 2026-11: mflux 0.20 -> 0.23 changed
    # the Qwen text-encoder path, and stale cached embeddings produced garbage).
    try:
        import app_version
        from mflux_adapter import MFLUX_VENDOR_VERSION
        import flux2_small_te

        te_tag = ":small9b" if flux2_small_te.is_enabled_and_installed() else ""
        return f"{app_version.APP_VERSION}:{_PROMPT_CACHE_SCHEMA}:mflux-{MFLUX_VENDOR_VERSION}{te_tag}"
    except Exception:
        return _PROMPT_CACHE_SCHEMA


def _prompt_cache_root():
    """mflux-only namespace so clearing it cannot touch other engines' entries."""
    return Path(DATA_DIR) / ".cache" / "prompt-embeddings" / "mflux"


def _prompt_cache_model_id(pipe) -> str:
    config = getattr(pipe, "model_config", None)
    name = getattr(config, "model_name", None)
    if name:
        return str(name)
    return str(getattr(pipe, "model_id", None) or type(pipe).__name__)


def _prompt_cache_lora_signature(pipe) -> tuple:
    paths = getattr(pipe, "lora_paths", None)
    if paths:
        from lora_compat import touches_text_encoder

        # Transformer-only LoRAs cannot change the embeddings; keying on them
        # reloaded the text encoder (~1.7 GB for FLUX.2) on every LoRA toggle.
        return tuple(sorted(
            _lora_signature(str(path)) for path in paths if touches_text_encoder(str(path))
        ))
    return ()


def _prompt_cache_quantization(pipe):
    value = getattr(pipe, "bits", None)
    if value is None:
        config = getattr(pipe, "model_config", None)
        value = getattr(config, "quantization_level", None)
    try:
        return int(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def _prompt_cache_resolved_model_path(model_id, local_path, info):
    """Turn a registry ``local:`` token or a path into the real weights directory."""
    candidate = local_path
    if candidate is None:
        repo = str((info or {}).get("repo") or "")
        if repo.startswith("local:"):
            candidate = ASSET_DIR / "models" / repo.split(":", 1)[1]
        elif repo:
            candidate = repo
    elif str(candidate).startswith("local:"):
        candidate = ASSET_DIR / "models" / str(candidate).split(":", 1)[1]
    return candidate


def _small_file_digest(path: Path, limit: int = 1 << 20) -> str | None:
    """SHA-256 of a small identity file, or None when it cannot be read."""
    try:
        if not path.is_file() or path.stat().st_size > limit:
            return None
        digest = hashlib.sha256()
        with open(path, "rb") as handle:
            for chunk in iter(lambda: handle.read(65536), b""):
                digest.update(chunk)
        return digest.hexdigest()
    except OSError:
        return None


def _prompt_cache_model_fingerprint(model_path, quantization=None):
    """Stable model identity: path, quantisation and weights/config metadata.

    Uses size + mtime for the multi-GB shards because hashing them on every
    pipeline build would be too slow. The small identity files that decide how
    the model is interpreted are hashed as well, so a size/mtime-preserving swap
    still changes the cache key.
    """
    try:
        base = Path(str(model_path)).expanduser()
        fingerprint = {
            "path": str(base),
            "quantization": None if quantization is None else int(quantization),
        }
        if not base.is_dir():
            return fingerprint
        for name in ("config.json", "model_index.json"):
            path = base / name
            if path.is_file():
                stat = path.stat()
                fingerprint[name] = [int(stat.st_size), int(stat.st_mtime_ns)]
                fingerprint[f"{name}_sha256"] = _small_file_digest(path)
        tokenizer = None
        for candidate in (
            base / "tokenizer.json",
            base / "tokenizer" / "tokenizer.json",
            base / "text_encoder" / "tokenizer.json",
            base / "processor" / "tokenizer.json",
        ):
            if candidate.is_file():
                tokenizer = candidate
                break
        if tokenizer is not None:
            fingerprint["tokenizer_sha256"] = _small_file_digest(tokenizer)
        root_files = []
        for path in sorted(base.iterdir()):
            if not path.is_file():
                continue
            if path.suffix not in (".safetensors", ".json"):
                continue
            relative = path.name
            if relative in ("config.json", "model_index.json"):
                continue
            try:
                stat = path.stat()
                root_files.append([relative, int(stat.st_size), int(stat.st_mtime_ns)])
            except OSError:
                root_files.append([relative, None, None])
        if root_files:
            fingerprint["files"] = root_files
        for sub in ("transformer", "text_encoder", "vae", "tokenizer"):
            directory = base / sub
            if not directory.is_dir():
                continue
            entries = []
            for path in sorted(directory.rglob("*")):
                if not path.is_file():
                    continue
                relative = path.relative_to(directory).as_posix()
                try:
                    stat = path.stat()
                    entries.append([relative, int(stat.st_size), int(stat.st_mtime_ns)])
                except OSError:
                    entries.append([relative, None, None])
            fingerprint[sub] = entries
        return fingerprint
    except Exception:
        return {"path": str(model_path), "quantization": quantization}


def _prompt_cache_te_signature(pipe) -> tuple:
    """Identity of the text encoder/tokenizers that produced the embeddings."""
    try:
        text_encoder = getattr(pipe, "text_encoder", None)
        parts = [type(text_encoder).__name__ if text_encoder is not None else "none"]
        if text_encoder is not None:
            for attr in ("quantization_level", "bits", "num_hidden_layers", "dtype"):
                value = getattr(text_encoder, attr, None)
                if value is not None:
                    parts.append(f"{attr}={value}")
        tokenizers = getattr(pipe, "tokenizers", None)
        if isinstance(tokenizers, dict):
            for name in sorted(tokenizers):
                tokenizer = tokenizers[name]
                parts.append(
                    f"{name}:{getattr(tokenizer, 'name_or_path', '')}:"
                    f"{getattr(tokenizer, 'vocab_size', '')}"
                )
        return tuple(parts)
    except Exception:
        return ()


def _prompt_cache_fingerprint_token(model_fingerprint):
    if model_fingerprint is None:
        return None
    # Fail closed. repr() is not a stable identity: two distinct objects can
    # share it, which would serve another model's cached embeddings.
    try:
        return json.dumps(
            model_fingerprint,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        )
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "prompt cache fingerprint must be strict JSON-serializable"
        ) from exc


def _prompt_cache_key(
    pipe,
    prompt,
    negative_prompt,
    guidance,
    lora_signature,
    version,
    quantization=None,
    model_fingerprint=None,
    te_signature=(),
):
    return (
        _prompt_cache_model_id(pipe),
        str(prompt),
        str(negative_prompt or ""),
        tuple(lora_signature or ()),
        str(version),
        float(guidance) if guidance is not None else 0.0,
        None if quantization is None else int(quantization),
        _prompt_cache_fingerprint_token(model_fingerprint),
        tuple(te_signature or ()),
    )


def _prompt_value_to_numpy(value):
    """Serialize an MLX array/tuple losslessly, evaluating before numpy.

    numpy has no bfloat16 buffer format, so each tensor is stored as raw uint8
    plus a small JSON header. Converting an un-evaluated MLX array to numpy can
    abort the process, hence the explicit ``mx.eval`` first. Any failure returns
    None so the caller falls back to a real encode.
    """
    try:
        import numpy as np

        if isinstance(value, mx.array):
            items, kind = [value], "array"
        elif isinstance(value, tuple):
            items, kind = list(value), "tuple"
        elif isinstance(value, list):
            items, kind = value, "list"
        else:
            return None
        payload = {}
        meta = {"kind": kind, "items": []}
        for index, item in enumerate(items):
            if item is None:
                meta["items"].append(None)
                continue
            if not isinstance(item, mx.array):
                return None
            mx.eval(item)
            raw = mx.contiguous(item).view(mx.uint8)
            mx.eval(raw)
            payload[f"i{index}"] = np.ascontiguousarray(np.asarray(raw))
            meta["items"].append(
                {
                    "dtype": str(item.dtype).rsplit(".", 1)[-1],
                    "shape": [int(n) for n in item.shape],
                }
            )
        payload["meta"] = np.frombuffer(
            json.dumps(meta, separators=(",", ":")).encode("utf-8"), dtype=np.uint8
        )
        return payload
    except Exception:
        return None


def _prompt_value_from_numpy(data):
    """Rebuild a cached MLX value; ``None`` for anything unreadable."""
    import numpy as np

    try:
        meta = json.loads(
            bytes(np.asarray(data["meta"], dtype=np.uint8)).decode("utf-8")
        )
        items = []
        for index, info in enumerate(meta["items"]):
            if info is None:
                items.append(None)
                continue
            dtype = getattr(mx, str(info["dtype"]).rsplit(".", 1)[-1])
            raw = np.asarray(data[f"i{index}"], dtype=np.uint8)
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


class _DiskPromptMapping:
    """Dict-like prompt cache backed by the shared safetensors store.

    Keys are tuples ``(model_id, prompt, negative_prompt, lora_signature,
    version, guidance, quantization, model_fingerprint, te_signature)``. The
    prompt text feeds the SHA-256 preimage only, never a filename. Reads and
    writes degrade to a miss on any failure.
    """

    def __init__(self, store=None):
        self._store = store

    def _get_store(self):
        if self._store is None:
            self._store = PromptEmbeddingCache(root=_prompt_cache_root())
        return self._store

    def _digest(self, key):
        (
            model_id,
            prompt,
            negative_prompt,
            lora_signature,
            version,
            guidance,
            quantization,
            model_fingerprint,
            te_signature,
        ) = key
        return PromptEmbeddingCache.key(
            _PROMPT_CACHE_ENGINE,
            model_id,
            prompt,
            negative_prompt=negative_prompt,
            clip_skip=0,
            te_signature=te_signature,
            extra={
                "loras": list(lora_signature or ()),
                "version": version,
                "guidance": float(guidance),
                "quantization": quantization,
                "model": model_fingerprint,
            },
        )

    def get(self, key, default=None):
        try:
            data = self._get_store().get(self._digest(key))
        except Exception:
            return default
        if not data:
            return default
        value = _prompt_value_from_numpy(data)
        return default if value is None else value

    def __getitem__(self, key):
        value = self.get(key)
        if value is None:
            raise KeyError(key)
        return value

    def __contains__(self, key):
        return self.get(key) is not None

    def __setitem__(self, key, value):
        try:
            digest = self._digest(key)
            payload = _prompt_value_to_numpy(value)
            if payload is None:
                return
            self._get_store().put(digest, payload)
        except Exception:
            return

    def clear(self):
        try:
            self._get_store().clear()
        except Exception:
            pass


_PROMPT_DISK = _DiskPromptMapping()


_PROCESS_READER_CHUNK = 65536
_PROCESS_READER_MAX_LINE = 4 * (1 << 20)
_ENGINE_TIMEOUT_DEFAULT_S = 1800.0
_qwen_process = None
_current_qwen_model = None
_qwen_reader_messages = None
_qwen_reader_done = None
_qwen_reader_thread = None
_qwen_stderr_thread = None
_qwen_stderr_done = None
_qwen_watchdog = None
_qwen_idle_since = None

_moss_process = None
_moss_reader_messages = None
_moss_reader_done = None
_moss_reader_thread = None
_moss_stderr_thread = None
_moss_stderr_done = None
_moss_stderr_tail = deque(maxlen=200)
_moss_watchdog = None
_moss_idle_since = None
MOSS_IDLE_KILL_S = 300


def _engine_timeout(name: str) -> float:
    try:
        value = float(os.environ.get(name, _ENGINE_TIMEOUT_DEFAULT_S))
    except (TypeError, ValueError):
        return _ENGINE_TIMEOUT_DEFAULT_S
    return max(1.0, value)


def _write_process_request(proc, payload: bytes, cancel_events, timeout_s: float):
    if proc is None or proc.stdin is None:
        raise RuntimeError("engine stdin is unavailable")
    try:
        fd = proc.stdin.fileno()
        os.set_blocking(fd, False)
    except (AttributeError, OSError, ValueError) as e:
        raise RuntimeError("engine stdin is unavailable") from e
    deadline = time.monotonic() + timeout_s
    offset = 0
    while offset < len(payload):
        if any(event is not None and event.is_set() for event in cancel_events):
            _terminate_process(proc)
            raise GenerationCancelled()
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            _terminate_process(proc, force=True)
            raise TimeoutError("engine request write timed out")
        try:
            _, writable, _ = select.select([], [fd], [], min(0.1, remaining))
        except (OSError, ValueError) as e:
            raise RuntimeError("engine stdin is unavailable") from e
        if not writable:
            continue
        try:
            written = os.write(fd, payload[offset:])
        except BlockingIOError:
            continue
        except (BrokenPipeError, OSError) as e:
            raise RuntimeError("engine closed its input") from e
        if written <= 0:
            raise RuntimeError("engine accepted no request bytes")
        offset += written


def _read_process_stream(stream, callback):
    fd = None
    try:
        fd = stream.fileno()
    except (AttributeError, OSError, ValueError):
        fd = None
    pending = bytearray()
    if fd is not None:
        while True:
            chunk = os.read(fd, _PROCESS_READER_CHUNK)
            if not chunk:
                break
            pending.extend(chunk)
            while True:
                index = pending.find(b"\n")
                if index < 0:
                    break
                line = bytes(pending[:index])
                del pending[: index + 1]
                callback(line.decode("utf-8", errors="replace"))
            if len(pending) > _PROCESS_READER_MAX_LINE:
                raise ValueError("subprocess output line exceeded size limit")
    else:
        while True:
            chunk = stream.read(_PROCESS_READER_CHUNK)
            if not chunk:
                break
            if isinstance(chunk, str):
                chunk = chunk.encode("utf-8", errors="replace")
            pending.extend(chunk)
            while True:
                index = pending.find(b"\n")
                if index < 0:
                    break
                line = bytes(pending[:index])
                del pending[: index + 1]
                callback(line.decode("utf-8", errors="replace"))
            if len(pending) > _PROCESS_READER_MAX_LINE:
                raise ValueError("subprocess output line exceeded size limit")
    if pending:
        callback(bytes(pending).decode("utf-8", errors="replace"))


def _python_subprocess_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    """Build a child Python environment that never writes .pyc files or leaks PYTHONHOME."""
    env = dict(os.environ)
    env.pop("PYTHONHOME", None)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    if extra:
        env.update(extra)
    return env


def _start_json_reader(proc):
    messages = queue.Queue()
    done = threading.Event()

    def _run():
        try:
            _read_process_stream(proc.stdout, messages.put)
        except Exception as exc:
            messages.put(exc)
        finally:
            messages.put(None)
            done.set()

    thread = threading.Thread(target=_run, daemon=True)
    thread.start()
    return messages, done, thread


def _start_stderr_reader(proc, tail):
    done = threading.Event()

    def _run():
        try:
            _read_process_stream(proc.stderr, lambda line: tail.append(f"{line}\n"))
        except Exception as exc:
            tail.append(f"[reader] {exc}\n")
        finally:
            done.set()

    thread = threading.Thread(target=_run, daemon=True)
    thread.start()
    return done, thread


def _close_process_streams(proc):
    for stream_name in ("stdin", "stdout", "stderr"):
        stream = getattr(proc, stream_name, None)
        if stream is None:
            continue
        try:
            stream.close()
        except Exception:
            pass


def _terminate_process(proc, force=False):
    if proc is None:
        return
    try:
        alive = proc.poll() is None
    except Exception:
        alive = True
    if alive:
        sig = signal.SIGKILL if force else signal.SIGTERM
        delivered = False
        if os.name == "posix" and getattr(proc, "_mlx_process_group", False):
            try:
                os.killpg(proc.pid, sig)
                delivered = True
            except (OSError, ProcessLookupError):
                pass
        if not delivered:
            try:
                if force:
                    proc.kill()
                else:
                    proc.terminate()
            except Exception:
                pass
        try:
            proc.wait(timeout=2.0)
        except subprocess.TimeoutExpired:
            try:
                if os.name == "posix" and getattr(proc, "_mlx_process_group", False):
                    os.killpg(proc.pid, signal.SIGKILL)
                else:
                    proc.kill()
            except Exception:
                pass
            try:
                proc.wait(timeout=5.0)
            except Exception:
                pass
        except Exception:
            try:
                proc.wait()
            except Exception:
                pass
    else:
        try:
            proc.wait(timeout=0.1)
        except Exception:
            pass
    _close_process_streams(proc)


def _join_reader(thread, timeout=1.0):
    if thread is not None:
        thread.join(timeout=timeout)


def _read_engine_message(proc, messages, done, cancel_events, timeout_s, label, tail=None):
    if proc is None or messages is None or done is None:
        raise RuntimeError(f"{label} reader is not initialized")
    deadline = time.monotonic() + timeout_s
    while True:
        if any(event is not None and event.is_set() for event in cancel_events):
            _terminate_process(proc)
            raise GenerationCancelled()
        try:
            message = messages.get(timeout=0.1)
        except queue.Empty:
            if done.is_set() and messages.empty():
                return None
            if proc.poll() is not None and done.is_set():
                return None
            if time.monotonic() >= deadline:
                _terminate_process(proc, force=True)
                detail = "".join(tail)[-2000:] if tail is not None else ""
                suffix = f": {detail}" if detail else ""
                raise TimeoutError(f"{label} timed out after {timeout_s:.0f}s{suffix}")
            continue
        if message is None:
            return None
        if isinstance(message, BaseException):
            raise RuntimeError(f"{label} reader failed: {message}") from message
        return message


def _kill_qwen_process():
    global _qwen_process, _current_qwen_model, _qwen_reader_messages, _qwen_reader_done, _qwen_reader_thread, _qwen_stderr_thread, _qwen_stderr_done
    _cancel_qwen_watchdog()
    proc = _qwen_process
    if proc is not None:
        _terminate_process(proc)
        _remove_qwen_pid(proc.pid)
    _join_reader(_qwen_stderr_thread)
    _join_reader(_qwen_reader_thread)
    if _qwen_process is proc:
        _qwen_process = None
        _current_qwen_model = None
    _qwen_reader_messages = None
    _qwen_reader_done = None
    _qwen_reader_thread = None
    _qwen_stderr_thread = None
    _qwen_stderr_done = None
    if proc is not None:
        gc.collect()
        try:
            import mlx.core as mx
            mx.clear_cache()
        except Exception:
            pass


def _kill_moss_process():
    global _moss_process, _moss_reader_messages, _moss_reader_done, _moss_reader_thread, _moss_stderr_thread, _moss_stderr_done
    _cancel_moss_watchdog()
    proc = _moss_process
    if proc is not None:
        _terminate_process(proc)
        _remove_moss_pid(proc.pid)
    _join_reader(_moss_stderr_thread)
    _join_reader(_moss_reader_thread)
    if _moss_process is proc:
        _moss_process = None
    _moss_reader_messages = None
    _moss_reader_done = None
    _moss_reader_thread = None
    _moss_stderr_thread = None
    _moss_stderr_done = None
    if proc is not None:
        gc.collect()
        try:
            import mlx.core as mx
            mx.clear_cache()
        except Exception:
            pass


def _get_taef_decoder(variant: str):
    """Lazy loader and in-memory cache for fast TAEF mini-VAEs."""
    global _taef_models
    if variant not in _taef_models:
        if variant not in mini_vae_assets.TAEF_VARIANTS:
            raise ValueError(f"unknown TAEF variant: {variant}")
        # Local weights only, never fetched here: the app does not go online
        # without consent. Missing weights fall back to the full VAE; they are
        # installed with the model from the Models tab.
        path = mini_vae_assets.local_decoder_path(variant)
        if path is None:
            return None
        m = mini_vae_assets._kernel_class(variant).from_pretrained_local(path)
        try:
            import mlx.core as mx
            if hasattr(m, "decoder"):
                m.decoder = mx.compile(m.decoder)
        except Exception:
            pass
        _taef_models[variant] = m
    return _taef_models[variant]


class GenerationCancelled(Exception):
    pass


_generation_lock = threading.Lock()


@contextlib.contextmanager
def generation_slot(cancel_event=None):
    while not _generation_lock.acquire(timeout=0.1):
        if cancel_event is not None and cancel_event.is_set():
            raise GenerationCancelled()
    try:
        if cancel_event is not None and cancel_event.is_set():
            raise GenerationCancelled()
        yield
    finally:
        _generation_lock.release()


def _serialized_generation(fn):
    @functools.wraps(fn)
    def run(*args, **kwargs):
        with generation_slot(kwargs.get("cancel_event")):
            return fn(*args, **kwargs)

    return run


class DownloadConsentRequired(ValueError):
    """A generation needs a missing auxiliary file (an accelerator LoRA, a
    tokenizer...) and the user has not allowed downloads for it. Nothing is
    fetched; ``error_code`` lets the UI ask for consent and retry."""

    error_code = "download_required"

    def __init__(self, message: str, model_id: str | None = None):
        super().__init__(message)
        self.model_id = model_id


class LayoutMismatchError(ValueError):
    """On-disk weights do not fit the engine's expected layout (e.g. a
    diffusers pack auto-bound to an mflux model). Carries a stable
    ``error_code`` so state.py can attach it to the job and the UI can offer
    a repair/reinstall instead of showing a bare message."""

    error_code = "layout_mismatch"

    def __init__(self, message: str, model_id: str | None = None, repo: str | None = None):
        super().__init__(message)
        self.model_id = model_id
        self.repo = repo


def cancel_current():
    _cancel_event.set()
    for proc in (_qwen_process, _moss_process, globals().get("_sdxl_daemon"), globals().get("_fibo_daemon")):
        try:
            if proc is not None and proc.poll() is None:
                _terminate_process(proc)
        except Exception:
            pass


def model_download_repo(model_id: str, minfo: dict) -> str | None:
    """Resolve the Hugging Face repo whose weights are fetched when (re)installing a model.

    Returns None for models with no remote source (e.g. ``local:`` krea2 checkpoints).

    This must be the repo the pipeline actually loads. It used to special-case
    flux2-klein-4b onto black-forest-labs/FLUX.2-klein-4B on the belief that
    mflux falls back to its own default when model_path is absent. It does not:
    the 4B branch passes model_path=local_arg, and when that resolves the
    configured repo the pipeline reads mlx-community/flux2-klein-4b-4bit. So a
    fresh install downloaded 22.1 GB of upstream BFL weights -- a duplicate
    transformer, a 7.4 GB single-file checkpoint and a pile of demo JPEGs --
    none of which the app ever loads, while the 4.3 GB it does need arrived
    separately on first use.
    """
    if minfo.get("engine") == "sdxl":
        # diffusers-format HF repos; snapshot_download(local_dir=<model_dir>) installs them.
        return minfo.get("repo")
    if model_id == "krea2-turbo":
        return KREA2_FULL_REPO
    return minfo.get("repo")


def _model_path_has_incomplete(path: Path) -> bool:
    ok, value = _probe_fs(
        lambda: any(
            candidate.name.endswith((".incomplete", ".part"))
            for candidate in path.rglob("*")
            if candidate.is_file()
        )
    )
    if ok and value:
        return True
    try:
        # For HF cache snapshots (inside snapshots/<hash>), also inspect sibling blobs/
        if path.parent.name == "snapshots":
            blobs_dir = path.parent.parent / "blobs"
            if blobs_dir.is_dir():
                return any(
                    candidate.name.endswith((".incomplete", ".part"))
                    for candidate in blobs_dir.iterdir()
                    if candidate.is_file()
                )
    except OSError:
        pass
    # Could not tell. Claiming "incomplete" on an unreadable directory is the
    # dangerous direction: it makes the model look un-downloaded and invites a
    # re-fetch of the whole checkpoint.
    return False


def _model_path_has_weights(path: Path) -> bool:
    try:
        from weight_layout import weight_index_satisfied

        indexes = list(path.rglob("*.safetensors.index.json"))
        if indexes:
            return all(weight_index_satisfied(index_path) for index_path in indexes)
        return any(path.rglob("*.safetensors"))
    except (OSError, UnicodeError, ValueError):
        return False


_MODEL_CACHED_TTL_S = 5.0
_model_cached_cache: tuple[float, str, bool] | None = None


def invalidate_model_caches(model_id: str | None = None) -> None:
    """Clear cached model availability state after download, repair, link, or removal."""
    global _model_cached_cache
    if model_id is None or (_model_cached_cache is not None and _model_cached_cache[1] == model_id):
        _model_cached_cache = None
    try:
        from routers import models as models_router

        models_router.invalidate_models_cache(model_id)
    except Exception:
        pass


def is_model_cached(model_id: str) -> bool:
    # Short TTL so a directory walk that fails outright cannot flip the
    # answer for every caller that follows within a few seconds.
    global _model_cached_cache
    cached = _model_cached_cache
    now = time.monotonic()
    if cached is not None and cached[1] == model_id and now - cached[0] < _MODEL_CACHED_TTL_S:
        return cached[2]
    result = _is_model_cached_uncached(model_id)
    _model_cached_cache = (now, model_id, result)
    return result


def _is_model_cached_uncached(model_id: str) -> bool:
    minfo = get_model_info(model_id)
    if not minfo:
        return False
    local = resolve_local_model_path(model_id)
    if model_id == "moebius-erase":
        from moebius_assets import complete
        return local is not None and complete(local) and not _model_path_has_incomplete(local)
    if local is not None:
        if model_id == "krea2-turbo" and any(local.glob("*.safetensors")):
            # Source TE shards are pruned after the quantised artifact is
            # persisted; a valid pointer makes the local install runnable.
            key = _krea_te_resolved_key(local, 4, 64)
            if key and _make_krea_te_cache().get(key) is not None:
                return True
        if minfo.get("engine") == "fibo2" or is_fibo2_engine(model_id):
            ok, _ = fibo2_layout_report(local)
            return ok
        if minfo.get("engine") == "sdxl":
            return (local / "model_index.json").is_file() and not _model_path_has_incomplete(local) and _model_path_has_weights(local)
        return not _model_path_has_incomplete(local) and _model_path_has_weights(local)
    if minfo.get("engine") == "sdxl":
        model_dir = minfo.get("model_dir")
        if not model_dir:
            return False
        path = Path(model_dir)
        return (path / "model_index.json").is_file() and not _model_path_has_incomplete(path) and _model_path_has_weights(path)
    if model_id == "krea2-turbo":
        for path in krea_install_paths():
            if not path.is_dir() or not any(path.glob("*.safetensors")):
                continue
            if krea_text_encoder_is_quantized(path):
                return not _model_path_has_incomplete(path) and _model_path_has_weights(path)
            # Legacy bundle: post-download pruned text_encoder/*.safetensors
            # after persisting the q4 artifact, so trust the validated pointer.
            key = _krea_te_resolved_key(path, 4, 64)
            if key and _make_krea_te_cache().get(key) is not None:
                return True
            if not _model_path_has_incomplete(path) and _model_path_has_weights(path):
                return True
        return False
    repo = model_download_repo(model_id, minfo) or ""
    for check_repo in (repo, *legacy_hf_repos_for_model(model_id)):
        if "/" not in str(check_repo or ""):
            continue
        cache_dir = _hf_repo_cache_dir(check_repo)
        snapshots = cache_dir / "snapshots"
        if not snapshots.is_dir():
            continue
        try:
            for snapshot in snapshots.iterdir():
                if snapshot.is_dir() and not _model_path_has_incomplete(snapshot) and _model_path_has_weights(snapshot) and any(snapshot.rglob("*.json")):
                    return True
        except OSError:
            continue
    return False


def _newest_hf_snapshot(repo_path: Path) -> Path | None:
    """Newest snapshot directory inside an HF cache repo folder, if any."""
    snaps = repo_path / "snapshots"
    if not snaps.is_dir():
        return None
    try:
        candidates = sorted(
            (p for p in snaps.iterdir() if p.is_dir()),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
    except OSError:
        return None
    return candidates[0] if candidates else None


def _resolve_hf_cache_snapshot(path: Path) -> Path:
    """If ``path`` is an HF cache repo root (``models--org--name``), return its
    newest snapshot directory containing weights; otherwise return it unchanged."""
    snaps = path / "snapshots"
    if not snaps.is_dir():
        return path
    try:
        candidates = sorted(
            (p for p in snaps.iterdir() if p.is_dir()),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
    except OSError:
        return path
    for candidate in candidates:
        try:
            if any(candidate.rglob("*.safetensors")) or any(candidate.rglob("*.index.json")):
                return candidate
        except OSError:
            continue
    return candidates[0] if candidates else path


def _directory_declares_model(directory: Path) -> set[str]:
    """Identity strings an installed model directory carries about itself.

    Sources, in order: the marker file the download worker writes
    (``DIFFUSIONBEAR_MODEL_ID``, content = registry id), the export manifests
    zimageapp-style packages ship at their root (``manifest.json``,
    ``package-manifest.json``, ``source-manifest.json``) and the root
    ``config.json`` ``model`` field. Only a small key vocabulary is scanned,
    and names are compared case-sensitively; a random directory yields an
    empty set.
    """
    import json as _json

    tokens: set[str] = set()
    marker = directory / "DIFFUSIONBEAR_MODEL_ID"
    try:
        if marker.is_file():
            value = marker.read_text("utf-8", errors="replace").strip()
            if value:
                tokens.add(value)
    except OSError:
        pass
    keys = ("model", "repo", "repo_id", "source", "source_repo", "model_name")
    for manifest_name in ("manifest.json", "package-manifest.json", "source-manifest.json", "config.json"):
        manifest = directory / manifest_name
        try:
            if not manifest.is_file():
                continue
            data = _json.loads(manifest.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            # A truncated or non-JSON manifest is a half-written download.
            continue
        if not isinstance(data, dict):
            continue
        for key in keys:
            value = data.get(key)
            if isinstance(value, str) and value:
                tokens.add(value)
    return tokens


def _auto_bind_unbound_model(model_id: str) -> Path | None:
    """Detect an unbound install of ``model_id`` in the model store and bind it.

    Fires only when the settings binding AND the default ``models/<id>``
    layout both miss a validated install. The trigger was real: FLUX.3 was
    installed green on a test machine, the first generate shipped the weights
    from the repo again (~6 GB), and the directory sat listed as a standalone
    "local model" needing a manual attach. zimageapp packages carry no root
    ``model_index.json``, so nothing could name the directory for the
    detected-models heuristics. This scan identifies the directory by what it
    declares about itself, writes the settings binding (so the model manager
    stops listing it as standalone) and returns the path for immediate use --
    current installs self-heal on the next generation, no attach required.
    """
    import app_settings as _app_settings

    minfo = get_model_info(model_id)
    if not minfo or minfo.get("engine") == "sdxl":
        return None
    root = ASSET_DIR / "models"
    try:
        if not root.is_dir():
            return None
        candidates = sorted(p for p in root.iterdir() if p.is_dir())
    except OSError:
        return None
    # The default layout is already checked by the caller; binding again is
    # pointless and would mask a corpse-directory with a validated one only
    # if one exists elsewhere.
    bound = set()
    for entry in (app_settings.get_settings().get("model_paths") or {}).values():
        try:
            bound.add(Path(entry).expanduser().resolve())
        except OSError:
            continue
    repo = model_download_repo(model_id, minfo) or ""
    identity = {str(model_id)}
    if "/" in repo:
        identity.add(repo)
    # Export manifests name the architecture, not the registry id
    # (zimageapp uses "flux-3-image-klein"), so a registry entry that knows
    # its declared names must carry them explicitly.
    identity.update(minfo.get("identity") or [])
    for directory in candidates:
        try:
            if directory.name == model_id or directory.resolve() in bound:
                continue
            if not _directory_declares_model(directory) & identity:
                continue
        except OSError:
            continue
        ok, _why = validate_local_model_dir(model_id, directory)
        if not ok:
            continue
        try:
            _app_settings.update_settings({"model_paths": {model_id: str(directory.resolve())}})
        except Exception as exc:
            print(f"[generator] WARN auto-bind of {model_id} to {directory} failed: {exc}", flush=True)
            continue
        print(
            f"[generator] auto-bound {model_id} -> {directory} "
            f"(installed without a model_paths entry)",
            flush=True,
        )
        return directory
    return None


def _model_dir_owned_by_other_model(model_id: str, raw: str) -> str | None:
    """Return another registry id whose default directory this override points at."""
    try:
        resolved = Path(raw).expanduser().resolve()
    except OSError:
        return None
    for other_id, info in MODELS.items():
        if other_id == model_id:
            continue
        other_dir = info.get("model_dir")
        if not other_dir:
            continue
        try:
            if Path(other_dir).expanduser().resolve() == resolved:
                return other_id
        except OSError:
            continue
    return None


def resolve_local_model_path(model_id: str, path: Path | str | None = None) -> Path | None:
    """Normalized local weights directory registered for a model, or None.

    HF-cache repo roots are resolved to their snapshot directory so the returned
    path can be handed straight to mflux's ``model_path`` / the SDXL ``model_dir``.
    """
    if path is None:
        explicit_path = False
        raw = app_settings.model_local_path(model_id)
        if not raw:
            minfo = get_model_info(model_id)
            if minfo and minfo.get("local_path"):
                raw = minfo.get("local_path")
        if not raw and model_id == "rmbg-3.0":
            rmbg_dir = _resolve_rmbg_model_dir()
            if rmbg_dir is not None:
                raw = str(rmbg_dir)
        elif not raw and is_fibo2_engine(model_id):
            repo_dev = Path(__file__).resolve().parent.parent / "tools" / "fibo2" / "output"
            if (repo_dev / "transformer").is_dir():
                raw = str(repo_dev)
            else:
                cand1 = ASSET_DIR / "models" / "fibo2-turbo"
                if (cand1 / "transformer").is_dir():
                    raw = str(cand1)
                else:
                    cand2 = ASSET_DIR / "models" / "FIBO2-Edit-Turbo-MLX-4bit"
                    if (cand2 / "transformer").is_dir():
                        raw = str(cand2)
        if raw:
            owner = _model_dir_owned_by_other_model(model_id, raw)
            if owner:
                print(
                    f"[generator] WARN ignoring {model_id} override {raw}: "
                    f"directory belongs to {owner}",
                    flush=True,
                )
                raw = ""
        if not raw:
            # Fall back to default model directory: ASSET_DIR / "models" / <model_id>
            path = ASSET_DIR / "models" / model_id
            if model_id == "krea2-turbo" and not path.is_dir():
                legacy = _krea_legacy_install_path()
                if legacy.is_dir():
                    path = legacy
        else:
            path = Path(raw).expanduser()
    else:
        explicit_path = True
        p = Path(path).expanduser()
        if not p.exists():
            return None
        return _resolve_hf_cache_snapshot(p)
    p = Path(path).expanduser()
    if p.exists():
        # A settings override (or a half-installed default dir) can point at a
        # corpse: the directory exists but holds no weights, e.g. an
        # interrupted download whose snapshot kept only config.json. Trusting
        # it hands the engine an unloadable path, so a weightless directory
        # falls through to the HF-cache resolution below, which finds the
        # complete copy. validate_local_model_dir is the existing gate, reused
        # rather than reimplemented. (Real case 2026-10-14: a stale override
        # aimed flux2-klein-4b at a dead black-forest-labs snapshot while the
        # complete mlx-community one sat unused in the same cache.)
        ok, _why = validate_local_model_dir(model_id, p)
    else:
        ok = False
    if not ok:
        if not explicit_path:
            # A validated install may exist under a name the registry knows only
            # by its identity (manifest exports are named after the architecture,
            # not the registry id). Bind before reaching for the network --
            # finding it here is the difference between "generate" and another
            # ~6 GB download (real case: FLUX.3 on a test machine, 2026-10-19).
            bound_path = _auto_bind_unbound_model(model_id)
            if bound_path is not None:
                return _resolve_hf_cache_snapshot(bound_path)
        # For mflux models, try HF cache if default path doesn't exist
        minfo = get_model_info(model_id)
        is_mflux = (
            minfo
            and (
                # Every registry entry now carries an explicit engine, so this is the
                # real discriminator. The id tuple stays only as a safety net for a
                # model added without one -- it is not load-bearing and should not be.
                minfo.get("engine") in ("mflux", "qwen", "fibo2", "ming")
                or model_id in ("flux2-klein-4b", "flux2-klein-9b", "z-image-turbo", "krea2-turbo", "qwen-image-2.1", "qwen-image-2.1-turbo")
            )
        )
        if minfo:
            if is_mflux:
                repo = model_download_repo(model_id, minfo) or ""
                if "/" in repo:
                    # Deliberately the SAME completeness test _is_model_cached_uncached uses
                    # (:1296). Accepting a snapshot on "has any .safetensors" alone means an
                    # interrupted download that finished one shard reads as installed, and
                    # the pipeline then loads half a model instead of triggering a re-fetch.
                    snapshot = _newest_complete_hf_snapshot(repo)
                    if snapshot is not None:
                        return snapshot
            for legacy_repo in legacy_hf_repos_for_model(model_id):
                snapshot = _newest_complete_hf_snapshot(legacy_repo)
                if snapshot is not None:
                    return snapshot
        return None
    return _resolve_hf_cache_snapshot(p)


def _newest_complete_hf_snapshot(repo_id: str) -> Path | None:
    """Newest HF-cache snapshot for ``repo_id`` that has weights and no partial files."""
    if "/" not in str(repo_id or ""):
        return None
    snapshots = _hf_repo_cache_dir(repo_id) / "snapshots"
    if not snapshots.is_dir():
        return None
    try:
        candidates = sorted(
            (p for p in snapshots.iterdir() if p.is_dir()),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
    except OSError:
        return None
    for candidate in candidates:
        if _model_path_has_incomplete(candidate):
            continue
        if _model_path_has_weights(candidate):
            return candidate
    return None


def validate_local_model_dir(model_id: str, path: Path | str) -> tuple[bool, str | None]:
    """Sanity-check that ``path`` plausibly holds this model's weights."""
    p = Path(path).expanduser()
    if not p.exists():
        return False, "path does not exist"
    if not p.is_dir():
        return False, "path is not a directory"
    resolved = _resolve_hf_cache_snapshot(p)
    minfo = get_model_info(model_id)
    if not minfo:
        return False, "unknown model"
    if model_id == "moebius-erase":
        from moebius_assets import complete
        return (True, None) if complete(resolved) else (False, "Moebius needs both UNet and VAE weights")
    if model_id in ("ideogram-4-fp8", "ideogram-4.6-dev-fp8") or minfo.get("family") == "ideogram":
        ok, reason, meta = ideogram_layout_report(resolved)
        if not ok:
            return ok, reason
        version = meta.get("ideogram_version")
        if model_id == "ideogram-4-fp8" and version == "4.6":
            return False, "checkpoint is Ideogram 4.6 (single transformer), not Ideogram 4"
        if model_id == "ideogram-4.6-dev-fp8" and version != "4.6":
            return False, "checkpoint is Ideogram 4 (dual transformer), not Ideogram 4.6"
        return True, None
    if minfo.get("engine") == "fibo2" or is_fibo2_engine(model_id):
        ok, reason = fibo2_layout_report(resolved)
        return ok, reason
    if minfo.get("engine") == "sdxl":
        if (resolved / "model_index.json").exists() or any(resolved.rglob("*.safetensors")):
            return True, None
        return False, "no diffusers model_index.json or .safetensors found in directory"
    try:
        has_weights = any(resolved.rglob("*.safetensors")) or any(
            resolved.rglob("*.safetensors.index.json")
        )
    except OSError as e:
        return False, f"cannot read directory: {e}"
    if not has_weights:
        return False, "no .safetensors weights found in directory"
    # mflux engines load mflux-save packs (weights at the root, e.g.
    # model.safetensors + ae.safetensors). A diffusers layout -- root
    # model_index.json with component subdirs -- passes the any-weights check
    # above but every weight name mismatches at load ("do not fit this model",
    # e.g. VAE bn.num_batches_tracked vs encoder.conv_norm_out). Seen live:
    # zimmerapp/FLUX-3-Klein-MLX-Q4 auto-bound as flux3-klein, then failed.
    if minfo.get("engine") == "mflux" and not minfo.get("diffusers_layout"):
        root_index = (resolved / "model_index.json").is_file()
        root_weights = any(resolved.glob("*.safetensors")) or any(
            resolved.glob("*.safetensors.index.json")
        )
        if root_index and not root_weights:
            repo_hint = minfo.get("repo") or model_id
            return False, (
                f"diffusers layout (model_index.json at root): mflux engines need an "
                f"mflux-save pack. Install '{repo_hint}' from the Models tab instead."
            )
    # A component can still be missing while others downloaded: the failure
    # mode is an interrupted pull that finished text_encoder/ but never wrote
    # transformer/. The engine loads the transformer first and dies scanning
    # an empty directory, so a present-but-weightless transformer/ is invalid
    # even when shards exist elsewhere. (Layouts without transformer/ at all
    # -- krea2-turbo-q4 keeps shards at the root -- or mflux packs like
    # zimageapp/FLUX-3-Klein-MLX-Q4 that put transformer/config.json in
    # transformer/ while keeping model.safetensors at the root, skip this rule
    # when root transformer weights are present.)
    has_root_transformer = (
        (resolved / "model.safetensors").is_file()
        or (resolved / "transformer.safetensors").is_file()
        or any(resolved.glob("model*.safetensors.index.json"))
    )
    transformer_dir = resolved / "transformer"
    if (
        transformer_dir.is_dir()
        and not has_root_transformer
        and not any(transformer_dir.glob("*.safetensors"))
    ):
        return False, "transformer/ has no .safetensors weights in directory"
    text_encoder_dir = resolved / "text_encoder"
    if text_encoder_dir.is_dir() and not any(text_encoder_dir.glob("*.safetensors")) and not any(text_encoder_dir.glob("*.safetensors.index.json")):
        return False, "text_encoder/ has no .safetensors weights in directory"
    return True, None


def list_local_model_sources(model_id: str | None = None) -> list[dict]:
    """Already-on-disk weight locations for the "install from local" UI.

    Lists every repo in the Hugging Face hub cache with a resolved snapshot path,
    annotating whether it looks like the requested model so the UI can rank it."""
    minfo = get_model_info(model_id) if model_id else None
    expected: set[str] = set()
    if minfo:
        for candidate in (
            model_download_repo(minfo.get("id"), minfo),
            minfo.get("repo"),
            minfo.get("id"),
        ):
            if candidate and "/" in str(candidate) and not str(candidate).startswith("local:"):
                expected.add(str(candidate))
    sources: list[dict] = []
    try:
        from huggingface_hub import scan_cache_dir

        for r in scan_cache_dir().repos:
            snapshot = _newest_hf_snapshot(Path(r.repo_path))
            sources.append(
                {
                    "type": "hf_cache",
                    "repo_id": r.repo_id,
                    "path": str(snapshot or r.repo_path),
                    "size_bytes": int(getattr(r, "size_on_disk", 0) or 0),
                    "matches_model": r.repo_id in expected,
                }
            )
    except Exception as e:
        print(f"[generator] local source scan failed: {e}", flush=True)
    sources.sort(key=lambda s: (not s["matches_model"], -s["size_bytes"]))
    return sources


def is_pipeline_loaded(model_id: str, quantization: int = 4, loras: list | None = None, variant: str = "standard") -> bool:
    """Check if the requested model and weights are already warm & resident in unified memory."""
    minfo = get_model_info(model_id) or {}
    if minfo.get("engine") == "fibo2" or model_id == "fibo2-turbo":
        return _fibo_daemon is not None and _fibo_daemon.poll() is None
    if minfo.get("engine") == "sdxl":
        model_dir = _resolve_sdxl_model_dir(model_id, minfo)
        return (
            _qwen_process is None
            and _sdxl_daemon is not None
            and _sdxl_daemon.poll() is None
            and _current_sdxl_model == model_dir
        )
    if minfo.get("engine") == "qwen" or model_id in ("qwen-image-2.1", "qwen-image-2.1-turbo", "qwen-image-edit"):
        return _qwen_process_is_healthy() and _current_qwen_model == (minfo.get("id") or model_id)
    if minfo.get("engine") == "moss" or "moss" in str(model_id):
        return _moss_process_is_healthy()
    key = _make_pipeline_key(model_id, quantization, loras or [], variant)
    return (
        _qwen_process is None
        and _sdxl_daemon is None
        and _moss_process is None
        and _fibo_daemon is None
        and _pipeline is not None
        and _current_pipeline_key == key
    )


def _dir_size(path) -> int:
    """Logical size of a model tree, including symlinked directories.

    Hugging Face and custom-model installs commonly use symlinked cache entries;
    Path.rglob does not reliably descend through those directory symlinks, which
    made installed models report 0 B. Directories are visited once by device/inode
    so symlink cycles cannot recurse forever.
    """
    p = Path(path)
    total = 0
    seen_dirs = set()
    seen_files = set()
    stack = [p]
    while stack:
        directory = stack.pop()
        try:
            stat = directory.stat()
            key = (stat.st_dev, stat.st_ino)
            if key in seen_dirs:
                continue
            seen_dirs.add(key)
            entries = list(os.scandir(directory))
        except OSError:
            continue
        for entry in entries:
            try:
                if entry.is_file(follow_symlinks=True):
                    file_stat = entry.stat(follow_symlinks=True)
                    key = (file_stat.st_dev, file_stat.st_ino)
                    if key not in seen_files:
                        seen_files.add(key)
                        total += file_stat.st_size
                elif entry.is_dir(follow_symlinks=True):
                    stack.append(Path(entry.path))
            except OSError:
                pass
    return total


def _hf_cache_root() -> Path:
    cache = os.environ.get("HF_HUB_CACHE") or os.environ.get("HUGGINGFACE_HUB_CACHE")
    if cache:
        return Path(cache).expanduser()
    if os.environ.get("HF_HOME"):
        return Path(os.environ["HF_HOME"]).expanduser() / "hub"
    if os.environ.get("XDG_CACHE_HOME"):
        return Path(os.environ["XDG_CACHE_HOME"]).expanduser() / "huggingface" / "hub"
    try:
        from huggingface_hub.constants import HF_HUB_CACHE

        return Path(HF_HUB_CACHE).expanduser()
    except ImportError:
        return Path.home() / ".cache" / "huggingface" / "hub"


def _hf_repo_cache_dir(repo_id: str) -> Path:
    return _hf_cache_root() / f"models--{repo_id.replace('/', '--')}"


_UNSET = object()


def model_disk_usage(model_id: str, minfo: dict | None = None, *, local_path=_UNSET) -> int:
    """Installed-on-disk size in bytes for a model (SDXL local dir, krea2 bundle,
    or the HF hub cache snapshot for mflux repos)."""
    try:
        minfo = minfo or get_model_info(model_id)
    except Exception:
        return 0
    if minfo:
        local = resolve_local_model_path(model_id) if local_path is _UNSET else local_path
        if local is not None:
            return _dir_size(local)
        # Custom entries own their directory via local_path, not via the
        # settings override resolve_local_model_path reads: without this a
        # verified local-source custom reports zero bytes and no home.
        entry_path = (minfo or {}).get("local_path")
        if entry_path:
            try:
                candidate = Path(entry_path).expanduser()
            except (OSError, RuntimeError):
                candidate = None
            if candidate is not None:
                try:
                    if candidate.is_dir():
                        return _dir_size(candidate)
                except (OSError, ValueError):
                    pass
        engine = minfo.get("engine")
        if engine == "sdxl":
            d = minfo.get("model_dir")
            if not d:
                return 0
            return _dir_size(d)
        if model_id == "krea2-turbo":
            for path in krea_install_paths():
                if path.is_dir():
                    return _dir_size(path)
            return 0
        default_dir = ASSET_DIR / "models" / model_id
        if (size := _dir_size(default_dir)):
            return size
        repo = model_download_repo(model_id, minfo) or ""
        for candidate in (repo, *legacy_hf_repos_for_model(model_id)):
            if "/" in candidate and (size := _dir_size(_hf_repo_cache_dir(candidate))):
                return size
    return 0


def _is_shared_asset_store() -> bool:
    try:
        asset_path = Path(ASSET_DIR).expanduser()
        asset_res = asset_path.resolve()
        data_res = Path(DATA_DIR).expanduser().resolve()
        models_dir = asset_path / "models"
        if asset_path.is_symlink() or models_dir.is_symlink():
            return True
        if asset_res == data_res or asset_res.is_relative_to(data_res):
            return False
        return True
    except OSError:
        return True


def classify_model_storage(model_id: str, minfo: dict | None = None, *, settings: dict | None = None) -> dict:
    """Classify where a model's weights live and whether removal should unlink or delete.

    Never mutates settings or touches disk (does not trigger auto-bind).
    """
    info = minfo if minfo is not None else get_model_info(model_id)
    if not info:
        return {
            "remove_action": "remove",
            "is_external": False,
            "is_symlink": False,
            "is_custom": False,
            "resolved_path": None,
        }

    # 1. Custom / onboarded models (custom_models.json): never delete user weights.
    if model_id not in MODELS:
        local_p = info.get("local_path")
        is_sym = False
        resolved_str = str(local_p) if local_p else None
        if local_p:
            try:
                p = Path(local_p).expanduser()
                is_sym = p.is_symlink()
                resolved_str = str(p)
            except OSError:
                pass
        return {
            "remove_action": "unlink",
            "is_external": True,
            "is_symlink": is_sym,
            "is_custom": True,
            "resolved_path": resolved_str,
        }

    # 2. Explicit settings.model_paths override (validated or raw cross-user entry).
    active_settings = settings if isinstance(settings, dict) else app_settings._get_settings_readonly()
    configured_local = app_settings.configured_model_local_path(model_id, settings=active_settings)
    raw_override = str((active_settings.get("model_paths") or {}).get(model_id, "") or "")
    if configured_local or raw_override:
        cand_str = configured_local or raw_override
        is_sym = False
        try:
            is_sym = Path(cand_str).expanduser().is_symlink()
        except OSError:
            pass
        return {
            "remove_action": "unlink",
            "is_external": True,
            "is_symlink": is_sym,
            "is_custom": False,
            "resolved_path": cand_str,
        }

    asset_dir = Path(ASSET_DIR).expanduser()
    models_root = asset_dir / "models"
    shared_store = _is_shared_asset_store()

    def _inspect_candidate(cand: Path, *, managed_name_ok: bool = True) -> dict | None:
        try:
            is_sym = cand.is_symlink()
            exists = cand.exists()
        except OSError:
            return None
        if not is_sym and not exists:
            return None
        if is_sym:
            return {
                "remove_action": "unlink",
                "is_external": True,
                "is_symlink": True,
                "is_custom": False,
                "resolved_path": str(cand),
            }
        try:
            inside_models = cand.resolve().is_relative_to(models_root.resolve())
        except OSError:
            inside_models = False
        if shared_store or not managed_name_ok or not inside_models:
            return {
                "remove_action": "unlink",
                "is_external": True,
                "is_symlink": False,
                "is_custom": False,
                "resolved_path": str(cand),
            }
        return {
            "remove_action": "remove",
            "is_external": False,
            "is_symlink": False,
            "is_custom": False,
            "resolved_path": str(cand),
        }

    if model_id == "rmbg-3.0":
        rmbg_dir = _resolve_rmbg_model_dir()
        if rmbg_dir is not None:
            try:
                is_canonical = (
                    not rmbg_dir.is_symlink()
                    and rmbg_dir.parent.resolve() == models_root.resolve()
                    and rmbg_dir.name == "rmbg-3.0"
                )
            except OSError:
                is_canonical = False
            res = _inspect_candidate(rmbg_dir, managed_name_ok=is_canonical)
            if res is not None:
                return res

    if is_fibo2_engine(model_id):
        repo_dev = Path(__file__).resolve().parent.parent / "tools" / "fibo2" / "output"
        if (repo_dev / "transformer").is_dir():
            return {
                "remove_action": "unlink",
                "is_external": True,
                "is_symlink": repo_dev.is_symlink(),
                "is_custom": False,
                "resolved_path": str(repo_dev),
            }
        for name in ("fibo2-turbo", "FIBO2-Edit-Turbo-MLX-4bit"):
            cand = models_root / name
            if cand.is_symlink() or (cand / "transformer").is_dir():
                res = _inspect_candidate(cand, managed_name_ok=(name == model_id))
                if res is not None:
                    return res

    if model_id == "krea2-turbo":
        for cand in krea_install_paths():
            res = _inspect_candidate(cand, managed_name_ok=True)
            if res is not None:
                return res

    if info.get("engine") == "sdxl" and info.get("model_dir"):
        sdxl_raw = Path(info["model_dir"]).expanduser()
        sdxl_live = models_root / sdxl_raw.name
        for cand in (sdxl_live, sdxl_raw):
            res = _inspect_candidate(cand, managed_name_ok=True)
            if res is not None:
                return res

    default_dir = models_root / model_id
    res = _inspect_candidate(default_dir, managed_name_ok=True)
    if res is not None:
        return res

    # Hugging Face hub cache fallback (current repo and legacy aliases).
    repo = model_download_repo(model_id, info) or ""
    for check_repo in (repo, *legacy_hf_repos_for_model(model_id)):
        if "/" not in str(check_repo or ""):
            continue
        cache_repo_dir = _hf_repo_cache_dir(check_repo)
        snap = _newest_complete_hf_snapshot(check_repo)
        if cache_repo_dir.is_symlink() or (snap is not None and snap.is_symlink()):
            return {
                "remove_action": "unlink",
                "is_external": True,
                "is_symlink": True,
                "is_custom": False,
                "resolved_path": str(snap if (snap is not None and snap.is_symlink()) else cache_repo_dir),
            }
        if snap is not None:
            try:
                hub_root = _hf_cache_root().resolve()
                snap_outside_hub = not snap.resolve().is_relative_to(hub_root)
            except OSError:
                snap_outside_hub = True
            return {
                "remove_action": "unlink" if snap_outside_hub else "remove",
                "is_external": snap_outside_hub,
                "is_symlink": False,
                "is_custom": False,
                "resolved_path": str(snap),
                "hf_repo_id": check_repo,
            }

    return {
        "remove_action": "remove",
        "is_external": False,
        "is_symlink": False,
        "is_custom": False,
        "resolved_path": None,
    }


def uninstall_model(model_id: str, force: bool = False) -> tuple[bool, str | None]:
    with _model_maintenance_lock:
        return _uninstall_model(model_id, force=force)


def _uninstall_model(model_id: str, force: bool = False) -> tuple[bool, str | None]:
    """Remove a model's weights from disk. Refuses (False, reason) while the model
    is queued/generating or a weights download is in-flight for it."""
    minfo = get_model_info(model_id)
    if not minfo:
        return False, "unknown model"
    if model_id not in MODELS:
        # Custom registry ids resolve through get_model_info above, but they
        # own no removable weights here: a translated sdxl entry reaching the
        # model_dir branch below would rmtree a built-in's weights. (The
        # DELETE /api/models/{id} route already 404s these ids; custom models
        # are unlinked via DELETE /api/custom-models/{id}.)
        return False, "custom models cannot be uninstalled"
    try:
        import state

        with state._JOBS_LOCK:
            for j in state.JOBS.values():
                if j.get("status") not in ("generating", "queued"):
                    continue
                req = j.get("request")
                if req is None:
                    continue
                rid = getattr(req, "model", "") if not isinstance(req, dict) else req.get("model", "")
                if rid == model_id or rid == minfo.get("repo") or (get_model_info(rid) or {}).get("id") == model_id:
                    return False, f"{model_id} has an active generation job"
        with state._MODEL_DOWNLOAD_LOCK:
            for t in state.MODEL_DOWNLOAD_TASKS.values():
                if t.get("model_id") == model_id and t.get("status") == "downloading":
                    return False, f"{model_id} is currently downloading"
    except Exception as e:
        print(f"[generator] uninstall guard error: {e}", flush=True)

    configured_local = app_settings.configured_model_local_path(model_id)
    raw_override = str((app_settings.get_settings().get("model_paths") or {}).get(model_id, "") or "")
    local_raw = app_settings.model_local_path(model_id)
    storage = classify_model_storage(model_id, minfo)
    unlinked = False
    try:
        if configured_local or raw_override or local_raw:
            # Pointer install: unlink only; never delete the user's own files.
            app_settings.update_settings({"model_paths": {model_id: ""}})
            unlinked = True
        elif storage.get("is_symlink") and storage.get("resolved_path"):
            sym_path = Path(storage["resolved_path"])
            if sym_path.is_symlink():
                # Symlinked model directory: unlink the symlink itself, never rmtree target.
                sym_path.unlink()
                unlinked = True
        elif minfo.get("engine") == "sdxl":
            d = storage.get("resolved_path") or minfo.get("model_dir")
            if d and Path(d).exists():
                if Path(d).is_symlink():
                    Path(d).unlink()
                    unlinked = True
                else:
                    if _is_shared_asset_store() and Path(d).resolve().is_relative_to(Path(ASSET_DIR).expanduser().resolve()):
                        if not force:
                            return False, "model is in the shared asset store; remove it from the source application (use force=true to override)"
                    if storage.get("is_external") and not force:
                        return False, "model is in an external/sideloaded directory; remove it from its source location (use force=true to override)"
                    import shutil

                    shutil.rmtree(Path(d), ignore_errors=True)
                    if Path(d).exists():
                        return False, "failed to remove model directory"
        elif model_id == "krea2-turbo":
            import shutil

            for d in krea_install_paths():
                if d.is_symlink():
                    d.unlink()
                    unlinked = True
                    continue
                if not d.exists():
                    continue
                if _is_shared_asset_store() and not force:
                    return False, "model is in the shared asset store; remove it from the source application (use force=true to override)"
                shutil.rmtree(d, ignore_errors=True)
                if d.exists():
                    return False, "failed to remove local model bundle"
        else:
            if storage.get("is_external") and not force:
                if _is_shared_asset_store():
                    return False, "model is in the shared asset store; remove it from the source application (use force=true to override)"
                return False, "model is in an external/sideloaded directory; remove it from its source location (use force=true to override)"
            import shutil

            default_dir = Path(ASSET_DIR).expanduser() / "models" / model_id
            removed_managed = False
            if default_dir.is_symlink():
                default_dir.unlink()
                unlinked = True
                removed_managed = True
            elif default_dir.is_dir():
                shutil.rmtree(default_dir, ignore_errors=True)
                if default_dir.exists():
                    return False, "failed to remove model directory"
                removed_managed = True
            elif force and storage.get("resolved_path"):
                res_p = Path(storage["resolved_path"])
                try:
                    in_models = res_p.resolve().is_relative_to((Path(ASSET_DIR).expanduser() / "models").resolve())
                except OSError:
                    in_models = False
                if in_models and res_p.is_dir() and not res_p.is_symlink():
                    shutil.rmtree(res_p, ignore_errors=True)
                    if res_p.exists():
                        return False, "failed to remove model directory"
                    removed_managed = True
            if not removed_managed:
                repo = storage.get("hf_repo_id") or model_download_repo(model_id, minfo) or ""
                if "/" not in repo:
                    return False, "model has no removable weights"
                if not _delete_hf_repo_cache(repo):
                    return False, "failed to remove model from Hugging Face cache"
    except Exception as e:
        return False, f"uninstall error: {e}"

    with _lock:
        if _current_pipeline_model == model_id:
            _drop_mflux_pipeline()
        if minfo.get("engine") == "sdxl" and _sdxl_daemon is not None and _sdxl_daemon.poll() is None:
            _kill_sdxl_daemon()
        if minfo.get("engine") == "qwen" and _qwen_process is not None and _qwen_process.poll() is None:
            _kill_qwen_process()
        if (minfo.get("engine") == "moss" or "moss" in str(model_id)) and _moss_process is not None and _moss_process.poll() is None:
            _kill_moss_process()
        if minfo.get("engine") == "fibo2" and _fibo_daemon is not None and _fibo_daemon.poll() is None:
            _kill_fibo_daemon()

    if unlinked:
        return True, "local path unlinked; files left on disk"
    return True, None


def _delete_hf_repo_cache(repo_id: str, cache_dir: str | Path | None = None) -> bool:
    """Remove one repo from the active configured Hugging Face cache root."""
    removed_any = False
    root = Path(cache_dir).expanduser() if cache_dir is not None else _hf_repo_cache_dir(repo_id).parent
    try:
        from huggingface_hub import scan_cache_dir

        info = scan_cache_dir(cache_dir=str(root))
        for r in info.repos:
            if r.repo_id == repo_id:
                r.delete()
                removed_any = True
                break
    except Exception as e:
        print(f"[generator] hf cache delete failed: {e}", flush=True)
    # belt & braces: drop a half-removed / stale directory (e.g. interrupted downloads)
    stale = root / f"models--{repo_id.replace('/', '--')}"
    try:
        if stale.exists():
            import shutil

            shutil.rmtree(stale, ignore_errors=True)
    except OSError:
        pass
    return removed_any or not stale.exists()


_STORAGE_STATS_TTL_S = 60.0
_storage_stats_cache: tuple[float, dict] | None = None


def _storage_stats() -> dict:
    """Disk counters for the engine panel, cached for a minute.

    Walking GENERATED_DIR costs ~32ms with ~4400 entries, and the frontend polls
    /api/engine/status every 5s from a component that is mounted on every tab, so
    the scan was burning ~0.6s of CPU per minute away from the generation thread.
    The numbers only move when an image is written or deleted, which the panel
    already reflects within one poll anyway.
    """
    global _storage_stats_cache
    now = time.monotonic()
    cached = _storage_stats_cache
    if cached is not None and now - cached[0] < _STORAGE_STATS_TTL_S:
        return dict(cached[1])
    stats: dict = {}
    try:
        images = [f for f in GENERATED_DIR.iterdir() if f.is_file() and f.suffix.lower() in (".png", ".jpeg", ".jpg", ".webp", ".heic")]
        stats["generated_dir"] = str(GENERATED_DIR)
        stats["image_count"] = len(images)
        stats["image_bytes"] = sum(f.stat().st_size for f in images)
        stats["settings_file"] = str(app_settings.SETTINGS_FILE)
        stats["settings_exists"] = app_settings.SETTINGS_FILE.exists()
    except Exception as e:
        stats["error"] = str(e)
    _storage_stats_cache = (now, stats)
    return dict(stats)


def get_engine_status() -> dict:
    """Live snapshot of the Apple Silicon / MLX runtime, resident pipelines and
    disk state — drives the ⚙️ Parameters > Engine & GPU section."""
    status: dict = {
        "meta": {},
        "metal": {"last_run_peak_memory": engine_metrics.last_completed_mlx_peak_bytes() or None},
        "wired": {},
        "mflux": {},
        "sdxl": {},
        "taef": [],
        "storage": {},
    }
    try:
        import platform

        status["meta"] = {
            "engine": "MLX",
            "python": platform.python_version(),
            "platform": platform.platform(),
        }
    except Exception:
        pass

    try:
        status["meta"]["memory_gb"] = hardware_limits.memory_profile()["total_gb"]
    except Exception:
        pass

    try:
        import mlx.core as mx

        dev_info = getattr(mx, "device_info", None) or getattr(mx.metal, "device_info", None)
        if dev_info:
            d = dev_info()
            status["metal"]["memory_size"] = d.get("memory_size")
            status["metal"]["recommended_max_working_set_size"] = (
                d.get("max_recommended_working_set_size") or d.get("recommended_max_working_set_size")
            )
            status["metal"]["name"] = d.get("name") or d.get("model")
    except Exception:
        pass

    try:
        import mlx.core as mx

        peak = getattr(mx, "get_peak_memory", None) or getattr(mx.metal, "get_peak_memory", None)
        if peak:
            # Generation stage metrics reset MLX's mutable peak counter. Use the
            # per-run value retained by those snapshots; before the first measured
            # run, fall back to MLX's raw counter.
            status["metal"]["peak_memory"] = engine_metrics.retained_mlx_peak_bytes() or peak()
        cache = getattr(mx, "get_cache_memory", None) or getattr(mx.metal, "get_cache_memory", None)
        if cache:
            status["metal"]["cache_memory"] = cache()
    except Exception:
        pass

    # auto/derived are reported separately from the configured number so the UI can say
    # "Auto (10.88 GB)" instead of showing a derived figure as though the user had typed
    # it -- which would then be persisted on the next save and freeze a machine-specific
    # constant into the settings again, the exact bug this change exists to remove.
    status["metal"]["cache_mode"] = hardware_limits.metal_cache_mode()
    status["metal"]["cache_limit_bytes"] = hardware_limits.metal_cache_limit_bytes()
    status["metal"]["compute_precision"] = app_settings.get_setting("compute_precision") or "auto"
    status["metal"]["ssd_stream"] = bool(app_settings.get_setting("ssd_stream"))
    status["metal"]["liteca_enabled"] = bool(app_settings.get_setting("liteca_enabled"))
    status["metal"]["liteca_speed_tier"] = app_settings.get_setting("liteca_speed_tier") or "normal"
    try:
        import flux2_small_te

        status["metal"]["flux2_9b_small_te"] = flux2_small_te.status_dict()
    except Exception:
        status["metal"]["flux2_9b_small_te"] = {"installed": False, "enabled": False, "downloading": False}
    status["wired"] = {
        "generic_limit_gb": _wired_limit_gb(),
        "generic_auto": _wired_limit_gb() is None,
        "generic_derived_gb": _derived_wired_budget_gb(),
        "generic_budget_bytes": _wired_limit_bytes(),
        "krea_limit_gb": _krea_wired_limit_gb(),
        "krea_auto": _krea_wired_limit_gb() is None,
        "krea_derived_gb": _derived_wired_budget_gb(),
        "krea_budget_bytes": _krea_wired_limit_bytes(),
    }

    now = time.time()
    mflux_idle = _mflux_idle_kill_s()
    status["mflux"] = {
        "resident": _pipeline is not None and _sdxl_daemon is None and _qwen_process is None,
        "model": _current_pipeline_model,
        "idle_kill_s": mflux_idle,
        "watchdog_armed": _mflux_watchdog is not None and _mflux_watchdog.is_alive(),
        "idle_since": _mflux_idle_since,
        "seconds_until_release": (
            max(0, mflux_idle - (now - _mflux_idle_since)) if _mflux_idle_since else None
        ),
        "prompt_cache_size": _prompt_cache_len(),
    }
    sdxl_idle = _sdxl_idle_kill_s()
    status["sdxl"] = {
        "resident": _pipeline is None and _qwen_process is None and _sdxl_daemon is not None and _sdxl_daemon.poll() is None,
        "pid": _sdxl_daemon.pid if _sdxl_daemon is not None else None,
        "model": Path(_current_sdxl_model).name if _current_sdxl_model else None,
        "idle_kill_s": sdxl_idle,
        "watchdog_armed": _sdxl_watchdog is not None and _sdxl_watchdog.is_alive(),
        "idle_since": _sdxl_idle_since,
        "seconds_until_release": (
            max(0, sdxl_idle - (now - _sdxl_idle_since)) if _sdxl_idle_since else None
        ),
        "stderr_tail": "".join(_sdxl_stderr_tail)[-1200:],
    }
    qwen_idle = _qwen_idle_kill_s()
    status["qwen"] = {
        "resident": _pipeline is None and _sdxl_daemon is None and _qwen_process is not None and _qwen_process.poll() is None,
        "pid": _qwen_process.pid if _qwen_process is not None else None,
        "idle_kill_s": qwen_idle,
        "watchdog_armed": _qwen_watchdog is not None and _qwen_watchdog.is_alive(),
        "idle_since": _qwen_idle_since,
        "seconds_until_release": (
            max(0, qwen_idle - (now - _qwen_idle_since)) if _qwen_idle_since else None
        ),
    }
    fibo_idle = _fibo_idle_kill_s()
    status["fibo2"] = {
        "resident": _pipeline is None and _sdxl_daemon is None and _qwen_process is None and _moss_process is None and _fibo_daemon is not None and _fibo_daemon.poll() is None,
        "pid": _fibo_daemon.pid if _fibo_daemon is not None else None,
        "idle_kill_s": fibo_idle,
        "watchdog_armed": _fibo_watchdog is not None and _fibo_watchdog.is_alive(),
        "idle_since": _fibo_idle_since,
        "seconds_until_release": (
            max(0, fibo_idle - (now - _fibo_idle_since)) if _fibo_idle_since else None
        ),
    }
    moss_idle = _moss_idle_kill_s()
    status["moss"] = {
        "resident": _pipeline is None and _sdxl_daemon is None and _qwen_process is None and _fibo_daemon is None and _moss_process is not None and _moss_process.poll() is None,
        "pid": _moss_process.pid if _moss_process is not None else None,
        "idle_kill_s": moss_idle,
        "watchdog_armed": _moss_watchdog is not None and _moss_watchdog.is_alive(),
        "idle_since": _moss_idle_since,
        "seconds_until_release": (
            max(0, moss_idle - (now - _moss_idle_since)) if _moss_idle_since else None
        ),
    }
    status["subprocesses"] = [
        {"id": "ming", "label": "Ming Design / Layer", "running": False, "idle_policy": "per_job"},
        {"id": "jev", "label": "Jeveration 4B", "running": False, "idle_policy": "per_job"},
        {"id": "rdflow", "label": "RD Flow 64", "running": False, "idle_policy": "per_job"},
        {"id": "rmbg", "label": "RMBG 3.0", "running": is_rmbg_running(), "idle_policy": "per_job"},
        {"id": "usvg", "label": "Unlimited SVG", "running": is_usvg_running(), "idle_policy": "per_job"},
    ]
    status["taef"] = sorted(_taef_models.keys())

    status["storage"].update(_storage_stats())
    return status


class _ProgressCallback:
    def __init__(self, cb, cancel_event=None, phase_cb=None):
        self._cb = cb
        self._cancel_event = cancel_event
        self._phase_cb = phase_cb

    def call_before_loop(self, **kwargs):
        if self._phase_cb:
            self._phase_cb("compiling", "Compiling Metal graph & encoding prompt...")

    def call_in_loop(self, t, **kwargs):
        if self._cancel_event is not None and self._cancel_event.is_set():
            raise GenerationCancelled()
        if self._phase_cb:
            self._phase_cb("generating", f"Denoising step {t + 1}...")
        self._cb(t)

    def call_after_loop(self, **kwargs):
        if self._phase_cb:
            self._phase_cb("saving", "Decoding VAE latents & saving image...")


class _MemoryLifecycleCallback:
    """Invariant 2: Inter-stage evaluation and Metal graph clearing.
    Clears scratch buffers after prompt encoding (before_loop) and forces
    latent evaluation, garbage collection, and cache clearing before VAE decode (after_loop).
    """
    def call_before_loop(self, **kwargs):
        try:
            import mlx.core as mx
            mx.clear_cache()
        except Exception:
            pass

    def call_after_loop(self, latents=None, **kwargs):
        try:
            import mlx.core as mx
            import gc
            if latents is not None:
                mx.eval(latents)
            gc.collect()
            mx.clear_cache()
        except Exception:
            pass


class _Flux1ControlnetStageEvictionCallback:
    """Release FLUX.1 ControlNet components once their stage finishes.

    Flux1Controlnet holds T5 + CLIP (~2.8 GB), the 12B q4 transformer (~6.5 GB),
    and the Canny ControlNet (~1.8 GB) at once (~11.1 GB total), leaving almost
    no headroom for VAE decode under the 10.88 GB wired budget on a 16 GB Mac.
    Dropping text encoders before denoising and transformer + controlnet before
    VAE decode keeps peak memory well inside 16 GB.
    """

    def __init__(self, pipe):
        self._pipe = pipe

    def call_before_loop(self, **kwargs):
        try:
            import mlx.core as mx
            self._pipe.t5_text_encoder = None
            self._pipe.clip_text_encoder = None
            self._pipe._stage_evicted = True
            gc.collect()
            mx.clear_cache()
        except Exception:
            pass

    def call_after_loop(self, latents=None, **kwargs):
        try:
            import mlx.core as mx
            if latents is not None:
                mx.eval(latents)
            self._pipe.transformer = None
            self._pipe.transformer_controlnet = None
            self._pipe._stage_evicted = True
            gc.collect()
            mx.clear_cache()
        except Exception:
            pass


def _normalize_lora_path(path: str) -> str:
    raw = str(path)
    candidate = Path(raw).expanduser()
    if candidate.exists() or raw.startswith(("/", "~", "./", "../")):
        return str(candidate.resolve())
    for folder in (
        ASSET_DIR / "SDXL",
        ASSET_DIR / "lora_files",
        DATA_DIR / "SDXL",
        DATA_DIR / "lora_files",
    ):
        p = folder / raw
        if p.is_file():
            return str(p.resolve())
    return raw


def _is_krea_distill_lora(item) -> bool:
    """True for either Krea 2 distill adapter (3-step or 4-step)."""
    path = item.get("path") if isinstance(item, dict) else str(item)
    path = str(path or "")
    return "krea2_turbo_3step" in path or "krea2_turbo_4step" in path


def _normalize_loras(loras: list[dict] | None) -> list[dict]:
    normalized = []
    for lora in loras or []:
        if not isinstance(lora, dict) or not lora.get("path"):
            continue
        item = dict(lora)
        item["path"] = _normalize_lora_path(item["path"])
        normalized.append(item)
    return normalized


_STAT_RETRY_ATTEMPTS = 3
_STAT_RETRY_DELAY_S = 0.05


def _probe_fs(fn):
    """Run a filesystem probe, retrying transient OSError. Returns (ok, value).

    The model store lives on an external volume, which was
    observed returning a transient ENOENT from stat() in the middle of a
    benchmark. Every consumer used to read a single failed probe as a fact
    about the filesystem, and each of those readings was expensive:

      _lora_signature  -> a different pipeline key -> full 20-40s reload of an
                          otherwise warm pipeline
      _model_path_has_incomplete -> "the download is incomplete" -> the Engine
                          panel offers to re-download 13GB of weights
      _model_is_fully_cached -> installed=False in /api/models

    A retry costs at most 100ms and only on an actual failure.
    """
    last = None
    for attempt in range(_STAT_RETRY_ATTEMPTS):
        try:
            return True, fn()
        except (OSError, ValueError) as e:
            last = e
            if attempt + 1 < _STAT_RETRY_ATTEMPTS:
                time.sleep(_STAT_RETRY_DELAY_S)
    return False, last


_lora_sig_cache: dict = {}


def _lora_signature(path: str) -> tuple:
    normalized = _normalize_lora_path(path)
    ok, stat = _probe_fs(lambda: Path(normalized).stat())
    if ok:
        signature = (normalized, stat.st_size, stat.st_mtime_ns)
        _lora_sig_cache[normalized] = signature
        return signature
    # Never let a failed probe invalidate a warm pipeline: fall back to the last
    # signature actually observed for this path. Only a path we have never seen
    # reports None, which is what a genuinely missing file should look like.
    previous = _lora_sig_cache.get(normalized)
    if previous is not None:
        return previous
    return (normalized, None, None)


def _effective_compute_precision(requested: str | None) -> str | None:
    """Resolve explicit per-request override, else fall back to Parameters setting."""
    if requested is not None:
        return requested
    configured = app_settings.get_setting("compute_precision")
    return "float16" if configured == "float16" else None


def _effective_ssd_stream(requested: bool | None = None) -> bool:
    """Resolve explicit per-request override, else fall back to Parameters setting."""
    if requested is not None:
        return bool(requested)
    return bool(app_settings.get_setting("ssd_stream"))


def _effective_liteca_enabled(requested: bool | None = None) -> bool:
    """Resolve explicit per-request override, else fall back to Parameters setting."""
    if requested is not None:
        return bool(requested)
    return bool(app_settings.get_setting("liteca_enabled"))


def _mflux_liteca_scope(model_id: str, pipe, steps: int, *, sampler: str | None = None, has_refs: bool = False):
    """Return a reversible LiteCa context manager for supported in-process mflux DiTs."""
    from contextlib import nullcontext

    if not _effective_liteca_enabled():
        return nullcontext()
    import liteca

    preset = liteca.resolve_preset(model_id, steps, sampler=sampler, has_refs=has_refs)
    if preset is None:
        return nullcontext()
    if preset.family == "ideogram":
        # 2026-12-17: loop-level hook on the monolithic pipeline (vendored
        # ideogram46.py reads pipe._liteca_state). Must come BEFORE the
        # pipe.transformer check: the Ideogram46 pipe only exposes
        # conditional_transformer, so the generic check returned nullcontext
        # and LiteCa never fired for ideogram.
        return liteca.attach_ideogram_loop_cache(pipe, steps, preset)
    transformer = getattr(pipe, "transformer", None)
    if transformer is None:
        return nullcontext()
    if preset.family == "flux2":
        return liteca.patch_flux2_transformer(transformer, steps, preset)
    if preset.family == "flux3":
        return liteca.patch_flux3_transformer(transformer, steps, preset)
    if preset.family == "anima":
        return liteca.patch_anima_transformer(transformer, steps, preset)
    return nullcontext()


def _resolve_compute_precision(value: str | None):
    """Resolve a requested compute precision string into (mx.Dtype | None, label)."""
    if value is None:
        return None, "default"
    normalized = str(value).strip().lower()
    if normalized in ("", "auto", "default"):
        return None, "default"
    import mlx.core as mx

    if normalized == "float16":
        return mx.float16, "float16"
    if normalized == "bfloat16":
        return mx.bfloat16, "bfloat16"
    raise ValueError(f"unsupported compute_precision: {value!r}")


def _mflux_compute_precision_kwargs(dtype) -> dict:
    """Return mflux constructor kwargs for supported lower-precision compute dtypes."""
    if dtype is None:
        return {}
    import mlx.core as mx

    # mflux's ComputePrecision only accepts lower-precision overrides (float16);
    # bfloat16 is the native default when compute_precision is omitted / None.
    if dtype == mx.float16:
        return {"compute_precision": dtype}
    return {}


def _make_pipeline_key(
    model_id: str,
    quantization: int,
    loras: list[dict],
    variant: str = "standard",
    compute_precision: str = "default",
    ssd_stream: bool = False,
) -> tuple:
    return (
        model_id,
        quantization,
        tuple(sorted(_lora_signature(l["path"]) for l in loras)),
        variant,
        compute_precision,
        bool(ssd_stream),
    )


def _update_pipeline_lora_scales(pipe, scales: list[float]):
    transformers = [
        transformer
        for name in ("transformer", "conditional_transformer")
        if (transformer := getattr(pipe, name, None)) is not None
    ]
    if not scales or not transformers:
        return
    try:
        from mflux.models.common.lora.layer.linear_lora_layer import LoRALinear
        from mflux.models.common.lora.layer.fused_linear_lora_layer import FusedLoRALinear

        for transformer in transformers:
            modules = list(transformer.modules())
            for mod in modules:
                if isinstance(mod, LoRALinear):
                    # mflux fuses 2+ LoRAs into FusedLoRALinear, so standalone LoRALinear
                    # only occurs in the single-LoRA case.
                    mod.scale = scales[0]
            for mod in modules:
                if isinstance(mod, FusedLoRALinear):
                    for idx, l in enumerate(mod.loras):
                        if idx < len(scales):
                            l.scale = scales[idx]
        if hasattr(pipe, "lora_scales"):
            pipe.lora_scales = scales
    except Exception as e:
        print(f"[generator] note on dynamic lora scaling: {e}", flush=True)


def _apply_prompt_cache(
    pipe,
    lora_signature=None,
    quantization=None,
    model_fingerprint=None,
    te_signature=None,
):
    return mflux_adapter.apply_prompt_cache(
        pipe,
        lora_signature=lora_signature,
        quantization=quantization,
        model_fingerprint=model_fingerprint,
        te_signature=te_signature,
    )


def _apply_prompt_cache_txt(
    pipe,
    lora_signature=None,
    quantization=None,
    model_fingerprint=None,
    te_signature=None,
):
    return mflux_adapter.apply_prompt_cache_txt(
        pipe,
        lora_signature=lora_signature,
        quantization=quantization,
        model_fingerprint=model_fingerprint,
        te_signature=te_signature,
    )


def _install_flux_text_encoder_tail_trim(pipe):
    return mflux_adapter.install_flux_text_encoder_tail_trim(pipe)


def _install_krea_sampler_scalar_cache():
    return mflux_adapter.install_krea_sampler_scalar_cache()


def _install_krea_euler_a_trailing():
    return mflux_adapter.install_krea_euler_a_trailing()


def _install_zit_dynamic_padding(pipe):
    return mflux_adapter.install_zit_dynamic_padding(pipe)


def _install_flux3_compiled_scheduler_step():
    return mflux_adapter.install_flux3_compiled_scheduler_step()


def _install_rope_cache(model_id: str):
    return mflux_adapter.install_rope_cache(model_id)


def _install_rope_cache_on_class(cls):
    """Patch one rope class in place. Split out of `_install_rope_cache` so the
    trace-safety behaviour can be tested against a throwaway class."""
    orig = cls.__call__
    cache = OrderedDict()

    def _call(self, ids):
        if ids.size == 0 or (hasattr(ids, "shape") and len(ids.shape) > 0 and ids.shape[0] == 0):
            return orig(self, ids)
        # Building the key calls `.tolist()`, which forces an evaluation. Inside an
        # mx.compile trace MLX refuses that outright:
        #   ValueError: [eval] Attempting to eval an array during function
        #   transformations like compile or vmap is not allowed.
        # That is what broke FLUX 4B *edit*: the reference-image path reaches this
        # rope while the compiled graph is being traced, and the whole generation died
        # at denoise step 3/4. It is a catchable Python exception, so fall through to
        # the uncached call instead of dying.
        #
        # Nothing is lost by skipping the cache during tracing: a compiled graph traces
        # once and then reuses its own fused result, so the memo would never be hit for
        # those steps anyway. The cache still does its job on the eager paths.
        try:
            key = (ids.shape, str(ids.dtype), tuple(ids.reshape(-1).tolist()))
        except ValueError:
            return orig(self, ids)
        hit = cache.get(key)
        if hit is None:
            hit = orig(self, ids)
            cache[key] = hit
            total = sum(_value_bytes(v) for v in cache.values())
            while cache and (len(cache) > 8 or total > 8 * (1 << 20)):
                _, value = cache.popitem(last=False) if isinstance(cache, OrderedDict) else (None, None)
                if value is None:
                    cache.clear()
                    break
                total -= _value_bytes(value)
        return hit

    cls.__call__ = _call


_ROPE_CACHE_INSTALLED = set()


def _resolve_sdxl_model_dir(model: str, minfo: dict | None) -> str:
    """Daemon identity for an SDXL id: settings override, then a custom
    entry's own directory, then the built-in model_dir."""
    local = resolve_local_model_path(model)
    if local is not None:
        return str(local)
    entry_path = (minfo or {}).get("local_path")
    if entry_path:
        return str(Path(entry_path).expanduser())
    return str((minfo or {}).get("model_dir") or (ASSET_DIR / "models" / "juggernaut-xl-lightning"))


# The quantised Krea 2 text encoder is a derived artifact: `text_encoder/`
# bf16 shards -> quantised parameter tree. It is keyed by the source shards'
# path, size and mtime, stored in the shared derived-artifact cache, and never
# copied under the model store.
_KREA_TE_ARTIFACT_KIND = "krea2-text-encoder"
_KREA_TE_ARTIFACT_SCHEMA = "krea2-te-artifact-v1"
_KREA_TE_CACHE_DIR_ENV = "DIFFUSIONBEAR_KREA_TE_CACHE_DIR"
_KREA_TE_CACHE_BYTES_ENV = "DIFFUSIONBEAR_KREA_TE_CACHE_BYTES"
_DEFAULT_KREA_TE_CACHE_BYTES = 8 * 1024**3


def _default_krea_te_cache_root() -> Path:
    override = os.environ.get(_KREA_TE_CACHE_DIR_ENV, "").strip()
    if override:
        return Path(override).expanduser()
    # app_settings.DATA_DIR is the writable store; ASSET_DIR can be read-only.
    return Path(app_settings.DATA_DIR) / ".cache" / "krea-te-artifacts"


def _krea_te_cache_bytes() -> int:
    raw = os.environ.get(_KREA_TE_CACHE_BYTES_ENV, "").strip()
    if not raw:
        return _DEFAULT_KREA_TE_CACHE_BYTES
    try:
        value = int(raw)
    except ValueError:
        return _DEFAULT_KREA_TE_CACHE_BYTES
    return value if value > 0 else _DEFAULT_KREA_TE_CACHE_BYTES


def _krea_te_cleanup_stale_pointers(root) -> list[Path]:
    """Delete pointers whose model is provably gone, and return them.

    Safe rule: remove a pointer only when its recorded model path's *parent*
    is still a reachable directory but the model path itself is absent. That
    proves the storage tree is mounted and the model was deleted or moved.

    If the parent (or any ancestor) is also absent, the pointer is kept: an
    external volume may simply be unmounted, and deleting the pointer would
    orphan an artifact that becomes valid again when the volume returns. A
    pointer with unreadable or missing metadata is kept for the same reason;
    only a parent-present/missing-model pair is proof.
    """
    removed = []
    try:
        pointers = list(Path(root).glob("pointer-*.json"))
    except OSError:
        return removed
    for path in pointers:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(data, dict):
            continue
        model_text = data.get("model_path")
        if not isinstance(model_text, str) or not model_text:
            continue
        model = Path(model_text)
        try:
            if model.exists():
                continue
            if model.parent.is_dir():
                path.unlink()
                removed.append(path)
        except OSError:
            continue
    return removed


def _krea_pointer_keys(root) -> set:
    """Cache keys referenced by a per-model pointer file."""
    keys = set()
    try:
        pointers = Path(root).glob("pointer-*.json")
    except OSError:
        return keys
    for path in pointers:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        key = data.get("key") if isinstance(data, dict) else None
        if isinstance(key, str) and len(key) == 64:
            keys.add(key)
    return keys


class _KreaTextEncoderCache(DerivedArtifactCache):
    """Artifact cache that never evicts an entry a pointer still references.

    The Krea source shards are pruned once the derived artifact exists, so
    evicting that artifact would leave the model unusable with no way to rebuild
    it offline. Pointer-referenced entries therefore stay pinned; the LRU only
    reclaims entries no pointer names.
    """

    def _prune(self, max_bytes, protected=None):
        if self.disabled:
            return 0
        if max_bytes is None or max_bytes <= 0:
            return 0
        import shutil

        try:
            with self._lock:
                entries = []
                for child in self.root.iterdir():
                    if not child.is_dir() or child.name.startswith("."):
                        continue
                    artifact = child / "artifact.bin"
                    try:
                        stat = artifact.stat()
                    except OSError:
                        continue
                    entries.append((child, stat.st_mtime, stat.st_size))

                total = sum(size for _, _, size in entries)
                if total <= max_bytes:
                    return 0
                _krea_te_cleanup_stale_pointers(self.root)
                pinned = _krea_pointer_keys(self.root)
                if protected:
                    pinned.add(str(protected))
                candidates = [
                    item for item in entries if item[0].name not in pinned
                ]
                candidates.sort(key=lambda item: (item[1], item[0].name))
                removed = 0
                for entry, _, size in candidates:
                    if total <= max_bytes:
                        break
                    try:
                        shutil.rmtree(entry)
                    except FileNotFoundError:
                        pass
                    except OSError:
                        continue
                    total -= size
                    removed += 1
                return removed
        except OSError:
            return 0


def _make_krea_te_cache() -> DerivedArtifactCache:
    # One q4 encoder is ~2.1GB; the default holds roughly three source versions.
    # Pointer-referenced entries are pinned against eviction.
    return _KreaTextEncoderCache(
        root=_default_krea_te_cache_root(),
        max_bytes=_krea_te_cache_bytes(),
    )


def krea_install_paths() -> list[Path]:
    """Preferred full install first, then the legacy quantized bundle."""
    return [
        ASSET_DIR / "models" / KREA2_INSTALL_DIR_NAME,
        ASSET_DIR / "models" / KREA2_LEGACY_DIR_NAME,
    ]


def krea_text_encoder_is_quantized(model_dir: Path | str) -> bool:
    """True when the text encoder on disk already carries MLX quantized scales.

    The full Ouinche repo ships this. Detecting it must happen before the
    legacy quantization path, or the app tries to quantize a quantized model
    and prunes the only TE it can load.
    """
    index = Path(model_dir) / "text_encoder" / "model.safetensors.index.json"
    if not index.is_file():
        return False
    try:
        data = json.loads(index.read_text("utf-8"))
        weight_map = data.get("weight_map") if isinstance(data, dict) else None
        if not isinstance(weight_map, dict) or not weight_map:
            return False
        return any(str(key).endswith(".scales") for key in weight_map)
    except (OSError, UnicodeError, json.JSONDecodeError):
        return False


def _krea_preferred_install_path() -> Path:
    return ASSET_DIR / "models" / KREA2_INSTALL_DIR_NAME


def _krea_legacy_install_path() -> Path:
    return ASSET_DIR / "models" / KREA2_LEGACY_DIR_NAME


def _krea_te_source_files(model_path) -> list[Path]:
    """Source files the quantised artifact is derived from.

    Weights, config and index are all included, but a key only exists while at
    least one weight shard is present. Pruning removes only the shards; the
    config/index that remain must not be treated as a usable source set.
    """
    te_dir = Path(str(model_path)).expanduser() / "text_encoder"
    files = []
    has_shard = False
    try:
        if te_dir.is_dir():
            for path in sorted(te_dir.rglob("*")):
                if not path.is_file():
                    continue
                if path.name.startswith("._"):
                    continue
                if path.suffix == ".safetensors":
                    has_shard = True
                    files.append(path)
                elif path.name == "config.json" or path.name.endswith(".index.json"):
                    files.append(path)
    except OSError:
        return []
    return files if has_shard else []


def _krea_te_cache_key(model_path, bits: int = 4, group_size: int = 64) -> str | None:
    """Cache key over the source text encoder plus the quantisation options.

    Returns None when the source files are absent or caching is disabled: a key
    built without a real fingerprint could not distinguish old weights.
    """
    if os.environ.get("MLX_DISABLE_KREA_TE_CACHE") == "1":
        return None
    sources = _krea_te_source_files(model_path)
    if not sources:
        return None
    try:
        return DerivedArtifactCache.key(
            _KREA_TE_ARTIFACT_KIND,
            sources,
            _KREA_TE_ARTIFACT_SCHEMA,
            {"bits": int(bits), "group_size": int(group_size)},
        )
    except Exception:
        return None


def _krea_te_legacy_sibling(model_path, bits: int = 4, group_size: int = 64):
    """The pre-Task-15 q4 sibling under ``ASSET_DIR/models``, if it exists.

    Older builds wrote ``<name>-te-q<bits>-g<group>-<sha10(str(path))>.safetensors``
    next to the model. Upgrade installs may have had the bf16 source pruned, so
    this file can be the only encoder copy left.
    """
    import hashlib

    models_dir = ASSET_DIR / "models"
    name = Path(str(model_path)).name or "krea2"
    candidates = []
    for text in (
        str(model_path),
        str(Path(str(model_path)).expanduser()),
        str(Path(str(model_path)).expanduser().resolve()),
    ):
        digest = hashlib.sha256(text.encode()).hexdigest()[:10]
        candidates.append(
            models_dir / f"{name}-te-q{bits}-g{group_size}-{digest}.safetensors"
        )
    for path in candidates:
        try:
            if path.is_file() and not path.name.startswith("._"):
                return path
        except OSError:
            continue
    try:
        loose = sorted(
            path
            for path in models_dir.glob(f"{name}-te-q{bits}-g{group_size}-*.safetensors")
            if not path.name.startswith("._")
        )
    except OSError:
        loose = []
    if len(loose) == 1:
        return loose[0]
    return None


def _krea_te_file_sha256(path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            chunk = handle.read(1 << 20)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _krea_te_manifest_sha256(artifact_path) -> str | None:
    try:
        data = json.loads(
            (Path(artifact_path).parent / "manifest.json").read_text(
                encoding="utf-8"
            )
        )
    except (OSError, ValueError):
        return None
    sha = data.get("sha256") if isinstance(data, dict) else None
    return sha if isinstance(sha, str) else None


def _krea_te_import_legacy(cache, model_path, bits: int = 4, group_size: int = 64):
    """One-time import of the legacy sibling into the artifact cache.

    Only runs when no source shards remain; a live source always rebuilds and
    wins. The legacy file is deleted only after the cached artifact's manifest
    SHA-256 matches the legacy file's SHA-256 and the pointer is durable, so a
    failed import never destroys the last copy. Returns the cache key, or None
    when there is nothing to import.
    """
    if cache is None or cache.disabled:
        return None
    if os.environ.get("MLX_DISABLE_KREA_TE_CACHE") == "1":
        return None
    if _krea_te_source_files(model_path):
        return None
    legacy = _krea_te_legacy_sibling(model_path, bits, group_size)
    if legacy is None:
        return None
    try:
        key = DerivedArtifactCache.key(
            _KREA_TE_ARTIFACT_KIND,
            [legacy],
            _KREA_TE_ARTIFACT_SCHEMA,
            {
                "bits": int(bits),
                "group_size": int(group_size),
                "legacy": True,
            },
        )
    except Exception:
        return None
    try:
        legacy_sha = _krea_te_file_sha256(legacy)
    except OSError:
        return None

    cached = cache.get(key)
    if cached is not None and _krea_te_manifest_sha256(cached) != legacy_sha:
        _discard_krea_te_entry(cache, key)
        cached = None
    if cached is None:
        cached = cache.put(key, legacy)
    if cached is None or _krea_te_manifest_sha256(cached) != legacy_sha:
        return None

    if _krea_te_write_pointer(cache, model_path, bits, group_size, key):
        try:
            legacy.unlink()
        except OSError:
            pass
    return key


def _krea_te_key_and_path(cache, model_path, bits: int = 4, group_size: int = 64):
    """Resolve a key and artifact path across source, pointer and legacy states."""
    try:
        _krea_te_cleanup_stale_pointers(cache.root)
    except Exception:
        pass
    key = _krea_te_resolved_key(model_path, bits, group_size)
    path = cache.get(key) if key else None
    if path is None:
        legacy_key = _krea_te_import_legacy(cache, model_path, bits, group_size)
        if legacy_key is not None:
            legacy_path = cache.get(legacy_key)
            if legacy_path is not None:
                return legacy_key, legacy_path
    return key, path


def _krea_te_pointer_path(cache, model_path, bits: int, group_size: int) -> Path:
    """Per-model pointer to the last artifact key.

    The key needs the source shards, but ``ensure_krea_text_encoder_quantized``
    prunes those shards once a valid artifact exists. The pointer lets a later
    process find the artifact after that prune. When the sources are present
    again (a re-download), the freshly computed key wins and a stale pointer is
    ignored.
    """
    import hashlib

    digest = hashlib.sha256(str(Path(str(model_path)).expanduser().resolve()).encode()).hexdigest()[:16]
    return cache.root / f"pointer-{digest}-q{bits}-g{group_size}.json"


def _krea_te_read_pointer(cache, model_path, bits: int, group_size: int) -> str | None:
    path = _krea_te_pointer_path(cache, model_path, bits, group_size)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    if data.get("schema") != _KREA_TE_ARTIFACT_SCHEMA:
        return None
    if data.get("bits") != int(bits) or data.get("group_size") != int(group_size):
        return None
    key = data.get("key")
    if not isinstance(key, str) or len(key) != 64:
        return None
    return key


def _krea_te_write_pointer(cache, model_path, bits: int, group_size: int, key: str) -> bool:
    """Persist the pointer; True only when it is durably on disk."""
    path = _krea_te_pointer_path(cache, model_path, bits, group_size)
    try:
        atomic_write_json(
            path,
            {
                "schema": _KREA_TE_ARTIFACT_SCHEMA,
                "model_path": str(Path(str(model_path)).expanduser().resolve()),
                "bits": int(bits),
                "group_size": int(group_size),
                "key": str(key),
                "sources": [
                    [str(source), int(source.stat().st_size), int(source.stat().st_mtime_ns)]
                    for source in _krea_te_source_files(model_path)
                ],
            },
            indent=None,
        )
        return True
    except Exception:
        return False


def _krea_te_resolved_key(model_path, bits: int = 4, group_size: int = 64) -> str | None:
    """Key from live source files, else the pointer recorded before they were pruned."""
    key = _krea_te_cache_key(model_path, bits, group_size)
    if key is not None:
        return key
    if os.environ.get("MLX_DISABLE_KREA_TE_CACHE") == "1":
        return None
    return _krea_te_read_pointer(
        _make_krea_te_cache(), model_path, bits, group_size
    )


def _discard_krea_te_entry(cache, key) -> None:
    if cache is None or key is None:
        return
    try:
        entry = cache.get_path(key).parent
        if entry.is_symlink() or not entry.is_dir():
            if entry.exists():
                entry.unlink()
        else:
            import shutil

            shutil.rmtree(entry, ignore_errors=True)
    except Exception:
        pass


def _install_krea_te_bf16_skip() -> None:
    return mflux_adapter.install_krea_te_bf16_skip()


def _krea_te_from_disk(model_path, bits: int = 4, group_size: int = 64):
    """Rebuild the quantised encoder from the artifact cache, or None on a miss."""
    import mlx.core as mx
    import mlx.nn as nn
    from mflux.models.krea2.model.krea2_text_encoder.text_encoder import Krea2TextEncoder

    cache = _make_krea_te_cache()
    key, path = _krea_te_key_and_path(cache, model_path, bits, group_size)
    if path is None:
        return None
    try:
        module = Krea2TextEncoder()
        nn.quantize(module, bits=bits, group_size=group_size)
        weights = mx.load(str(path), format="safetensors")
        module.load_weights(list(weights.items()))
        mx.eval(module.parameters())
        return module
    except Exception as exc:
        print(f"[generator] WARN Krea 2 q4 text-encoder cache unusable ({exc}); falling back", flush=True)
        _discard_krea_te_entry(cache, key)
        return None


def _krea_te_save_disk(module, model_path, bits: int = 4, group_size: int = 64) -> Path | None:
    """Persist the quantised encoder so later processes never load bf16 at all."""
    import mlx.core as mx
    from mlx.utils import tree_flatten

    if os.environ.get("MLX_DISABLE_KREA_TE_CACHE") == "1":
        return None
    key = _krea_te_cache_key(model_path, bits, group_size)
    if key is None:
        return None
    cache = _make_krea_te_cache()
    if cache.disabled:
        return None
    temp_dir = None
    try:
        cache.root.parent.mkdir(parents=True, exist_ok=True)
        temp_dir = tempfile.mkdtemp(prefix=".krea-te-", dir=str(cache.root.parent))
        tmp = Path(temp_dir) / "text_encoder.partial.safetensors"
        mx.save_safetensors(str(tmp), dict(tree_flatten(module.parameters())))
        cached = cache.put(key, tmp)
        if cached is not None:
            _krea_te_write_pointer(cache, model_path, bits, group_size, key)
        return cached
    except Exception as exc:
        print(f"[generator] WARN could not persist Krea 2 q4 text encoder ({exc})", flush=True)
        return None
    finally:
        if temp_dir is not None:
            import shutil

            shutil.rmtree(temp_dir, ignore_errors=True)


def _krea_quantized_text_encoder(pipe, model_path, bits: int = 4, group_size: int = 64):
    """Return a 4-bit Krea 2 text encoder, reusing the in-memory cache or disk if available."""
    import mlx.core as mx
    import mlx.nn as nn

    key = (str(model_path), bits, group_size)
    disabled = os.environ.get("MLX_DISABLE_KREA_TE_CACHE") == "1"
    with _krea_te_lock:
        cached = None if disabled else (_krea_te_cache.get("module") if _krea_te_cache.get("key") == key else None)
        fresh = getattr(pipe, "text_encoder", None)
        if cached is not None:
            if fresh is not None and fresh is not cached:
                pipe.text_encoder = None
                del fresh
                gc.collect()
                mx.clear_cache()
            pipe.text_encoder = cached
            return cached

        if fresh is None:
            return None
        nn.quantize(fresh, bits=bits, group_size=group_size)
        mx.eval(fresh)
        mx.clear_cache()
        gc.collect()
        if not disabled:
            _krea_te_cache["key"] = key
            _krea_te_cache["module"] = fresh
            _krea_te_save_disk(fresh, model_path, bits, group_size)
        return fresh


def _clear_krea_te_cache():
    """Release the cached quantized Krea 2 text encoder (~2.1GB q4)."""
    global _krea_te_cache
    with _krea_te_lock:
        if not _krea_te_cache:
            return
        _krea_te_cache = {}
    gc.collect()
    try:
        import mlx.core as mx
        mx.clear_cache()
    except Exception:
        pass


def ensure_krea_text_encoder_quantized(model_dir: Path | str, task_progress_cb=None) -> Path | None:
    """Ensure the derived q4 Krea 2 text encoder is cached, and prune bf16 shards."""
    import gc
    model_dir = Path(model_dir)
    if krea_text_encoder_is_quantized(model_dir):
        return None
    cache = _make_krea_te_cache()
    te_dir = model_dir / "text_encoder"
    if cache.disabled:
        has_bf16_sources = te_dir.is_dir() and any(
            not f.name.startswith("._") for f in te_dir.glob("*.safetensors")
        )
        if has_bf16_sources:
            return None

    def _resolve():
        return _krea_te_key_and_path(cache, model_dir, 4, 64)

    key, q4_path = _resolve()

    if q4_path is None and te_dir.is_dir():
        shards = [f for f in te_dir.glob("*.safetensors") if not f.name.startswith("._")]
        saved_path = None
        if shards:
            print(f"[generator] Quantizing Krea 2 text encoder at {te_dir} to 4-bit...", flush=True)
            if task_progress_cb:
                task_progress_cb("Quantizing text encoder to 4-bit...")
            try:
                import mlx.core as mx
                import mlx.nn as nn
                from mflux.models.common.weights.loading.weight_loader import WeightLoader
                from mflux.models.krea2.model.krea2_text_encoder.text_encoder import Krea2TextEncoder
                from mflux.models.krea2.weights.krea2_weight_definition import Krea2WeightDefinition

                comp = next(c for c in Krea2WeightDefinition.get_components() if c.name == "text_encoder")
                raw_weights, _, _ = WeightLoader._load_component(model_dir, comp)

                te_mod = Krea2TextEncoder()
                te_mod.update(raw_weights)
                del raw_weights
                nn.quantize(te_mod, bits=4, group_size=64)
                mx.eval(te_mod)
                saved_path = _krea_te_save_disk(te_mod, model_dir, 4, 64)
                del te_mod
                gc.collect()
                mx.clear_cache()
                print(f"[generator] Successfully quantized Krea 2 TE to {saved_path}", flush=True)
            except Exception as exc:
                print(f"[generator] Failed to quantize Krea 2 TE during setup: {exc}", flush=True)
        if saved_path is not None:
            key = _krea_te_cache_key(model_dir, 4, 64) or key
            q4_path = saved_path
        else:
            key, q4_path = _resolve()

    # Prune unneeded BF16 shards only once the derived artifact is safely cached
    # AND a durable pointer can still find it afterwards.
    if q4_path is not None and q4_path.stat().st_size > 1 << 30 and te_dir.is_dir():
        if key is None:
            key = _krea_te_resolved_key(model_dir, 4, 64)
        pointer_ok = (
            key is not None
            and _krea_te_read_pointer(cache, model_dir, 4, 64) == key
        )
        if not pointer_ok and key is not None:
            pointer_ok = _krea_te_write_pointer(cache, model_dir, 4, 64, key)
        if not pointer_ok:
            print(
                "[generator] WARN Krea 2 pointer is not durable; keeping bf16 text-encoder shards",
                flush=True,
            )
            return q4_path
        shards = [f for f in te_dir.glob("*.safetensors") if not f.name.startswith("._")]
        total_bytes = sum(f.stat().st_size for f in shards)
        if total_bytes > 3 << 30:  # > 3GB unquantized shards
            for f in shards:
                try:
                    f.unlink()
                except OSError:
                    pass
            print(f"[generator] Pruned {total_bytes // (1 << 20)} MB of unneeded BF16 text encoder shards", flush=True)

    return q4_path


def _build_flux3_pipeline(model_path: str, quantization: int, variant: str, compute_precision=None):
    """Construct a Flux3Klein / Flux3KleinEdit pipeline with base-variant fallback."""
    _install_flux3_compiled_scheduler_step()
    if variant == "edit":
        from mflux.models.flux3.variants.edit.flux3_klein_edit import Flux3KleinEdit as pipe_cls
    else:
        from mflux.models.flux3 import Flux3Klein as pipe_cls
    precision_kwargs = _mflux_compute_precision_kwargs(compute_precision)
    try:
        pipe = pipe_cls(model_path=model_path, quantize=quantization, **precision_kwargs)
    except Exception as exc:
        if "target_timestep_embedder" in str(exc) or "flux3-image-klein-base" in str(exc):
            from mflux.models.common.config.model_config import ModelConfig
            pipe = pipe_cls(
                model_path=model_path,
                quantize=quantization,
                model_config=ModelConfig.flux3_image_klein_base(),
                **precision_kwargs,
            )
        elif "do not fit this model" in str(exc):
            # Surface the exact underlying loader diagnostic (which component +
            # expected vs found keys) alongside the reinstall CTA so genuine
            # layout mismatches and broken weights are never masked by a generic claim.
            is_official_repo = "FLUX-3-Klein-MLX-Q4" in str(model_path)
            hint = (
                "Reinstall 'zimageapp/FLUX-3-Klein-MLX-Q4' (Models tab or Full re-download)."
                if is_official_repo
                else "Reinstall 'zimageapp/FLUX-3-Klein-MLX-Q4' (Models tab or Full re-download) and remove any incompatible third-party copy."
            )
            raise LayoutMismatchError(
                f"FLUX.3-klein: weights in '{model_path}' failed layout validation: {exc}. {hint}",
                model_id="flux3-klein",
                repo="zimageapp/FLUX-3-Klein-MLX-Q4",
            ) from exc
        else:
            raise
    _apply_vae_tiling(pipe, default_size=512, model_label="flux3-klein")
    return pipe


def _build_custom_pipeline(model_id: str, info: dict, quantization: int, loras: list[dict],
                           scales: list, variant: str, local_arg: str | None, phase_cb=None,
                           compute_precision=None):
    """In-process pipeline for a custom registry id. Custom ids only; the
    built-in model_id == chain in _get_pipeline is untouched.

    Delegates to the existing per-family builders with entry-derived args:
    Flux2Klein with the ModelConfig matching the verified variant, while SDXL
    (daemon) and Qwen/MOSS/FIBO2 (subprocesses) dispatch in generate() before
    reaching this function. A vanished directory fails with the existing
    friendly validation error, never a traceback. Custom entries run family
    defaults: no Lightning-style auto-injection, no tuning flags.
    """
    label = info.get("label", model_id)
    family = info.get("family")
    entry_path = info.get("local_path") or local_arg
    if entry_path is None:
        raise ValueError(f"{label}: no local weights directory is registered for this model")
    entry_dir = Path(entry_path).expanduser()
    if family in ("sdxl", "qwen", "moss", "fibo2"):
        # Never built in-process: SDXL runs in its daemon keyed by entry_dir;
        # Qwen, MOSS and FIBO 2.0 run in subprocesses. Reaching here means
        # dispatch regressed -- except a vanished directory still deserves
        # a friendly layout error instead of a bare unknown-model refusal.
        if family == "sdxl":
            ok, why = sdxl_layout_report(entry_dir)
            if not ok:
                raise ValueError(f"SDXL cannot load this model: {why}")
        else:
            ok, why = validate_local_model_dir(model_id, entry_dir)
            if not ok:
                raise ValueError(f"{label}: {why}")
        raise ValueError(f"unknown model: {model_id}")
    if family == "ideogram":
        ok, why = validate_local_model_dir(model_id, entry_dir)
        if not ok:
            raise ValueError(f"{label}: {why}")
        import json
        from mflux.models.common.config.model_config import ModelConfig

        model_index = {}
        try:
            model_index = json.loads((entry_dir / "model_index.json").read_text(encoding="utf-8"))
        except Exception:
            pass
        lora_paths = [l["path"] for l in loras] or None
        lora_scales = scales or None
        if "Ideogram46" in str(model_index.get("_class_name", "")):
            from mflux.models.ideogram4.variants.txt2img.ideogram46 import Ideogram46

            return Ideogram46(
                model_path=str(entry_dir),
                quantize=quantization,
                model_config=ModelConfig.ideogram46_dev_fp8(),
                lora_paths=lora_paths,
                lora_scales=lora_scales,
                bake_lora=False,
            )
        from mflux.models.ideogram4.variants.txt2img.ideogram4 import Ideogram4

        return Ideogram4(
            model_path=str(entry_dir),
            quantize=quantization,
            model_config=ModelConfig.ideogram4_fp8(),
            lora_paths=lora_paths,
            lora_scales=lora_scales,
        )
    if family == "ernie":
        ok, why = validate_local_model_dir(model_id, entry_dir)
        if not ok:
            raise ValueError(f"{label}: {why}")
        from mflux.models.common.config.model_config import ModelConfig
        from mflux.models.ernie_image.variants.txt2img.ernie_image import ErnieImage

        cfg = ModelConfig.ernie_image_turbo()
        cfg_file = entry_dir / "mflux_model_config.json"
        if cfg_file.is_file():
            try:
                cfg_meta = json.loads(cfg_file.read_text(encoding="utf-8"))
                name_str = str(cfg_meta.get("model_name") or cfg_meta.get("base_model") or "")
                if "ernie-image" in name_str.lower() and "turbo" not in name_str.lower():
                    cfg = ModelConfig.ernie_image()
            except Exception:
                pass
        return ErnieImage(
            quantize=quantization,
            model_path=str(entry_dir),
            model_config=cfg,
            lora_paths=[l["path"] for l in loras] or None,
            lora_scales=scales or None,
            bake_lora=False,
        )
    if family == "flux1":
        ok, why = validate_local_model_dir(model_id, entry_dir)
        if not ok:
            raise ValueError(f"{label}: {why}")
        from mflux.models.flux.variants.txt2img.flux import Flux1

        return Flux1(
            model_path=str(entry_dir),
            quantize=quantization,
            lora_paths=[l["path"] for l in loras] or None,
            lora_scales=scales or None,
            bake_lora=False,
        )
    if family == "flux3":
        ok, why = validate_local_model_dir(model_id, entry_dir)
        if not ok:
            raise ValueError(f"{label}: {why}")
        return _build_flux3_pipeline(str(entry_dir), quantization, variant, compute_precision=compute_precision)
    if family == "flux2":
        ok, why = validate_local_model_dir(model_id, entry_dir)
        if not ok:
            raise ValueError(f"{label}: {why}")
        model_path = str(entry_dir)
        lora_paths = [l["path"] for l in loras] or None
        lora_scales = scales or None
        precision_kwargs = _mflux_compute_precision_kwargs(compute_precision)
        if variant == "edit":
            from mflux.models.flux2.variants.edit.flux2_klein_edit import Flux2KleinEdit

            if info.get("variant") == "9b":
                from mflux.models.common.config.model_config import ModelConfig

                return Flux2KleinEdit(
                    model_config=ModelConfig.flux2_klein_9b(),
                    model_path=model_path,
                    quantize=quantization,
                    lora_paths=lora_paths,
                    lora_scales=lora_scales,
                    bake_lora=False,
                    **precision_kwargs,
                )
            return Flux2KleinEdit(
                model_path=model_path,
                quantize=quantization,
                lora_paths=lora_paths,
                lora_scales=lora_scales,
                bake_lora=False,
                **precision_kwargs,
            )
        from mflux.models.flux2 import Flux2Klein

        if info.get("variant") == "9b":
            from mflux.models.common.config.model_config import ModelConfig

            return Flux2Klein(
                model_config=ModelConfig.flux2_klein_9b(),
                model_path=model_path,
                quantize=quantization,
                lora_paths=lora_paths,
                lora_scales=lora_scales,
                bake_lora=False,
                **precision_kwargs,
            )
        return Flux2Klein(
            model_path=model_path,
            quantize=quantization,
            lora_paths=lora_paths,
            lora_scales=lora_scales,
            bake_lora=False,
            **precision_kwargs,
        )
    if family == "zit":
        ok, why = validate_local_model_dir(model_id, entry_dir)
        if not ok:
            raise ValueError(f"{label}: {why}")
        from mflux.models.z_image import ZImageTurbo

        pipe = ZImageTurbo(
            quantize=quantization,
            model_path=str(entry_dir),
            lora_paths=[l["path"] for l in loras] or None,
            lora_scales=scales or None,
            bake_lora=False,  # runtime fp16 adapters — baking erodes deltas in q4 weights
            **_mflux_compute_precision_kwargs(compute_precision),
        )
        _install_zit_dynamic_padding(pipe)
        return pipe
    if family == "krea":
        ok, why = validate_local_model_dir(model_id, entry_dir)
        if not ok:
            raise ValueError(f"{label}: {why}")
        from mflux.models.krea2 import Krea2
        import mlx.core as mx

        _install_krea_sampler_scalar_cache()
        krea_source = str(entry_dir)
        te_prequantized = krea_text_encoder_is_quantized(krea_source)
        disk_te = None
        if not te_prequantized and os.environ.get("MLX_DISABLE_KREA_TE_CACHE") != "1":
            disk_te = _krea_te_from_disk(krea_source, bits=4, group_size=64)
            if disk_te is None:
                ensure_krea_text_encoder_quantized(krea_source)
                disk_te = _krea_te_from_disk(krea_source, bits=4, group_size=64)
            # Do not preload q4 unless BOTH vendor hooks that suppress the bf16
            # encoder are installed. A partial patch would retain both encoders.
            patched = _install_krea_te_bf16_skip()
            if disk_te is not None and patched is False:
                disk_te = None
            _krea_te_skip_bf16["on"] = disk_te is not None
        try:
            pipe = Krea2(
                quantize=4,
                model_path=krea_source,
                lora_paths=[l["path"] for l in loras] or None,
                lora_scales=scales or None,
                bake_lora=False,
                **_mflux_compute_precision_kwargs(compute_precision),
            )
        finally:
            _krea_te_skip_bf16["on"] = False

        if disk_te is not None:
            stale = getattr(pipe, "text_encoder", None)
            if stale is not None:
                pipe.text_encoder = None
                del stale
                gc.collect()
                mx.clear_cache()
            pipe.text_encoder = disk_te
        elif hasattr(pipe, "text_encoder") and pipe.text_encoder is not None:
            _krea_quantized_text_encoder(pipe, krea_source, bits=4, group_size=64)

        _apply_krea_vae_tiling(pipe)
        return pipe
    raise ValueError(f"unknown model: {model_id}")


_MACHINE_MEM_GB: int | None = None


def _unified_memory_gb() -> int:
    global _MACHINE_MEM_GB
    if _MACHINE_MEM_GB is None:
        try:
            page = os.sysconf("SC_PAGE_SIZE")
            phys = os.sysconf("SC_PHYS_PAGES")
            _MACHINE_MEM_GB = max(1, int(page * phys / (1 << 30)))
        except (ValueError, OSError):
            _MACHINE_MEM_GB = 16
    return _MACHINE_MEM_GB


# On 32 GB and up a moss pipeline (~10 GB) can sit beside an SDXL q4 daemon
# (~6.5 GB) inside the auto wired budget without thrashing, so keeping both
# warm beats paying reload + Metal kernel recompile on every switch. Under
# 32 GB the shared budget is smaller than the pair, measured this afternoon:
# 4-step SDXL 26.9s -> 124-146s with 14.6/15.4 GB of swap committed.
KEEP_ALIVE_MIN_UNIFIED_GB = engine_memory.KEEP_ALIVE_MIN_UNIFIED_GB


def _evict_other_engines(keep: str) -> None:
    """Apply the shared one-heavy-engine policy (kept for existing callers)."""
    engine_memory.one_heavy_engine_policy(keep)


def _evict_other_engines_impl(keep: str) -> None:
    """Free every engine the requested one does not own, immediately.

    The 5-minute idle watchdogs are per engine, so switching engines left the
    outgoing engine's weights resident through the whole incoming run. On the
    16 GB reference machine that ended in committed swap and 4x-longer
    denoise times (measured 2026-10-21). Eviction costs a cold reload plus a
    Metal kernel recompile on the next switch, so on machines that can hold
    the pair in wired memory we keep the idle watchdogs in charge instead.
    """
    if _unified_memory_gb() >= KEEP_ALIVE_MIN_UNIFIED_GB:
        return
    if keep != "mflux":
        _drop_mflux_pipeline()
        _clear_krea_te_cache()
    if keep != "sdxl":
        _kill_sdxl_daemon()
    if keep != "moss":
        _kill_moss_process()
    if keep != "qwen":
        _kill_qwen_process()
    if keep != "fibo2":
        _kill_fibo_daemon()
    if keep != "moebius":
        try:
            import moebius_engine
            moebius_engine.unload_model()
        except Exception:
            pass


def _get_pipeline(
    model_id: str,
    quantization: int,
    loras: list[dict],
    variant: str = "standard",
    phase_cb=None,
    allow_downloads: bool = False,
    compute_precision: str | None = None,
    ssd_stream: bool | None = None,
):
    global _pipeline, _current_pipeline_key, _current_pipeline_model
    loras = sorted(_normalize_loras(loras), key=lambda item: item["path"])
    precision_dtype, precision_label = _resolve_compute_precision(compute_precision)
    precision_kwargs = _mflux_compute_precision_kwargs(precision_dtype)
    eff_ssd_stream = _effective_ssd_stream(ssd_stream)
    key = _make_pipeline_key(
        model_id,
        quantization,
        loras,
        variant,
        compute_precision=precision_label,
        ssd_stream=eff_ssd_stream,
    )
    if _pipeline is not None and _current_pipeline_key == key:
        _evict_other_engines("mflux")
        _ensure_tokenizer_chat_template(_pipeline)
        return _pipeline
    info = get_model_info(model_id)
    if not info:
        raise ValueError(f"unknown model: {model_id}")
    if phase_cb is not None:
        if is_model_cached(model_id):
            phase_cb("loading_model", f"Loading {info['label']} weights into Apple Silicon unified memory...")
        else:
            phase_cb("downloading", f"Downloading {info['label']} weights from repository...")
    _evict_other_engines("mflux")
    _drop_mflux_pipeline()
    scales = [l.get("scale", 1.0) for l in loras]
    local_path = resolve_local_model_path(model_id)
    local_arg = str(local_path) if local_path is not None else None
    if model_id in ("flux2-klein-4b", "flux2-klein-9b", "flux3-klein"):
        _ensure_flux_tokenizer_available(local_arg, allow_downloads=allow_downloads, model_id=model_id, repo=info.get("repo"))
    elif model_id == "anima-turbo":
        _ensure_anima_tokenizers(local_arg, info["repo"], allow_downloads=allow_downloads)
    if model_id == "flux2-klein-4b":
        if variant == "edit":
            from mflux.models.flux2.variants.edit.flux2_klein_edit import Flux2KleinEdit

            _pipeline = Flux2KleinEdit(
                # Same reason as the txt2img branch below: with model_path=None, mflux
                # falls back to its own default repo (black-forest-labs/FLUX.2-klein-4B,
                # 22.1 GB of weights this app never loads) instead of the 4.3 GB
                # quantized repo the app downloads.
                model_path=local_arg or info["repo"],
                quantize=quantization,
                lora_paths=[l["path"] for l in loras] or None,
                lora_scales=scales or None,
                bake_lora=False,
                **precision_kwargs,
            )
        else:
            from mflux.models.flux2 import Flux2Klein

            _pipeline = Flux2Klein(
                model_path=local_arg or info["repo"],
                quantize=quantization,
                lora_paths=[l["path"] for l in loras] or None,
                lora_scales=scales or None,
                bake_lora=False,
                **precision_kwargs,
            )
    elif model_id == "flux2-klein-9b":
        from mflux.models.common.config.model_config import ModelConfig

        if variant == "edit":
            from mflux.models.flux2.variants.edit.flux2_klein_edit import Flux2KleinEdit

            _pipeline = Flux2KleinEdit(
                model_config=ModelConfig.flux2_klein_9b(),
                model_path=local_arg or info["repo"],
                quantize=quantization,
                lora_paths=[l["path"] for l in loras] or None,
                lora_scales=scales or None,
                bake_lora=False,
                **precision_kwargs,
            )
        else:
            from mflux.models.flux2 import Flux2Klein

            _pipeline = Flux2Klein(
                model_config=ModelConfig.flux2_klein_9b(),
                model_path=local_arg or info["repo"],
                quantize=quantization,
                lora_paths=[l["path"] for l in loras] or None,
                lora_scales=scales or None,
                bake_lora=False,
                **precision_kwargs,
            )
    elif model_id == "flux3-klein":
        # FLUX.3 Image Klein (5.6B) flow-matching pipeline
        _pipeline = _build_flux3_pipeline(
            local_arg or info["repo"],
            quantization,
            variant,
            compute_precision=precision_dtype,
        )
    elif model_id == "z-image-turbo":
        if variant == "controlnet":
            from mflux.models.common.config.model_config import ModelConfig
            from mflux.models.z_image.variants.controlnet.z_image_turbo_controlnet import ZImageTurboControlnet

            # ControlNet-Union 2.1 q4 branch read from <model_path>/controlnet (see
            # _ensure_zimage_controlnet_branch); the base weights come from the same dir.
            _pipeline = ZImageTurboControlnet(
                quantize=quantization,
                model_path=local_arg or info["repo"],
                lora_paths=[l["path"] for l in loras] or None,
                lora_scales=scales or None,
                model_config=ModelConfig.z_image_turbo_controlnet_union_2_1(),
            )
        else:
            from mflux.models.z_image import ZImageTurbo

            zit_kwargs = {
                "quantize": None if eff_ssd_stream else quantization,
                "model_path": local_arg or info["repo"],
                "lora_paths": [l["path"] for l in loras] or None,
                "lora_scales": scales or None,
                "bake_lora": False,  # runtime fp16 adapters — baking erodes deltas in q4 weights
            }
            if eff_ssd_stream:
                zit_kwargs["ssd_stream"] = True
            else:
                zit_kwargs.update(precision_kwargs)
            _pipeline = ZImageTurbo(**zit_kwargs)
        _install_zit_dynamic_padding(_pipeline)
    elif model_id == "ernie-image-turbo":
        from mflux.models.common.config.model_config import ModelConfig
        from mflux.models.ernie_image.variants.txt2img.ernie_image import ErnieImage

        _pipeline = ErnieImage(
            quantize=quantization,
            model_path=local_arg or info["repo"],
            model_config=ModelConfig.ernie_image_turbo(),
            lora_paths=[l["path"] for l in loras] or None,
            lora_scales=scales or None,
            bake_lora=False,
        )
    elif model_id == "ideogram-4-fp8":
        from mflux.models.common.config.model_config import ModelConfig
        from mflux.models.ideogram4.variants.txt2img.ideogram4 import Ideogram4

        _pipeline = Ideogram4(
            quantize=quantization,
            model_path=local_arg or info["repo"],
            model_config=ModelConfig.ideogram4_fp8(),
            lora_paths=None,
            lora_scales=None,
        )
    elif model_id == "ideogram-4.6-dev-fp8":
        from mflux.models.common.config.model_config import ModelConfig
        from mflux.models.ideogram4.variants.txt2img.ideogram46 import Ideogram46

        _pipeline = Ideogram46(
            quantize=quantization,
            model_path=local_arg or info["repo"],
            model_config=ModelConfig.ideogram46_dev_fp8(),
            lora_paths=[l["path"] for l in loras] or None,
            lora_scales=scales or None,
            bake_lora=False,
        )
    elif model_id == "dreamlite-mobile":
        from mflux.models.common.config.model_config import ModelConfig
        from mflux.models.dreamlite.variants.txt2img.dreamlite import DreamLite

        # DreamLite-mobile: 0.39B UNet distilled to 4 guidance-free steps
        # (ModelConfig.dreamlite_mobile has supports_guidance=False, so the
        # pipeline forces guidance to 1.0 itself). Measured 8.25 s at
        # 512x768 / 4 steps, q8, on the 16 GB M1 (2026-11-19). No LoRA branch:
        # the class takes none.
        _pipeline = DreamLite(
            quantize=quantization,
            model_path=local_arg or info["repo"],
            model_config=ModelConfig.dreamlite_mobile(),
            **precision_kwargs,
        )
    elif model_id == "anima-turbo":
        from mflux.models.anima.variants.txt2img.anima import Anima
        from mflux.models.common.config.model_config import ModelConfig

        # The repo is a pre-quantized q4 mflux pack: quantize=None loads the
        # stored q4 weights as-is (passing a level would re-quantize them).
        # Tokenizers (Qwen3 + T5) ship inside the pack under tokenizer/ and
        # tokenizer_2/. Measured 32.9 s / 4 steps and 58.0 s / 10 steps at
        # 512x768 on the 16 GB M1 (2026-11-19).
        _pipeline = Anima(
            quantize=None,
            model_path=local_arg or info["repo"],
            model_config=ModelConfig.anima_turbo(),
            lora_paths=[l["path"] for l in loras] or None,
            lora_scales=scales or None,
            bake_lora=False,  # runtime adapters — baking erodes deltas in q4 weights
            **precision_kwargs,
        )
    elif model_id == "krea2-turbo":
        from mflux.models.krea2 import Krea2
        import mlx.core as mx

        _install_krea_sampler_scalar_cache()
        _install_krea_euler_a_trailing()
        local = ASSET_DIR / "models" / "krea2-turbo-q4"
        krea_source = local_arg or str(local)

        te_prequantized = krea_text_encoder_is_quantized(krea_source)
        disk_te = None
        if not te_prequantized and os.environ.get("MLX_DISABLE_KREA_TE_CACHE") != "1":
            disk_te = _krea_te_from_disk(krea_source, bits=4, group_size=64)
            if disk_te is None:
                ensure_krea_text_encoder_quantized(krea_source)
                disk_te = _krea_te_from_disk(krea_source, bits=4, group_size=64)
            # Do not preload q4 unless BOTH vendor hooks that suppress the bf16
            # encoder are installed. A partial patch would retain both encoders.
            patched = _install_krea_te_bf16_skip()
            if disk_te is not None and patched is False:
                disk_te = None
            _krea_te_skip_bf16["on"] = disk_te is not None
        try:
            _pipeline = Krea2(
                quantize=4,
                model_path=krea_source,
                lora_paths=[l["path"] for l in loras] or None,
                lora_scales=scales or None,
                bake_lora=False,
                **_mflux_compute_precision_kwargs(compute_precision),
            )
        finally:
            _krea_te_skip_bf16["on"] = False

        if disk_te is not None:
            stale = getattr(_pipeline, "text_encoder", None)
            if stale is not None:
                _pipeline.text_encoder = None
                del stale
                gc.collect()
                import mlx.core as _mx
                _mx.clear_cache()
            _pipeline.text_encoder = disk_te
        elif (
            not te_prequantized
            and hasattr(_pipeline, "text_encoder")
            and _pipeline.text_encoder is not None
        ):
            _krea_quantized_text_encoder(_pipeline, krea_source, bits=4, group_size=64)
        # Tiled VAE decode.
        #
        # mflux 0.20.0 made --vae-tiling actually work on Krea 2, where the flag was
        # previously accepted and ignored; the changelog puts the peak decode at ~7GB for
        # a 1024px output, cut to ~3GB tiled. That matters here because the decode is the
        # second place this pipeline can run out of room, right after the weights load.
        #
        # Krea2 is a correct target: FLUX.2 Klein, Klein edit, Lens and Ideogram 4 all set
        # supports_implicit_tiling=False, because their decoder takes normalisation
        # statistics per tile and shifts colour between tiles. Krea2 opts in.
        #
        # Krea2.__init__ does not accept tiling_config, but self.tiling_config is read at
        # decode time (krea2.py:186) and at encode time (:167) and defaults to None, so
        # assigning it after construction is enough -- no patch to mflux is needed.
        _apply_krea_vae_tiling(_pipeline)
    elif model_id == "flux1-schnell":
        if variant == "controlnet":
            from mflux.models.common.config.model_config import ModelConfig
            from mflux.models.flux.variants.controlnet.flux_controlnet import Flux1Controlnet

            _pipeline = Flux1Controlnet(
                model_path=local_arg or info["repo"],
                quantize=quantization,
                lora_paths=[l["path"] for l in loras] or None,
                lora_scales=scales or None,
                bake_lora=False,
                model_config=ModelConfig.schnell_controlnet_canny(),
            )
        else:
            from mflux.models.flux.variants.txt2img.flux import Flux1

            # model_config defaults to ModelConfig.schnell() in the class itself;
            # passing nothing keeps the single source of truth there, not here.
            _pipeline = Flux1(
                model_path=local_arg or info["repo"],
                quantize=quantization,
                lora_paths=[l["path"] for l in loras] or None,
                lora_scales=scales or None,
                bake_lora=False,
            )
    # NOTE: qwen-image-2.1 and qwen-image-2.1-turbo deliberately have NO branch here.
    # generate() dispatches both to _generate_qwen_subprocess, which runs qwen_engine.py
    # in a separate interpreter -- that is where QwenImage21 is constructed and where the
    # text_encoder layout patch lives. Reaching this function with a Qwen id would mean
    # the dispatch regressed; raise rather than silently loading in the wrong process.
    else:
        if model_id not in MODELS and info.get("family"):
            _pipeline = _build_custom_pipeline(
                model_id,
                info,
                quantization,
                loras,
                scales,
                variant,
                local_arg,
                phase_cb,
                compute_precision=precision_dtype,
            )
        else:
            raise ValueError(f"unknown model: {model_id}")
    _current_pipeline_key = key
    _current_pipeline_model = model_id
    _clear_prompt_cache(False, model_id=_prompt_cache_model_id(_pipeline))
    _clear_staged_prompt_cache(keep_model_id=model_id)
    prompt_model_path = _prompt_cache_resolved_model_path(model_id, local_path, info)
    prompt_fingerprint = _prompt_cache_model_fingerprint(
        prompt_model_path, quantization
    )
    prompt_te_signature = _prompt_cache_te_signature(_pipeline)
    if model_id in ("flux2-klein-4b", "flux2-klein-9b"):
        _install_flux_text_encoder_tail_trim(_pipeline)
    if model_id in ("flux2-klein-4b", "flux2-klein-9b", "flux3-klein"):
        if os.environ.get("MLX_DISABLE_ROPE_CACHE") != "1":
            _install_rope_cache(model_id)
            if model_id in ("flux2-klein-4b", "flux2-klein-9b"):
                _apply_prompt_cache(
                    _pipeline,
                    lora_signature=key[2],
                    quantization=quantization,
                    model_fingerprint=prompt_fingerprint,
                    te_signature=prompt_te_signature,
                )
                if (
                    variant != "edit"
                    and not _loras_touch_text_encoder(loras)
                    and _mono_te_evict_enabled()
                    and prompt_model_path
                    and Path(prompt_model_path).is_dir()
                ):
                    object.__setattr__(
                        _pipeline,
                        "_mlxdiffusion_te_reloader",
                        _make_flux2_te_reloader(
                            Path(prompt_model_path), _resident_quant_bits(_pipeline.text_encoder)
                        ),
                    )
    elif model_id in ("z-image-turbo", "krea2-turbo"):
        _install_rope_cache(model_id)
        # ControlNet variants (e.g. ZImageTurboControlnet) encode prompts inside
        # generate_image and expose no _encode_prompts; the txt prompt cache does
        # not apply to them.
        if variant != "controlnet" and os.environ.get("MLX_DISABLE_ROPE_CACHE") != "1":
            _apply_prompt_cache_txt(
                _pipeline,
                lora_signature=key[2],
                quantization=quantization,
                model_fingerprint=prompt_fingerprint,
                te_signature=prompt_te_signature,
            )
    if model_id not in ("krea2-turbo", "ernie-image-turbo"):
        _apply_vae_tiling(_pipeline, default_size=512, model_label=model_id)
    _ensure_tokenizer_chat_template(_pipeline)
    return _pipeline


def _enrich_loras_with_registry(loras: list[dict] | None) -> list[dict]:
    """Enrich LoRA list with civitai_version_id, civitai_model_name, and triggers from loras.json."""
    if not loras:
        return []
    registry = []
    try:
        import state

        if state.DATA_DIR == DATA_DIR:
            registry = state._read_loras()
        else:
            loras_file = DATA_DIR / "loras.json"
            if loras_file.exists():
                registry = json.loads(loras_file.read_text())
    except Exception:
        registry = []

    enriched = []
    for lora in loras:
        if not isinstance(lora, dict):
            continue
        entry = dict(lora)
        path_str = entry.get("path", "")
        name_str = entry.get("name", "")
        match = next(
            (r for r in registry if (path_str and r.get("path") == path_str) or (name_str and r.get("name") == name_str)),
            None
        )
        if match:
            entry.setdefault("name", match.get("name"))
            if match.get("sha256"):
                entry["sha256"] = match["sha256"]
            if match.get("civitai_version_id"):
                entry["modelVersionId"] = match["civitai_version_id"]
                entry["civitai_version_id"] = match["civitai_version_id"]
            if match.get("civitai_model_id"):
                entry["modelId"] = match["civitai_model_id"]
                entry["civitai_model_id"] = match["civitai_model_id"]
            if match.get("civitai_model_name"):
                entry["civitai_model_name"] = match["civitai_model_name"]
            if match.get("civitai_version_name"):
                entry["civitai_version_name"] = match["civitai_version_name"]
            if match.get("base_model") and not entry.get("base_model"):
                entry["base_model"] = match["base_model"]
            if match.get("triggers") and not entry.get("triggers"):
                entry["triggers"] = match["triggers"]
        enriched.append(entry)
    return enriched

def _validate_dimensions(width, height, minfo):
    return validate_dimensions(width, height, minfo)


def _custom_sampler_ids(minfo):
    """custom:* ids the given model may run. krea2's engine whitelist has no
    external-scheduler support, so custom samplers stay off it."""
    engine = str(minfo.get("engine") or "").lower()
    # krea2's engine whitelist has no external-scheduler support; Anima only
    # accepts er_sde/euler and DreamLite takes no scheduler argument at all, so
    # custom samplers stay off all three.
    if minfo.get("id") in ("krea2-turbo", "anima-turbo", "dreamlite-mobile") or (minfo.get("family") and not minfo.get("engine")):
        return []
    if engine not in ("mflux", "sdxl", "moss"):
        return []
    return custom_ids_for_engine(engine)


def _validate_sampler(sampler, minfo, strict: bool = False):
    allowed = list(minfo.get("samplers") or []) + _custom_sampler_ids(minfo)
    if not minfo.get("samplers"):
        model_id = minfo.get("id")
        sampler_sets = {
            "flux2-klein-4b": ["flow_match_euler_discrete", "euler"],
            "flux2-klein-9b": ["flow_match_euler_discrete", "euler"],
            "flux3-klein": ["flow_match_euler_discrete", "euler"],
            "moss-image-sft": ["flow_match_euler_discrete", "euler"],
            "moss-image-base": ["flow_match_euler_discrete", "euler"],
            "kromoss": ["flow_match_euler_discrete", "euler"],
            "z-image-turbo": ["linear", "flow_match_euler_discrete", "euler"],
            "ernie-image-turbo": ["linear", "flow_match_euler_discrete", "euler"],
            "krea2-turbo": ["er_sde", "euler"],
        }
        fallback_list = list(sampler_sets.get(model_id, []))
        if not fallback_list and minfo.get("family"):
            fallback_list = list(sampler_sets.get(_custom_canonical_id(minfo) or "", []))
        allowed = fallback_list + _custom_sampler_ids(minfo)

    if not allowed:
        return "Euler"

    default_choice = minfo.get("default_sampler") or allowed[0]
    value = sampler or default_choice

    # Exact or case-insensitive match against allowed
    match = next((s for s in allowed if s.lower() == str(value).lower()), None)
    if match is not None:
        return match

    # If the user explicitly requested an external custom: sampler that is not installed for this engine
    if sampler_is_custom(value):
        raise ValueError(f"custom sampler {value!r} is not installed for {minfo.get('id')}")

    # API callers get a hard refusal: an impossible dropdown value is not a
    # stale UI value. Internal callers keep the fallback for carried-over state.
    if strict:
        raise ValueError(
            f"sampler {value!r} is not available for {minfo.get('id')}; "
            f"choose one of {sorted(allowed)}"
        )

    # A sampler picked on one model and carried over to another whose list differs is
    # a stale UI value, not a hostile one: fall back to the model's default instead.
    print(
        f"[generator] sampler {value!r} not offered by {minfo.get('id')}; "
        f"falling back to {default_choice!r}",
        flush=True,
    )
    return default_choice


def _ideogram_official_preset(steps, effective_guidance) -> str | None:
    try:
        guidance_value = float(effective_guidance)
    except (TypeError, ValueError):
        return None
    if abs(guidance_value - 7.0) > 1e-9:
        return None
    return {12: "V4_TURBO_12", 20: "V4_DEFAULT_20", 48: "V4_QUALITY_48"}.get(int(steps))


def _clear_ideogram_prompt_cache(pipe) -> bool:
    cache = getattr(pipe, "prompt_cache", None)
    clear = getattr(cache, "clear", None)
    if not callable(clear):
        return False
    clear()
    gc.collect()
    clear_mlx = getattr(globals().get("mx"), "clear_cache", None)
    if callable(clear_mlx):
        clear_mlx()
    return True


def _effective_guidance(minfo, guidance, negative_prompt=""):
    if not minfo.get("supports_guidance") and minfo.get("id") != "flux3-klein":
        return 1.0
    value = minfo.get("default_guidance", 1.0) if guidance is None else guidance
    try:
        value = float(value)
    except (TypeError, ValueError) as e:
        raise ValueError("guidance must be numeric") from e
    if not math.isfinite(value) or value < 0:
        raise ValueError("guidance must be a finite non-negative number")
    if (
        minfo.get("id") != "qwen-image-2.1-turbo"
        and (minfo.get("id") == "qwen-image-2.1" or minfo.get("family") == "qwen")
        and negative_prompt
        and value <= 1.0
    ):
        return 3.0
    return value


def _conditional_default_steps(minfo: dict, reference_images) -> int | None:
    defaults = minfo.get("conditional_default_steps") or {}
    if not defaults:
        return None
    has_reference = any(isinstance(p, str) and p.strip() for p in (reference_images or []))
    mode = "reference" if has_reference else "text_to_image"
    return int(defaults.get(mode, minfo.get("default_steps", 4)))


def _ideogram46_conditional_default_steps(reference_images) -> int:
    """Validated Ideogram 4.6 default: 10 steps for text-to-image and reference/edit."""
    return _conditional_default_steps(MODELS["ideogram-4.6-dev-fp8"], reference_images)


def _effective_steps(minfo, steps, overrides=None, log_clamp=True):
    """Clamp the step count for guidance-distilled models.

    A distilled checkpoint (SDXL-Lightning, FLUX.2-klein, Z-Image Turbo) is
    trained for a handful of steps. The request schema and the settings UI both
    allow up to 50, and app_settings permits a persisted model_defaults.steps of
    50, so a stray override silently turned a 4-step run into a 12x slower one
    with no quality gain - the extra steps land on a distribution the model was
    never distilled for. Non-distilled models are left alone.

    ``log_clamp=False`` is for callers that only need the number (state.py's
    progress readout): the engine logs the clamp itself once per image, and a
    second identical line per job would just be noise.
    """
    if steps is None:
        conditional = _conditional_default_steps(minfo, (overrides or {}).get("reference_images"))
        value = int(conditional if conditional is not None else minfo.get("default_steps", 1))
    else:
        value = int(steps)
    if not minfo.get("is_distilled"):
        return value
    cap = minfo.get("max_steps", _FLUX3_MAX_STEPS if minfo.get("id") == "flux3-klein" else _DISTILLED_MAX_STEPS)
    override = (overrides or {}).get("steps")
    if override is not None:
        try:
            cap = min(cap, max(1, int(override)))
        except (TypeError, ValueError):
            pass
    if value > cap and log_clamp:
        print(
            f"[generator] {minfo.get('label')}: {value} steps clamped to {cap} "
            "(guidance-distilled model)",
            flush=True,
        )
    return min(value, cap)


def detect_architecture(directory) -> str | None:
    """Which engine can execute this checkpoint, or None if we do not know.

    Read from what the checkpoint declares, never from its folder name. The old path
    substring-matched the directory -- "flux", "krea", "z-image" -- which is a guess
    with no failure mode: a folder called `flux-typo` was claimed as FLUX, and an
    unrecognised checkpoint silently borrowed an engine it did not belong to. That is
    how RealVisXL could show as installed next to "not runnable here".

    A diffusers repo states its architecture in `model_index.json` under
    `_class_name`, so that is the authority. Only architectures we actually have a
    pipeline for are returned; everything else is None, which means "unknown", and
    the caller must not guess on our behalf.
    """
    import json as _json

    try:
        root = Path(directory)
        index = root / "model_index.json"
        if not index.is_file():
            return None
        declared = _json.loads(index.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        # A truncated or non-JSON index is a half-written download, not a crash.
        return None
    if not isinstance(declared, dict):
        return None

    class_name = str(declared.get("_class_name") or "")
    architectures = declared.get("architectures")
    names = [class_name]
    if isinstance(architectures, str):
        names = [architectures]
    elif isinstance(architectures, (list, tuple)):
        names = [str(item) for item in architectures if item] or [class_name]

    for name in names:
        if not name:
            continue
        # SDXL, and every finetune of it -- RealVis, Juggernaut, anything a
        # user drops in -- declares the XLPipeline classes.
        if "StableDiffusionXL" in name or "SDXL" in name:
            return "sdxl"
        # FLUX diffusers pipelines. mflux runs these natively, but FLUX.1, FLUX.2 and
        # FLUX.3 differ in layout, text encoder and scheduler: name the generation.
        if "Flux3" in name:
            return "flux3"
        if "Flux2" in name:
            return "flux2"
        if name.startswith("Flux") or "Flux" in name:
            return "flux1"
    return None


def _effective_quantization(model_id, quantization):
    try:
        value = int(quantization)
    except (TypeError, ValueError) as e:
        raise ValueError("quantization must be an integer") from e
    if model_id in ("krea2-turbo", "qwen-image-2.1", "qwen-image-2.1-turbo", "qwen-image-edit", "fibo2-turbo", "anima-turbo"):
        # anima-turbo's repo is a pre-quantized q4 mflux pack; the pipeline is
        # built with quantize=None, so the request level is validated only.
        if value != 4:
            raise ValueError(f"{model_id} supports only 4-bit quantization")
        return 4
    if value not in (2, 3, 4, 8):
        raise ValueError("quantization must be 2, 3, 4, or 8")
    return value


def supports_painted_mask(minfo: dict) -> bool:
    """Whether generate() actually consumes a painted reference mask for this model."""
    if "supports_painted_mask" in minfo:
        return bool(minfo.get("supports_painted_mask"))
    model_id = str(minfo.get("id") or "")
    return (
        minfo.get("engine") == "fibo2"
        or model_id == "ideogram-4.6-dev-fp8"
        or "ideogram-4.6" in model_id
        or minfo.get("family") == "ideogram"
        or minfo.get("ecosystem") == "Ideogram 4"
    )


def effective_max_reference_images(minfo: dict, *, unlock_cap: bool = False) -> int:
    """Hardware-aware reference cap.

    FLUX.2 edit concatenates every reference's tokens and keeps a KV cache.
    The registry limit is a capability ceiling, not a RAM safety limit.
    On machines up to 32 GB (incl. 16 GB) 4 references on FLUX.2-klein complete
    — the KV cache swaps to disk and it is slow, but it passes (validated on a
    16 GB M1, 2026-11-20), so the default cap is 4 there. More than 4 refs is
    still possible per request via ``unlock_cap`` (``unlock_reference_cap``),
    at the user's risk.
    """
    configured = int(minfo.get("max_reference_images") or 1)
    if unlock_cap:
        return configured
    if minfo.get("id") in ("flux2-klein-4b", "flux2-klein-9b"):
        if device_memory_bytes() <= 32 * (1 << 30):
            return min(configured, 4)
    return configured


def _validate_reference_capability(
    minfo,
    ref_paths,
    image_strength,
    *,
    unlock_reference_cap: bool = False,
):
    if ref_paths:
        if not minfo.get("supports_ref"):
            raise ValueError(f"reference images are not supported on {minfo['label']}")
        maximum = effective_max_reference_images(minfo, unlock_cap=bool(unlock_reference_cap))
        if len(ref_paths) > maximum:
            raise ValueError(
                f"{minfo['label']} accepts at most {maximum} reference image(s)"
            )
    if image_strength is not None:
        try:
            strength = float(image_strength)
        except (TypeError, ValueError) as e:
            raise ValueError("image_strength must be numeric") from e
        if not math.isfinite(strength) or not 0.0 < strength <= 1.0:
            raise ValueError("image_strength must be in the interval (0, 1]")


def _resolve_reference_path(value: str) -> str:
    raw = str(value or "").strip()
    if not raw or "\x00" in raw:
        raise ValueError("invalid reference image path")
    candidate = Path(raw).expanduser()
    roots = (GENERATED_DIR.resolve(), (DATA_DIR / "uploads").resolve())
    if candidate.is_absolute():
        resolved = candidate.resolve()
        if not any(resolved.is_relative_to(root) for root in roots):
            raise ValueError("reference image is outside the gallery and uploads directories")
        return str(resolved)
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,254}", raw):
        raise ValueError("invalid reference image name")
    names = [raw]
    if not Path(raw).suffix:
        names.extend(f"{raw}{ext}" for ext in (".png", ".jpg", ".jpeg", ".webp", ".heic", ".heif"))
    for root in roots:
        for name in names:
            option = (root / name).resolve()
            if option.is_file() and option.is_relative_to(root):
                return str(option)
    raise ValueError(f"reference image not found: {raw}")


def _qwen_variant_tag(name: str) -> str:
    """Classify a Qwen checkout as edit, turbo, or base from its directory name."""
    lowered = (name or "").lower()
    if "edit" in lowered:
        return "edit"
    if "turbo" in lowered:
        return "turbo"
    return "base"


_QWEN21_MODEL_INDEX = {
    "_class_name": "QwenImage21Pipeline",
    "_diffusers_version": "0.37.0.dev0",
    "processor": ["transformers", "Qwen3VLProcessor"],
    "scheduler": ["diffusers", "FlowMatchEulerDiscreteScheduler"],
    "text_encoder": ["transformers", "Qwen3VLForConditionalGeneration"],
    "transformer": ["diffusers", "QwenImage21Transformer2DModel"],
    "vae": ["diffusers", "AutoencoderKLQwenImage21"],
}

_QWEN21_SCHEDULER = {
    "_class_name": "FlowMatchEulerDiscreteScheduler",
    "_diffusers_version": "0.37.0.dev0",
    "base_image_seq_len": 256,
    "base_shift": 0.5,
    "invert_sigmas": False,
    "max_image_seq_len": 8192,
    "max_shift": 0.9,
    "num_train_timesteps": 1000,
    "shift": 1.0,
    "shift_terminal": 0.02,
    "stochastic_sampling": False,
    "time_shift_type": "exponential",
    "use_beta_sigmas": False,
    "use_dynamic_shifting": True,
    "use_exponential_sigmas": False,
    "use_karras_sigmas": False,
}


def _write_json_scaffold(path: Path, payload: dict) -> None:
    """Write a small config file, replacing a dangling symlink if needed."""
    try:
        if path.is_symlink() and not path.exists():
            path.unlink()
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            return
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        tmp.replace(path)
    except OSError:
        pass


def _ensure_qwen_tokenizer_scaffold(root: Path) -> None:
    """Make a base Qwen pack self-contained from its own processor directory."""
    tokenizer = root / "tokenizer"
    processor = root / "processor"
    if tokenizer.exists() or tokenizer.is_symlink() or not _is_qwen_image_tokenizer_dir(processor):
        return
    try:
        tokenizer.symlink_to(processor, target_is_directory=True)
    except OSError:
        try:
            import shutil
            shutil.copytree(processor, tokenizer)
        except OSError:
            pass


def _ensure_qwen_model_complete(model_path: str | Path | None, variant_hint: str | None = None,
                                allow_downloads: bool = False) -> None:
    """Ensure a local Qwen model directory has all required components (processor, scheduler, text_encoder).

    If any auxiliary components or text_encoder weights are missing, links them from any other
    complete local Qwen installation with zero duplication.
    """
    if not model_path:
        return
    try:
        p = Path(model_path).resolve()
        if not p.is_dir():
            return

        te_dir = p / "text_encoder"
        has_te_weights = te_dir.is_dir() and (
            any(te_dir.glob("*.safetensors")) or any(te_dir.glob("*.safetensors.index.json"))
        )
        # Existence is not enough: the installer once linked processor/ and
        # tokenizer/ to the MOSS qwen3_5-te-q8g64 text encoder, which has a
        # tokenizer_config.json but a different vocabulary. Treat that as
        # missing and repair it from the Qwen-Image repo's own processor.
        has_processor = _is_qwen_image_tokenizer_dir(p / "processor")
        has_scheduler = (p / "scheduler").is_dir()
        has_tokenizer = _is_qwen_image_tokenizer_dir(p / "tokenizer")
        has_index = (p / "model_index.json").is_file()

        base_variant = _qwen_variant_tag(variant_hint) if variant_hint else _qwen_variant_tag(p.name)
        if base_variant == "base" and (not has_processor or not has_tokenizer):
            try:
                download_and_register_qwen_tokenizer(target_dir=p, allow_downloads=allow_downloads)
                has_processor = _is_qwen_image_tokenizer_dir(p / "processor")
                has_tokenizer = _is_qwen_image_tokenizer_dir(p / "tokenizer")
            except Exception as exc:
                print(f"[generator] WARN Qwen base tokenizer repair failed: {exc}", flush=True)

        if has_te_weights and has_processor and has_scheduler and has_tokenizer and has_index:
            return

        # Never borrow components across Qwen variants: the Edit pipeline is a
        # 60-layer model with its own scheduler/model_index, so a Qwen-Image 2.1
        # donor must not be linked into an Edit checkout (or vice versa).
        target_variant = _qwen_variant_tag(variant_hint) if variant_hint else _qwen_variant_tag(p.name)
        # HF cache paths end in a snapshot hash; the repo directory above carries
        # the variant ("...--qwen-image-edit-mflux-q4").
        if not variant_hint and target_variant == "base" and p.parent.name == "snapshots":
            target_variant = _qwen_variant_tag(p.parent.parent.name)
        candidates: list[tuple[Path, str]] = []
        models_dir = ASSET_DIR / "models"
        if models_dir.is_dir():
            for d in models_dir.iterdir():
                if d.is_dir() and "qwen" in d.name.lower() and d.resolve() != p:
                    candidates.append((d, d.name))
        hf_hub = Path.home() / ".cache" / "huggingface" / "hub"
        if hf_hub.is_dir():
            for repo_dir in hf_hub.iterdir():
                if "qwen" in repo_dir.name.lower() and repo_dir.is_dir():
                    snaps = repo_dir / "snapshots"
                    if snaps.is_dir():
                        for snapshot in snaps.iterdir():
                            if snapshot.is_dir() and snapshot.resolve() != p:
                                candidates.append((snapshot, repo_dir.name))

        # Only the base Qwen pack lacks these files. Turbo/Edit ship their own
        # model_index/scheduler, and borrowing the base scaffold there would be
        # the exact cross-variant mistake this function exists to prevent.
        if base_variant == "base":
            _ensure_qwen_tokenizer_scaffold(p)
            _write_json_scaffold(p / "model_index.json", _QWEN21_MODEL_INDEX)
            _write_json_scaffold(p / "scheduler" / "scheduler_config.json", _QWEN21_SCHEDULER)

        source = None
        for cand, cand_name in candidates:
            if _qwen_variant_tag(cand_name) != target_variant:
                continue
            c_te = cand / "text_encoder"
            if (
                _is_qwen_image_tokenizer_dir(cand / "processor")
                and _is_qwen_image_tokenizer_dir(cand / "tokenizer")
                and c_te.is_dir()
                and any(c_te.glob("*.safetensors"))
            ):
                source = cand
                break

        if not source:
            return

        for name in ("processor", "scheduler", "tokenizer", "model_index.json"):
            target = p / name
            src_item = source / name
            if not target.exists() and not target.is_symlink() and src_item.exists():
                try:
                    target.symlink_to(src_item)
                except OSError:
                    pass

        if not has_te_weights and (source / "text_encoder").is_dir():
            te_dir.mkdir(parents=True, exist_ok=True)
            for fname in ("model.safetensors", "model.safetensors.index.json"):
                target = te_dir / fname
                src_file = source / "text_encoder" / fname
                if not target.exists() and not target.is_symlink() and src_file.exists():
                    try:
                        target.symlink_to(src_file)
                    except OSError:
                        pass
    except (OSError, ValueError):
        pass
    except Exception as e:
        print(f"[generator] WARN _ensure_qwen_model_complete: {e}", flush=True)


_QWEN_MIN_COMPONENT_BYTES = {
    "base": {"transformer": 3_000_000_000, "text_encoder": 3_000_000_000, "vae": 800_000_000},
    "turbo": {"transformer": 3_000_000_000, "text_encoder": 3_000_000_000, "vae": 400_000_000},
    "edit": {"transformer": 5_000_000_000, "text_encoder": 2_500_000_000, "vae": 150_000_000},
}


def _qwen_component_bytes(root: Path, subdir: str) -> int:
    folder = root / subdir
    if not folder.is_dir():
        return 0
    try:
        return sum(
            p.stat().st_size for p in folder.rglob("*.safetensors") if p.is_file()
        )
    except OSError:
        return 0


def _qwen_integrity_report(path: str | Path, variant_hint: str | None = None) -> tuple[bool, str]:
    """Reject a half-downloaded Qwen pack before it renders a texture."""
    root = Path(path)
    variant = _qwen_variant_tag(variant_hint) if variant_hint else _qwen_variant_tag(root.name)
    if variant not in _QWEN_MIN_COMPONENT_BYTES:
        variant = "base"
    minima = _QWEN_MIN_COMPONENT_BYTES[variant]
    labels = {"transformer": "transformer", "text_encoder": "text encoder", "vae": "VAE"}
    for component, minimum in minima.items():
        got = _qwen_component_bytes(root, component)
        if got < minimum:
            return False, (
                f"{labels[component]} weights are incomplete "
                f"({got / 1e9:.2f} GB, need at least {minimum / 1e9:.1f} GB)"
            )
    tokenizer = root / "processor" / "tokenizer.json"
    try:
        if not tokenizer.is_file() or tokenizer.stat().st_size < 1_000_000:
            return False, "processor/tokenizer.json is missing or incomplete"
    except OSError:
        return False, "processor/tokenizer.json is unreadable"
    if not _is_qwen_image_tokenizer_dir(root / "processor"):
        return False, "processor is not a Qwen-Image tokenizer"
    return True, ""


def _qwen_local_model(minfo, allow_downloads: bool = False):
    variant_hint = (minfo or {}).get("variant") or (minfo or {}).get("id")
    entry_path = (minfo or {}).get("local_path")
    if entry_path:
        p = str(Path(entry_path).expanduser())
        _ensure_qwen_model_complete(p, variant_hint, allow_downloads=allow_downloads)
        # Custom/local Qwen entries may use their own valid layout; the
        # generation path validates the directory itself. Integrity minima are
        # for the packaged registry checkpoints.
        return p
    model_id = minfo.get("id")
    variant = minfo.get("variant")
    if model_id == "qwen-image-2.1-turbo" or variant == "turbo":
        local = resolve_local_model_path(model_id or "qwen-image-2.1-turbo")
        fallback = str(minfo.get("repo") or "Qwen/Qwen-Image-2.1-Turbo")
    elif model_id == "qwen-image-edit" or variant == "edit":
        local = resolve_local_model_path(model_id or "qwen-image-edit")
        fallback = str(minfo.get("repo") or "mflux-community/qwen-image-edit-mflux-q4")
    else:
        local = resolve_local_model_path(model_id or "qwen-image-2.1")
        fallback = str(minfo.get("repo") or "mlx-community/Qwen-Image-2.1-mflux-q4")
    if local is None and not allow_downloads:
        raise ValueError(
            f"{minfo.get('label', model_id or 'Qwen model')} is not installed. "
            "Download it in the Models tab, or tick Allow required downloads in Generate → Advanced Settings."
        )
    p = str(local.resolve()) if local is not None else fallback
    _ensure_qwen_model_complete(p, variant_hint, allow_downloads=allow_downloads)
    if local is not None:
        ok, why = _qwen_integrity_report(p, variant_hint)
        if not ok:
            raise ValueError(
                f"{minfo.get('label', model_id or 'Qwen model')} is incomplete: {why}. "
                "Download the model again in the Models tab."
            )
    return p


# The q4 ControlNet-Union branch for Qwen-Image-2.1 (mflux 0.24, QwenImage21Controlnet).
# The branch is read from controlnet/ beside the base checkpoint (a model saved by
# mflux) — NOT from alibaba-pai's 7.5 GB bf16 single file, which would not fit next to
# the ~10.5 GB turbo pack on a 16 GB machine. The q4 pack's controlnet/ dir is 2.0 GB.
QWEN21_CONTROLNET_BRANCH_REPO = "mflux-community/qwen-image-2-1-controlnet-union-mflux-q4"
QWEN21_CONTROLNET_BRANCH_REVISION = "75b32be6f1a5caa826f696c795a1610c0a1755be"
ZIMAGE_CONTROLNET_BRANCH_REPO = "mflux-community/z-image-turbo-controlnet-union-2-1-mflux-q4"
ZIMAGE_CONTROLNET_BRANCH_REVISION = "f7a4ab9f5f96bf48ce5c3b9fc2ff626656bcd91b"
# Apache-2.0 schnell pack (base black-forest-labs/FLUX.1-schnell). NOT the
# InstantX FLUX.1-dev pack: that one is flux-1-dev-non-commercial-licensed, and
# shipping an NC ControlNet next to an Apache-2.0 schnell row would be a licence trap.
FLUX1_CONTROLNET_CANNY_REPO = "mflux-community/flux-1-schnell-controlnet-canny-mflux-q4"
FLUX1_CONTROLNET_CANNY_REVISION = "e23a38491871d04ba193abb90fc76fd29ee9ea10"


def _ensure_model_controlnet_branch(model_path, repo, revision, what, allow_downloads: bool = False, phase_cb=None, subdir: str = "controlnet") -> Path:
    """Make sure ``<model_path>/<subdir>`` holds the q4 ControlNet branch.

    Downloads the branch pack's ``<subdir>/*`` once (gated by ``allow_downloads``,
    like every other auxiliary fetch) and symlinks it into the model directory when
    the filesystem allows it, copies otherwise. Returns the branch directory.
    """
    root = Path(model_path).expanduser()
    target = root / subdir
    if any(target.glob("*.safetensors")):
        return target
    if os.environ.get("HF_HUB_OFFLINE") == "1":
        raise ValueError(f"the {what} is not installed and HF_HUB_OFFLINE=1")
    if not allow_downloads:
        raise ValueError(
            f"the {what} is not installed. Open Generate → "
            "Advanced Settings, tick “Allow required downloads”, then generate again."
        )
    try:
        import shutil
        from huggingface_hub import snapshot_download

        if phase_cb is not None:
            phase_cb(
                "downloading",
                f"Downloading the {what} ({repo})...",
            )
        import hf_service
        token = hf_service.get_hf_token()
        snap = Path(
            snapshot_download(
                repo_id=repo,
                revision=revision,
                allow_patterns=[f"{subdir}/*"],
                token=token,
            )
        )
        src = snap / subdir
        if not any(src.glob("*.safetensors")):
            raise ValueError(f"the downloaded ControlNet pack has no {subdir}/*.safetensors")
        root.mkdir(parents=True, exist_ok=True)
        if target.is_symlink() or target.is_file():
            target.unlink()
        elif target.exists():
            shutil.rmtree(target)
        try:
            target.symlink_to(src, target_is_directory=True)
        except OSError:
            shutil.copytree(src, target)
        if not any(target.glob("*.safetensors")):
            raise ValueError("could not install the ControlNet branch into the model directory")
        return target
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(f"could not download the {what}: {exc}") from exc


def _ensure_qwen_controlnet_branch(model_path, allow_downloads: bool = False, phase_cb=None) -> Path:
    return _ensure_model_controlnet_branch(
        model_path,
        QWEN21_CONTROLNET_BRANCH_REPO,
        QWEN21_CONTROLNET_BRANCH_REVISION,
        "Qwen-Image-2.1 ControlNet branch (~2 GB)",
        allow_downloads=allow_downloads,
        phase_cb=phase_cb,
    )


def _ensure_zimage_controlnet_branch(model_path, allow_downloads: bool = False, phase_cb=None) -> Path:
    return _ensure_model_controlnet_branch(
        model_path,
        ZIMAGE_CONTROLNET_BRANCH_REPO,
        ZIMAGE_CONTROLNET_BRANCH_REVISION,
        "Z-Image-Turbo ControlNet-Union branch (~2.3 GB)",
        allow_downloads=allow_downloads,
        phase_cb=phase_cb,
    )


def _local_model_with_download(model_id: str, allow_downloads: bool = False) -> Path:
    """Local directory of a model checkpoint (HF-cache snapshot included).

    ControlNet branches are read from ``<model>/<subdir>`` beside the base
    checkpoint, so ControlNet runs need a local directory. Downloads the base pack
    first when missing and ``allow_downloads`` is set, like the other engines.
    """
    minfo = get_model_info(model_id) or {}
    label = minfo.get("label", model_id)
    local = resolve_local_model_path(model_id)
    if local is not None:
        return local
    if not allow_downloads:
        raise ValueError(
            f"{label} is not installed. Download it in the Models tab, or tick "
            "“Allow required downloads” in Generate → Advanced Settings."
        )
    import hf_service
    from huggingface_hub import snapshot_download

    repo = minfo.get("repo")
    revision = None
    try:
        import model_integrity

        manifests = model_integrity.load_manifests()
        entry = (manifests.get("models") or manifests).get(model_id) or {}
        revision = entry.get("revision")
    except Exception:
        revision = None
    if not repo:
        raise ValueError(f"no download repo registered for {label}")
    snapshot_download(repo_id=repo, revision=revision, token=hf_service.get_hf_token())
    local = resolve_local_model_path(model_id)
    if local is None:
        raise ValueError(f"could not resolve the local {label} directory after download")
    return local


def _zimage_local_model(minfo, allow_downloads: bool = False) -> Path:
    return _local_model_with_download((minfo or {}).get("id") or "z-image-turbo", allow_downloads=allow_downloads)


def _ensure_flux1_controlnet_canny(model_path=None, allow_downloads: bool = False, phase_cb=None) -> Path:
    """Ensure ``<flux1-schnell model dir>/transformer_controlnet`` holds the q4 Canny branch.

    ``Flux1Controlnet`` loads the branch locally from ``transformer_controlnet/``
    beside the base checkpoint when present (mflux-save layout), so the branch is
    installed into the local model directory once — gated by ``allow_downloads`` and
    ``HF_HUB_OFFLINE``, revision pinned. The pack is the Apache-2.0 schnell one
    (see FLUX1_CONTROLNET_CANNY_REPO), not the NC-licensed InstantX FLUX.1-dev repo.
    """
    root = Path(model_path).expanduser() if model_path is not None else _local_model_with_download(
        "flux1-schnell", allow_downloads=allow_downloads
    )
    return _ensure_model_controlnet_branch(
        root,
        FLUX1_CONTROLNET_CANNY_REPO,
        FLUX1_CONTROLNET_CANNY_REVISION,
        "FLUX.1-schnell ControlNet Canny branch (~1.8 GB)",
        allow_downloads=allow_downloads,
        phase_cb=phase_cb,
        subdir="transformer_controlnet",
    )


def _resolve_scheduler_id(model_id, sampler):
    """Map a UI sampler to a scheduler mflux actually implements.

    `euler` is a Krea2Sampler alias, registered globally under that name. Passing
    it to Z-Image/FLUX resolves to the Krea2 scheduler and raises its
    "Krea2Sampler steppers" NotImplementedError, so those families use the
    flow-matching Euler scheduler instead.
    """
    if sampler == "euler":
        # Anima names its Euler sampler "euler" (AnimaSampler.NAMES); the generic
        # mapping below would send it mflux's flow-matching Euler, which Anima rejects.
        return "euler" if model_id in ("krea2-turbo", "anima-turbo") else "flow_match_euler_discrete"
    if sampler in ("er_sde", "linear", "flow_match_euler_discrete"):
        return sampler
    return _flow_scheduler_id(model_id)


def _flow_scheduler_id(model_id):
    return {
        "flux2-klein-4b": "flow_match_euler_discrete",
        "flux2-klein-9b": "flow_match_euler_discrete",
        "flux3-klein": "flow_match_euler_discrete",
        "moss-image-sft": "flow_match_euler_discrete",
        "moss-image-base": "flow_match_euler_discrete",
        "kromoss": "flow_match_euler_discrete",
        "z-image-turbo": "linear",
        "ernie-image-turbo": "linear",
        "krea2-turbo": "er_sde",
        "anima-turbo": "er_sde",
        "dreamlite-mobile": "flow_match_euler_discrete",
    }.get(model_id)


def _sidecar_model_value(minfo: dict | None, model: str) -> str:
    """Model key recorded in image sidecars.

    Built-ins record their HF repo. A local-source custom has repo None, and
    persisting None makes the gallery fall back to a wrong built-in label.
    The entry id resolves back through get_model_info and displays as-is.
    """
    if isinstance(minfo, dict):
        repo = minfo.get("repo")
        if repo:
            return repo
        entry_id = minfo.get("id")
        if entry_id:
            return entry_id
    return model


def _render_limited_dimensions(width, height, minfo, max_pixels=None, *, preserve_aspect=False):
    """Apply the model and hardware render caps to requested dimensions.

    Auto-sized Ideogram edits preserve the source aspect ratio while fitting
    those caps; other requests keep the historical independent-axis clamp.
    """
    width, height = int(width), int(height)
    max_side = minfo.get("max_side")
    cap_pixels = minfo.get("max_pixels")
    if max_pixels is not None:
        try:
            requested_cap = int(max_pixels)
        except (TypeError, ValueError) as e:
            raise ValueError("max_pixels must be an integer") from e
        if requested_cap < 256 * 256:
            raise ValueError("max_pixels must be at least 256×256")
        if cap_pixels is None or requested_cap < cap_pixels:
            cap_pixels = requested_cap
    hw_cap = safe_max_pixels_for_model(minfo)
    if cap_pixels is None or hw_cap < cap_pixels:
        cap_pixels = hw_cap

    if preserve_aspect:
        scale = 1.0
        if max_side:
            side_limit = float(max_side)
            scale = min(scale, side_limit / width, side_limit / height)
        if cap_pixels and width * height > cap_pixels:
            scale = min(scale, (cap_pixels / (width * height)) ** 0.5)
        if scale < 1.0:
            width = int(width * scale) // 16 * 16
            height = int(height * scale) // 16 * 16
        if width < 256 or height < 256:
            # The output pipeline cannot go below 256 px on either axis. Raise
            # the short axis to that floor, then shrink the long axis instead
            # of rejecting panoramas that still fit the pixel cap (for example
            # 1440x352 -> 1024x256 under a 256x256-pixel cap).
            if width < 256:
                width = 256
            if height < 256:
                height = 256
            if max_side:
                width = min(width, int(max_side) // 16 * 16)
                height = min(height, int(max_side) // 16 * 16)
            if cap_pixels and width * height > cap_pixels:
                if width >= height:
                    width = int(cap_pixels / height) // 16 * 16
                else:
                    height = int(cap_pixels / width) // 16 * 16
        if width < 256 or height < 256 or (cap_pixels and width * height > cap_pixels):
            raise ValueError("dimensions cannot be reduced below the requested pixel cap")
        return width, height

    if max_side:
        width = min(width, int(max_side))
        height = min(height, int(max_side))
    if cap_pixels and width * height > cap_pixels:
        scale = (cap_pixels / (width * height)) ** 0.5
        width = max(256, int(width * scale) // 16 * 16)
        height = max(256, int(height * scale) // 16 * 16)
    if cap_pixels and width * height > cap_pixels:
        raise ValueError("dimensions cannot be reduced below the requested pixel cap")
    return width, height


@_serialized_generation
def generate(
    prompt: str,
    width: int = 1024,
    height: int = 1024,
    steps: int | None = None,
    guidance: float | None = 1.0,
    seed: int | None = None,
    quantization: int = 4,
    loras: list[dict] | None = None,
    progress_cb=None,
    phase_cb=None,
    model: str = DEFAULT_MODEL_ID,
    cancel_event: threading.Event | None = None,
    negative_prompt: str = "",
    sampler: str | None = None,
    cache_interval: int = 1,
    reference_images: list[str] | None = None,
    magic_prompt: bool = False,
    image_strength: float | None = None,
    output_format: str = "png",
    transparent: bool = False,
    num_layers: int | None = None,
    stealth: bool = False,
    fast_vae: bool = True,
    mossfet_vae: bool = False,
    max_pixels: int | None = None,  # per-request overridable hard pixel cap (defaults to model max_pixels)
    use_teacache: bool = True,
    teacache_threshold: float | None = None,
    use_kv_cache: bool = True,
    clip_skip: int = 2,
    bounding_boxes: list[list[int]] | None = None,
    spatial_boxes: list[dict] | None = None,
    moss_distill: str = "auto",
    allow_downloads: bool = False,
    mask_path: str | Path | None = None,
    allow_extended_steps: bool = False,
    unlock_reference_cap: bool = False,
    controlnet_image_path: str | Path | None = None,
    controlnet_strength: float | None = None,
    compute_precision: str | None = None,
    ideogram46_auto_size: bool = False,
) -> dict:
    """Blocking generation, serialized with mask-conditioned erase."""
    compute_precision = _effective_compute_precision(compute_precision)
    _, compute_precision_label = _resolve_compute_precision(compute_precision)
    if loras is not None:
        if not isinstance(loras, list) or len(loras) > 16:
            raise ValueError("LoRA list must contain at most 16 entries")
        if any(not isinstance(lora, dict) or not lora.get("path") for lora in loras):
            raise ValueError("each LoRA must contain a path")
        for lora in loras:
            try:
                scale = float(lora.get("scale", 1.0))
            except (TypeError, ValueError) as e:
                raise ValueError("LoRA scales must be numeric") from e
            if not math.isfinite(scale) or not 0.0 <= scale <= 10.0:
                raise ValueError("LoRA scales must be between 0 and 10")
    loras = _enrich_loras_with_registry(loras)
    minfo = get_model_info(model)
    if not minfo:
        raise ValueError(f"unknown model: {model}")
    if model == "moebius-erase":
        raise ValueError("Moebius requires a painted mask. Use Erase in the Gallery.")
    # Custom entries borrow their family's engine behavior: the id-keyed
    # rules below (quantization pin, Qwen ceilings, scheduler, edit variant)
    # resolve through the same-variant canonical built-in. Built-in ids map
    # to themselves, so their behavior is unchanged.
    rule_id = minfo["id"] if minfo["id"] in MODELS else (_custom_canonical_id(minfo) or minfo["id"])
    if not is_model_cached(model):
        raise ValueError(
            f"{minfo['label']} is not installed. Download it in the Models tab first."
        )
    is_layer_task = minfo.get("task") == "layer-decompose"
    if not isinstance(prompt, str) or (not prompt.strip() and not is_layer_task):
        raise ValueError("prompt is required")
    if is_layer_task and not prompt.strip():
        prompt = ""
    if str(output_format).lower() not in ("png", "jpeg", "jpg"):
        raise ValueError("output_format must be png or jpeg")
    max_prompt_bytes = int(minfo.get("max_prompt_bytes") or _MAX_PROMPT_BYTES)
    if len(prompt.encode("utf-8")) > max_prompt_bytes:
        raise ValueError(
            f"prompt exceeds the {max_prompt_bytes}-byte limit for {minfo['label']}"
        )
    try:
        if steps is None:
            default_steps = _conditional_default_steps(minfo, reference_images)
            steps = int(default_steps if default_steps is not None else minfo.get("default_steps", 4))
        else:
            steps = int(steps)
    except (TypeError, ValueError) as e:
        raise ValueError("steps must be an integer") from e
    width, height = _validate_dimensions(width, height, minfo)
    policy = hardware_limits.step_policy(minfo, pixels=width * height)
    if steps < 1 or steps > policy.hard_max_steps:
        raise ValueError(f"steps must be between 1 and {policy.hard_max_steps}")
    if steps > policy.safe_max_steps and not allow_extended_steps:
        raise ValueError(
            f"{steps} steps exceeds the no-warning ceiling of {policy.safe_max_steps}"
        )
    steps = _effective_steps(minfo, steps, {})
    quantization = _effective_quantization(rule_id, quantization)
    if minfo.get("engine") == "sdxl" and int(quantization) not in (4, 8):
        # Reject here, not in the engine subprocess: the engine accepts only
        # 4 or 8, and a subprocess failure after model load is an opaque error.
        raise ValueError("SDXL supports only 4-bit or 8-bit quantization")
    if loras and not minfo.get("supports_loras"):
        raise ValueError(
            f"LoRAs are not supported on {minfo['label']} (needs {minfo.get('lora_format', 'compatible')}-format LoRAs)"
        )
    if not minfo.get("supports_negative"):
        negative_prompt = ""
    if len(str(negative_prompt).encode("utf-8")) > max_prompt_bytes:
        raise ValueError(
            f"negative prompt exceeds the {max_prompt_bytes}-byte limit for {minfo['label']}"
        )
    chosen_sampler = _validate_sampler(sampler, minfo)
    effective_guidance = _effective_guidance(minfo, guidance, negative_prompt)
    if rule_id == "qwen-image-2.1-turbo" and width * height > 768 * 768:
        min_steps = _qwen_turbo_min_steps(width, height)
        if steps < min_steps:
            raise ValueError(
                f"{minfo['label']}: {steps} steps at {width}x{height} leaves faded duplicate "
                f"objects. Use at least {min_steps} steps above 768x768, or render at <= 768x768."
            )
    if rule_id in ("qwen-image-2.1", "qwen-image-2.1-turbo", "qwen-image-edit") and steps > _QWEN_MAX_STEPS:
        raise ValueError(
            f"{minfo['label']}: {steps} steps exceeds the {_QWEN_MAX_STEPS}-step ceiling for this "
            f"machine. Measured median at 25 steps is 790.8s vs 910s at 40 steps, so the extra "
            f"steps are not worth the time. Use ≤ {_QWEN_MAX_STEPS} steps, or change the "
            f"per-model default in Parameters > Defaults."
        )
    # The 589k-pixel ceiling was removed 2026-10-23: measured 1024x1024 at 25 steps
    # on the 16GB M1 completed in 1446s with the tiled VAE decode and no OOM.

    ref_paths: list[str] = []
    if reference_images:
        for p in reference_images:
            if p and isinstance(p, str) and p.strip():
                ref_paths.append(p.strip())

    if minfo.get("task") == "layer-decompose":
        if len(ref_paths) != 1:
            raise ValueError(f"{minfo['label']} requires exactly one reference image to decompose")
        if mask_path:
            raise ValueError(f"{minfo['label']} does not support painted reference masks; remove the mask or use an editing model")
        if num_layers is not None:
            try:
                parsed_layers = int(num_layers)
            except (TypeError, ValueError) as exc:
                raise ValueError("num_layers must be an integer between 1 and 12") from exc
            if not 1 <= parsed_layers <= 12:
                raise ValueError(f"num_layers must be between 1 and 12, got {parsed_layers}")
            num_layers = parsed_layers
    elif num_layers is not None:
        raise ValueError(f"num_layers is not supported on {minfo['label']}")

    if ref_paths:
        _validate_reference_capability(
            minfo,
            ref_paths,
            image_strength,
            unlock_reference_cap=bool(unlock_reference_cap),
        )
        resolved_ref_paths = [_resolve_reference_path(p) for p in ref_paths]

        # If any reference image is raw HEIC/HEIF, normalize to PNG to prevent codec issues in downstream MLX
        normalized_ref_paths: list[str] = []
        for p in resolved_ref_paths:
            p_obj = Path(p)
            if p_obj.suffix.lower() in (".heic", ".heif"):
                uploads_dir = DATA_DIR / "uploads"
                uploads_dir.mkdir(parents=True, exist_ok=True)
                cached_png = uploads_dir / f"converted_{p_obj.stem}.png"
                if not cached_png.exists() or cached_png.stat().st_mtime < p_obj.stat().st_mtime:
                    try:
                        from PIL import ImageOps
                        with Image.open(p_obj) as img:
                            img.load()
                            trans = ImageOps.exif_transpose(img) or img
                            if trans.mode not in ("RGB", "RGBA"):
                                trans = trans.convert("RGB")
                            trans.save(cached_png, format="PNG")
                            _strip_macos_quarantine(cached_png)
                    except Exception:
                        try:
                            subprocess.run(
                                ["/usr/bin/sips", "-s", "format", "png", str(p_obj), "--out", str(cached_png)],
                                capture_output=True,
                                timeout=15,
                            )
                        except Exception:
                            pass
                if cached_png.exists():
                    normalized_ref_paths.append(str(cached_png.resolve()))
                else:
                    normalized_ref_paths.append(p)
            else:
                normalized_ref_paths.append(p)
        ref_paths = normalized_ref_paths
    else:
        _validate_reference_capability(minfo, [], image_strength)

    if image_strength is not None and not ref_paths:
        raise ValueError("image_strength requires at least one reference image")
    if ref_paths and image_strength is None:
        if rule_id == "ideogram-4.6-dev-fp8":
            image_strength = 0.9 if mask_path else 1.0
        else:
            image_strength = 0.6
    if mask_path and rule_id == "ideogram-4.6-dev-fp8" and len(ref_paths) != 1:
        raise ValueError("Ideogram 4.6 painted-mask edits require exactly one reference image")
    if mask_path is not None and str(mask_path).strip():
        if not ref_paths:
            raise ValueError("mask_path requires at least one reference image")
        resolved_mask = _resolve_reference_path(str(mask_path))
        if not Path(resolved_mask).is_file():
            raise ValueError(f"mask image not found: {mask_path}")
        mask_path = Path(resolved_mask)
    else:
        mask_path = None

    # ControlNet (Qwen-Image-2.1-Turbo): a control image steers the turbo
    # checkpoint through the ControlNet-Union branch. It replaces the reference
    # image on this model — the vendor class takes either a control image or an
    # inpaint source+mask, never both a control and a reference.
    effective_controlnet_path: str | None = None
    effective_controlnet_strength: float | None = None
    if controlnet_image_path:
        if not minfo.get("supports_controlnet"):
            raise ValueError(f"ControlNet control images are not supported on {minfo['label']}")
        if ref_paths:
            raise ValueError("a ControlNet control image replaces the reference image on this model")
        effective_controlnet_path = _resolve_reference_path(str(controlnet_image_path))
        if not Path(effective_controlnet_path).is_file():
            raise ValueError(f"control image not found: {controlnet_image_path}")
        strength = 1.0 if controlnet_strength is None else float(controlnet_strength)
        if not math.isfinite(strength) or not 0.0 < strength <= 1.0:
            raise ValueError("controlnet_strength must be in the interval (0, 1]")
        effective_controlnet_strength = strength
    elif controlnet_strength is not None:
        raise ValueError("controlnet_strength requires a control image")

    width, height = _render_limited_dimensions(
        width,
        height,
        minfo,
        max_pixels,
        preserve_aspect=bool(ideogram46_auto_size),
    )

    magic_prompt_info = None
    with _lock, engine_metrics.measure_mlx_run():
        # Invariant 1: Unconditional Prompt Enhancer Unload
        # Must execute at the very start of EVERY generation path (including SDXL and Qwen subprocesses),
        # so the parent process never holds the 1.2 GB Qwen-1.5B weights in Unified Memory.
        try:
            import prompt_enhancer
            if hasattr(prompt_enhancer, "unload_model"):
                prompt_enhancer.unload_model()
        except Exception:
            pass

        if rule_id == "ideogram-4.6-dev-fp8" and spatial_boxes:
            from spatial_boxes import compose_ideogram_bbox_prompt
            prompt = compose_ideogram_bbox_prompt(prompt, spatial_boxes, width=width, height=height)

        if magic_prompt:
            if rule_id != "ideogram-4.6-dev-fp8":
                raise ValueError(f"magic prompt is not supported on {minfo['label']}")
            from ideogram46_magic_prompt import converted_model_path, expand_edit, expand_text_to_image

            model_root = resolve_local_model_path(model)
            magic_model = converted_model_path(model_root)
            if not magic_model.exists():
                raise ValueError(
                    "Ideogram 4.6 Magic Prompt Q4 (5.8 GB) is not installed. "
                    "Disable Magic Prompt or click Download below."
                )
            original_prompt = prompt
            try:
                already_structured = isinstance(json.loads(prompt), dict)
            except (TypeError, ValueError):
                already_structured = False
            if already_structured:
                expansion = {
                    "caption": prompt,
                    "caption_json": None,
                    "mode": "already_structured",
                }
            else:
                # The Q4 magic-prompt VLM needs ~5.5 GB before the diffusion text
                # encoder is even loaded; unconditionally evict other engines,
                # staged caches, Moebius, and any resident mflux pipeline first.
                _evict_other_engines("mflux")
                _drop_mflux_pipeline()
                if phase_cb is not None:
                    phase_cb("magic_prompt", "Expanding prompt with the official Ideogram magic-prompt LoRA")
                if ref_paths:
                    expansion = expand_edit(
                        prompt,
                        width=width,
                        height=height,
                        model_path=magic_model,
                        reference_images=ref_paths,
                    )
                else:
                    expansion = expand_text_to_image(
                        prompt,
                        width=width,
                        height=height,
                        model_path=magic_model,
                    )
            prompt = expansion["caption"]
            magic_prompt_info = dict(expansion)
            magic_prompt_info["original_prompt"] = original_prompt
            magic_prompt_info["changed_prompt"] = prompt != original_prompt
            if phase_cb is not None:
                phase_cb("magic_prompt", "Magic prompt complete; image generation uses the un-adapted text encoder")

        if minfo.get("engine") == "sdxl":
            _evict_other_engines("sdxl")
            return _generate_sdxl(
                prompt=prompt, width=width, height=height, steps=steps,
                guidance=effective_guidance, seed=seed, loras=loras, progress_cb=progress_cb,
                phase_cb=phase_cb, model=model, cancel_event=cancel_event,
                negative_prompt=negative_prompt, sampler=chosen_sampler,
                cache_interval=cache_interval, quantization=quantization,
                output_format=output_format, stealth=stealth, fast_vae=fast_vae,
                clip_skip=clip_skip,
            )
        if (
            rule_id == "qwen-image-edit"
            and ref_paths
            and os.environ.get("DIFFUSIONBEAR_STAGED_MFLUX", "1") != "0"
        ):
            try:
                from staged_mflux import supports_staged

                if supports_staged(rule_id, ref_paths=ref_paths):
                    _evict_other_engines("mflux")
                    edit_loras = sorted(
                        _normalize_loras(list(loras or [])[:16]), key=lambda item: item["path"]
                    )
                    edit_loras = _enrich_loras_with_registry(edit_loras)
                    edit_loras.sort(key=lambda item: item["path"])
                    edit_scheduler = _resolve_scheduler_id(rule_id, chosen_sampler)
                    return _generate_staged_mflux(
                        model=model,
                        prompt=prompt,
                        width=width,
                        height=height,
                        steps=steps,
                        guidance=effective_guidance,
                        seed=seed if seed is not None else int(time.time()),
                        quantization=quantization,
                        actual_loras=edit_loras,
                        negative_prompt=negative_prompt,
                        sampler=edit_scheduler,
                        sampler_label=chosen_sampler,
                        scheduler_id=edit_scheduler,
                        output_format=output_format,
                        stealth=stealth,
                        fast_vae=fast_vae,
                        mossfet_vae=mossfet_vae,
                        ref_paths=ref_paths,
                        minfo=minfo,
                        image_strength=image_strength,
                        use_kv_cache=use_kv_cache,
                        compute_precision=compute_precision,
                        phase_cb=phase_cb,
                        progress_cb=progress_cb,
                        cancel_event=cancel_event,
                    )
            except GenerationCancelled:
                raise
            except Exception as _staged_edit_exc:
                print(f"[staged-mflux] Qwen-Edit fallback: {_staged_edit_exc}", flush=True)

        if (
            rule_id in ("qwen-image-2.1", "qwen-image-2.1-turbo")
            and not ref_paths
            and not transparent
            and os.environ.get("DIFFUSIONBEAR_STAGED_MFLUX", "1") != "0"
        ):
            try:
                from staged_mflux import supports_staged

                if supports_staged(rule_id):
                    _evict_other_engines("mflux")
                    qwen_loras = sorted(
                        _normalize_loras(list(loras or [])[:16]), key=lambda item: item["path"]
                    )
                    if int(steps) <= 2:
                        qwen_loras = _with_qwen_dmd2(
                            qwen_loras, steps, phase_cb, allow_downloads=allow_downloads,
                        )
                    qwen_loras = _enrich_loras_with_registry(qwen_loras)
                    qwen_loras.sort(key=lambda item: item["path"])
                    qwen_dmd2 = int(steps) <= 2 and any("dmd2" in str(it.get("path", "")).lower() for it in qwen_loras)
                    qwen_sampler = "linear" if qwen_dmd2 else chosen_sampler
                    qwen_guidance = 1.0 if qwen_dmd2 else effective_guidance
                    return _generate_staged_mflux(
                        model=model,
                        prompt=normalize_qwen_prompt(prompt),
                        width=width,
                        height=height,
                        steps=steps,
                        guidance=qwen_guidance,
                        seed=seed if seed is not None else int(time.time()),
                        quantization=quantization,
                        actual_loras=qwen_loras,
                        negative_prompt=normalize_qwen_prompt(negative_prompt) if negative_prompt else "",
                        sampler=_resolve_scheduler_id(rule_id, qwen_sampler),
                        sampler_label=qwen_sampler,
                        scheduler_id=_resolve_scheduler_id(rule_id, qwen_sampler),
                        output_format=output_format,
                        stealth=stealth,
                        fast_vae=fast_vae,
                        ref_paths=[],
                        minfo=minfo,
                        compute_precision=compute_precision,
                        phase_cb=phase_cb,
                        progress_cb=progress_cb,
                        cancel_event=cancel_event,
                    )
            except GenerationCancelled:
                raise
            except Exception as _staged_qwen_exc:
                print(f"[staged-mflux] Qwen fallback to isolated engine: {_staged_qwen_exc}", flush=True)

        if transparent and rule_id not in ("qwen-image-2.1", "qwen-image-2.1-turbo", "ming-image-design", "rd-flow-64"):
            raise ValueError("Transparent RGBA PNG output is only supported on Qwen-Image 2.1, Ming Design and RD Flow models")
        if minfo.get("engine") == "ming" or rule_id in ("ming-image-design", "ming-image-design-layer"):
            _evict_other_engines("ming")
            return _generate_ming_subprocess(
                prompt=prompt, width=width, height=height, steps=steps,
                guidance=effective_guidance, seed=seed, progress_cb=progress_cb,
                phase_cb=phase_cb, model=model, cancel_event=cancel_event,
                output_format=output_format, transparent=bool(transparent),
                stealth=stealth, allow_downloads=allow_downloads,
                ref_paths=ref_paths, num_layers=num_layers,
            )
        if minfo.get("engine") == "rdflow" or rule_id == "rd-flow-64":
            _evict_other_engines("rdflow")
            return _generate_rdflow_subprocess(
                prompt=prompt, width=width, height=height, steps=steps,
                guidance=effective_guidance, seed=seed, progress_cb=progress_cb,
                phase_cb=phase_cb, model=model, cancel_event=cancel_event,
                output_format=output_format, transparent=bool(transparent),
                stealth=stealth, allow_downloads=allow_downloads,
            )
        if minfo.get("engine") == "jev" or rule_id == "jeveration":
            _evict_other_engines("jev")
            return _generate_jev_subprocess(
                prompt=prompt, width=width, height=height, steps=steps,
                guidance=effective_guidance, seed=seed, progress_cb=progress_cb,
                phase_cb=phase_cb, model=model, cancel_event=cancel_event,
                output_format=output_format, stealth=stealth,
                allow_downloads=allow_downloads,
            )
        if rule_id in ("qwen-image-2.1", "qwen-image-2.1-turbo", "qwen-image-edit"):
            _evict_other_engines("qwen")
            return _generate_qwen_subprocess(
                prompt=prompt, width=width, height=height, steps=steps,
                guidance=effective_guidance, seed=seed, progress_cb=progress_cb,
                phase_cb=phase_cb, model=model, cancel_event=cancel_event,
                negative_prompt=negative_prompt, sampler=chosen_sampler,
                ref_paths=ref_paths, image_strength=image_strength,
                quantization=quantization,
                output_format="png" if transparent else output_format,
                transparent=bool(transparent),
                stealth=stealth, fast_vae=fast_vae, loras=loras,
                allow_downloads=allow_downloads,
                controlnet_image_path=effective_controlnet_path,
                controlnet_strength=effective_controlnet_strength,
                compute_precision=compute_precision,
            )
        if minfo.get("engine") == "moss" or rule_id in ("moss-image-sft", "moss-image-base", "kromoss"):
            _evict_other_engines("moss")
            return _generate_moss_subprocess(
                prompt=prompt, width=width, height=height, steps=steps,
                guidance=effective_guidance, seed=seed, progress_cb=progress_cb,
                phase_cb=phase_cb, model=model, cancel_event=cancel_event,
                negative_prompt=negative_prompt, sampler=chosen_sampler,
                ref_paths=ref_paths, image_strength=image_strength,
                quantization=quantization, output_format=output_format,
                stealth=stealth, fast_vae=fast_vae, spatial_boxes=spatial_boxes,
                loras=loras, moss_distill=moss_distill,
                allow_downloads=allow_downloads,
                compute_precision=compute_precision,
                mossfet_vae=mossfet_vae,
            )
        if minfo.get("engine") == "fibo2" or rule_id in ("fibo2-turbo",):
            _evict_other_engines("fibo2")
            return _generate_fibo2_subprocess(
                prompt=prompt, width=width, height=height, steps=steps,
                seed=seed, progress_cb=progress_cb,
                phase_cb=phase_cb, model=model, cancel_event=cancel_event,
                output_format=output_format, stealth=stealth,
                ref_paths=ref_paths, image_strength=image_strength,
                mask_path=mask_path,
                compute_precision=compute_precision,
            )
        _cancel_event.clear()
        _cancel_mflux_watchdog()
        _evict_other_engines("mflux")
        seed = seed if seed is not None else int(time.time())

        variant = "standard"
        scheduler_id = _resolve_scheduler_id(rule_id, chosen_sampler)
        if sampler_is_custom(chosen_sampler) and chosen_sampler != "custom:":
            # Custom mflux schedulers resolve through mflux's own registry
            # (registered under their custom:<name> id); krea2 never gets here,
            # its engine whitelist rejects external ids.
            if ensure_mflux_registered():
                scheduler_id = chosen_sampler
        is_flux2 = rule_id in ("flux2-klein-4b", "flux2-klein-9b")
        is_flux3 = rule_id == "flux3-klein"
        if (is_flux2 or is_flux3) and ref_paths:
            variant = "edit"
        if rule_id == "flux1-schnell" and effective_controlnet_path:
            variant = "controlnet"
            _ensure_flux1_controlnet_canny(allow_downloads=allow_downloads, phase_cb=phase_cb)
        if rule_id == "z-image-turbo" and effective_controlnet_path:
            variant = "controlnet"
            _ensure_zimage_controlnet_branch(
                _zimage_local_model(minfo, allow_downloads=allow_downloads),
                allow_downloads=allow_downloads,
                phase_cb=phase_cb,
            )

        if is_flux3 and spatial_boxes:
            from spatial_boxes import compose_flux3_bbox_prompt
            if "[{" not in prompt:
                prompt = compose_flux3_bbox_prompt(prompt, spatial_boxes, has_reference=bool(ref_paths))

        if is_flux3 and bounding_boxes is None:
            from flux3_spatial import parse_bounding_boxes
            boxes, _ = parse_bounding_boxes(prompt)
            if boxes:
                bounding_boxes = boxes

        actual_loras = sorted(_normalize_loras(list(loras or [])[:16]), key=lambda item: item["path"])
        if minfo["id"] == "krea2-turbo" and steps <= 4:
            krea_distill_path = ASSET_DIR / "lora_files" / "krea2_turbo_4step_rank_64_lora_latest.safetensors"
            if not krea_distill_path.exists():
                krea_distill_path = ASSET_DIR / "lora_files" / "krea2_turbo_4step_rank_64_lora.safetensors"
            if krea_distill_path.exists():
                has_krea_distill = any(_is_krea_distill_lora(l) for l in actual_loras)
                if not has_krea_distill:
                    if len(actual_loras) >= 16:
                        raise ValueError("cannot auto-add the Krea distillation LoRA when 16 LoRAs are already active")
                    actual_loras.append({
                        "path": str(krea_distill_path),
                        "scale": 1.0,
                        "name": "krea2_turbo_4step_rank_64_lora_latest",
                        "base_model": "krea2",
                    })
        actual_loras = _enrich_loras_with_registry(actual_loras)
        actual_loras.sort(key=lambda item: item["path"])
        _check_lora_families(model, actual_loras, minfo)
        _check_lora_layouts(model, actual_loras)

        # Smart tiered mflux lifecycle: compact models stay warm-resident by
        # default on <= 1 MP txt2img runs; heavy models, reference edits, and
        # explicit DIFFUSIONBEAR_STAGED_MFLUX=1 use 3/4-stage component eviction.
        env_staged = os.environ.get("DIFFUSIONBEAR_STAGED_MFLUX")
        staged_ok = False
        if env_staged != "0":
            try:
                from staged_mflux import should_use_staged_default, supports_staged

                if env_staged is not None:
                    staged_ok = supports_staged(rule_id, variant=variant, ref_paths=ref_paths)
                else:
                    staged_ok = should_use_staged_default(
                        rule_id,
                        variant=variant,
                        width=width,
                        height=height,
                        ref_paths=ref_paths,
                    )
            except Exception:
                staged_ok = False
            if staged_ok:
                if _pipeline is not None:
                    # Resident -> staged (reference or > 1 MP): keeping the resident
                    # pipeline would hold a second full copy of the weights
                    # (+2.1 GB peak measured).
                    print(
                        f"[staged-mflux] releasing resident {_current_pipeline_model} pipeline",
                        flush=True,
                    )
                    _drop_mflux_pipeline()
                staged_failed = False
                try:
                    return _generate_staged_mflux(
                        model=model,
                        prompt=prompt,
                        width=width,
                        height=height,
                        steps=steps,
                        guidance=effective_guidance,
                        seed=seed,
                        quantization=quantization,
                        actual_loras=actual_loras,
                        negative_prompt=negative_prompt,
                        sampler=scheduler_id or chosen_sampler,
                        sampler_label=chosen_sampler,
                        scheduler_id=scheduler_id,
                        output_format=output_format,
                        stealth=stealth,
                        fast_vae=fast_vae,
                        mossfet_vae=mossfet_vae,
                        ref_paths=ref_paths,
                        minfo=minfo,
                        image_strength=image_strength,
                        use_kv_cache=use_kv_cache,
                        compute_precision=compute_precision,
                        phase_cb=_guard_staged_callback(phase_cb),
                        progress_cb=_guard_staged_callback(progress_cb),
                        cancel_event=cancel_event,
                        magic_prompt_info=magic_prompt_info,
                        mask_path=mask_path,
                        ideogram46_auto_size=bool(ideogram46_auto_size),
                    )
                except GenerationCancelled:
                    raise
                except _StagedCallbackError as _cb_exc:
                    raise _cb_exc.original
                except Exception as _staged_exc:
                    if (mask_path or ref_paths) and (rule_id == "ideogram-4.6-dev-fp8" or "ideogram-4.6" in str(model)):
                        raise
                    print(
                        f"[staged-mflux] fallback to monolithic pipeline: "
                        f"{type(_staged_exc).__name__}: {_staged_exc}",
                        flush=True,
                    )
                    staged_failed = True
                if staged_failed:
                    # The staged components were only reachable from the
                    # exception's frames; free them before the full pipeline loads.
                    _clear_staged_prompt_cache()
                    release_job_memory()

        if mask_path and (rule_id == "ideogram-4.6-dev-fp8" or "ideogram-4.6" in str(model)) and not staged_ok:
            raise ValueError(
                "Ideogram 4.6 painted-mask edits require the staged mflux path; "
                "refusing to fall back to an unmasked monolithic generation"
            )
        if ref_paths and (rule_id == "ideogram-4.6-dev-fp8" or "ideogram-4.6" in str(model)) and not staged_ok:
            raise ValueError(
                "Ideogram 4.6 reference edits require the staged mflux path; "
                "enable DIFFUSIONBEAR_STAGED_MFLUX instead of falling back to text-to-image."
            )

        eff_ssd_stream = _effective_ssd_stream()
        is_already_loaded = (
            _pipeline is not None
            and _current_pipeline_key == _make_pipeline_key(
                model,
                quantization,
                actual_loras,
                variant,
                compute_precision=compute_precision_label,
                ssd_stream=eff_ssd_stream,
            )
        )
        if is_already_loaded and phase_cb is not None:
            phase_cb("preparing", "Preparing prompt conditioning & latents...")

        t_load_start = time.time()
        try:
            pipe = _get_pipeline(
                model, quantization, actual_loras, variant=variant,
                phase_cb=phase_cb, allow_downloads=allow_downloads,
                compute_precision=compute_precision,
                ssd_stream=eff_ssd_stream,
            )
        except LayoutMismatchError:
            raise
        except Exception as _exc:
            # Any mflux model fed a non-mflux-save pack hits the same loader
            # error; tag it once here so every engine gets the repair CTA.
            if "do not fit this model" in str(_exc):
                _info = get_model_info(model) or {}
                raise LayoutMismatchError(
                    f"{_info.get('label') or model}: the installed weights do not fit this "
                    f"model's expected layout ({_exc}). Reinstall the model "
                    f"('{_info.get('repo') or model}') to fix it.",
                    model_id=model,
                    repo=_info.get("repo"),
                ) from _exc
            raise
        load_time = round(time.time() - t_load_start, 2)
        if (cancel_event is not None and cancel_event.is_set()) or _cancel_event.is_set():
            raise GenerationCancelled()
        lora_scales = [
            float(item.get("scale", 1.0)) if isinstance(item, dict) else 1.0
            for item in actual_loras
        ]
        _update_pipeline_lora_scales(pipe, lora_scales)

        prev_wired = None
        prev_cache_limit = None
        restore_callbacks = []
        used_fast_vae = False
        used_mossfet_vae = False
        try:
            import mlx.core as mx
            pipe.callbacks.register(_MemoryLifecycleCallback())
            if rule_id == "flux1-schnell" and variant == "controlnet":
                pipe.callbacks.register(_Flux1ControlnetStageEvictionCallback(pipe))
            if progress_cb is not None:
                pipe.callbacks.register(
                    _ProgressCallback(progress_cb, cancel_event=cancel_event or _cancel_event, phase_cb=phase_cb)
                )
            if model == "krea2-turbo":
                # krea2 only. Unbounded by default: its 9 GB pin showed no speed
                # benefit and a pixel-identical result (see the A/B note above).
                limit = _krea_wired_limit_bytes()
            else:
                # FLUX.2-klein, Z-Image, SDXL and qwen-image-2.1. qwen is on the
                # generic budget rather than krea2's because its q4 pipeline is
                # ~10.5GB resident and a too-low cap starves the load.
                limit = _wired_limit_bytes()
            if limit > 0:
                try:
                    set_limit = getattr(mx, "set_wired_limit", None) or mx.metal.set_wired_limit
                    prev_wired = set_limit(limit)
                except Exception:
                    prev_wired = None
            from staged_mflux import apply_mlx_cache_limit
            prev_cache_limit = apply_mlx_cache_limit()
            try:
                mx.reset_peak_memory()
            except Exception:
                pass

            # mflux's FLUX.2 predict reads transformer.model_config off M1/M2
            # but never sets it (AttributeError on M3/M4).
            if is_flux2 and getattr(pipe, "transformer", None) is not None and not hasattr(pipe.transformer, "model_config"):
                pipe.transformer.model_config = pipe.model_config

            # Acceleration Hooks: Fast VAE
            if is_flux2:
                if fast_vae and hasattr(pipe, "vae") and hasattr(pipe.vae, "decode_packed_latents"):
                    taef2_dec = _get_taef_decoder("taef2")
                    if taef2_dec is not None:
                        orig_decode_packed = pipe.vae.decode_packed_latents

                        def _taef2_decode_packed(packed_latents, tiling_config=None, *args, **kwargs):
                            # Ollin's TAEF2 expects raw unpatchified latents without VAE BatchNorm
                            # denormalization (identity BN). unpack_packed_latents multiplies by bn_std
                            # (~1.77) which oversaturates and crushes shadows.
                            if packed_latents.ndim == 5:
                                packed_latents = packed_latents[:, :, 0, :, :]
                            unpacked = pipe.vae._unpatchify_latents(packed_latents)
                            nhwc = mx.transpose(unpacked, (0, 2, 3, 1))
                            decoded_nhwc = taef2_dec.decode(nhwc)
                            return mx.transpose(decoded_nhwc, (0, 3, 1, 2)) * 2.0 - 1.0

                        pipe.vae.decode_packed_latents = _taef2_decode_packed
                        restore_callbacks.append(lambda: setattr(pipe.vae, "decode_packed_latents", orig_decode_packed))
                        used_fast_vae = True
                elif not fast_vae and _vae_decoder_compilable(pipe):
                    if not getattr(pipe.vae.decoder, "_compiled", False):
                        try:
                            pipe.vae.decoder = mx.compile(pipe.vae.decoder)
                            pipe.vae.decoder._compiled = True
                        except Exception:
                            pass

            elif is_flux3:
                if _vae_decoder_compilable(pipe):
                    if getattr(pipe, "_compiled_vae_decoder", None) is not pipe.vae.decoder:
                        try:
                            pipe.vae.decoder = mx.compile(pipe.vae.decoder)
                            pipe._compiled_vae_decoder = pipe.vae.decoder
                        except Exception:
                            pass

            elif model == "krea2-turbo":
                if fast_vae and hasattr(pipe, "_decode_latents"):
                    krea_dec = _get_taef_decoder("krea2")
                    if krea_dec is not None:
                        orig_krea_decode = pipe._decode_latents

                        def _taew_decode_krea(*, latents, prompt, seed, **kwargs):
                            nhwc = mx.transpose(latents, (0, 2, 3, 1))
                            decoded_nhwc = krea_dec.decode(nhwc)
                            return mx.transpose(decoded_nhwc, (0, 3, 1, 2)) * 2.0 - 1.0

                        pipe._decode_latents = _taew_decode_krea
                        restore_callbacks.append(lambda: setattr(pipe, "_decode_latents", orig_krea_decode))
                        used_fast_vae = True

            elif model == "anima-turbo":
                if fast_vae and getattr(pipe, "vae", None) is not None:
                    taew_dec = _get_taef_decoder("krea2")
                    if taew_dec is not None:
                        orig_anima_decode = pipe.vae.decode

                        def _taew_decode_anima(latents):
                            if latents.ndim == 5:
                                latents = latents[:, :, 0, :, :]
                            nhwc = mx.transpose(latents, (0, 2, 3, 1))
                            decoded_nhwc = taew_dec.decode(nhwc)
                            return mx.transpose(decoded_nhwc, (0, 3, 1, 2)) * 2.0 - 1.0

                        # taew2.1 decodes the whole latent in a fraction of the full VAE's
                        # memory, so the full VAE's tiling would only add per-tile overhead.
                        orig_anima_tiling = pipe.tiling_config
                        pipe.vae.decode = _taew_decode_anima
                        pipe.tiling_config = None
                        restore_callbacks.append(lambda: setattr(pipe.vae, "decode", orig_anima_decode))
                        restore_callbacks.append(lambda: setattr(pipe, "tiling_config", orig_anima_tiling))
                        used_fast_vae = True

            elif model == "z-image-turbo":
                if fast_vae and hasattr(pipe, "_decode_latents"):
                    taef1_dec = _get_taef_decoder("taef1")
                    if taef1_dec is not None:
                        orig_zit_decode = pipe._decode_latents

                        def _taef1_decode_zit(*, latents, config, prompt, seed, **kwargs):
                            from mflux.models.z_image.latent_creator import ZImageLatentCreator
                            unpacked = ZImageLatentCreator.unpack_latents(latents, config.height, config.width)
                            nhwc = mx.transpose(unpacked, (0, 2, 3, 1))
                            decoded_nhwc = taef1_dec.decode(nhwc)
                            return mx.transpose(decoded_nhwc, (0, 3, 1, 2)) * 2.0 - 1.0

                        pipe._decode_latents = _taef1_decode_zit
                        restore_callbacks.append(lambda: setattr(pipe, "_decode_latents", orig_zit_decode))
                        used_fast_vae = True

            # Acceleration Hooks: TeaCache step-skipping (mlx-teacache)
            # Supported: flux2-klein-4b, flux2-klein-9b (mlx-teacache rejects ZImage / Z-Image-Turbo)
            # DISABLED for FLUX2 img2img (KV cache handles caching) and <= 4-step distilled runs
            # where the polynomial gate never skips a step and only adds overhead.
            teacache_handle = None
            # LiteCa and mlx-teacache both skip steps on FLUX.2; teacache patches
            # the predict closure and captures the original transformer call, which
            # would silently defeat the LiteCa class-level patch. When a LiteCa
            # preset applies, LiteCa wins and teacache stays off.
            _liteca_will_patch_flux2 = False
            if model in ("flux2-klein-4b", "flux2-klein-9b") and _TEACACHE_AVAILABLE:
                import liteca as _liteca_mod
                _liteca_will_patch_flux2 = (
                    _effective_liteca_enabled()
                    and _liteca_mod.resolve_preset(model, steps, sampler=chosen_sampler, has_refs=bool(ref_paths)) is not None
                )
            use_teacache_for_this_run = (
                use_teacache
                and _TEACACHE_AVAILABLE
                and model in ("flux2-klein-4b", "flux2-klein-9b")
                and int(steps) > 4
                and not _liteca_will_patch_flux2
            )
            # Disable TeaCache for FLUX2 img2img (KV cache handles caching)
            is_flux2_img2img = model in ("flux2-klein-4b", "flux2-klein-9b") and variant == "edit" and ref_paths
            if use_teacache_for_this_run and not is_flux2_img2img:
                # Conservative threshold: 0.12 for FLUX.2 prevents over-skipping on distilled schedules.
                if teacache_threshold is None:
                    teacache_threshold = 0.12
                try:
                    teacache_handle = apply_teacache(pipe, rel_l1_thresh=teacache_threshold)
                    print(f"[generator] TeaCache enabled for {model} with threshold={teacache_threshold}", flush=True)
                except Exception as _teacache_err:
                    print(f"[generator] TeaCache failed for {model}: {_teacache_err}", flush=True)
                    teacache_handle = None

            t_infer_start = time.time()
            sampler_label = chosen_sampler
            is_flux3_family = is_flux3 or pipe.__class__.__name__.startswith("Flux3")
            flux3_guidance = effective_guidance if (effective_guidance is not None and effective_guidance > 1.0) else None

            try:
                import inspect
                sig_params = inspect.signature(pipe.generate_image).parameters
                has_var_kwargs = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig_params.values())
            except Exception:
                sig_params = {}
                has_var_kwargs = True

            if variant == "edit":
                # NOTE: image_strength is deliberately NOT passed here.
                # The FLUX edit variant starts from PURE NOISE (create_noise) and feeds
                # the reference as concatenated conditioning tokens -- it is not classic
                # img2img. image_strength only feeds Config.init_time_step, so on this
                # path it would not make the result more faithful to the reference; it
                # would just skip the first `int(steps * strength)` denoise steps and
                # degrade the image. Verified: passing the app's 0.6 default skips 60%
                # of the steps. Fidelity here is controlled by the prompt and guidance,
                # not by a strength slider. `reference_strength` is therefore accepted
                # and recorded but has no effect on FLUX -- see RELEASE_BLOCKERS.md.
                edit_kwargs = {
                    "seed": seed,
                    "prompt": prompt,
                    "num_inference_steps": steps,
                    "height": height,
                    "width": width,
                    "guidance": flux3_guidance if is_flux3_family else effective_guidance,
                }
                if "image_paths" in sig_params or has_var_kwargs:
                    edit_kwargs["image_paths"] = [Path(p) for p in ref_paths]
                elif "image_path" in sig_params:
                    edit_kwargs["image_path"] = ref_paths[0] if ref_paths else None

                if not is_flux3_family and scheduler_id is not None and ("scheduler" in sig_params or has_var_kwargs):
                    edit_kwargs["scheduler"] = scheduler_id
                if bounding_boxes and ("bounding_boxes" in sig_params or has_var_kwargs):
                    edit_kwargs["bounding_boxes"] = bounding_boxes

                if not has_var_kwargs and sig_params:
                    edit_kwargs = {k: v for k, v in edit_kwargs.items() if k in sig_params}

                try:
                    with _mono_compile_scope(model), _mflux_liteca_scope(
                        model, pipe, steps, sampler=chosen_sampler, has_refs=bool(ref_paths)
                    ):
                        out = pipe.generate_image(**edit_kwargs)
                except Exception as exc:
                    message = str(exc).lower()
                    if ("insufficient memory" in message or "out of memory" in message
                            or "metal" in message):
                        _drop_mflux_pipeline()
                    raise
            else:
                gen_kwargs = {
                    "seed": seed,
                    "prompt": prompt,
                    "num_inference_steps": steps,
                    "height": height,
                    "width": width,
                    "guidance": flux3_guidance if is_flux3_family else effective_guidance,
                }
                if not is_flux3_family:
                    if rule_id == "z-image-turbo" and effective_controlnet_path and "controls" in sig_params:
                        # ZImageTurboControlnet.generate_image takes controls=[ControlSpec(...)]
                        # instead of controlnet_image_path. mode "union" is deliberately not a
                        # ControlType member, so _preprocess falls through and the hint image
                        # is used as-is (depth map / canny edges / pose…): the Union-2.1
                        # checkpoint VAE-encodes any modality.
                        from mflux.models.z_image.variants.controlnet.control_types import ControlSpec, ControlType

                        mode = str(minfo.get("controlnet_mode") or "union")
                        ctype = ControlType(mode) if mode in ControlType._value2member_map_ else mode
                        gen_kwargs["controls"] = [
                            ControlSpec(
                                type=ctype,
                                image_path=Path(effective_controlnet_path),
                                strength=float(effective_controlnet_strength or 1.0),
                            )
                        ]
                        if "controlnet_strength" in sig_params or has_var_kwargs:
                            gen_kwargs["controlnet_strength"] = effective_controlnet_strength
                    elif effective_controlnet_path and ("controlnet_image_path" in sig_params or has_var_kwargs):
                        gen_kwargs["controlnet_image_path"] = effective_controlnet_path
                        if "controlnet_strength" in sig_params or has_var_kwargs:
                            gen_kwargs["controlnet_strength"] = effective_controlnet_strength
                    elif ref_paths:
                        if "image_path" in sig_params or has_var_kwargs:
                            gen_kwargs["image_path"] = ref_paths[0]
                            if "image_strength" in sig_params or has_var_kwargs:
                                gen_kwargs["image_strength"] = image_strength
                        else:
                            raise RuntimeError(
                                f"{minfo.get('label', model)} does not support reference images on the monolithic pipeline; "
                                f"refusing to ignore {len(ref_paths)} reference image(s)."
                            )
                    elif "image_path" in sig_params:
                        gen_kwargs["image_path"] = None
                        if "image_strength" in sig_params:
                            gen_kwargs["image_strength"] = image_strength

                    if minfo.get("supports_negative") and ("negative_prompt" in sig_params or has_var_kwargs):
                        gen_kwargs["negative_prompt"] = negative_prompt or None
                    if scheduler_id is not None and ("scheduler" in sig_params or has_var_kwargs):
                        gen_kwargs["scheduler"] = scheduler_id

                if model != "ideogram-4.6-dev-fp8" and (minfo.get("family") == "ideogram" or model == "ideogram-4-fp8"):
                    # Official Ideogram presets own the step count, guidance schedule and
                    # logit-normal noise schedule. Use them only for their exact step counts
                    # at the default guidance; a manual step count or guidance value keeps
                    # mflux's custom constant-guidance path instead of being silently ignored.
                    official_preset = _ideogram_official_preset(steps, effective_guidance)
                    if official_preset:
                        gen_kwargs.pop("num_inference_steps", None)
                        gen_kwargs.pop("guidance", None)
                        gen_kwargs["preset"] = official_preset

                # KV Cache for FLUX2 img2img (enabled by default when reference image provided, unless explicitly disabled)
                if model in ("flux2-klein-4b", "flux2-klein-9b") and ref_paths and use_kv_cache:
                    if "use_kv_cache" in sig_params or has_var_kwargs:
                        gen_kwargs["use_kv_cache"] = True

                if bounding_boxes and ("bounding_boxes" in sig_params or has_var_kwargs):
                    gen_kwargs["bounding_boxes"] = bounding_boxes

                if not has_var_kwargs and sig_params:
                    gen_kwargs = {k: v for k, v in gen_kwargs.items() if k in sig_params}

                sampler_label = chosen_sampler
                import mossfet_vae as _mossfet_vae_mod

                used_mossfet_vae = (
                    _mossfet_vae_mod.should_use_mossfet_vae(
                        bool(mossfet_vae) and bool(minfo.get("supports_mossfet_vae")),
                        has_refs=bool(ref_paths),
                    )
                    and not used_fast_vae
                )
                if used_mossfet_vae and hasattr(pipe, "vae"):
                    _orig_pipe_vae = pipe.vae
                    if phase_cb is not None:
                        phase_cb("loading_vae", "Loading MOSSFET v2 Enhanced VAE...")
                    pipe.vae = _mossfet_vae_mod.load_mossfet_vae(phase_cb=phase_cb)
                    restore_callbacks.append(lambda p=pipe, v=_orig_pipe_vae: setattr(p, "vae", v))
                try:
                    with _mono_compile_scope(model), _mflux_liteca_scope(
                        model, pipe, steps, sampler=chosen_sampler, has_refs=bool(ref_paths)
                    ):
                        out = pipe.generate_image(**gen_kwargs)
                except Exception as exc:
                    # A failed Metal command buffer keeps its allocations until the
                    # pipeline and MLX cache are released; without this the next
                    # model in the same process starts from a fragmented heap and
                    # OOMs at sizes it already rendered. Measured 2026-10-22:
                    # flux3-klein OOMed at 512x512 after a plain 9B run, then the
                    # same request succeeded in a fresh process.
                    message = str(exc).lower()
                    if ("insufficient memory" in message or "out of memory" in message
                            or "metal" in message):
                        _drop_mflux_pipeline()
                    raise
            infer_time = round(time.time() - t_infer_start, 2)
        finally:
            for _cb in reversed(restore_callbacks):
                try:
                    _cb()
                except Exception:
                    pass
            pipe.callbacks.in_loop = [
                c for c in pipe.callbacks.in_loop
                if not isinstance(c, (_ProgressCallback, _MemoryLifecycleCallback, _Flux1ControlnetStageEvictionCallback))
            ]
            pipe.callbacks.before_loop = [
                c for c in getattr(pipe.callbacks, "before_loop", [])
                if not isinstance(c, (_ProgressCallback, _MemoryLifecycleCallback, _Flux1ControlnetStageEvictionCallback))
            ]
            pipe.callbacks.after_loop = [
                c for c in getattr(pipe.callbacks, "after_loop", [])
                if not isinstance(c, (_ProgressCallback, _MemoryLifecycleCallback, _Flux1ControlnetStageEvictionCallback))
            ]
            if minfo.get("family") == "ideogram" or model == "ideogram-4-fp8":
                _clear_ideogram_prompt_cache(pipe)
            if getattr(pipe, "_stage_evicted", False):
                _drop_mflux_pipeline()
            from staged_mflux import restore_mlx_cache_limit
            restore_mlx_cache_limit(prev_cache_limit)
            if prev_wired is not None:
                try:
                    set_limit = getattr(mx, "set_wired_limit", None) or mx.metal.set_wired_limit
                    set_limit(prev_wired)
                except Exception:
                    pass
            # Restore TeaCache
            if teacache_handle is not None:
                try:
                    teacache_handle.restore()
                except Exception:
                    pass
            _arm_mflux_watchdog()
        if phase_cb is not None:
            phase_cb("saving", "Decoding VAE latents & saving image...")
        elapsed = infer_time
        if load_time > 0.5:
            print(f"[{model}] Model load/quantize: {load_time}s | Pure inference: {elapsed}s", flush=True)
        image_id = uuid.uuid4().hex
        fmt = "jpeg" if str(output_format).lower() in ("jpeg", "jpg") else "png"
        image_path = GENERATED_DIR / f"{image_id}.{fmt}"
        meta = {
            "id": image_id,
            "prompt": prompt,
            "negative_prompt": negative_prompt or "",
            "sampler": sampler_label,
            "width": width,
            "height": height,
            "steps": steps,
            "guidance": effective_guidance,
            "seed": seed,
            # Bits the weights actually run at: a pre-quantized checkpoint wins
            # over the requested level.
            "quantization": _effective_bits(getattr(_pipeline, "bits", None), quantization),
            "loras": actual_loras,
            "generation_time": elapsed,
            "load_time": load_time,
            "created_at": time.time(),
            "software": "DiffusionBear",
            "generator": "DiffusionBear",
            "artist": app_settings.metadata_artist(),
            "tags": [],
            "file": image_path.name,
            "model": _sidecar_model_value(minfo, model),
            "reference_images": [Path(p).name for p in ref_paths],
            "stealth": stealth,
            "format": fmt,
            "fast_vae": used_fast_vae,
            "mossfet_vae": used_mossfet_vae,
            "memory_policy": engine_memory.policy_label("mflux", width, height),
            "memory_peaks": {"generation": _mlx_memory_snapshot()},
            **_metrology_fields(
                compute_precision=compute_precision_label,
                vae_mode=_resolve_mflux_vae_mode(_pipeline, width=width, height=height),
                compile_state=_resolve_mflux_compile_state(model),
            ),
        }
        if scheduler_id is not None:
            meta["scheduler"] = scheduler_id
        if (rule_id == "ideogram-4.6-dev-fp8" or "ideogram-4.6" in str(model)) and ref_paths:
            reference_fp8_path = os.environ.get("DIFFUSIONBEAR_IDEOGRAM46_REFERENCE_FP8_WEIGHTS", "")
            reference_fp8_modules = []
            if reference_fp8_path:
                try:
                    import json as _json
                    import struct as _struct

                    with open(reference_fp8_path, "rb") as _fp8_file:
                        _header_len = _struct.unpack("<Q", _fp8_file.read(8))[0]
                        _header = _json.loads(_fp8_file.read(_header_len))
                    supported = (
                        "input_proj", "ref_latent_proj", "adaln_proj", "final_layer.linear",
                        "final_layer.adaln_modulation", "embed_image_indicator", "reference_latent_indicator",
                    )
                    reference_fp8_modules = [
                        prefix for prefix in supported
                        if prefix + ".weight" in _header
                    ]
                except Exception:
                    reference_fp8_modules = []
            meta["ideogram46_reference_experiment"] = {
                "patch_order": os.environ.get("DIFFUSIONBEAR_IDEOGRAM46_REFERENCE_PATCH_ORDER", "rowmajor"),
                "mrope_mode": _ideogram46_reference_mrope_mode(),
                "scheduler_mode": _ideogram46_scheduler_mode(),
                "reference_timestep_mode": _ideogram46_reference_timestep_mode(),
                "clean_timestep": os.environ.get("DIFFUSIONBEAR_IDEOGRAM46_REFERENCE_CLEAN_TIMESTEP", "").lower() in ("1", "true", "yes", "on"),
                "fp8_reference_weights": bool(reference_fp8_path),
                "fp8_reference_weights_file": os.path.basename(reference_fp8_path) if reference_fp8_path else "",
                "fp8_boundary_modules": reference_fp8_modules,
                "reference_init_strength": float(os.environ.get("DIFFUSIONBEAR_IDEOGRAM46_REFERENCE_INIT_STRENGTH", "") or (image_strength or 0)),
                "reference_init_schedule": os.environ.get("DIFFUSIONBEAR_IDEOGRAM46_REFERENCE_INIT_SCHEDULE", "rescaled"),
                "reference_init_source": os.environ.get("DIFFUSIONBEAR_IDEOGRAM46_REFERENCE_INIT_SOURCE", "erased"),
                "reference_embed_scale": float(os.environ.get("DIFFUSIONBEAR_IDEOGRAM46_REFERENCE_EMBED_SCALE", "1.0") or 1.0),
                "reference_embed_scale_start": os.environ.get("DIFFUSIONBEAR_IDEOGRAM46_REFERENCE_EMBED_SCALE_START", ""),
                "reference_embed_scale_end": os.environ.get("DIFFUSIONBEAR_IDEOGRAM46_REFERENCE_EMBED_SCALE_END", ""),
                "reference_embed_scale_cutoff": os.environ.get("DIFFUSIONBEAR_IDEOGRAM46_REFERENCE_EMBED_SCALE_CUTOFF", ""),
                "reference_latent_anchor_outside": os.environ.get("DIFFUSIONBEAR_IDEOGRAM46_REFERENCE_LATENT_ANCHOR_OUTSIDE", "1" if mask_path else "0"),
                "reference_latent_anchor_mask": os.path.basename(os.environ.get("DIFFUSIONBEAR_IDEOGRAM46_REFERENCE_LATENT_ANCHOR_MASK", "")),
                "reference_latent_anchor_mask_ceil": os.environ.get("DIFFUSIONBEAR_IDEOGRAM46_REFERENCE_LATENT_ANCHOR_MASK_CEIL", "1"),
                "reference_latent_anchor_mask_dilate_px": int(os.environ.get("DIFFUSIONBEAR_IDEOGRAM46_REFERENCE_LATENT_ANCHOR_MASK_DILATE_PX", "0") or 0),
                "reference_latent_anchor_edit_start": os.environ.get("DIFFUSIONBEAR_IDEOGRAM46_REFERENCE_LATENT_ANCHOR_EDIT_START", ""),
                "reference_latent_anchor_edit_end": os.environ.get("DIFFUSIONBEAR_IDEOGRAM46_REFERENCE_LATENT_ANCHOR_EDIT_END", ""),
                "reference_latent_anchor_edit_cutoff": os.environ.get("DIFFUSIONBEAR_IDEOGRAM46_REFERENCE_LATENT_ANCHOR_EDIT_CUTOFF", ""),
                "reference_prompt_trim": os.environ.get("DIFFUSIONBEAR_IDEOGRAM46_REFERENCE_PROMPT_TRIM", "0"),
                "reference_erase_mode": os.environ.get("DIFFUSIONBEAR_IDEOGRAM46_REFERENCE_ERASE_MODE", ""),
                "reference_erase_tint": os.environ.get("DIFFUSIONBEAR_IDEOGRAM46_REFERENCE_ERASE_TINT", ""),
                "reference_erase_mask": os.path.basename(os.environ.get("DIFFUSIONBEAR_IDEOGRAM46_REFERENCE_ERASE_MASK", "")),
                "reference_erase_tone": os.environ.get("DIFFUSIONBEAR_IDEOGRAM46_REFERENCE_ERASE_TONE", "structure"),
                "reference_erase_keep_original": os.environ.get("DIFFUSIONBEAR_IDEOGRAM46_REFERENCE_ERASE_KEEP_ORIGINAL", "0"),
                "reference_erase_blur": float(os.environ.get("DIFFUSIONBEAR_IDEOGRAM46_REFERENCE_ERASE_BLUR", "1.0") or 1.0),
                "reference_erase_tone_floor": float(os.environ.get("DIFFUSIONBEAR_IDEOGRAM46_REFERENCE_ERASE_TONE_FLOOR", "0.55") or 0.55),
                "reference_erase_tone_range": float(os.environ.get("DIFFUSIONBEAR_IDEOGRAM46_REFERENCE_ERASE_TONE_RANGE", "0.65") or 0.65),
                "reference_erase_edge_blend": os.environ.get("DIFFUSIONBEAR_IDEOGRAM46_REFERENCE_ERASE_EDGE_BLEND", "1"),
                "reference_erase_soft_edge_radius": float(os.environ.get("DIFFUSIONBEAR_IDEOGRAM46_REFERENCE_ERASE_SOFT_EDGE_RADIUS", "0") or 0),
                "reference_erase_soft_edge_boundary_lift": float(os.environ.get("DIFFUSIONBEAR_IDEOGRAM46_REFERENCE_ERASE_SOFT_EDGE_BOUNDARY_LIFT", "0") or 0),
                "reference_erase_darkline_close_px": int(float(os.environ.get("DIFFUSIONBEAR_IDEOGRAM46_REFERENCE_ERASE_DARKLINE_CLOSE_PX", "0") or 0)),
                "reference_edge_cleanup": os.environ.get("DIFFUSIONBEAR_IDEOGRAM46_REFERENCE_EDGE_CLEANUP", "0"),
                "reference_edge_cleanup_strength": float(os.environ.get("DIFFUSIONBEAR_IDEOGRAM46_REFERENCE_EDGE_CLEANUP_STRENGTH", "1.0") or 1.0),
                "reference_composite_mask": os.path.basename(os.environ.get("DIFFUSIONBEAR_IDEOGRAM46_REFERENCE_COMPOSITE_MASK", "")),
                "reference_composite_feather": float(os.environ.get("DIFFUSIONBEAR_IDEOGRAM46_REFERENCE_COMPOSITE_FEATHER", "0") or 0),
            }
        if bounding_boxes is not None:
            meta["bounding_boxes"] = bounding_boxes
        if spatial_boxes is not None:
            meta["spatial_boxes"] = spatial_boxes
        # Strength is meaningful only for strength-based single-ref conditioning
        # (Z-Image / Krea2). FLUX.2 in-context edit ignores strength entirely.
        if ref_paths and variant == "standard":
            meta["reference_strength"] = round(float(image_strength if image_strength is not None else 0.6), 3)
        if effective_controlnet_path:
            meta["controlnet_image"] = Path(effective_controlnet_path).name
            meta["controlnet_strength"] = round(
                float(effective_controlnet_strength if effective_controlnet_strength is not None else 1.0), 3
            )
        if minfo.get("civitai_version_id"):
            meta["modelVersionId"] = minfo["civitai_version_id"]
        if minfo.get("civitai_model_id"):
            meta["modelId"] = minfo["civitai_model_id"]
        if minfo.get("civitai_model_name"):
            meta["model_label"] = minfo["civitai_model_name"]
        if minfo.get("civitai_version_name"):
            meta["modelVersionName"] = minfo["civitai_version_name"]

        save_image_with_metadata(
            image=out.image,
            dest_path=image_path,
            meta=meta,
            output_format=fmt,
            stealth=stealth,
        )
        atomic_write_json(GENERATED_DIR / f"{image_id}.json", meta)
        gc.collect()
        return meta


_sdxl_daemon = None
_sdxl_watchdog = None
_sdxl_idle_since = None
_sdxl_reader_messages = None
_sdxl_reader_done = None
_sdxl_reader_thread = None
_sdxl_stderr_thread = None
_sdxl_stderr_done = None
# Ceiling applied to guidance-distilled models by _effective_steps. The slowest
# distilled model in the registry runs 6 steps, so this is generous.
_DISTILLED_MAX_STEPS = 12
_FLUX3_MAX_STEPS = 24

# Hard ceiling for qwen-image-2.1 / qwen-image-2.1-turbo, by owner decision (2026-09-28): 40 steps is
# never worth running on a 16GB M1. Its own measured medians are 790.8s at
# 512x768 / 25 steps and 910s at 512x768 / 40 steps, so the extra 15 steps buy
# almost nothing for ~15% more time. Refused loudly rather than silently
# clamped, so a saved model_defaults of 40 cannot quietly keep costing that.
_QWEN_MAX_STEPS = 25


def _qwen_turbo_min_steps(width, height) -> int:
    """Turbo's distilled schedule needs more steps once the grid grows.

    Measured on the 16 GB M1 with the Sawfwair mixed-4bit pack, same prompt and
    seed 42: 768x768 / 8 steps is clean; 1024x1024 / 8 steps leaves a faded
    duplicate apple; 1024x1024 / 10 and 12 steps are clean. Keep 8 through
    768², require 10 above it.
    """
    return 10 if int(width) * int(height) > 768 * 768 else 8


SDXL_IDLE_KILL_S = 1800


def _arm_sdxl_watchdog():
    global _sdxl_watchdog, _sdxl_idle_since
    idle_s = _sdxl_idle_kill_s()
    proc = _sdxl_daemon
    if idle_s <= 0 or proc is None or proc.poll() is not None:
        _cancel_sdxl_watchdog()
        return
    if _sdxl_watchdog is not None:
        _sdxl_watchdog.cancel()
    _sdxl_idle_since = time.time()
    timer_ref = [None]

    def _kill():
        global _sdxl_daemon, _sdxl_watchdog, _current_sdxl_model, _sdxl_idle_since
        with _lock:
            if _sdxl_watchdog is not timer_ref[0] or _sdxl_daemon is not proc:
                return
            if proc.poll() is None:
                _terminate_process(proc)
                _remove_sdxl_pid(proc.pid)
                print("[sdxl] watchdog: idle daemon terminated", flush=True)
            _remove_sdxl_pid(proc.pid)
            if _sdxl_daemon is proc:
                _sdxl_daemon = None
                _current_sdxl_model = None
            if _sdxl_watchdog is timer_ref[0]:
                _sdxl_watchdog = None
                _sdxl_idle_since = None

    timer = threading.Timer(idle_s, _kill)
    timer.daemon = True
    timer_ref[0] = timer
    _sdxl_watchdog = timer
    timer.start()


def _cancel_sdxl_watchdog():
    global _sdxl_watchdog, _sdxl_idle_since
    if _sdxl_watchdog is not None:
        _sdxl_watchdog.cancel()
        _sdxl_watchdog = None
    _sdxl_idle_since = None


_mflux_watchdog = None
_mflux_idle_since = None
MFLUX_IDLE_KILL_S = 300

# The Qwen daemon holds ~10.5GB resident, so it follows the same 5-minute idle
# release policy as the SDXL daemon. 0 = keep it warm indefinitely.
QWEN_IDLE_KILL_S = 300


def _mflux_idle_kill_s() -> int:
    """Effective mflux idle-kill seconds: persisted setting > built-in 300. 0 = never release."""
    v = app_settings.get_setting("idle_kill_s_mflux")
    if v is None:
        return MFLUX_IDLE_KILL_S
    return max(0, int(v))


def _qwen_idle_kill_s() -> int:
    """Effective Qwen idle-kill seconds: persisted setting > built-in 300. 0 = never release."""
    v = app_settings.get_setting("idle_kill_s_qwen")
    if v is None:
        return QWEN_IDLE_KILL_S
    return max(0, int(v))


def _qwen_process_is_healthy() -> bool:
    """A live daemon is reusable only if it is still running and its readers are up."""
    proc = _qwen_process
    if proc is None or proc.stdin is None:
        return False
    try:
        if proc.poll() is not None:
            return False
    except Exception:
        return False
    return _qwen_reader_messages is not None and not _qwen_reader_done.is_set()


def _arm_qwen_watchdog():
    global _qwen_watchdog, _qwen_idle_since
    idle_s = _qwen_idle_kill_s()
    proc = _qwen_process
    if idle_s <= 0 or proc is None or proc.poll() is not None:
        _cancel_qwen_watchdog()
        return
    if _qwen_watchdog is not None:
        _qwen_watchdog.cancel()
    _qwen_idle_since = time.time()
    timer_ref = [None]

    def _kill():
        global _qwen_watchdog, _qwen_idle_since
        with _lock:
            if _qwen_watchdog is not timer_ref[0] or _qwen_process is not proc:
                return
            _kill_qwen_process()
            print("[qwen] watchdog: idle daemon terminated", flush=True)
            if _qwen_watchdog is timer_ref[0]:
                _qwen_watchdog = None
                _qwen_idle_since = None

    timer = threading.Timer(idle_s, _kill)
    timer.daemon = True
    timer_ref[0] = timer
    _qwen_watchdog = timer
    timer.start()


def _cancel_qwen_watchdog():
    global _qwen_watchdog, _qwen_idle_since
    if _qwen_watchdog is not None:
        _qwen_watchdog.cancel()
        _qwen_watchdog = None
    _qwen_idle_since = None


def _moss_idle_kill_s() -> int:
    """Effective MOSS idle-kill seconds: persisted setting > built-in 300. 0 = never release."""
    v = app_settings.get_setting("idle_kill_s_moss")
    if v is None:
        return MOSS_IDLE_KILL_S
    return max(0, int(v))


def _moss_process_is_healthy() -> bool:
    proc = _moss_process
    if proc is None or proc.stdin is None:
        return False
    try:
        if proc.poll() is not None:
            return False
    except Exception:
        return False
    return _moss_reader_messages is not None and not _moss_reader_done.is_set()


def _arm_moss_watchdog():
    global _moss_watchdog, _moss_idle_since
    idle_s = _moss_idle_kill_s()
    proc = _moss_process
    if idle_s <= 0 or proc is None or proc.poll() is not None:
        _cancel_moss_watchdog()
        return
    if _moss_watchdog is not None:
        _moss_watchdog.cancel()
    _moss_idle_since = time.time()
    timer_ref = [None]

    def _kill():
        global _moss_watchdog, _moss_idle_since
        with _lock:
            if _moss_watchdog is not timer_ref[0] or _moss_process is not proc:
                return
            _kill_moss_process()
            print("[moss] watchdog: idle daemon terminated", flush=True)
            if _moss_watchdog is timer_ref[0]:
                _moss_watchdog = None
                _moss_idle_since = None

    timer = threading.Timer(idle_s, _kill)
    timer.daemon = True
    timer_ref[0] = timer
    _moss_watchdog = timer
    timer.start()


def _cancel_moss_watchdog():
    global _moss_watchdog, _moss_idle_since
    if _moss_watchdog is not None:
        _moss_watchdog.cancel()
        _moss_watchdog = None
    _moss_idle_since = None


def _sdxl_idle_kill_s() -> int:
    """Effective SDXL idle-kill seconds: persisted setting > built-in 300. 0 = never release."""
    v = app_settings.get_setting("idle_kill_s_sdxl")
    if v is None:
        return SDXL_IDLE_KILL_S
    return max(0, int(v))


def _arm_mflux_watchdog():
    global _mflux_watchdog, _mflux_idle_since
    idle_s = _mflux_idle_kill_s()
    pipe_ref = _pipeline
    if idle_s <= 0 or pipe_ref is None:
        _cancel_mflux_watchdog()
        return
    if _mflux_watchdog is not None:
        _mflux_watchdog.cancel()
    _mflux_idle_since = time.time()
    timer_ref = [None]

    def _release():
        global _mflux_watchdog, _mflux_idle_since
        with _lock:
            if _mflux_watchdog is not timer_ref[0] or _pipeline is not pipe_ref:
                return
            _drop_mflux_pipeline()
            print("[mflux] watchdog: idle pipeline released", flush=True)
            if _mflux_watchdog is timer_ref[0]:
                _mflux_watchdog = None
                _mflux_idle_since = None

    timer = threading.Timer(idle_s, _release)
    timer.daemon = True
    timer_ref[0] = timer
    _mflux_watchdog = timer
    timer.start()


def _cancel_mflux_watchdog():
    global _mflux_watchdog, _mflux_idle_since
    if _mflux_watchdog is not None:
        _mflux_watchdog.cancel()
        _mflux_watchdog = None
    _mflux_idle_since = None


def rearm_engine_watchdogs():
    if not _lock.acquire(blocking=False):
        return
    try:
        _cancel_mflux_watchdog()
        _cancel_sdxl_watchdog()
        _cancel_qwen_watchdog()
        _cancel_moss_watchdog()
        _cancel_fibo_watchdog()
        if _pipeline is not None and _mflux_idle_kill_s() > 0:
            _arm_mflux_watchdog()
        if _sdxl_daemon is not None and _sdxl_daemon.poll() is None and _sdxl_idle_kill_s() > 0:
            _arm_sdxl_watchdog()
        if _qwen_process is not None and _qwen_process.poll() is None and _qwen_idle_kill_s() > 0:
            _arm_qwen_watchdog()
        if _moss_process is not None and _moss_process.poll() is None and _moss_idle_kill_s() > 0:
            _arm_moss_watchdog()
        if _fibo_daemon is not None and _fibo_daemon.poll() is None and _fibo_idle_kill_s() > 0:
            _arm_fibo_watchdog()
    finally:
        _lock.release()
    gc.collect()
    try:
        import mlx.core as mx
        mx.clear_cache()
    except Exception:
        pass


def _krea_vae_tile_size() -> int:
    """VAE decode tile size in px; 0 disables tiled decoding."""
    v = app_settings.get_setting("krea_vae_tile_size")
    if v is None:
        v = os.environ.get("MLX_KREA_VAE_TILE_SIZE", "256")
    try:
        return max(0, int(v))
    except (TypeError, ValueError):
        return 256


def _apply_vae_tiling(pipe, default_size: int = 512, model_label: str = "model") -> None:
    return mflux_adapter.apply_vae_tiling(pipe, default_size, model_label)


def _apply_krea_vae_tiling(pipe) -> None:
    size = _krea_vae_tile_size()
    if size <= 0:
        return
    _apply_vae_tiling(pipe, default_size=size, model_label="krea2")



_STAGED_PHASE_TO_UI = {
    "loading_text_encoder": "loading_model",
    "loading_transformer": "loading_model",
    "encoding_references": "loading_model",
    "evicting_text_encoder": "loading_model",
    "evicting_transformer": "saving",
    "loading_vae": "saving",
    "evicting_vae": "saving",
}


def _vae_decoder_compilable(pipe) -> bool:
    """mx.compile replaces vae.decoder with a function; mflux's block decoder
    (any decode_mode other than legacy) reads decoder submodules directly."""
    vae = getattr(pipe, "vae", None)
    if vae is None or not hasattr(vae, "decoder"):
        return False
    return getattr(vae, "decode_mode", "legacy") == "legacy"


def _mlx_memory_snapshot() -> dict:
    try:
        from staged_mflux import _stage_memory

        return _stage_memory()
    except Exception:
        return {}


@functools.lru_cache(maxsize=1)
def _hardware_summary() -> str:
    """Return a cached chip/memory summary string without spawning subprocesses."""
    info = hardware_limits._device_info()
    profile = hardware_limits.memory_profile()
    device_name = str(info.get("device_name") or "").strip()
    total_gb = profile.get("total_gb")
    if device_name and total_gb:
        return f"{device_name} ({total_gb:g} GB)"
    if device_name:
        return device_name
    if total_gb:
        return f"{total_gb:g} GB"
    return "unknown"


def _resolve_mflux_vae_mode(pipe=None, *, width: int = 0, height: int = 0, staged: bool = False) -> str:
    """Infer the active VAE decode mode ('tiled', 'strips', or 'untiled')."""
    if pipe is not None:
        vae = getattr(pipe, "vae", None)
        decode_mode = str(getattr(vae, "decode_mode", "") or "").lower()
        if "low_memory" in decode_mode or "strip" in decode_mode:
            return "strips"
        if getattr(pipe, "tiling_config", None) is not None:
            return "tiled"
        return "untiled"
    if staged:
        return "tiled" if (width * height > 512 * 768) else "untiled"
    return "untiled"


def _resolve_mflux_compile_state(model_id: str) -> str:
    """Return 'eager' when compilation is disabled for this process/model, else 'compiled'."""
    if os.environ.get("MLX_DISABLE_COMPILE") or _mono_compile_disabled(model_id):
        return "eager"
    return "compiled"


def _ideogram46_scheduler_mode() -> str:
    mode = os.environ.get("DIFFUSIONBEAR_IDEOGRAM46_SCHEDULER_MODE", "official46-logit").strip().lower()
    if mode in ("official46-logit", "official-logit", "v46-logit", "v46-turbo-logit"):
        return "official46-logit"
    if mode in ("official-inverted-linear", "official-inverted", "inverted-linear", "inverted"):
        return "official-inverted-linear"
    if mode in ("official", "flowmatch", "flow_match", "direct-sigma"):
        return "official"
    if mode in ("legacy", "logitnormal", "logit_normal"):
        return "legacy"
    return mode


def _ideogram46_reference_mrope_mode() -> str:
    return os.environ.get("DIFFUSIONBEAR_IDEOGRAM46_REFERENCE_MROPE_MODE", "qwen")


def _ideogram46_reference_timestep_mode() -> str:
    mode = os.environ.get("DIFFUSIONBEAR_IDEOGRAM46_REFERENCE_TIMESTEP_MODE", "").strip().lower()
    if not mode:
        legacy_clean = os.environ.get("DIFFUSIONBEAR_IDEOGRAM46_REFERENCE_CLEAN_TIMESTEP", "").lower() in ("1", "true", "yes", "on")
        return "sigma1" if legacy_clean else "sigma0"
    if mode in ("0", "clean", "sigma0"):
        return "sigma0"
    if mode in ("1", "sigma1"):
        return "sigma1"
    if mode in ("scalar", "current"):
        return "scalar"
    return mode


def _metrology_fields(
    *,
    compute_precision: str | None = None,
    vae_mode: str = "untiled",
    compile_state: str = "unknown",
) -> dict:
    """Build lightweight metrology metadata for generated image sidecars."""
    precision = str(compute_precision or "").strip() or "default"
    if vae_mode not in ("tiled", "strips", "untiled"):
        vae_mode = "untiled"
    if compile_state not in ("compiled", "eager", "unknown"):
        compile_state = "unknown"
    return {
        "hardware": _hardware_summary(),
        "compute_precision": precision,
        "vae_mode": vae_mode,
        "compile_state": compile_state,
    }


def _generate_staged_mflux(
    *, model, prompt, width, height, steps, guidance, seed, quantization,
    actual_loras, negative_prompt, sampler, sampler_label, scheduler_id,
    output_format, stealth, fast_vae, ref_paths, minfo, image_strength=None,
    use_kv_cache=True, compute_precision=None, phase_cb=None, progress_cb=None, cancel_event=None,
    magic_prompt_info=None, mask_path=None, mossfet_vae=False,
    ideogram46_auto_size: bool = False,
):
    """Run one txt2img generation through staged_mflux and write the sidecar."""
    from staged_mflux import arm_staged_transformer_watchdog, generate_staged, to_generated_image

    model_path = resolve_local_model_path(model)
    if model_path is None:
        raise RuntimeError(f"{minfo.get('label', model)} is not available as a local directory")

    def _cancel_check():
        if (cancel_event is not None and cancel_event.is_set()) or _cancel_event.is_set():
            raise GenerationCancelled()

    def _staged_phase_cb(phase, detail=""):
        if phase_cb is None:
            return
        ui_phase = _STAGED_PHASE_TO_UI.get(phase, phase)
        phase_cb(ui_phase, detail)

    if phase_cb is not None:
        phase_cb("loading_model", "3-stage load: text encoder -> DiT -> VAE")
    prev_wired = None
    limit = _krea_wired_limit_bytes() if minfo.get("id") == "krea2-turbo" else _wired_limit_bytes()
    if limit > 0:
        try:
            set_limit = getattr(mx, "set_wired_limit", None) or mx.metal.set_wired_limit
            prev_wired = set_limit(limit)
        except Exception:
            prev_wired = None
    try:
        import mossfet_vae as _mossfet_vae_mod

        effective_mossfet_vae = _mossfet_vae_mod.should_use_mossfet_vae(
            bool(mossfet_vae) and bool(minfo.get("supports_mossfet_vae")),
            has_refs=bool(ref_paths),
        )
        staged_model_id = minfo["id"] if minfo["id"] in MODELS else (_custom_canonical_id(minfo) or minfo["id"])
        result = generate_staged(
            model_id=staged_model_id,
            model_path=model_path,
            prompt=prompt,
            width=width,
            height=height,
            steps=steps,
            guidance=guidance,
            seed=seed,
            quantization=quantization,
            loras=actual_loras,
            negative_prompt=negative_prompt,
            sampler=sampler,
            ref_paths=ref_paths,
            image_strength=image_strength,
            use_kv_cache=use_kv_cache,
            fast_vae=fast_vae,
            mossfet_vae=effective_mossfet_vae,
            compute_precision=compute_precision,
            liteca_enabled=_effective_liteca_enabled(),
            reference_edit_mask_path=mask_path,
            reference_auto_size=bool(ideogram46_auto_size),
            phase_cb=_staged_phase_cb,
            progress_cb=progress_cb,
            cancel_check=_cancel_check,
        )
    finally:
        if prev_wired is not None:
            try:
                set_limit = getattr(mx, "set_wired_limit", None) or mx.metal.set_wired_limit
                set_limit(prev_wired)
            except Exception:
                pass
        try:
            arm_staged_transformer_watchdog(_mflux_idle_kill_s())
        except Exception:
            pass
    out = to_generated_image(result)
    elapsed = round(float(out.inference_time), 2)
    load_time = round(float(out.load_time), 2)
    image_id = uuid.uuid4().hex
    output_width = int(getattr(out.image, "width", width) or width)
    output_height = int(getattr(out.image, "height", height) or height)
    fmt = "jpeg" if str(output_format).lower() in ("jpeg", "jpg") else "png"
    image_path = GENERATED_DIR / f"{image_id}.{fmt}"
    meta = {
        "id": image_id,
        "prompt": prompt,
        "negative_prompt": negative_prompt or "",
        "sampler": sampler_label,
        "width": output_width,
        "height": output_height,
        "steps": steps,
        "guidance": guidance,
        "seed": seed,
        "quantization": _effective_bits(getattr(out, "quantization", None), quantization),
        "loras": actual_loras,
        "generation_time": elapsed,
        "load_time": load_time,
        "created_at": time.time(),
        "software": "DiffusionBear",
        "generator": "DiffusionBear",
        "artist": app_settings.metadata_artist(),
        "tags": [],
        "file": image_path.name,
        "model": _sidecar_model_value(minfo, model),
        "reference_images": [Path(p).name for p in ref_paths],
        "stealth": stealth,
        "format": fmt,
        "fast_vae": bool(fast_vae) and bool(minfo.get("supports_fast_vae")),
        "mossfet_vae": effective_mossfet_vae and not (bool(fast_vae) and bool(minfo.get("supports_fast_vae"))),
        "memory_policy": engine_memory.policy_label("mflux", width, height) + (" / 4-stage" if ref_paths else " / 3-stage"),
        "memory_stages": dict(result.stage_times),
        "memory_peaks": dict(result.stage_memory),
        "magic_prompt": bool(magic_prompt_info),
        "magic_prompt_changed": bool((magic_prompt_info or {}).get("changed_prompt")),
        "original_prompt": (magic_prompt_info or {}).get("original_prompt"),
        "magic_prompt_mode": (magic_prompt_info or {}).get("mode"),
        **_metrology_fields(
            compute_precision=getattr(result, "compute_precision", None) or _resolve_compute_precision(compute_precision)[1],
            vae_mode=_resolve_mflux_vae_mode(width=width, height=height, staged=True),
            compile_state=_resolve_mflux_compile_state(model),
        ),
    }
    if scheduler_id is not None:
        meta["scheduler"] = scheduler_id
    if (staged_model_id == "ideogram-4.6-dev-fp8" or "ideogram-4.6" in str(model)) and ref_paths:
        env_composite_mask = os.environ.get("DIFFUSIONBEAR_IDEOGRAM46_REFERENCE_COMPOSITE_MASK", "")
        user_mask = bool(mask_path)
        composite_mask_name = (
            f"{image_id}_mask.png" if user_mask else
            Path(env_composite_mask).name if env_composite_mask else ""
        )
        meta["ideogram46_reference_experiment"] = {
            "patch_order": os.environ.get("DIFFUSIONBEAR_IDEOGRAM46_REFERENCE_PATCH_ORDER", "rowmajor"),
            "mrope_mode": _ideogram46_reference_mrope_mode(),
            "scheduler_mode": _ideogram46_scheduler_mode(),
            "auto_size": bool(ideogram46_auto_size),
            "reference_timestep_mode": _ideogram46_reference_timestep_mode(),
            "reference_composite_mask": composite_mask_name,
            "reference_composite_mask_convention": (
                "white_regenerates_black_preserves" if user_mask else
                "white_preserves_black_regenerates" if env_composite_mask else ""
            ),
            "reference_composite_feather": float(
                os.environ.get(
                    "DIFFUSIONBEAR_IDEOGRAM46_REFERENCE_COMPOSITE_FEATHER",
                    "0",
                ) or 0
            ),
            "mask_as_reference": bool(
                user_mask
                and os.environ.get("DIFFUSIONBEAR_IDEOGRAM46_MASK_AS_REFERENCE", "0").lower() not in ("0", "false", "no", "off")
            ),
            "mask_reference_convention": "black_regenerates_white_preserves" if user_mask else "",
            "mask_reference_order": "appended_after_user_references" if user_mask else "",
            "reference_input_count_actual": int(getattr(out, "reference_input_count", 0) or 0),
            "reference_token_count_actual": int(getattr(out, "reference_token_count", 0) or 0),
            "reference_erase_mode": os.environ.get("DIFFUSIONBEAR_IDEOGRAM46_REFERENCE_ERASE_MODE", "") if user_mask else "",
            "reference_erase_tint": os.environ.get("DIFFUSIONBEAR_IDEOGRAM46_REFERENCE_ERASE_TINT", "") if user_mask else "",
            "reference_erase_mask": os.path.basename(os.environ.get("DIFFUSIONBEAR_IDEOGRAM46_REFERENCE_ERASE_MASK", "")) if user_mask else "",
            "reference_erase_tone": os.environ.get("DIFFUSIONBEAR_IDEOGRAM46_REFERENCE_ERASE_TONE", "structure") if user_mask else "",
            "reference_erase_keep_original": os.environ.get("DIFFUSIONBEAR_IDEOGRAM46_REFERENCE_ERASE_KEEP_ORIGINAL", "0") if user_mask else "",
            "reference_erase_blur": float(os.environ.get("DIFFUSIONBEAR_IDEOGRAM46_REFERENCE_ERASE_BLUR", "1.0") or 1.0) if user_mask else 0.0,
            "reference_erase_tone_floor": float(os.environ.get("DIFFUSIONBEAR_IDEOGRAM46_REFERENCE_ERASE_TONE_FLOOR", "0.55") or 0.55) if user_mask else 0.0,
            "reference_erase_tone_range": float(os.environ.get("DIFFUSIONBEAR_IDEOGRAM46_REFERENCE_ERASE_TONE_RANGE", "0.65") or 0.65) if user_mask else 0.0,
            "reference_prompt_trim": os.environ.get("DIFFUSIONBEAR_IDEOGRAM46_REFERENCE_PROMPT_TRIM", "0"),
            "reference_init_strength": float(os.environ.get("DIFFUSIONBEAR_IDEOGRAM46_REFERENCE_INIT_STRENGTH", "") or (image_strength or 0)),
            "reference_init_schedule": os.environ.get("DIFFUSIONBEAR_IDEOGRAM46_REFERENCE_INIT_SCHEDULE", "rescaled"),
            "reference_init_source": os.environ.get("DIFFUSIONBEAR_IDEOGRAM46_REFERENCE_INIT_SOURCE", "erased"),
            "reference_embed_scale": float(os.environ.get("DIFFUSIONBEAR_IDEOGRAM46_REFERENCE_EMBED_SCALE", "1.0") or 1.0),
            "reference_embed_scale_start": os.environ.get("DIFFUSIONBEAR_IDEOGRAM46_REFERENCE_EMBED_SCALE_START", ""),
            "reference_embed_scale_end": os.environ.get("DIFFUSIONBEAR_IDEOGRAM46_REFERENCE_EMBED_SCALE_END", ""),
            "reference_embed_scale_cutoff": os.environ.get("DIFFUSIONBEAR_IDEOGRAM46_REFERENCE_EMBED_SCALE_CUTOFF", ""),
            "reference_latent_anchor_outside": os.environ.get("DIFFUSIONBEAR_IDEOGRAM46_REFERENCE_LATENT_ANCHOR_OUTSIDE", "1" if user_mask else "0"),
            "reference_latent_anchor_mask": os.path.basename(os.environ.get("DIFFUSIONBEAR_IDEOGRAM46_REFERENCE_LATENT_ANCHOR_MASK", "")),
            "reference_latent_anchor_mask_ceil": os.environ.get("DIFFUSIONBEAR_IDEOGRAM46_REFERENCE_LATENT_ANCHOR_MASK_CEIL", "1"),
            "reference_latent_anchor_mask_dilate_px": int(os.environ.get("DIFFUSIONBEAR_IDEOGRAM46_REFERENCE_LATENT_ANCHOR_MASK_DILATE_PX", "0") or 0),
            "reference_latent_anchor_edit_start": os.environ.get("DIFFUSIONBEAR_IDEOGRAM46_REFERENCE_LATENT_ANCHOR_EDIT_START", ""),
            "reference_latent_anchor_edit_end": os.environ.get("DIFFUSIONBEAR_IDEOGRAM46_REFERENCE_LATENT_ANCHOR_EDIT_END", ""),
            "reference_latent_anchor_edit_cutoff": os.environ.get("DIFFUSIONBEAR_IDEOGRAM46_REFERENCE_LATENT_ANCHOR_EDIT_CUTOFF", ""),
        }
    if minfo.get("civitai_version_id"):
        meta["modelVersionId"] = minfo["civitai_version_id"]
    if minfo.get("civitai_model_id"):
        meta["modelId"] = minfo["civitai_model_id"]
    if minfo.get("civitai_model_name"):
        meta["model_label"] = minfo["civitai_model_name"]
    if minfo.get("civitai_version_name"):
        meta["modelVersionName"] = minfo["civitai_version_name"]
    save_image_with_metadata(
        image=out.image,
        dest_path=image_path,
        meta=meta,
        output_format=fmt,
        stealth=stealth,
    )
    atomic_write_json(GENERATED_DIR / f"{image_id}.json", meta)
    del out, result
    gc.collect()
    return meta


def _effective_bits(stored, requested):
    """The bit width the weights actually run at, else the requested level."""
    if isinstance(stored, int) and not isinstance(stored, bool) and stored > 0:
        return stored
    return requested


_LORA_MIN_RESOLVED_FRACTION = 0.5


def _lora_family_label(family: str | None) -> str:
    if not family:
        return "unknown-family"
    import model_families

    record = model_families.FAMILIES.get(str(family).lower())
    return record.label if record else str(family)


def _inspect_lora_family(path: str | Path):
    """Header-only safetensors family verdict, or None when the file cannot be inspected."""
    import state

    try:
        resolved = state._inspect_safetensors_resolved(Path(path))
    except Exception:
        resolved = None
    return resolved


def _check_lora_families(model_id: str, loras: list[dict], minfo: dict | None = None) -> list[str]:
    """Refuse adapters whose declared/detected family cannot serve the active model.

    This is intentionally cheaper and stricter than layer matching: a FLUX.1 adapter
    can share enough module names with FLUX.2 to look partially applicable while its
    deltas are semantically inert. Unknown layouts are warned about, not rejected,
    because some valid trainers write no useful metadata and ambiguous key layouts.
    """
    import model_families

    minfo = minfo or get_model_info(model_id) or {}
    resolved_model = model_families.resolve_model(model_id, minfo)
    if resolved_model is None or resolved_model.unsupported:
        return []
    model_family = resolved_model.family
    if not model_families.is_lora_supported(model_family):
        return []

    warnings: list[str] = []
    required_label = _lora_family_label(model_family)
    model_label = str(minfo.get("label") or model_id)
    for item in loras or []:
        path = str(item.get("path") or "")
        if not path:
            continue
        name = str(item.get("name") or Path(path).name)
        resolved = _inspect_lora_family(path)
        detected_family = None
        filename_family = None
        unsupported_family = None
        if resolved is not None:
            if resolved.unsupported and resolved.evidence in ("layout", "metadata"):
                unsupported_family = resolved.family
            elif resolved.evidence in ("layout", "metadata"):
                detected_family = resolved.family
            elif resolved.evidence == "filename":
                filename_family = resolved.family
        declared_family = model_families.canonical(item.get("base_model"))
        family = detected_family or declared_family
        if unsupported_family:
            raise ValueError(
                f"{name} is a {_lora_family_label(unsupported_family)} LoRA, an architecture DiffusionBear cannot load. "
                "Remove it or convert a supported adapter."
            )
        if not family:
            hint = f" (filename suggests {_lora_family_label(filename_family)})" if filename_family else ""
            message = f"{name}: LoRA architecture could not be verified{hint}; verify that it is a {required_label} LoRA"
            print(f"[lora] {message}", flush=True)
            warnings.append(message)
            continue
        if family != model_family:
            evidence = "detected from its safetensors layout/metadata" if detected_family else "registered as"
            raise ValueError(
                f"{name} is {evidence} a {_lora_family_label(family)} LoRA, but {model_label} requires "
                f"{required_label} LoRAs. Remove it or switch models."
            )
    return warnings


def _check_lora_layouts(model_id: str, loras: list[dict]) -> list[str]:
    """Refuse adapters whose layers mostly miss this model; report partial ones.

    mflux applies whatever matches and only prints the unmatched keys, so a LoRA
    trained for a sibling base silently half-applied. Unknown verdicts (weights
    not downloaded, unreadable file) are left to the loader.
    """
    import lora_compat

    warnings: list[str] = []
    for item in loras or []:
        try:
            verdict = lora_compat.check(item["path"], model_id)
        except Exception:
            continue
        if verdict.get("compatible") is not False:
            continue
        if verdict.get("reason") not in ("architecture_mismatch", "size_mismatch", "no_recognised_keys", "dimension_mismatch"):
            continue
        resolved = int(verdict.get("resolved_layers") or 0)
        total = int(verdict.get("total_layers") or 0)
        name = Path(str(item["path"])).name
        if verdict.get("reason") == "dimension_mismatch":
            raise ValueError(f"{name}: {verdict.get('message') or 'LoRA tensor dimensions do not match this model'}")
        if total and resolved / total >= _LORA_MIN_RESOLVED_FRACTION:
            message = f"{name}: only {resolved}/{total} layers match {model_id}; the others are ignored"
            print(f"[lora] {message}", flush=True)
            warnings.append(message)
            continue
        raise ValueError(f"{name}: {verdict.get('message') or 'LoRA does not match this model'}")
    return warnings


def _mono_compile_disabled(model_id: str) -> bool:
    """Run the warm FLUX.2 denoise eagerly on machines under the keep-alive line.

    mflux compiles the predict closure after two warm-up steps; the traced graph
    keeps the transformer weights as constants. Across pipeline reloads (LoRA
    toggle, model switch) MLX intermittently kept one stale copy alive: +1.3 to
    +2 GB active in 2 of 3 ten-reload runs, none with compilation off, for a
    ~1.5 % slower 1024px denoise. DIFFUSIONBEAR_MONO_COMPILE=1 keeps compiling.
    """
    flag = os.environ.get("DIFFUSIONBEAR_MONO_COMPILE")
    if flag in ("0", "1"):
        return flag == "0"
    if model_id not in ("flux2-klein-4b", "flux2-klein-9b"):
        return False
    return _unified_memory_gb() < KEEP_ALIVE_MIN_UNIFIED_GB


@contextlib.contextmanager
def _mono_compile_scope(model_id: str):
    if not _mono_compile_disabled(model_id) or os.environ.get("MLX_DISABLE_COMPILE"):
        yield
        return
    import mlx.core as mx

    mx.disable_compile()
    try:
        yield
    finally:
        mx.enable_compile()


def _loras_touch_text_encoder(loras) -> bool:
    """A reloaded encoder would come back without the LoRA deltas fused into it."""
    if not loras:
        return False
    from lora_compat import touches_text_encoder

    return any(touches_text_encoder(str(item["path"])) for item in loras)


def _mono_te_evict_enabled() -> bool:
    """Free the warm FLUX.2 text encoder after each encode on small Macs.

    The resident encoder is ~1.7 GB (4B) and only runs on a prompt-cache miss.
    Below 16 GB that residency is what pushes a warm pipeline into swap; at 16 GB
    and up keeping it saves a reload per new prompt, so it stays unless
    DIFFUSIONBEAR_MONO_TE_EVICT=1 asks otherwise (=0 disables it everywhere).
    """
    flag = os.environ.get("DIFFUSIONBEAR_MONO_TE_EVICT")
    if flag in ("0", "1"):
        return flag == "1"
    return _unified_memory_gb() < 16


def _resident_quant_bits(module) -> int | None:
    """Bit width of the quantized layers in ``module``, None when it runs unquantized."""
    import mlx.nn as nn

    for _, child in module.named_modules():
        if isinstance(child, (nn.QuantizedLinear, nn.QuantizedEmbedding)):
            return int(child.bits)
    return None


def _make_flux2_te_reloader(model_path: Path, bits: int | None):
    """Rebuild the encoder at the precision it was first loaded with.

    The initializer resolves precision from the whole checkpoint's metadata, so a
    pre-quantized transformer next to a bf16 encoder keeps the encoder in bf16;
    loading the encoder alone at the requested level would quantize it instead
    and make new prompt embeddings disagree with the cached ones.
    """
    def reload(pipe) -> None:
        from mflux.models.flux2.model.flux2_text_encoder.qwen3_text_encoder import Qwen3TextEncoder
        from mflux.models.flux2.weights.flux2_weight_definition import Flux2KleinWeightDefinition

        import staged_mflux

        overrides = getattr(getattr(pipe, "model_config", None), "text_encoder_overrides", None) or {}
        encoder = Qwen3TextEncoder(**overrides)
        staged_mflux._load_one(Flux2KleinWeightDefinition, "text_encoder", model_path, bits, encoder)
        pipe.text_encoder = encoder
        _install_flux_text_encoder_tail_trim(pipe)

    return reload


class _StagedCallbackError(Exception):
    """A UI callback raised inside the staged path: a caller bug, not a reason to
    reload the whole monolithic pipeline as a fallback."""

    def __init__(self, original: BaseException):
        super().__init__(str(original))
        self.original = original


def _guard_staged_callback(cb):
    if cb is None:
        return None

    def guarded(*args, **kwargs):
        try:
            return cb(*args, **kwargs)
        except GenerationCancelled:
            raise
        except Exception as exc:
            raise _StagedCallbackError(exc) from exc

    return guarded


def release_job_memory() -> None:
    """Hand freed Metal buffers back once a job has fully unwound.

    Inside an ``except`` block the traceback still pins the failed stage's
    arrays, so clearing there frees nothing; callers run this afterwards.
    """
    hardware_limits.release_metal_cache()


def _clear_staged_prompt_cache(keep_model_id: str | None = None) -> None:
    staged = sys.modules.get("staged_mflux")
    if staged is None:
        return
    try:
        staged.clear_staged_prompt_cache(keep_model_id)
        staged.clear_staged_transformer_cache(keep_model_id)
        if keep_model_id is None:
            staged.clear_reference_cache()
    except Exception:
        pass


def _drop_mflux_pipeline():
    global _pipeline, _current_pipeline_key, _current_pipeline_model, _prompt_cache
    _cancel_mflux_watchdog()
    dropped_model_id = (
        _prompt_cache_model_id(_pipeline) if _pipeline is not None else None
    )
    _pipeline = None
    _current_pipeline_key = None
    _current_pipeline_model = None
    _clear_prompt_cache(False, model_id=dropped_model_id)
    _clear_staged_prompt_cache()
    _clear_krea_te_cache()
    _taef_models.clear()
    try:
        from taesd_mlx import clear_taesd_cache
        clear_taesd_cache()
    except Exception:
        pass
    try:
        import moebius_engine
        moebius_engine.unload_model()
    except Exception:
        pass
    gc.collect()
    try:
        import mlx.core as mx
        mx.clear_cache()
    except Exception:
        pass


def _kill_sdxl_daemon():
    global _sdxl_daemon, _current_sdxl_model
    global _sdxl_reader_messages, _sdxl_reader_done, _sdxl_reader_thread
    global _sdxl_stderr_thread, _sdxl_stderr_done
    proc = _sdxl_daemon
    had_sdxl = proc is not None or _current_sdxl_model is not None
    _cancel_sdxl_watchdog()
    if proc is not None:
        _terminate_process(proc)
        _remove_sdxl_pid(proc.pid)
    _join_reader(_sdxl_stderr_thread)
    _join_reader(_sdxl_reader_thread)
    if _sdxl_daemon is proc:
        _sdxl_daemon = None
    _current_sdxl_model = None
    _sdxl_reader_messages = None
    _sdxl_reader_done = None
    _sdxl_reader_thread = None
    _sdxl_stderr_thread = None
    _sdxl_stderr_done = None
    if had_sdxl:
        try:
            import mlx.core as mx
            mx.clear_cache()
        except Exception:
            pass
        gc.collect()


_QWEN_PID_FILE = DATA_DIR / ".tmp" / "qwen_daemon.pid"


def _read_qwen_pid() -> int | None:
    return _read_daemon_pid(_QWEN_PID_FILE)


def _write_qwen_pid(pid: int):
    _write_daemon_pid(_QWEN_PID_FILE, pid)


def _remove_qwen_pid(pid: int | None = None):
    _remove_daemon_pid(_QWEN_PID_FILE, pid)


def _cleanup_stale_qwen_daemon() -> bool:
    """Reap a Qwen daemon left behind by a crashed parent."""
    return _cleanup_stale_daemon_pid(_QWEN_PID_FILE, "qwen_engine.py", kill_fn=os.kill, run_fn=subprocess.run)


_MOSS_PID_FILE = DATA_DIR / ".tmp" / "moss_daemon.pid"


def _read_moss_pid() -> int | None:
    return _read_daemon_pid(_MOSS_PID_FILE)


def _write_moss_pid(pid: int):
    _write_daemon_pid(_MOSS_PID_FILE, pid)


def _remove_moss_pid(pid: int | None = None):
    _remove_daemon_pid(_MOSS_PID_FILE, pid)


def _cleanup_stale_moss_daemon() -> bool:
    """Reap a MOSS daemon left behind by a crashed parent."""
    return _cleanup_stale_daemon_pid(_MOSS_PID_FILE, "moss_engine.py", kill_fn=os.kill, run_fn=subprocess.run)


_SDXL_PID_FILE = DATA_DIR / ".tmp" / "sdxl_daemon.pid"


def _read_sdxl_pid() -> int | None:
    return _read_daemon_pid(_SDXL_PID_FILE)


def _write_sdxl_pid(pid: int):
    _write_daemon_pid(_SDXL_PID_FILE, pid)


def _remove_sdxl_pid(pid: int | None = None):
    _remove_daemon_pid(_SDXL_PID_FILE, pid)


def _cleanup_stale_sdxl_daemon() -> bool:
    """Reap an SDXL daemon left behind by a crashed parent."""
    return _cleanup_stale_daemon_pid(_SDXL_PID_FILE, "mlx_sdxl_engine.py", kill_fn=os.kill, run_fn=subprocess.run)


_sdxl_stderr_tail = collections.deque(maxlen=100)
_MAX_SDXL_DIAGNOSTIC_CHARS = 8000


def _first_actionable_line(text):
    """Return the first non-traceback line from engine output."""
    for raw_line in str(text or "").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line == "Traceback (most recent call last):":
            continue
        if line.startswith("File ") and ", line " in raw_line:
            continue
        return _redact_local_paths(line)
    return ""


def _redact_local_paths(text):
    """Keep filenames useful without exposing local absolute paths."""
    cleaned = str(text or "")
    replacements = (
        (str(ASSET_DIR), "<asset-dir>"),
        (str(DATA_DIR), "<data-dir>"),
        (str(Path(__file__).resolve().parent), "<backend>"),
        (os.path.expanduser("~"), "~"),
    )
    for root, label in sorted(replacements, key=lambda item: len(item[0]), reverse=True):
        if root and root != "/" and root in cleaned:
            cleaned = cleaned.replace(root, label)
    return cleaned


def _format_sdxl_engine_failure(engine_error, stderr_tail, job_ref):
    """Split rich operator diagnostics from the narrow user-facing error."""
    first_line = _first_actionable_line(engine_error) or "SDXL engine failed"
    tail = str(stderr_tail or "").strip()
    if not tail:
        return first_line, ""
    user_message = f"{first_line} (engine diagnostics logged for generation {job_ref})"
    diagnostic = (
        f"[generator] SDXL generation {job_ref} failed: {first_line}\n"
        f"[generator] engine stderr:\n{tail[-_MAX_SDXL_DIAGNOSTIC_CHARS:]}"
    )
    return user_message, diagnostic


def _get_sdxl_daemon():
    global _sdxl_daemon, _sdxl_reader_messages, _sdxl_reader_done, _sdxl_reader_thread
    global _sdxl_stderr_thread, _sdxl_stderr_done
    if _sdxl_daemon is not None and _sdxl_daemon.poll() is None:
        return _sdxl_daemon
    if _sdxl_daemon is not None:
        _kill_sdxl_daemon()
    if not _cleanup_stale_sdxl_daemon():
        raise RuntimeError("could not verify the previous SDXL daemon")
    script = Path(__file__).parent / "mlx_sdxl_engine.py"
    repo_python = Path(__file__).resolve().parent.parent / "venv" / "bin" / "python"
    engine = str(repo_python) if repo_python.exists() else sys.executable
    _sdxl_stderr_tail.clear()
    proc = subprocess.Popen(
        [str(engine), str(script), "--serve",
         "--parent-pid", str(os.getpid())],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=False,
        bufsize=0,
        start_new_session=True,
        cwd=str(Path(__file__).resolve().parent),
        env=_python_subprocess_env(),
    )
    proc._mlx_process_group = True
    _write_sdxl_pid(proc.pid)
    _sdxl_daemon = proc
    _sdxl_reader_messages, _sdxl_reader_done, _sdxl_reader_thread = _start_json_reader(proc)
    _sdxl_stderr_done, _sdxl_stderr_thread = _start_stderr_reader(proc, _sdxl_stderr_tail)
    return proc


# A step-distillation adapter, by filename or registry name. Two of them stacked
# (our auto-injected 4-step Lightning against a user-picked Hyper-SD 8-step, say)
# fight over the same timestep schedule and the result is worse than either alone,
# so anything that auto-adds one has to ask whether another is already active.
_DISTILL_LORA_RE = re.compile(r"lightning|hyper[-_ ]?sd|distill|lcm", re.IGNORECASE)


def _is_distill_lora_name(name) -> bool:
    return bool(_DISTILL_LORA_RE.search(str(name or "")))


def _distill_lora_active(loras) -> bool:
    for lora in loras or []:
        if _is_distill_lora_name(Path(str(lora.get("path", ""))).name):
            return True
        if _is_distill_lora_name(lora.get("name")):
            return True
    return False


def _sdxl_lightning_injection(minfo, steps, sampler, loras):
    """Path of the 4-step Lightning LoRA to auto-add for a fast run, or None.

    Factored out of _generate_sdxl so the decision (distilled model? short run?
    already-a-distill-LoRA-active?) is testable without spawning the engine.

    Custom entries run family defaults: no auto-injection for custom ids.
    """
    if minfo.get("family"):
        return None
    if minfo.get("is_distilled"):
        return None
    if not (steps <= 4 or sampler in ("euler_trailing", "trailing")):
        return None
    lightning_path = str(ASSET_DIR / "SDXL" / "sdxl_lightning_4step_lora.safetensors")
    if not os.path.exists(lightning_path):
        return None
    if _distill_lora_active(loras):
        return None
    if len(loras or []) >= 16:
        raise ValueError("cannot auto-add the SDXL Lightning LoRA when 16 LoRAs are already active")
    return lightning_path


def _generate_sdxl(prompt, width, height, steps, guidance, seed, loras,
                   progress_cb, model, cancel_event, negative_prompt, sampler,
                   cache_interval=1, quantization=4, output_format="png", stealth=False,
                   fast_vae=True, phase_cb=None, clip_skip=2):
    global _current_sdxl_model
    raw_image_path = None
    with _lock:
        minfo = get_model_info(model) or {}
        model_dir = _resolve_sdxl_model_dir(model, minfo)
        # Reuse a live daemon for the same model instead of paying a ~6.5 GB
        # reload on every run. The engine keys its own pipeline on
        # (model_dir, quantize_unet) and applies LoRAs per request: the request
        # below carries the effective quantization (4 or 8) and a changed
        # quantization rebuilds the engine pipeline in place, so only a changed
        # model_dir needs a fresh process. wired_limit_bytes is applied per
        # request by the engine, so it does not belong in this identity.
        if (
            _sdxl_daemon is None
            or _sdxl_daemon.poll() is not None
            or _current_sdxl_model != model_dir
        ):
            _kill_sdxl_daemon()
        _cancel_mflux_watchdog()
        _cancel_qwen_watchdog()
        try:
            _drop_mflux_pipeline()
            sampler = sampler or (minfo.get("samplers")[0] if minfo.get("samplers") else "euler_trailing")
            if sampler in ("euler", None) and (steps <= 8 or "lightning" in str(model).lower() or minfo.get("is_distilled")):
                sampler = "euler_trailing"
            seed = seed if seed is not None else int(time.time())
            try:
                cache_interval = int(cache_interval)
            except (TypeError, ValueError) as e:
                raise ValueError("cache_interval must be an integer") from e
            if not 1 <= cache_interval <= 10:
                raise ValueError("cache_interval must be between 1 and 10")
            image_id = uuid.uuid4().hex
            fmt = "jpeg" if str(output_format).lower() in ("jpeg", "jpg") else "png"
            raw_image_path = GENERATED_DIR / f"{image_id}.raw.png"
            final_image_path = GENERATED_DIR / f"{image_id}.{fmt}"
            actual_loras = _normalize_loras(list(loras or []))
            lightning_path = _sdxl_lightning_injection(minfo, steps, sampler, actual_loras)
            if lightning_path:
                actual_loras.append({"path": lightning_path, "scale": 1.0, "base_model": "sdxl"})
            actual_loras = _enrich_loras_with_registry(actual_loras)
            _check_lora_families(model, actual_loras, minfo)
            sdxl_wired_limit = _wired_limit_bytes()
            tile_vae = width * height >= 768 * 768
            # Check the diffusers layout HERE, before handing the path to the engine.
            # Without this the owner gets a forty-line traceback ending in
            # "No .safetensors files in .../unet" and learns nothing; it was reported
            # from a second machine whose download had been interrupted, leaving an
            # empty unet/ behind an INSTALLED badge. This is the last point at which
            # the app can still explain itself.
            ok_sdxl, why_sdxl = sdxl_layout_report(Path(model_dir))
            if not ok_sdxl:
                raise ValueError(f"SDXL cannot load this model: {why_sdxl}")
            sdxl_policy = hardware_limits.step_policy(minfo, pixels=width * height)
            req = {
                "prompt": prompt,
                "negative_prompt": negative_prompt or "",
                "height": height,
                "width": width,
                "steps": steps,
                "hard_max_steps": sdxl_policy.hard_max_steps,
                "guidance": guidance,
                "seed": seed,
                "sampler": sampler,
                "image_id": image_id,
                "dest": str(raw_image_path),
                "loras": actual_loras,
                "cache_interval": cache_interval,
                "tile_vae": tile_vae,
                "model_dir": model_dir,
                "fast_vae": bool(fast_vae),
                "quantize_unet": int(quantization),
                "wired_limit_bytes": sdxl_wired_limit,
                "clip_skip": int(clip_skip or 2),
            }
            is_daemon_alive = (
                _sdxl_daemon is not None
                and _sdxl_daemon.poll() is None
                and _current_sdxl_model == model_dir
            )
            if phase_cb is not None:
                if is_daemon_alive:
                    phase_cb("preparing", "Preparing prompt conditioning & latents...")
                else:
                    phase_cb("loading_model", "Loading SDXL UNet & text encoders into unified memory...")
            _cancel_event.clear()
            proc = _get_sdxl_daemon()
            _current_sdxl_model = model_dir
            result = None
            try:
                _write_process_request(
                    proc,
                    (json.dumps(req, separators=(",", ":")) + "\n").encode("utf-8"),
                    (cancel_event, _cancel_event),
                    _engine_timeout("SDXL_ENGINE_TIMEOUT_S"),
                )
                while True:
                    line = _read_engine_message(
                        proc,
                        _sdxl_reader_messages,
                        _sdxl_reader_done,
                        (cancel_event, _cancel_event),
                        _engine_timeout("SDXL_ENGINE_TIMEOUT_S"),
                        "SDXL engine",
                        _sdxl_stderr_tail,
                    )
                    if line is None:
                        err = "".join(_sdxl_stderr_tail)[-2000:] or "EOF on stdout"
                        raise RuntimeError(f"SDXL engine died: {err}")
                    try:
                        payload = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if not isinstance(payload, dict):
                        continue
                    if "progress" in payload:
                        step = payload["progress"].get("step")
                        if progress_cb is not None and isinstance(step, int):
                            progress_cb(max(0, step - 1))
                    elif "phase" in payload:
                        if phase_cb is not None:
                            phase_cb(str(payload["phase"]), str(payload.get("detail", "")))
                    elif "diag" in payload:
                        print(f"[sdxl-engine diag] {json.dumps(payload)}", flush=True)
                        continue
                    elif payload.get("status") == "success" or "error" in payload or "width" in payload or "generation_time" in payload or "dest_size" in payload:
                        result = payload
                        break
                    else:
                        print(f"[sdxl-engine unhandled] {json.dumps(payload)}", flush=True)
                        continue
            except BaseException:
                _kill_sdxl_daemon()
                raise

            if result is None:
                _kill_sdxl_daemon()
                raise RuntimeError("SDXL engine returned no result")
            if result.get("error"):
                tail = "".join(_sdxl_stderr_tail).strip()
                message, diagnostic = _format_sdxl_engine_failure(
                    result.get("error"), tail, image_id
                )
                if diagnostic:
                    print(diagnostic, flush=True)
                _kill_sdxl_daemon()
                raise RuntimeError(message)
            if phase_cb is not None:
                phase_cb("saving", "Finalizing image and metadata...")
            actual_w = int(result.get("width", width))
            actual_h = int(result.get("height", height))
            actual_sampler = result.get("sampler") or sampler
            actual_guidance = float(result.get("guidance", guidance if guidance is not None else 1.0))
            actual_quantization = result.get("quantization", quantization or 4)
            actual_loras = result.get("loras") or actual_loras
            raw_bytes = raw_image_path.read_bytes()
            expected_bytes = actual_w * actual_h * 3
            if len(raw_bytes) != expected_bytes:
                raise RuntimeError(
                    f"SDXL raw image has {len(raw_bytes)} bytes, expected {expected_bytes}"
                )
            img_rgb = Image.frombytes("RGB", (actual_w, actual_h), raw_bytes)
            meta = {
                "id": image_id,
                "prompt": prompt,
                "negative_prompt": negative_prompt or "",
                "sampler": actual_sampler,
                "scheduler": result.get("scheduler"),
                "width": actual_w,
                "height": actual_h,
                "steps": int(result.get("steps", steps)),
                "guidance": actual_guidance,
                "seed": seed,
                "quantization": actual_quantization,
                "loras": actual_loras,
                "generation_time": result["generation_time"],
                "load_time": result.get("load_time", 0.0),
                "created_at": time.time(),
                "software": "DiffusionBear",
                "generator": "DiffusionBear",
                "artist": app_settings.metadata_artist(),
                "tags": [],
                "file": final_image_path.name,
                "model": _sidecar_model_value(minfo, model),
                "engine": "sdxl",
                "stealth": stealth,
                "format": fmt,
                "memory_peaks": {"mlx_peak_mb": result.get("mlx_peak_mb")},
                "fast_vae": bool(result.get("fast_vae", fast_vae)),
                "cache_interval": int(result.get("cache_interval", cache_interval)),
                "cache_final_step": bool(result.get("cache_final_step", cache_interval > 1)),
                "tile_vae": bool(result.get("tile_vae", tile_vae)),
                "clip_skip": int(result.get("clip_skip", clip_skip or 2)),
                "memory_policy": engine_memory.policy_label("sdxl", actual_w, actual_h) + (
                    " / 3-stage" if os.environ.get("DIFFUSIONBEAR_SDXL_STAGED", "0") == "1" else ""
                ),
                **_metrology_fields(
                    compute_precision=result.get("compute_precision"),
                    vae_mode="tiled" if bool(result.get("tile_vae", tile_vae)) else "untiled",
                    compile_state="eager" if os.environ.get("MLX_DISABLE_COMPILE") else "compiled",
                ),
            }
            if minfo.get("civitai_version_id"):
                meta["modelVersionId"] = minfo["civitai_version_id"]
            if minfo.get("civitai_model_id"):
                meta["modelId"] = minfo["civitai_model_id"]
            if minfo.get("civitai_model_name"):
                meta["model_label"] = minfo["civitai_model_name"]
            if minfo.get("civitai_version_name"):
                meta["modelVersionName"] = minfo["civitai_version_name"]
            save_image_with_metadata(
                image=img_rgb,
                dest_path=final_image_path,
                meta=meta,
                output_format=fmt,
                stealth=stealth,
            )
            atomic_write_json(GENERATED_DIR / f"{image_id}.json", meta)
            gc.collect()
            return engine_metrics.record_engine_result(meta)
        except BaseException:
            _kill_sdxl_daemon()
            raise
        finally:
            if raw_image_path is not None:
                try:
                    raw_image_path.unlink()
                except OSError:
                    pass
            _arm_sdxl_watchdog()
            # We cancelled the Qwen watchdog on the way in (a live timer would fire
            # mid-render). Re-arm it here: a warm Qwen daemon left with no idle timer
            # holds ~10.5 GB until the next Qwen job or app quit, which on a 16 GB machine
            # is the documented OOM-adjacent state. _arm_qwen_watchdog self-guards -- it
            # no-ops when there is no live daemon.
            _arm_qwen_watchdog()


_qwen_stderr_tail = collections.deque(maxlen=100)
_QWEN_ENGINE_LOCK = Path(tempfile.gettempdir()) / "diffusionbear-qwen-engine.lock"
_METAL_FAILURE_MARKERS = (
    "MTLCompilerService",
    "Unable to load kernel",
    "Reentrancy avoided",
    "metal::Device",
)


def _is_metal_compiler_failure(text: str) -> bool:
    """True for the Metal errors that kill the compiler service, not the model.

    Retrying these in a fresh interpreter is safe: the weights are unchanged and
    the failure is process-global Metal state. Ordinary errors (bad prompt, lock
    conflict, weight load) must not be retried.
    """
    haystack = str(text or "")
    return any(marker in haystack for marker in _METAL_FAILURE_MARKERS)


def _run_with_metal_retry(attempt, retry, attempts: int = 2):
    """Run ``attempt`` once, and one more time after a Metal compiler failure.

    ``retry`` performs the side effects that make a second attempt viable
    (kill the wedged engine, remove a partial output). Exceptions that do not
    look like Metal failures propagate unchanged.
    """
    for index in range(attempts):
        try:
            return attempt()
        except Exception as exc:
            if index + 1 >= attempts or not _is_metal_compiler_failure(str(exc)):
                raise
            retry()
    raise RuntimeError("Metal retry loop exhausted without a result")


QWEN_DMD2_REPO = "linoyts/Qwen-Image-2.1-DMD2-2steps"
QWEN_DMD2_WEIGHT_NAME = "pytorch_lora_weights_v1_5.safetensors"
QWEN_DMD2_LOCAL_NAME = "qwen-image-2.1-dmd2-2steps-v1.5.safetensors"

# Qwen-Image-Edit ships with a Lightning distillation adapter (4 steps). Unlike
# DMD2 it is an optimization, not a requirement: at 4 steps WITHOUT it the model
# still produces a sane image, just slower-quality. So it is auto-added when
# present and never fails the request when absent.
QWEN_EDIT_LIGHTNING_MARKERS = ("edit-2511-lightning", "edit-lightning", "qwen-image-edit-lightning")


def _is_qwen_edit_lightning_lora(item) -> bool:
    if isinstance(item, dict):
        haystack = f"{item.get('name') or ''} {item.get('path') or ''}".lower()
    else:
        haystack = str(item or "").lower()
    return any(m in haystack for m in QWEN_EDIT_LIGHTNING_MARKERS)


def _with_qwen_edit_lightning(actual_loras: list[dict], steps: int) -> list[dict]:
    """Attach the Qwen-Image-Edit Lightning 4-step adapter when running few steps."""
    if int(steps) > 4:
        return actual_loras
    if any(_is_qwen_edit_lightning_lora(item) for item in actual_loras):
        return actual_loras
    if len(actual_loras) >= 16:
        return actual_loras
    for base in (ASSET_DIR / "lora_files", DATA_DIR / "lora_files"):
        try:
            if not base.is_dir():
                continue
            for cand in sorted(base.glob("*.safetensors")):
                if _is_qwen_edit_lightning_lora(cand.name):
                    return actual_loras + [{
                        "path": str(cand),
                        "scale": 1.0,
                        "name": cand.stem,
                        "base_model": "qwen",
                    }]
        except OSError:
            continue
    return actual_loras


def _is_qwen_dmd2_lora(item) -> bool:
    if isinstance(item, dict):
        haystack = f"{item.get('name') or ''} {item.get('path') or ''}".lower()
    else:
        haystack = str(item or "").lower()
    return "dmd2" in haystack or "2step" in haystack or "2-step" in haystack or "2_step" in haystack


def _register_qwen_dmd2_lora(path: Path) -> None:
    """Make an auto-downloaded DMD2 adapter visible in the LoRA registry."""
    try:
        import state

        state._upsert_lora_entries([{
            "name": "qwen-image-2.1-dmd2-2steps-v1.5",
            "path": str(path),
            "scale": 1.0,
            "base_model": "qwen",
            "source": "huggingface",
            "hf_repo_id": QWEN_DMD2_REPO,
            "hf_filename": QWEN_DMD2_WEIGHT_NAME,
            "triggers": [],
        }])
    except Exception as exc:
        print(
            f"[qwen] could not register DMD2 LoRA: {exc}\n{traceback.format_exc()}",
            flush=True,
        )


def _ensure_qwen_dmd2_lora(phase_cb=None, allow_downloads: bool = False,
                           force_restore: bool = False) -> Path | None:
    """Resolve the Qwen DMD2 LoRA; mandatory adapter can be restored automatically."""
    candidates = [
        DATA_DIR / "lora_files" / QWEN_DMD2_LOCAL_NAME,
        ASSET_DIR / "lora_files" / QWEN_DMD2_LOCAL_NAME,
        Path(__file__).resolve().parent / "data" / "lora_files" / QWEN_DMD2_LOCAL_NAME,
        DATA_DIR / "lora_files" / QWEN_DMD2_WEIGHT_NAME,
        ASSET_DIR / "lora_files" / QWEN_DMD2_WEIGHT_NAME,
    ]
    for p in candidates:
        if p.is_file() and p.stat().st_size > 1_000_000:
            _register_qwen_dmd2_lora(p)
            return p
    if os.environ.get("HF_HUB_OFFLINE") == "1":
        return None
    if not allow_downloads and not force_restore:
        raise DownloadConsentRequired(
            "Qwen-Image 2.1 needs the DMD2 2-step LoRA at 2 steps, but it is not installed. "
            "Open Generate → Advanced Settings, tick “Allow required downloads”, then generate "
            "again. Or set Steps to 3 or more."
        )
    try:
        import shutil
        from huggingface_hub import hf_hub_download

        if phase_cb is not None:
            phase_cb("downloading", f"Downloading Qwen 2-step DMD2 LoRA ({QWEN_DMD2_REPO})...")
        cached = Path(hf_hub_download(repo_id=QWEN_DMD2_REPO, filename=QWEN_DMD2_WEIGHT_NAME))
        dest_dir = DATA_DIR / "lora_files"
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest = dest_dir / QWEN_DMD2_LOCAL_NAME
        # A previous interrupted copy must not be mistaken for a complete adapter.
        if not dest.is_file() or dest.stat().st_size != cached.stat().st_size:
            shutil.copy2(cached, dest)
            _strip_macos_quarantine(dest)
        if dest.stat().st_size <= 1_000_000:
            raise ValueError(f"downloaded DMD2 LoRA is unexpectedly small: {dest}")
        _register_qwen_dmd2_lora(dest)
        return dest
    except Exception as exc:
        print(f"[qwen] could not auto-download DMD2 LoRA: {exc}\n{traceback.format_exc()}", flush=True)
        raise ValueError(f"Could not download the Qwen DMD2 LoRA: {exc}") from exc


def _should_auto_attach_qwen_dmd2(model_key: str, steps: int, controlnet_image_path=None) -> bool:
    """The base 2-step adapter must never replace Turbo's own distilled schedule."""
    return model_key == "qwen-image-2.1" and int(steps) <= 2 and not controlnet_image_path


def _with_qwen_dmd2(
    actual_loras: list[dict], steps: int, phase_cb=None, allow_downloads: bool = False
) -> list[dict]:
    """Attach the 2-step DMD2 adapter, or fail loudly when it cannot be resolved.

    Silently continuing at 2 steps without the adapter produces noise that looks
    like a generation failure, so an unavailable adapter is a request error.
    """
    if int(steps) > 2:
        return actual_loras

    # A stale registry row can carry the DMD2 name without a usable path. Treat
    # that as missing: returning early here would run the base model at 2 steps
    # and produce noise while the sidecar still claims the LoRA was applied.
    usable = []
    for item in actual_loras:
        if not _is_qwen_dmd2_lora(item):
            usable.append(item)
            continue
        raw_path = str(item.get("path") or "").strip() if isinstance(item, dict) else ""
        if raw_path and Path(raw_path).expanduser().is_file():
            usable.append(item)
    actual_loras = usable
    if any(_is_qwen_dmd2_lora(item) for item in actual_loras):
        return actual_loras

    # DMD2 is mandatory at 2 steps, but it is still only fetched with the
    # user's consent: without it the request fails with a consent prompt.
    dmd2_path = _ensure_qwen_dmd2_lora(phase_cb=phase_cb, allow_downloads=allow_downloads)
    if dmd2_path is None or not dmd2_path.is_file():
        raise ValueError(
            "Qwen-Image 2.1 needs the DMD2 2-step LoRA (linoyts/Qwen-Image-2.1-DMD2-2steps) "
            "at 2 steps, but it could not be resolved or downloaded. Open Generate → "
            "Advanced Settings, tick “Allow required downloads”, check your connection, then "
            "generate again. Or set Steps to 3 or more."
        )
    if len(actual_loras) >= 16:
        raise ValueError("cannot auto-add the Qwen DMD2 LoRA when 16 LoRAs are already active")
    return actual_loras + [{
        "path": str(dmd2_path),
        "scale": 1.0,
        "name": "qwen-image-2.1-dmd2-2steps-v1.5",
        "base_model": "qwen",
    }]



def _ming_resolution_bucket(width: int, height: int) -> int:
    """Match upstream Ming: snap sqrt(width × height) to the 1024/2048 bucket."""
    geometric_side = round(math.sqrt(int(width) * int(height)))
    return min((1024, 2048), key=lambda value: (abs(value - geometric_side), value))


def _generate_ming_subprocess(prompt, width, height, steps, guidance, seed,
                              progress_cb=None, phase_cb=None, model="ming-image-design",
                              cancel_event=None, output_format="png", transparent=False,
                              stealth=False, allow_downloads=False, ref_paths=None,
                              num_layers=None):
    """Run one Ming generation through the one-shot Swift helper bridge.

    Ming is deliberately not kept resident: conditioning and denoising already
    approach the 16 GB ceiling when staged, so every request is an isolated
    process that disappears completely at the end.
    """
    raw_image_path = None
    proc = None
    reader_thread = None
    stderr_thread = None
    with _lock:
        _kill_sdxl_daemon()
        _kill_fibo_daemon()
        _cancel_mflux_watchdog()
        _cancel_qwen_watchdog()
        try:
            _drop_mflux_pipeline()
            minfo = get_model_info(model) or {}
            seed = seed if seed is not None else int(time.time())
            steps = int(steps or minfo.get("default_steps") or 12)
            guidance = float(guidance if guidance is not None else (minfo.get("default_guidance") or 1.0))
            width = int(width)
            height = int(height)
            is_layer = minfo.get("task") == "layer-decompose"
            if is_layer:
                refs = [str(p) for p in (ref_paths or []) if str(p).strip()]
                if len(refs) != 1:
                    raise ValueError("Ming Design Layer requires exactly one reference image to decompose")
            image_id = uuid.uuid4().hex
            fmt = "png" if is_layer else ("jpeg" if str(output_format).lower() in ("jpeg", "jpg") and not transparent else "png")
            raw_image_path = GENERATED_DIR / f"{image_id}.raw.png"
            layer_output_dir = GENERATED_DIR / f"{image_id}.layers" if is_layer else None
            final_image_path = GENERATED_DIR / f"{image_id}.{fmt}"
            model_path = _local_model_with_download(model, allow_downloads=allow_downloads)
            if minfo.get("local_path"):
                ok_ming, why_ming = validate_local_model_dir(model, model_path)
                if not ok_ming:
                    raise ValueError(f"{minfo.get('label', model)}: {why_ming}")
            req = {
                "model_path": str(model_path),
                "prompt": prompt,
                "dest": str(layer_output_dir if is_layer else raw_image_path),
                "width": width,
                "height": height,
                "steps": steps,
                "guidance": guidance,
                "seed": seed,
                "transparent": bool(transparent),
                "dtype": os.environ.get("DIFFUSIONBEAR_MING_DTYPE", "bf16"),
                "cache_gb": int(os.environ.get("DIFFUSIONBEAR_MING_CACHE_GB", "1")),
            }
            if is_layer:
                req.update({
                    "task": "layer-decompose",
                    "input_image": refs[0],
                    # Layer output dimensions come from the reference image, not W/H.
                    # The 1024 bucket can monopolise the GPU long enough for macOS to
                    # abort command buffers as "Impacting Interactivity" on real 16 GB
                    # machines. Keep app runs on the validated 512 bucket unless a power
                    # user explicitly opts into 1024 through the environment.
                    "resolution": 1024 if (
                        width == 1024 and height == 1024
                        and os.environ.get("DIFFUSIONBEAR_MING_LAYER_ALLOW_1024") == "1"
                    ) else 512,
                })
                if num_layers is not None:
                    parsed_layers = int(num_layers)
                    if not 1 <= parsed_layers <= 12:
                        raise ValueError(f"num_layers must be between 1 and 12, got {parsed_layers}")
                    req["num_layers"] = parsed_layers
            else:
                # Ming selects the internal aspect bucket by snapping the
                # geometric mean of the requested output dimensions, as upstream does.
                req["resolution"] = _ming_resolution_bucket(width, height)
            if phase_cb is not None:
                phase_cb("preparing", "Preparing Ming Design subprocess...")
            engine = Path(__file__).parent / "ming_engine.py"
            repo_python = Path(__file__).resolve().parent.parent / "venv" / "bin" / "python"
            python_exe = str(repo_python) if repo_python.exists() else sys.executable
            _cancel_event.clear()
            stderr_tail = []
            proc = subprocess.Popen(
                [python_exe, str(engine)],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=False,
                bufsize=0,
                start_new_session=True,
                cwd=str(Path(__file__).resolve().parent),
                env=_python_subprocess_env(),
            )
            proc._mlx_process_group = True
            messages, reader_done, reader_thread = _start_json_reader(proc)
            stderr_done, stderr_thread = _start_stderr_reader(proc, stderr_tail)
            payload = (json.dumps(req, separators=(",", ":")) + "\n").encode("utf-8")
            timeout_s = float(os.environ.get("MING_ENGINE_TIMEOUT_S", "3600"))
            _write_process_request(proc, payload, (cancel_event, _cancel_event), timeout_s)
            try:
                if proc.stdin is not None:
                    proc.stdin.close()
                    proc.stdin = None
            except Exception:
                pass
            started = time.perf_counter()
            result = None
            while True:
                line = _read_engine_message(
                    proc,
                    messages,
                    reader_done,
                    (cancel_event, _cancel_event),
                    timeout_s,
                    "Ming engine",
                    stderr_tail,
                )
                if line is None:
                    break
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not isinstance(event, dict):
                    continue
                if "progress" in event:
                    progress = event["progress"]
                    if progress_cb is not None:
                        progress_cb(progress.get("step", 0), progress.get("total", steps))
                elif "phase" in event:
                    if phase_cb is not None:
                        phase_cb(str(event.get("phase", "denoise")), str(event.get("detail", "")))
                elif "status" in event or "error" in event:
                    result = event
                    break
            if result is None:
                err = "".join(stderr_tail)[-2000:] or "EOF on stdout"
                raise RuntimeError(f"Ming engine died: {err}")
            if result.get("status") != "success":
                raise RuntimeError(str(result.get("error") or "Ming engine failed"))
            source_image_path = raw_image_path
            layer_files = []
            if is_layer:
                source_image_path = Path(str(result.get("composite") or (layer_output_dir / "composite.png")))
                layer_files = [Path(str(p)) for p in (result.get("layers") or [])]
            if not source_image_path.exists() or source_image_path.stat().st_size == 0:
                raise RuntimeError("Ming helper claimed success but did not write an image")
            if is_layer:
                missing_layers = [p for p in layer_files if not p.is_file() or p.stat().st_size == 0]
                if missing_layers:
                    raise RuntimeError(f"Ming helper did not write all layer PNGs: {missing_layers[0]}")
            if phase_cb is not None:
                phase_cb("saving", "Finalizing image and metadata...")
            with Image.open(source_image_path) as source:
                image = source.copy()
            actual_w = int(result.get("width", image.width))
            actual_h = int(result.get("height", image.height))
            if image.size != (actual_w, actual_h):
                raise RuntimeError(
                    f"Ming returned {image.width}x{image.height}, expected {actual_w}x{actual_h}"
                )
            generation_time = round(time.perf_counter() - started, 3)
            layers_zip_path = None
            if is_layer:
                layers_zip_path = GENERATED_DIR / f"{image_id}.layers.zip"
                with zipfile.ZipFile(layers_zip_path, "w", compression=zipfile.ZIP_STORED) as bundle:
                    bundle.write(source_image_path, "composite.png")
                    for layer_path in layer_files:
                        bundle.write(layer_path, layer_path.name)
                    bundle.writestr("manifest.json", json.dumps({
                        "task": "layer-decompose",
                        "source": Path(refs[0]).name,
                        "composite": "composite.png",
                        "layers": [p.name for p in layer_files],
                        "width": actual_w,
                        "height": actual_h,
                        "steps": steps,
                        "guidance": guidance,
                        "seed": seed,
                        "working_resolution": req["resolution"],
                    }, indent=2, sort_keys=True))
                _strip_macos_quarantine(layer_output_dir, source_image_path, *layer_files, layers_zip_path)
            raw_alpha_transparent = result.get("alpha_transparent", True)
            if isinstance(raw_alpha_transparent, str):
                alpha_transparent = raw_alpha_transparent.strip().lower() not in ("0", "false", "no")
            else:
                alpha_transparent = bool(raw_alpha_transparent)
            actual_transparent = bool(transparent) and alpha_transparent
            meta = {
                "id": image_id,
                "prompt": prompt,
                "negative_prompt": "",
                "sampler": "flow_match_euler_discrete",
                "scheduler": "flow_match_euler_discrete",
                "width": actual_w,
                "height": actual_h,
                "steps": int(result.get("steps", steps)),
                "guidance": float(result.get("guidance", guidance)),
                "seed": seed,
                "quantization": "mllm-q4 connector-q8 dit-q8 g64",
                "loras": [],
                "generation_time": generation_time,
                "load_time": 0.0,
                "created_at": time.time(),
                "software": "DiffusionBear",
                "generator": "DiffusionBear",
                "artist": app_settings.metadata_artist(),
                "tags": [],
                "file": final_image_path.name,
                "model": _sidecar_model_value(minfo, model),
                "engine": "ming",
                "stealth": stealth,
                "format": fmt,
                "transparent": actual_transparent,
                "fast_vae": False,
                "tiled_vae": True,
                "memory_policy": engine_memory.policy_label("ming", actual_w, actual_h) + " / staged-helper",
                "ming_dtype": result.get("dtype") or os.environ.get("DIFFUSIONBEAR_MING_DTYPE", "bf16"),
            }
            if bool(transparent):
                meta["transparent_requested"] = True
                if result.get("transparent_attempt") is not None:
                    meta["transparent_attempt"] = int(result["transparent_attempt"])
                if not actual_transparent:
                    meta["transparent_fallback_opaque"] = True
            if result.get("memory_peaks") is not None:
                meta["memory_peaks"] = result["memory_peaks"]
            if is_layer:
                meta.update({
                    "task": "layer-decompose",
                    # The helper expands an empty request into the effective default
                    # decomposition instruction. Record what the model actually read,
                    # not a blank or an unrelated benchmark caption.
                    "prompt": str(result.get("prompt") or prompt),
                    "reference_image": Path(refs[0]).name,
                    "layer_count": len(layer_files),
                    "layer_dir": layer_output_dir.name,
                    "layer_files": [p.name for p in layer_files],
                    "composite_file": source_image_path.name,
                    "layers_zip": layers_zip_path.name,
                    "working_resolution": int(result.get("resolution", req["resolution"])),
                })
                if num_layers is not None:
                    meta["requested_num_layers"] = int(num_layers)
            if minfo.get("civitai_version_id"):
                meta["modelVersionId"] = minfo["civitai_version_id"]
            save_image_with_metadata(
                image=image,
                dest_path=final_image_path,
                meta=meta,
                output_format=fmt,
                stealth=stealth,
            )
            _strip_macos_quarantine(final_image_path)
            atomic_write_json(GENERATED_DIR / f"{image_id}.json", meta)
            gc.collect()
            return engine_metrics.record_engine_result(meta)
        finally:
            if proc is not None:
                _terminate_process(proc)
            _join_reader(stderr_thread)
            _join_reader(reader_thread)
            if raw_image_path is not None:
                try:
                    raw_image_path.unlink()
                except OSError:
                    pass

def _generate_rdflow_subprocess(prompt, width, height, steps, guidance, seed,
                                progress_cb=None, phase_cb=None, model="rd-flow-64",
                                cancel_event=None, output_format="png", transparent=False,
                                stealth=False, allow_downloads=False):
    """Run one RD Flow 64 pixel-art generation in an isolated subprocess.

    Like Jeveration, RD Flow 64 is deliberately not kept resident: the Qwen3-VL
    27-layer prompt reader plus the 271M DiT approach the 16 GB ceiling, so every
    request is a one-shot process that disappears at the end. The model renders
    64x64 RGBA natively (exact palette colours); the PNG is upscaled NEAREST to
    the requested canvas inside the engine.
    """
    raw_image_path = None
    proc = None
    reader_thread = None
    stderr_thread = None
    with _lock:
        _kill_sdxl_daemon()
        _kill_fibo_daemon()
        _cancel_mflux_watchdog()
        _cancel_qwen_watchdog()
        try:
            _drop_mflux_pipeline()
            minfo = get_model_info(model) or {}
            seed = seed if seed is not None else int(time.time())
            steps = int(steps or minfo.get("default_steps") or 16)
            guidance = float(guidance if guidance is not None else (minfo.get("default_guidance") or 4.0))
            width = int(width)
            height = int(height)
            image_id = uuid.uuid4().hex
            fmt = "jpeg" if str(output_format).lower() in ("jpeg", "jpg") and not transparent else "png"
            raw_image_path = GENERATED_DIR / f"{image_id}.raw.png"
            final_image_path = GENERATED_DIR / f"{image_id}.{fmt}"
            model_path = _local_model_with_download(model, allow_downloads=allow_downloads)
            if minfo.get("local_path"):
                ok_rd, why_rd = validate_local_model_dir(model, model_path)
                if not ok_rd:
                    raise ValueError(f"{minfo.get('label', model)}: {why_rd}")
            req = {
                "model_path": str(model_path),
                "prompt": prompt,
                "dest": str(raw_image_path),
                "width": width,
                "height": height,
                "seed": int(seed),
                "steps": steps,
                "guidance": guidance,
                "transparent": bool(transparent),
                "text_q": os.environ.get("DIFFUSIONBEAR_RDFLOW_TEXT_Q", "8"),
                "liteca_enabled": _effective_liteca_enabled(),
                "liteca_speed_tier": app_settings.get_setting("liteca_speed_tier") or "normal",
            }
            if phase_cb is not None:
                phase_cb("preparing", "Preparing RD Flow 64 subprocess...")
            engine = Path(__file__).parent / "rdflow_engine.py"
            repo_python = Path(__file__).resolve().parent.parent / "venv" / "bin" / "python"
            python_exe = str(repo_python) if repo_python.exists() else sys.executable
            _cancel_event.clear()
            stderr_tail = []
            proc = subprocess.Popen(
                [python_exe, str(engine)],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=False,
                bufsize=0,
                start_new_session=True,
                cwd=str(Path(__file__).resolve().parent),
                env=_python_subprocess_env(),
            )
            proc._mlx_process_group = True
            messages, reader_done, reader_thread = _start_json_reader(proc)
            stderr_done, stderr_thread = _start_stderr_reader(proc, stderr_tail)
            payload = (json.dumps(req, separators=(",", ":")) + "\n").encode("utf-8")
            timeout_s = float(os.environ.get("RDFLOW_ENGINE_TIMEOUT_S", "3600"))
            _write_process_request(proc, payload, (cancel_event, _cancel_event), timeout_s)
            try:
                if proc.stdin is not None:
                    proc.stdin.close()
                    proc.stdin = None
            except Exception:
                pass
            started = time.perf_counter()
            result = None
            while True:
                line = _read_engine_message(
                    proc, messages, reader_done,
                    (cancel_event, _cancel_event), timeout_s,
                    "RD Flow 64 engine", stderr_tail,
                )
                if line is None:
                    break
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not isinstance(event, dict):
                    continue
                if "progress" in event:
                    progress = event["progress"]
                    if progress_cb is not None:
                        progress_cb(progress.get("step", 0), progress.get("total", steps))
                elif "phase" in event:
                    if phase_cb is not None:
                        phase_cb(str(event.get("phase", "diffusion")), str(event.get("detail", "")))
                elif "status" in event or "error" in event:
                    result = event
                    break
            if result is None:
                err = "".join(stderr_tail)[-2000:] or "EOF on stdout"
                raise RuntimeError(f"RD Flow 64 engine died: {err}")
            if result.get("status") != "success":
                raise RuntimeError(str(result.get("error") or "RD Flow 64 engine failed"))
            if not raw_image_path.exists() or raw_image_path.stat().st_size == 0:
                raise RuntimeError("RD Flow 64 engine claimed success but did not write an image")
            if phase_cb is not None:
                phase_cb("saving", "Finalizing image and metadata...")
            with Image.open(raw_image_path) as source:
                image = source.copy()
            actual_w = int(result.get("width", image.width))
            actual_h = int(result.get("height", image.height))
            actual_steps = int(result.get("steps", steps))
            actual_guidance = float(result.get("guidance", guidance))
            generation_time = round(time.perf_counter() - started, 3)
            meta = {
                "id": image_id,
                "prompt": prompt,
                "negative_prompt": "",
                "sampler": "euler_flow",
                "scheduler": "euler_flow",
                "width": actual_w,
                "height": actual_h,
                "steps": actual_steps,
                "guidance": actual_guidance,
                "seed": seed,
                "quantization": f"text-q{result.get('text_q')}",
                "loras": [],
                "generation_time": generation_time,
                "load_time": float(result.get("load_time") or 0.0),
                "created_at": time.time(),
                "software": "DiffusionBear",
                "generator": "DiffusionBear",
                "artist": app_settings.metadata_artist(),
                "tags": [],
                "file": final_image_path.name,
                "model": _sidecar_model_value(minfo, model),
                "engine": "rdflow",
                "stealth": stealth,
                "format": fmt,
                "transparent": bool(transparent),
                "fast_vae": False,
                "mossfet_vae": False,
                "tiled_vae": False,
                "memory_policy": engine_memory.policy_label("rdflow", actual_w, actual_h) + " / one-shot-subprocess",
                "experimental": True,
            }
            if result.get("memory_peaks") is not None:
                meta["memory_peaks"] = result["memory_peaks"]
            if minfo.get("civitai_version_id"):
                meta["modelVersionId"] = minfo["civitai_version_id"]
            save_image_with_metadata(
                image=image,
                dest_path=final_image_path,
                meta=meta,
                output_format=fmt,
                stealth=stealth,
            )
            atomic_write_json(GENERATED_DIR / f"{image_id}.json", meta)
            gc.collect()
            return engine_metrics.record_engine_result(meta)
        finally:
            if proc is not None:
                _terminate_process(proc)
            _join_reader(stderr_thread)
            _join_reader(reader_thread)
            if raw_image_path is not None:
                try:
                    raw_image_path.unlink()
                except OSError:
                    pass


def _generate_jev_subprocess(prompt, width, height, steps, guidance, seed,
                             progress_cb=None, phase_cb=None, model="jeveration",
                             cancel_event=None, output_format="png", stealth=False,
                             allow_downloads=False):
    """Run one Jeveration one-pass generation in an isolated subprocess.

    Like Ming, Jeveration is deliberately not kept resident: the 4B backbone plus
    heads/decoder approach the 16 GB ceiling, so every request is a one-shot process
    that disappears at the end. The model always renders 512x512 natively; the PNG is
    resized to the requested canvas inside the engine.
    """
    raw_image_path = None
    proc = None
    reader_thread = None
    stderr_thread = None
    with _lock:
        _kill_sdxl_daemon()
        _kill_fibo_daemon()
        _cancel_mflux_watchdog()
        _cancel_qwen_watchdog()
        try:
            _drop_mflux_pipeline()
            minfo = get_model_info(model) or {}
            seed = seed if seed is not None else int(time.time())
            width = int(width)
            height = int(height)
            image_id = uuid.uuid4().hex
            fmt = "png"  # jeveration has no alpha path; jpeg handled by save_image_with_metadata
            if str(output_format).lower() in ("jpeg", "jpg"):
                fmt = "jpeg"
            raw_image_path = GENERATED_DIR / f"{image_id}.raw.png"
            final_image_path = GENERATED_DIR / f"{image_id}.{fmt}"
            model_path = _local_model_with_download(model, allow_downloads=allow_downloads)
            if minfo.get("local_path"):
                ok_jev, why_jev = validate_local_model_dir(model, model_path)
                if not ok_jev:
                    raise ValueError(f"{minfo.get('label', model)}: {why_jev}")
            quant_raw = os.environ.get("DIFFUSIONBEAR_JEV_QUANT", "4")
            req = {
                "model_path": str(model_path),
                "prompt": prompt,
                "dest": str(raw_image_path),
                "width": width,
                "height": height,
                "seed": int(seed),
                "quantize": quant_raw,
                "backbone": os.environ.get("DIFFUSIONBEAR_JEVERATION_BACKBONE") or None,
                "allow_downloads": bool(allow_downloads),
            }
            if phase_cb is not None:
                phase_cb("preparing", "Preparing Jeveration subprocess...")
            engine = Path(__file__).parent / "jev_engine.py"
            repo_python = Path(__file__).resolve().parent.parent / "venv" / "bin" / "python"
            python_exe = str(repo_python) if repo_python.exists() else sys.executable
            _cancel_event.clear()
            stderr_tail = []
            proc = subprocess.Popen(
                [python_exe, str(engine)],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=False,
                bufsize=0,
                start_new_session=True,
                cwd=str(Path(__file__).resolve().parent),
                env=_python_subprocess_env(),
            )
            proc._mlx_process_group = True
            messages, reader_done, reader_thread = _start_json_reader(proc)
            stderr_done, stderr_thread = _start_stderr_reader(proc, stderr_tail)
            payload = (json.dumps(req, separators=(",", ":")) + "\n").encode("utf-8")
            timeout_s = float(os.environ.get("JEV_ENGINE_TIMEOUT_S", "3600"))
            _write_process_request(proc, payload, (cancel_event, _cancel_event), timeout_s)
            try:
                if proc.stdin is not None:
                    proc.stdin.close()
                    proc.stdin = None
            except Exception:
                pass
            started = time.perf_counter()
            result = None
            while True:
                line = _read_engine_message(
                    proc, messages, reader_done,
                    (cancel_event, _cancel_event), timeout_s,
                    "Jeveration engine", stderr_tail,
                )
                if line is None:
                    break
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if "phase" in event:
                    if phase_cb is not None:
                        phase_cb(str(event.get("phase", "decide")), str(event.get("detail", "")))
                elif "status" in event or "error" in event:
                    result = event
                    break
            if result is None:
                err = "".join(stderr_tail)[-2000:] or "EOF on stdout"
                raise RuntimeError(f"Jeveration engine died: {err}")
            if result.get("status") != "success":
                message = str(result.get("error") or "Jeveration engine failed")
                if result.get("error_code") == "download_required":
                    raise DownloadConsentRequired(message, model_id=model)
                raise RuntimeError(message)
            if not raw_image_path.exists() or raw_image_path.stat().st_size == 0:
                raise RuntimeError("Jeveration engine claimed success but did not write an image")
            if phase_cb is not None:
                phase_cb("saving", "Finalizing image and metadata...")
            with Image.open(raw_image_path) as source:
                image = source.copy()
            actual_w = int(result.get("width", image.width))
            actual_h = int(result.get("height", image.height))
            generation_time = round(time.perf_counter() - started, 3)
            meta = {
                "id": image_id,
                "prompt": prompt,
                "negative_prompt": "",
                "sampler": "one_pass",
                "scheduler": "one_pass",
                "width": actual_w,
                "height": actual_h,
                "steps": 1,
                "guidance": 1.0,
                "seed": seed,
                "quantization": f"backbone-q{result.get('quantize')}",
                "loras": [],
                "generation_time": generation_time,
                "load_time": float(result.get("load_time") or 0.0),
                "created_at": time.time(),
                "software": "DiffusionBear",
                "generator": "DiffusionBear",
                "artist": app_settings.metadata_artist(),
                "tags": [],
                "file": final_image_path.name,
                "model": _sidecar_model_value(minfo, model),
                "engine": "jev",
                "stealth": stealth,
                "format": fmt,
                "transparent": False,
                "fast_vae": False,
                "mossfet_vae": False,
                "tiled_vae": False,
                "memory_policy": engine_memory.policy_label("jev", actual_w, actual_h) + " / one-shot-subprocess",
                "experimental": True,
            }
            if result.get("memory_peaks") is not None:
                meta["memory_peaks"] = result["memory_peaks"]
            if minfo.get("civitai_version_id"):
                meta["modelVersionId"] = minfo["civitai_version_id"]
            save_image_with_metadata(
                image=image,
                dest_path=final_image_path,
                meta=meta,
                output_format=fmt,
                stealth=stealth,
            )
            atomic_write_json(GENERATED_DIR / f"{image_id}.json", meta)
            gc.collect()
            return engine_metrics.record_engine_result(meta)
        finally:
            if proc is not None:
                _terminate_process(proc)
            _join_reader(stderr_thread)
            _join_reader(reader_thread)
            if raw_image_path is not None:
                try:
                    raw_image_path.unlink()
                except OSError:
                    pass


def _generate_qwen_subprocess(prompt, width, height, steps, guidance, seed,
                              progress_cb=None, phase_cb=None, model="qwen-image-2.1",
                              cancel_event=None, negative_prompt="", sampler=None,
                              ref_paths=None, image_strength=None, quantization=4,
                              output_format="png", transparent=False, stealth=False, fast_vae=True,
                              loras=None, allow_downloads=False,
                              controlnet_image_path=None, controlnet_strength=None,
                              compute_precision=None):
    # model arg is one of "qwen-image-2.1" or "qwen-image-2.1-turbo"
    global _qwen_process, _current_qwen_model, _qwen_reader_messages, _qwen_reader_done, _qwen_reader_thread
    global _qwen_stderr_thread, _qwen_stderr_done
    raw_image_path = None
    with _lock:
        _kill_sdxl_daemon()
        _kill_fibo_daemon()
        _cancel_mflux_watchdog()
        try:
            _drop_mflux_pipeline()
            minfo = get_model_info(model) or {}
            seed = seed if seed is not None else int(time.time())
            try:
                quantization = int(quantization)
            except (TypeError, ValueError) as e:
                raise ValueError("Qwen quantization must be an integer") from e
            sampler_label = str(sampler or minfo.get("default_sampler") or "linear").lower()
            if sampler_label not in _QWEN_SCHEDULERS:
                raise ValueError(f"unsupported Qwen sampler: {sampler_label}")
            actual_loras = sorted(_normalize_loras(list(loras or [])[:16]), key=lambda item: item["path"])
            model_key = minfo.get("id") or model
            _current_qwen_model = model_key
            is_edit = model_key == "qwen-image-edit" or minfo.get("variant") == "edit"
            if not is_edit and ref_paths:
                print(
                    "[qwen] Qwen-Image 2.1 uses plain img2img for references; "
                    "instruction edits require Qwen-Image Edit",
                    flush=True,
                )
                if phase_cb is not None:
                    phase_cb(
                        "preparing",
                        "Qwen 2.1 references are img2img; use Qwen-Image Edit "
                        "for instruction-based edits.",
                    )
            if is_edit and not ref_paths:
                raise ValueError("Qwen-Image Edit requires at least one reference image (up to 3)")
            if is_edit:
                # Qwen-Image Edit has a 60-layer architecture incompatible with Qwen-Image 2.1 32-layer DMD2
                actual_loras = [l for l in actual_loras if not _is_qwen_dmd2_lora(l)]
            elif _should_auto_attach_qwen_dmd2(model_key, steps, controlnet_image_path):
                # The base checkpoint's DMD2 adapter rewrites its schedule for plain
                # txt2img. Turbo already has its own distilled fixed-sigma schedule;
                # attaching the base adapter would also erase its model identity.
                actual_loras = _with_qwen_dmd2(
                    actual_loras, steps, phase_cb, allow_downloads=allow_downloads
                )
            if is_edit and int(steps) <= 4:
                # Qwen-Image-Edit Lightning adapter: 4 steps instead of 25.
                actual_loras = _with_qwen_edit_lightning(actual_loras, steps)
            actual_loras = _enrich_loras_with_registry(actual_loras)
            _check_lora_families(model, actual_loras, minfo)
            actual_loras.sort(key=lambda item: item["path"])
            is_dmd2 = (not is_edit) and any(_is_qwen_dmd2_lora(l) for l in actual_loras)
            if is_dmd2 and int(steps) <= 2:
                sampler_label = "linear"
                guidance = 1.0
            image_id = uuid.uuid4().hex
            fmt = "jpeg" if str(output_format).lower() in ("jpeg", "jpg") else "png"
            raw_image_path = GENERATED_DIR / f"{image_id}.raw.png"
            final_image_path = GENERATED_DIR / f"{image_id}.{fmt}"
            model_path = _qwen_local_model(minfo, allow_downloads=allow_downloads)
            if minfo.get("local_path"):
                # Custom entry: a vanished directory must fail here with the
                # existing friendly validation error, not inside the engine
                # subprocess as a traceback.
                ok_qwen, why_qwen = validate_local_model_dir(model, model_path)
                if not ok_qwen:
                    raise ValueError(f"{minfo.get('label', model)}: {why_qwen}")
            req = {
                "model_id": model_key,
                "is_edit": is_edit,
                "prompt": normalize_qwen_prompt(prompt),
                "negative_prompt": normalize_qwen_prompt(negative_prompt) if negative_prompt else "",
                "width": width,
                "height": height,
                "steps": steps,
                "guidance": guidance if guidance is not None else (minfo.get("default_guidance") or (4.0 if is_edit else 1.0)),
                "seed": seed,
                "sampler": sampler_label,
                "dest": str(raw_image_path),
                "ref_paths": [str(Path(p).resolve()) for p in (ref_paths or [])],
                "image_strength": float(image_strength) if image_strength is not None else (0.6 if ref_paths and not is_edit else None),
                # Qwen-Image 2.1 has no TAESD/TAEF path. Keep the request field
                # for engine-contract compatibility, but never enable it.
                "fast_vae": False,
                "phase_cb": phase_cb is not None,
                "model_path": model_path,
                "quantization": quantization,
                "transparent": bool(transparent) and not is_edit,
                "wired_limit_bytes": _wired_limit_bytes(),
                "loras": actual_loras,
                "dmd2": is_dmd2,
                "liteca_enabled": _effective_liteca_enabled(),
                "liteca_speed_tier": app_settings.get_setting("liteca_speed_tier") or "normal",
                "allow_downloads": bool(allow_downloads),
                "controlnet_image_path": (
                    str(Path(controlnet_image_path).resolve()) if controlnet_image_path else None
                ),
                "controlnet_strength": (
                    round(float(controlnet_strength), 4) if controlnet_strength is not None else None
                ),
                "compute_precision": compute_precision,
                "ssd_stream": _effective_ssd_stream(),
            }
            if phase_cb is not None:
                phase_cb("preparing", "Preparing prompt & Qwen-Image 2.1 subprocess...")
            _cancel_event.clear()
            engine = Path(__file__).parent / "qwen_engine.py"
            repo_python = Path(__file__).resolve().parent.parent / "venv" / "bin" / "python"
            python_exe = str(repo_python) if repo_python.exists() else sys.executable

            def _attempt():
                global _qwen_process, _qwen_reader_messages, _qwen_reader_done
                global _qwen_reader_thread, _qwen_stderr_done, _qwen_stderr_thread
                proc = _qwen_process
                if proc is not None and not _qwen_process_is_healthy():
                    _kill_qwen_process()
                    proc = None
                if proc is None:
                    if not _cleanup_stale_qwen_daemon():
                        raise RuntimeError("could not verify the previous Qwen daemon")
                    _qwen_stderr_tail.clear()
                    env = _python_subprocess_env({"DIFFUSIONBEAR_QWEN_LOCK": str(_QWEN_ENGINE_LOCK)})
                    proc = subprocess.Popen(
                        [python_exe, str(engine), "--serve",
                         "--parent-pid", str(os.getpid())],
                        stdin=subprocess.PIPE,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.PIPE,
                        text=False,
                        bufsize=0,
                        start_new_session=True,
                        cwd=str(Path(__file__).resolve().parent),
                        env=env,
                    )
                    proc._mlx_process_group = True
                    _qwen_process = proc
                    _write_qwen_pid(proc.pid)
                    _qwen_reader_messages, _qwen_reader_done, _qwen_reader_thread = _start_json_reader(proc)
                    _qwen_stderr_done, _qwen_stderr_thread = _start_stderr_reader(proc, _qwen_stderr_tail)
                _write_process_request(
                    proc,
                    (json.dumps(req, separators=(",", ":")) + "\n").encode("utf-8"),
                    (cancel_event, _cancel_event),
                    _engine_timeout("QWEN_ENGINE_TIMEOUT_S"),
                )
                payload_result = None
                while True:
                    line = _read_engine_message(
                        proc,
                        _qwen_reader_messages,
                        _qwen_reader_done,
                        (cancel_event, _cancel_event),
                        _engine_timeout("QWEN_ENGINE_TIMEOUT_S"),
                        "Qwen engine",
                        _qwen_stderr_tail,
                    )
                    if line is None:
                        err = "".join(_qwen_stderr_tail)[-2000:] or "EOF on stdout"
                        raise RuntimeError(f"Qwen engine died: {err}")
                    try:
                        payload = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if not isinstance(payload, dict):
                        continue
                    if "progress" in payload:
                        step = payload["progress"].get("step")
                        if progress_cb is not None and isinstance(step, int):
                            progress_cb(max(0, step - 1))
                    elif "phase" in payload:
                        if phase_cb is not None:
                            phase_cb(str(payload["phase"]), str(payload.get("detail", "")))
                    elif "diag" in payload:
                        print(f"[qwen-engine diag] {json.dumps(payload)}", flush=True)
                    elif payload.get("status") == "ready":
                        continue
                    elif (
                        payload.get("status") in ("success", "done", "ok")
                        or payload.get("ok") is True
                        or "error" in payload
                        or "inference_time" in payload
                        or "generation_time" in payload
                    ):
                        payload_result = payload
                        break
                if payload_result is None:
                    err = "".join(_qwen_stderr_tail)[-2000:] or "no result received"
                    raise RuntimeError(f"Qwen engine returned no result: {err}")
                if payload_result.get("error"):
                    raise RuntimeError(str(payload_result["error"]))
                return payload_result

            def _restart_after_metal_failure():
                _kill_qwen_process()
                if raw_image_path is not None:
                    try:
                        raw_image_path.unlink()
                    except OSError:
                        pass
                print(
                    "[qwen] Metal compiler failure; restarting engine and retrying once",
                    flush=True,
                )
                time.sleep(1.0)

            result = _run_with_metal_retry(_attempt, _restart_after_metal_failure)
            if phase_cb is not None:
                phase_cb("saving", "Finalizing image and metadata...")
            with Image.open(raw_image_path) as source:
                image = source.copy()
            actual_w = int(result.get("width", image.width))
            actual_h = int(result.get("height", image.height))
            if image.size != (actual_w, actual_h):
                raise RuntimeError(
                    f"Qwen returned {image.width}x{image.height}, expected {actual_w}x{actual_h}"
                )
            actual_sampler = result.get("sampler") or sampler_label
            actual_guidance = float(result.get("guidance", guidance if guidance is not None else 1.0))
            actual_quantization = result.get("quantization", quantization)
            meta = {
                "id": image_id,
                "prompt": prompt,
                "negative_prompt": negative_prompt or "",
                "sampler": actual_sampler,
                "scheduler": result.get("scheduler"),
                "width": actual_w,
                "height": actual_h,
                "steps": int(result.get("steps", steps)),
                "guidance": actual_guidance,
                "seed": seed,
                "quantization": actual_quantization,
                "loras": actual_loras,
                "generation_time": result["generation_time"],
                "load_time": result.get("load_time", 0.0),
                "created_at": time.time(),
                "software": "DiffusionBear",
                "generator": "DiffusionBear",
                "artist": app_settings.metadata_artist(),
                "tags": [],
                "file": final_image_path.name,
                "model": _sidecar_model_value(minfo, model),
                "engine": "qwen",
                "reference_images": [Path(p).name for p in (ref_paths or [])],
                "stealth": stealth,
                "format": fmt,
                "transparent": bool(transparent) and not is_edit,
                "fast_vae": False,
                "tiled_vae": bool(result.get("tiled_vae")),
                "memory_policy": engine_memory.policy_label("qwen", actual_w, actual_h),
                **_metrology_fields(
                    compute_precision=result.get("compute_precision"),
                    vae_mode="tiled" if bool(result.get("tiled_vae")) else "untiled",
                    compile_state=result.get("compile_state", "eager"),
                ),
            }
            if result.get("guidance_requested") is not None:
                meta["guidance_requested"] = float(result["guidance_requested"])
            if result.get("scheduler_requested") is not None:
                meta["scheduler_requested"] = str(result["scheduler_requested"])
            if result.get("memory_peaks") is not None:
                meta["memory_peaks"] = result["memory_peaks"]
            if ref_paths:
                effective_strength = float(image_strength) if image_strength is not None else 0.6
                meta["reference_strength"] = round(effective_strength, 3)
            if controlnet_image_path:
                meta["controlnet_image"] = Path(controlnet_image_path).name
                meta["controlnet_strength"] = round(
                    float(controlnet_strength) if controlnet_strength is not None else 1.0, 3
                )
            if minfo.get("civitai_version_id"):
                meta["modelVersionId"] = minfo["civitai_version_id"]
            if minfo.get("civitai_model_id"):
                meta["modelId"] = minfo["civitai_model_id"]
            if minfo.get("civitai_model_name"):
                meta["model_label"] = minfo["civitai_model_name"]
            if minfo.get("civitai_version_name"):
                meta["modelVersionName"] = minfo["civitai_version_name"]
            save_image_with_metadata(
                image=image,
                dest_path=final_image_path,
                meta=meta,
                output_format=fmt,
                stealth=stealth,
            )
            atomic_write_json(GENERATED_DIR / f"{image_id}.json", meta)
            gc.collect()
            return engine_metrics.record_engine_result(meta)
        except Exception:
            # A failed request leaves the daemon in an unknown state (it may be
            # mid-graph or holding a bad tiling config), so drop it and let the
            # next generation pay a cold load rather than inherit the damage.
            _kill_qwen_process()
            raise
        finally:
            if not _qwen_process_is_healthy():
                _kill_qwen_process()
            else:
                _arm_qwen_watchdog()
            if raw_image_path is not None:
                try:
                    raw_image_path.unlink()
                except OSError:
                    pass



MOSS_ADAPTER_FILES = ("lora.safetensors", "time_embedding.safetensors", "dataspace.safetensors")

# Step-distillation adapters, in ascending NFE order. Short runs on
# moss-image-sft auto-select one (krea2-turbo precedent), because a 4- or
# 8-step stock run is strictly worse than its DMD adapter: less compute for
# the same schedule family. Base has no distributed adapter yet. Third field
# is the public HF repo a missing kit can be fetched from: both repos ship
# exactly the three kit files under these names. A missing kit used to make
# auto-selection silently fall back to the stock schedule, which at 4-8 steps
# with CFG 3 produces garbage — the kinds of ugly 4- and 8-step outputs from
# the test-MC session of 2026-10-20.
MOSS_AUTO_DMD = (
    (8, "moss_distill/lodestones-8step", "lodestones/MOSS-Image-SFT-8-steps-dmd"),
)

# 4-step runs use a plain LoRA instead of a DMD kit (the darask0 kit was
# withdrawn from HF in 2026-11). It is trained on the stock scheduler's own
# 4-step sigmas (1.0, 0.91, 0.717, 0.024) at CFG 1, so it runs on the stock
# sampler with no dataspace / time-embedding siblings. Apache 2.0.
MOSS_4STEP_LORA_REPO = "lvladikov/MOSS-SFT-Distill-4step-LoRA"
MOSS_4STEP_LORA_FILENAME = "moss_sft_4step_rank_64_lora.safetensors"
MOSS_4STEP_LORA_DIR = "moss_distill/lvladikov-4step"
MOSS_4STEP_LORA_STEPS = 4

MOSS_DMD_ADAPTER_REPOS = {rel: repo for _, rel, repo in MOSS_AUTO_DMD}

# Decommissioned official LoRAs / distillation kits:
# - darask0/MOSS-Image_4-step_adapter_lora (moss_distill/darask0-4step):
#   decommissioned in v0.5.1 (PR #42, 2026-11) — withdrawn from Hugging Face
#   (HTTP 401), replaced by lvladikov/MOSS-SFT-Distill-4step-LoRA.
# - Legacy top-level lora_files/MOSS-Image-SFT-8-steps-dmd/ (containing
#   lora.safetensors + lora_latest.safetensors): decommissioned in v0.5.1 —
#   superseded by moss_distill/lodestones-8step/.


def _ensure_moss_dmd_adapter(target_dir, repo, phase_cb=None) -> str | None:
    """Download a missing MOSS step-distillation adapter kit into target_dir.

    Both public kits ship exactly the three files the engine expects
    (lora.safetensors + time_embedding.safetensors + dataspace.safetensors),
    so a missing kit is fetched as a unit (~1.24 GB for the 1.19 GB lora).
    hf_hub_download resumes and skips files that are already there, so a
    half-installed kit completes instead of re-downloading. Returns the
    directory on success, None on any failure (offline, repo gone) so the run
    falls back to the stock schedule instead of dying.
    """
    if not repo:
        return None
    if phase_cb is not None:
        phase_cb("download", f"MOSS: fetching DMD adapter from {repo}...")
    try:
        from huggingface_hub import hf_hub_download
        import hf_service
        token = hf_service.get_hf_token()
        d = Path(target_dir)
        d.mkdir(parents=True, exist_ok=True, mode=0o755)
        for name in MOSS_ADAPTER_FILES:
            hf_hub_download(
                repo_id=repo,
                filename=name,
                local_dir=str(d),
                token=token,
            )
        if not all((d / name).is_file() for name in MOSS_ADAPTER_FILES):
            raise RuntimeError("missing adapter files after download")
        return str(d)
    except Exception as exc:
        print(f"[moss-dmd] adapter download failed ({repo}): {exc}", flush=True)
        if phase_cb is not None:
            phase_cb("download", f"MOSS adapter download failed: {exc}")
        return None


def _auto_dmd_adapter(model_id: str, steps, mode: str = "auto",
                      download_missing: bool = False, phase_cb=None) -> str | None:
    """Adapter dir to select for a moss-image-sft run, or None.

    Testable without spawning the engine (same rationale as
    _sdxl_lightning_injection). mode="auto" follows the run length (small =
    smallest sufficient NFE); mode="dmd4"/"dmd8" forces that adapter regardless
    of steps (the engine clamps steps to the adapter's code count); mode="stock"
    never auto-selects. None when the adapter files are missing on disk, the
    model is not the SFT checkpoint, or nothing applies. With
    download_missing=True a missing kit is fetched from its public repo first
    (kept off the default so the pure selection logic stays unit-testable
    without network).
    """
    if model_id != "moss-image-sft":
        return None
    if mode == "stock":
        return None
    if mode in ("auto", "dmd4", "dmd8"):
        pass
    else:
        raise ValueError(f"unknown moss distillation mode: {mode!r}")
    wanted: int | None
    if mode == "auto":
        if not steps:
            return None
        try:
            requested = int(steps)
        except (TypeError, ValueError):
            return None
        if requested > 8:
            return None
        wanted = next((n for n, _, _ in MOSS_AUTO_DMD if requested <= n), None)
        if wanted is None:
            return None
    else:
        wanted = 4 if mode == "dmd4" else 8
    # The nearest adapter at or above the requested NFE: a DMD kit run with
    # fewer steps than it was distilled for still beats the stock schedule.
    candidates = [(nfe, rel, repo) for nfe, rel, repo in MOSS_AUTO_DMD if nfe >= wanted]
    for _, rel, _ in candidates:
        d = ASSET_DIR / "lora_files" / rel
        if all((d / name).is_file() for name in MOSS_ADAPTER_FILES):
            return str(d)
    if download_missing:
        for _, rel, repo in candidates:
            if not repo:
                continue
            fetched = _ensure_moss_dmd_adapter(ASSET_DIR / "lora_files" / rel, repo, phase_cb)
            if fetched and all((Path(fetched) / name).is_file() for name in MOSS_ADAPTER_FILES):
                return fetched
    return None


def _ensure_moss_4step_lora(target_dir: Path, phase_cb=None) -> str | None:
    """Download the MOSS-Image SFT 4-step LoRA file into target_dir."""
    if phase_cb is not None:
        phase_cb("download", f"MOSS: fetching 4-step LoRA from {MOSS_4STEP_LORA_REPO}...")
    try:
        from huggingface_hub import hf_hub_download
        import hf_service
        token = hf_service.get_hf_token()
        d = Path(target_dir)
        d.mkdir(parents=True, exist_ok=True, mode=0o755)
        hf_hub_download(
            repo_id=MOSS_4STEP_LORA_REPO,
            filename=MOSS_4STEP_LORA_FILENAME,
            local_dir=str(d),
            token=token,
        )
        out = d / MOSS_4STEP_LORA_FILENAME
        if not out.is_file():
            raise RuntimeError(f"missing {MOSS_4STEP_LORA_FILENAME} after download")
        return str(out)
    except Exception as exc:
        print(f"[moss-4step] LoRA download failed ({MOSS_4STEP_LORA_REPO}): {exc}", flush=True)
        if phase_cb is not None:
            phase_cb("download", f"MOSS 4-step LoRA download failed: {exc}")
        return None


def _auto_moss_4step_lora(model_id: str, steps, mode: str = "auto",
                          download_missing: bool = False, phase_cb=None) -> str | None:
    """4-step LoRA path for a moss-image-sft run, or None.

    mode="auto" selects it for runs of 4 steps or fewer, mode="dmd4" always;
    "dmd8" and "stock" never do. None also when the file is missing and
    download_missing is False (or the download fails), so the caller can fall
    back to the 8-step DMD kit.
    """
    if model_id != "moss-image-sft" or mode in ("stock", "dmd8"):
        return None
    if mode not in ("auto", "dmd4"):
        raise ValueError(f"unknown moss distillation mode: {mode!r}")
    if mode == "auto":
        try:
            requested = int(steps)
        except (TypeError, ValueError):
            return None
        if requested <= 0 or requested > MOSS_4STEP_LORA_STEPS:
            return None
    target_dir = ASSET_DIR / "lora_files" / MOSS_4STEP_LORA_DIR
    cand = target_dir / MOSS_4STEP_LORA_FILENAME
    if cand.is_file():
        return str(cand)
    if download_missing:
        return _ensure_moss_4step_lora(target_dir, phase_cb=phase_cb)
    return None


KROMOSS_DMD2_REPO = "Ouinche/kromoss-mlx-q4"
KROMOSS_DMD2_LORA_FILENAME = "8-steps-dmd2-lora.safetensors"


def _ensure_kromoss_dmd_lora(target_dir: Path, phase_cb=None) -> str | None:
    """Download Kromoss's 8-step DMD2 LoRA file into target_dir."""
    if phase_cb is not None:
        phase_cb("download", f"Kromoss: fetching 8-step DMD2 LoRA from {KROMOSS_DMD2_REPO}...")
    try:
        from huggingface_hub import hf_hub_download
        import hf_service
        token = hf_service.get_hf_token()
        d = Path(target_dir)
        d.mkdir(parents=True, exist_ok=True, mode=0o755)
        hf_hub_download(
            repo_id=KROMOSS_DMD2_REPO,
            filename=KROMOSS_DMD2_LORA_FILENAME,
            local_dir=str(d),
            token=token,
        )
        out = d / KROMOSS_DMD2_LORA_FILENAME
        if not out.is_file():
            raise RuntimeError("missing 8-steps-dmd2-lora.safetensors after download")
        return str(out)
    except Exception as exc:
        print(f"[kromoss-dmd2] LoRA download failed ({KROMOSS_DMD2_REPO}): {exc}", flush=True)
        if phase_cb is not None:
            phase_cb("download", f"Kromoss DMD2 LoRA download failed: {exc}")
        return None


def _auto_kromoss_dmd_lora(
    model_id: str,
    steps,
    mode: str = "auto",
    download_missing: bool = False,
    phase_cb=None,
) -> str | None:
    """Return 8-steps-dmd2-lora.safetensors path for Kromoss, or None."""
    if model_id != "kromoss":
        return None
    if mode == "stock":
        return None
    if mode not in ("auto", "dmd8"):
        raise ValueError(f"unknown kromoss distillation mode: {mode!r}")
    if mode == "auto":
        if not steps:
            return None
        try:
            requested = int(steps)
        except (TypeError, ValueError):
            return None
        if requested > 8:
            return None

    local_model = resolve_local_model_path("kromoss")
    candidates = []
    if local_model is not None and local_model.is_dir():
        candidates.append(local_model)
    candidates.extend([
        ASSET_DIR / "models" / "kromoss",
        ASSET_DIR / "lora_files" / "moss_distill" / "kromoss-8step",
    ])
    for cand_dir in candidates:
        cand = cand_dir / KROMOSS_DMD2_LORA_FILENAME
        if cand.is_file():
            return str(cand)
    if download_missing:
        target_dir = local_model if (local_model is not None and local_model.is_dir()) else (
            ASSET_DIR / "lora_files" / "moss_distill" / "kromoss-8step"
        )
        return _ensure_kromoss_dmd_lora(target_dir, phase_cb=phase_cb)
    return None


def _moss_adapter_dir(loras: list[dict] | None) -> str:
    """Distilled-adapter directory for a MOSS request, or "".

    The 8-step DMD adapter is a *directory* (lora.safetensors +
    time_embedding.safetensors + dataspace.safetensors), not a bare LoRA file:
    the dataspace sampler and the fp32 step embedder live beside the adapter
    weights. The presence of those siblings next to a selected LoRA is what
    marks a request as distilled, so the engine can switch sampler and embedder.
    """
    for lora in loras or []:
        parent = Path(str(lora.get("path", ""))).expanduser().parent
        if all((parent / name).is_file() for name in MOSS_ADAPTER_FILES):
            return str(parent)
    return ""


def _generate_moss_subprocess(prompt, width, height, steps, guidance, seed,
                              progress_cb=None, phase_cb=None, model="moss-image-sft",
                              cancel_event=None, negative_prompt="", sampler=None,
                              ref_paths=None, image_strength=None, quantization=4,
                              output_format="png", stealth=False, fast_vae=False,
                              spatial_boxes=None, loras=None, moss_distill="auto",
                              allow_downloads=False, compute_precision=None,
                              mossfet_vae=False):
    global _moss_process, _moss_reader_messages, _moss_reader_done, _moss_reader_thread
    global _moss_stderr_thread, _moss_stderr_done
    raw_image_path = None
    with _lock:
        _kill_sdxl_daemon()
        _kill_qwen_process()
        _kill_fibo_daemon()
        _cancel_mflux_watchdog()
        _cancel_moss_watchdog()
        try:
            _drop_mflux_pipeline()
            minfo = get_model_info(model) or {}
            seed = seed if seed is not None else int(time.time())
            eff_guidance = guidance if guidance is not None else (minfo.get("default_guidance") or 3.0)
            eff_steps = steps if steps is not None else (minfo.get("default_steps") or 50)

            image_id = uuid.uuid4().hex
            fmt = "jpeg" if str(output_format).lower() in ("jpeg", "jpg") else "png"
            raw_image_path = GENERATED_DIR / f"{image_id}.raw.png"
            final_image_path = GENERATED_DIR / f"{image_id}.{fmt}"

            # Resolve local model path or repo
            local = resolve_local_model_path(model)
            model_path = str(local) if local is not None else (minfo.get("repo") or "OpenMOSS-Team/MOSS-Image-SFT")

            if ref_paths:
                print(f"[generator] MOSS-Image is a text/layout diffusion model and does not accept image references; ignoring {len(ref_paths)} reference path(s)", flush=True)

            effective_prompt = prompt
            if spatial_boxes and '"bbox_format"' not in prompt:
                from spatial_boxes import compose_moss_bbox_prompt
                effective_prompt = compose_moss_bbox_prompt(prompt, spatial_boxes, width=width, height=height)

            moss_loras = [
                {"path": str(l["path"]), "scale": float(l.get("scale", 1.0) or 1.0)}
                for l in (loras or [])
                if isinstance(l, dict) and l.get("path") and str(l.get("format", "MOSS")).upper() in ("MOSS", "")
            ]
            # The 4-step LoRA is auto-managed: a reused image carries it in its
            # LoRA list, but only the distillation mode decides whether it applies.
            managed_step_lora = (ASSET_DIR / "lora_files" / MOSS_4STEP_LORA_DIR / MOSS_4STEP_LORA_FILENAME).resolve()
            moss_loras = [e for e in moss_loras if Path(e["path"]).expanduser().resolve() != managed_step_lora]
            moss_adapter_dir = _moss_adapter_dir(moss_loras)
            moss_step_lora = ""
            if not moss_adapter_dir:
                moss_step_lora = _auto_moss_4step_lora(
                    model, eff_steps, moss_distill,
                    download_missing=bool(allow_downloads), phase_cb=phase_cb,
                ) or ""
            if moss_step_lora:
                # A user-imported copy of the same file already carries the accelerator.
                if not any(Path(e["path"]).name == MOSS_4STEP_LORA_FILENAME for e in moss_loras):
                    moss_loras = moss_loras + [{"path": moss_step_lora, "scale": 1.0}]
                # The LoRA only holds at the 4 sigmas it was trained on, CFG-free.
                eff_steps = MOSS_4STEP_LORA_STEPS
                eff_guidance = 1.0
            elif not moss_adapter_dir:
                auto_dmd = _auto_dmd_adapter(
                    model, eff_steps, moss_distill,
                    download_missing=bool(allow_downloads), phase_cb=phase_cb,
                )
                needs_adapter = (
                    model == "moss-image-sft"
                    and moss_distill != "stock"
                    and (moss_distill in ("dmd4", "dmd8") or int(eff_steps) <= 8)
                )
                if needs_adapter and not auto_dmd:
                    raise DownloadConsentRequired(
                        "MOSS needs its step-distillation adapter, which is not installed yet. "
                        "Allow the download to fetch it from Hugging Face, or set the "
                        "accelerator to Off.",
                        model_id=model,
                    )
                if auto_dmd:
                    # Short-run auto-selection (krea2-turbo precedent): a
                    # 4-8 step stock run is strictly worse than its DMD
                    # adapter, so the adapter wins the hide.
                    moss_adapter_dir = auto_dmd
                    moss_loras = moss_loras + [
                        {"path": str(auto_dmd + "/lora.safetensors"), "scale": 1.0}
                    ]
            if moss_adapter_dir:
                # DMD/DMAD adapters sample CFG-free: the t=1 vector is folded
                # into the step embedder and the dataspace codes replace the
                # schedule, so a guidance > 1 would just add a wasted pass.
                eff_guidance = 1.0
            elif model == "kromoss":
                auto_kromoss = _auto_kromoss_dmd_lora(
                    model, eff_steps, moss_distill,
                    download_missing=bool(allow_downloads), phase_cb=phase_cb,
                )
                needs_kromoss_lora = (
                    moss_distill != "stock"
                    and (moss_distill == "dmd8" or int(eff_steps) <= 8)
                )
                if needs_kromoss_lora and not auto_kromoss:
                    raise DownloadConsentRequired(
                        "Kromoss needs its 8-step DMD2 LoRA, which is not installed yet. "
                        "Allow the download to fetch it from Hugging Face, or set the "
                        "accelerator to Off.",
                        model_id=model,
                    )
                if auto_kromoss:
                    if not any(Path(str(entry["path"])).name == KROMOSS_DMD2_LORA_FILENAME for entry in moss_loras):
                        moss_loras = moss_loras + [{"path": auto_kromoss, "scale": 1.0}]
                    eff_guidance = 1.0
                    if moss_distill == "dmd8":
                        eff_steps = 8

            req = {
                "prompt": effective_prompt,
                "negative_prompt": negative_prompt or "",
                "width": width,
                "height": height,
                "steps": eff_steps,
                "guidance": eff_guidance,
                "seed": seed,
                "dest": str(raw_image_path),
                "model_path": model_path,
                "model_id": model,
                "loras": moss_loras,
                "adapter_dir": moss_adapter_dir,
                "sampler": sampler if sampler_is_custom(sampler) else None,
                "phase_cb": phase_cb is not None,
                "allow_downloads": bool(allow_downloads),
                "compute_precision": compute_precision,
                "liteca_enabled": _effective_liteca_enabled(),
                "liteca_speed_tier": app_settings.get_setting("liteca_speed_tier") or "normal",
                "mossfet_vae": bool(mossfet_vae) and bool(minfo.get("supports_mossfet_vae")),
            }

            if phase_cb is not None:
                phase_cb("preparing", "Preparing prompt & MOSS-Image engine...")

            _cancel_event.clear()
            engine_script = Path(__file__).parent / "moss_engine.py"
            _moss_stderr_tail.clear()
            repo_python = Path(__file__).resolve().parent.parent / "venv" / "bin" / "python"
            python_exe = str(repo_python) if repo_python.exists() else sys.executable

            proc = _moss_process
            if proc is None or proc.poll() is not None:
                if not _cleanup_stale_moss_daemon():
                    raise RuntimeError("could not verify the previous MOSS daemon")
                proc = subprocess.Popen(
                    [python_exe, str(engine_script), "--serve",
                     "--parent-pid", str(os.getpid())],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=False,
                    bufsize=0,
                    start_new_session=True,
                    cwd=str(Path(__file__).resolve().parent),
                    env=_python_subprocess_env(),
                )
                proc._mlx_process_group = True
                _moss_process = proc
                _write_moss_pid(proc.pid)
                _moss_reader_messages, _moss_reader_done, _moss_reader_thread = _start_json_reader(proc)
                _moss_stderr_done, _moss_stderr_thread = _start_stderr_reader(proc, _moss_stderr_tail)

            _write_process_request(
                proc,
                (json.dumps(req, separators=(",", ":")) + "\n").encode("utf-8"),
                (cancel_event, _cancel_event),
                _engine_timeout("MOSS_ENGINE_TIMEOUT_S"),
            )
            result = None
            while True:
                line = _read_engine_message(
                    proc,
                    _moss_reader_messages,
                    _moss_reader_done,
                    (cancel_event, _cancel_event),
                    _engine_timeout("MOSS_ENGINE_TIMEOUT_S"),
                    "MOSS engine",
                    _moss_stderr_tail,
                )
                if line is None:
                    err = "".join(_moss_stderr_tail)[-2000:] or "EOF on stdout"
                    raise RuntimeError(f"MOSS engine died: {err}")
                try:
                    payload = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not isinstance(payload, dict):
                    continue
                # The daemon announces itself with {"status": "ready"} (and answers
                # ping with "pong"); without this skip the parent accepted that
                # message as the final result -- before any image existed -- and
                # crashed opening the .raw.png with FileNotFoundError.
                if payload.get("status") in ("ready", "pong"):
                    continue
                if "progress" in payload:
                    step = payload["progress"].get("step")
                    if progress_cb is not None and isinstance(step, int):
                        progress_cb(max(0, step - 1))
                elif "phase" in payload:
                    if phase_cb is not None:
                        phase_cb(str(payload["phase"]), str(payload.get("detail", "")))
                elif "diag" in payload:
                    print(f"[moss-engine diag] {json.dumps(payload)}", flush=True)
                    continue
                elif payload.get("status") == "success" or "error" in payload or "width" in payload or "generation_time" in payload or "dest_size" in payload:
                    result = payload
                    break
                else:
                    print(f"[moss-engine unhandled] {json.dumps(payload)}", flush=True)
                    continue

            if result is None:
                err = "".join(_moss_stderr_tail)[-2000:] or "no result received"
                raise RuntimeError(f"MOSS engine returned no result: {err}")
            if result.get("error"):
                raise RuntimeError(str(result["error"]))

            if phase_cb is not None:
                phase_cb("saving", "Finalizing image and metadata...")

            # Sounds cheap fails silent: the daemon sends success only after its
            # own save, so a missing raw here means the write did not survive
            # (external volume hiccup, half-write visible race). Surface the
            # engine's own stderr instead of a bare [Errno 2] at Image.open --
            # and the file name, so the user's bug report contains the answer.
            if not raw_image_path.exists() or raw_image_path.stat().st_size == 0:
                _engine_tail = "".join(_moss_stderr_tail)[-800:]
                raise RuntimeError(
                    "MOSS engine claimed success but never wrote the image to "
                    f"{raw_image_path.name} "
                    f"({raw_image_path}, engine stderr: "
                    f"{_engine_tail or 'empty'}): "
                    f"result={json.dumps(result, default=str)}")

            with Image.open(raw_image_path) as source:
                image = source.copy()

            actual_w = int(result.get("width", image.width))
            actual_h = int(result.get("height", image.height))
            meta = {
                "id": image_id,
                "prompt": prompt,
                "negative_prompt": negative_prompt or "",
                "sampler": result.get("sampler", "flow_match_euler_discrete"),
                "scheduler": "flow_match_euler_discrete",
                "width": actual_w,
                "height": actual_h,
                "steps": int(result.get("steps", eff_steps)),
                "guidance": float(result.get("guidance", eff_guidance)),
                "seed": seed,
                "quantization": None,
                "loras": moss_loras,
                "generation_time": result.get("generation_time", 0.0),
                "load_time": result.get("load_time", 0.0),
                "created_at": time.time(),
                "software": "DiffusionBear",
                "generator": "DiffusionBear",
                "artist": app_settings.metadata_artist(),
                "tags": [],
                "file": final_image_path.name,
                "model": _sidecar_model_value(minfo, model),
                "engine": "moss",
                "reference_images": [Path(p).name for p in (ref_paths or [])],
                "stealth": stealth,
                "format": fmt,
                "fast_vae": False,
                "mossfet_vae": bool(mossfet_vae) and bool(minfo.get("supports_mossfet_vae")),
                "tiled_vae": False,
                "memory_policy": engine_memory.policy_label("moss", actual_w, actual_h) + (
                    " / 3-stage" if os.environ.get("DIFFUSIONBEAR_MOSS_STAGED", "1") != "0" else ""
                ),
                **_metrology_fields(
                    compute_precision=result.get("compute_precision") or _resolve_compute_precision(compute_precision)[1],
                    vae_mode="strips",
                    compile_state=result.get("compile_state", "unknown"),
                ),
            }
            if result.get("memory_peaks") is not None:
                meta["memory_peaks"] = result["memory_peaks"]
            if spatial_boxes:
                meta["spatial_boxes"] = spatial_boxes
            if moss_step_lora:
                meta["moss_step_lora"] = MOSS_4STEP_LORA_REPO
            if moss_adapter_dir or moss_step_lora:
                if moss_adapter_dir:
                    meta["adapter_dir"] = moss_adapter_dir
                if moss_distill and moss_distill != "auto":
                    meta["moss_distill"] = moss_distill

            save_image_with_metadata(
                image=image,
                dest_path=final_image_path,
                meta=meta,
                output_format=fmt,
                stealth=stealth,
            )
            atomic_write_json(GENERATED_DIR / f"{image_id}.json", meta)
            gc.collect()
            return engine_metrics.record_engine_result(meta)
        except Exception:
            _kill_moss_process()
            raise
        finally:
            if not _moss_process_is_healthy():
                _kill_moss_process()
            else:
                _arm_moss_watchdog()
            if raw_image_path is not None:
                try:
                    raw_image_path.unlink()
                except OSError:
                    pass


_FIBO_PID_FILE = DATA_DIR / ".tmp" / "fibo_daemon.pid"
_fibo_daemon = None
_fibo_reader_messages = None
_fibo_reader_done = None
_fibo_reader_thread = None
_fibo_stderr_thread = None
_fibo_stderr_done = None
_fibo_stderr_tail = collections.deque(maxlen=100)
_fibo_watchdog = None
_fibo_idle_since = None
FIBO_IDLE_KILL_S = 300


def _fibo_idle_kill_s() -> int:
    v = app_settings.get_setting("idle_kill_s_fibo")
    if v is None:
        return FIBO_IDLE_KILL_S
    return max(0, int(v))


def _cancel_fibo_watchdog():
    global _fibo_watchdog, _fibo_idle_since
    if _fibo_watchdog is not None:
        _fibo_watchdog.cancel()
        _fibo_watchdog = None
    _fibo_idle_since = None


def _arm_fibo_watchdog():
    global _fibo_watchdog, _fibo_idle_since
    idle_s = _fibo_idle_kill_s()
    proc = _fibo_daemon
    if idle_s <= 0 or proc is None or proc.poll() is not None:
        _cancel_fibo_watchdog()
        return
    if _fibo_watchdog is not None:
        _fibo_watchdog.cancel()
    _fibo_idle_since = time.time()
    timer_ref = [None]

    def _on_timeout():
        global _fibo_daemon, _fibo_watchdog, _fibo_idle_since
        with _lock:
            if _fibo_watchdog is not timer_ref[0] or _fibo_daemon is not proc:
                return
            _kill_fibo_daemon()

    t = threading.Timer(idle_s, _on_timeout)
    t.daemon = True
    timer_ref[0] = t
    _fibo_watchdog = t
    t.start()


def _read_fibo_pid() -> int | None:
    return _read_daemon_pid(_FIBO_PID_FILE)


def _write_fibo_pid(pid: int):
    _write_daemon_pid(_FIBO_PID_FILE, pid)


def _remove_fibo_pid(pid: int | None = None):
    _remove_daemon_pid(_FIBO_PID_FILE, pid)


def _cleanup_stale_fibo_daemon() -> bool:
    """Reap a FIBO daemon left behind by a crashed parent."""
    return _cleanup_stale_daemon_pid(_FIBO_PID_FILE, "fibo_engine.py", kill_fn=os.kill, run_fn=subprocess.run)


def _find_fibo_python() -> str:
    if "FIBO_PYTHON" in os.environ and os.path.exists(os.environ["FIBO_PYTHON"]):
        return os.environ["FIBO_PYTHON"]
    # FIBO runs in the main venv; a leftover venv-fibo/ predates the single dependency set.
    return sys.executable


def _fibo_process_is_healthy() -> bool:
    proc = _fibo_daemon
    if proc is None or proc.stdin is None:
        return False
    try:
        if proc.poll() is not None:
            return False
    except Exception:
        return False
    return _fibo_reader_messages is not None and not _fibo_reader_done.is_set()


def _kill_fibo_daemon():
    global _fibo_daemon, _fibo_reader_messages, _fibo_reader_done, _fibo_reader_thread
    global _fibo_stderr_thread, _fibo_stderr_done
    _cancel_fibo_watchdog()
    proc = _fibo_daemon
    if proc is not None:
        _terminate_process(proc)
        _remove_fibo_pid(proc.pid)
    _join_reader(_fibo_stderr_thread)
    _join_reader(_fibo_reader_thread)
    if _fibo_daemon is proc:
        _fibo_daemon = None
    _fibo_reader_messages = None
    _fibo_reader_done = None
    _fibo_reader_thread = None
    _fibo_stderr_thread = None
    _fibo_stderr_done = None
    if proc is not None:
        gc.collect()
        try:
            import mlx.core as mx
            mx.clear_cache()
        except Exception:
            pass


def _get_fibo_daemon():
    global _fibo_daemon, _fibo_reader_messages, _fibo_reader_done, _fibo_reader_thread
    global _fibo_stderr_thread, _fibo_stderr_done
    if _fibo_daemon is not None and _fibo_daemon.poll() is None:
        return _fibo_daemon
    if _fibo_daemon is not None:
        _kill_fibo_daemon()
    if not _cleanup_stale_fibo_daemon():
        raise RuntimeError("could not verify the previous FIBO daemon")
    script = Path(__file__).parent / "fibo_engine.py"
    python_exe = _find_fibo_python()
    _fibo_stderr_tail.clear()
    proc = subprocess.Popen(
        [python_exe, str(script), "--serve",
         "--parent-pid", str(os.getpid())],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=False,
        bufsize=0,
        start_new_session=True,
        cwd=str(Path(__file__).resolve().parent),
        env=_python_subprocess_env(),
    )
    proc._mlx_process_group = True
    _write_fibo_pid(proc.pid)
    _fibo_daemon = proc
    _fibo_reader_messages, _fibo_reader_done, _fibo_reader_thread = _start_json_reader(proc)
    _fibo_stderr_done, _fibo_stderr_thread = _start_stderr_reader(proc, _fibo_stderr_tail)
    return proc


def _generate_fibo2_subprocess(prompt, width, height, steps, seed,
                               progress_cb=None, phase_cb=None, model="fibo2-turbo",
                               cancel_event=None, output_format="png", stealth=False,
                               ref_paths=None, image_strength=None, mask_path=None,
                               compute_precision=None):
    global _fibo_daemon, _fibo_reader_messages, _fibo_reader_done, _fibo_reader_thread
    global _fibo_stderr_thread, _fibo_stderr_done
    raw_image_path = None
    with _lock:
        _evict_other_engines("fibo2")
        _cancel_mflux_watchdog()
        _cancel_fibo_watchdog()
        try:
            _drop_mflux_pipeline()
            minfo = get_model_info(model) or {}
            seed = seed if seed is not None else int(time.time())
            eff_steps = steps if steps is not None else (minfo.get("default_steps") or 4)

            image_id = uuid.uuid4().hex
            fmt = "jpeg" if str(output_format).lower() in ("jpeg", "jpg") else "png"
            raw_image_path = GENERATED_DIR / f"{image_id}.raw.png"
            final_image_path = GENERATED_DIR / f"{image_id}.{fmt}"

            local = resolve_local_model_path(model)
            model_path = str(local) if local is not None else ""

            clean_ref_paths = [str(p) for p in (ref_paths or []) if Path(p).exists()][:4]
            req = {
                "prompt": prompt,
                "width": width,
                "height": height,
                "steps": eff_steps,
                "seed": seed,
                "dest": str(raw_image_path),
                "model_path": model_path,
                "model_id": model,
                "ref_paths": clean_ref_paths,
                "mask_path": str(mask_path) if mask_path else None,
                "composite": True if mask_path else False,
                "phase_cb": phase_cb is not None,
                "compute_precision": compute_precision,
                "wired_limit_bytes": _wired_limit_bytes(),
            }

            if phase_cb is not None:
                phase_cb("preparing", "Preparing prompt & FIBO 2.0 engine...")

            _cancel_event.clear()
            proc = _get_fibo_daemon()
            result = None

            try:
                _write_process_request(
                    proc,
                    (json.dumps(req, separators=(",", ":")) + "\n").encode("utf-8"),
                    (cancel_event, _cancel_event),
                    _engine_timeout("FIBO_ENGINE_TIMEOUT_S"),
                )
                while True:
                    line = _read_engine_message(
                        proc,
                        _fibo_reader_messages,
                        _fibo_reader_done,
                        (cancel_event, _cancel_event),
                        tail=_fibo_stderr_tail,
                        label="FIBO 2.0 engine",
                        timeout_s=_engine_timeout("FIBO_ENGINE_TIMEOUT_S"),
                    )
                    if line is None:
                        break
                    try:
                        payload = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if "progress" in payload:
                        p = payload["progress"]
                        if progress_cb is not None:
                            step = p.get("step", 0)
                            if isinstance(step, int):
                                progress_cb(max(0, step - 1))
                    elif "phase" in payload:
                        if phase_cb is not None:
                            phase_cb(payload.get("phase", "denoising"), payload.get("detail", ""))
                    elif payload.get("status") == "ready":
                        continue
                    elif "status" in payload or "error" in payload:
                        result = payload
                        break
                    else:
                        continue
            except BaseException:
                _kill_fibo_daemon()
                raise

            if result is None:
                _engine_tail = "".join(_fibo_stderr_tail)[-1200:]
                _kill_fibo_daemon()
                raise RuntimeError(
                    f"FIBO 2.0 engine returned no result (stderr: {_engine_tail or 'empty'})"
                )
            if result.get("error"):
                _kill_fibo_daemon()
                raise RuntimeError(str(result.get("error")))

            if phase_cb is not None:
                phase_cb("saving", "Finalizing image and metadata...")

            if not raw_image_path.exists() or raw_image_path.stat().st_size == 0:
                _engine_tail = "".join(_fibo_stderr_tail)[-800:]
                _kill_fibo_daemon()
                raise RuntimeError(
                    f"FIBO 2.0 engine claimed success but never wrote the image to {raw_image_path.name} "
                    f"(stderr: {_engine_tail or 'empty'})"
                )

            with Image.open(raw_image_path) as source:
                image = source.copy()

            actual_w = int(result.get("width", image.width))
            actual_h = int(result.get("height", image.height))
            meta = {
                "id": image_id,
                "prompt": prompt,
                "negative_prompt": "",
                "sampler": "flow_match_euler_discrete",
                "scheduler": "flow_match_euler_discrete",
                "width": actual_w,
                "height": actual_h,
                "steps": int(result.get("steps", eff_steps)),
                "guidance": 1.0,
                "seed": seed,
                "quantization": 4,
                "loras": [],
                "generation_time": result.get("generation_time", 0.0),
                "denoise_time": result.get("denoise_time", 0.0),
                "reference_images": [Path(p).name for p in clean_ref_paths],
                "created_at": time.time(),
                "software": "DiffusionBear",
                "generator": "DiffusionBear",
                "artist": app_settings.metadata_artist(),
                "tags": [],
                "file": final_image_path.name,
                "model": _sidecar_model_value(minfo, model),
                "engine": "fibo2",
                "stealth": stealth,
                "format": fmt,
                "fast_vae": False,
                "mossfet_vae": False,
                "tiled_vae": False,
                "memory_policy": engine_memory.policy_label("fibo2", actual_w, actual_h),
                **_metrology_fields(
                    compute_precision=result.get("compute_precision") or _resolve_compute_precision(compute_precision)[1],
                    vae_mode="strips",
                    compile_state=result.get("compile_state", "unknown"),
                ),
            }
            if result.get("memory_peaks") is not None:
                meta["memory_peaks"] = result["memory_peaks"]
            if clean_ref_paths:
                meta["reference_image"] = Path(clean_ref_paths[0]).name
            if mask_path and Path(mask_path).exists():
                meta["mask_file"] = Path(mask_path).name
                try:
                    import shutil
                    shutil.copyfile(mask_path, GENERATED_DIR / f"{image_id}_mask.png")
                    _strip_macos_quarantine(GENERATED_DIR / f"{image_id}_mask.png")
                except Exception:
                    pass

            save_image_with_metadata(
                image=image,
                dest_path=final_image_path,
                meta=meta,
                output_format=fmt,
                stealth=stealth,
            )
            atomic_write_json(GENERATED_DIR / f"{image_id}.json", meta)
            gc.collect()
            return engine_metrics.record_engine_result(meta)
        except Exception:
            _kill_fibo_daemon()
            raise
        finally:
            if not _fibo_process_is_healthy():
                _kill_fibo_daemon()
            else:
                _arm_fibo_watchdog()
            if raw_image_path is not None:
                try:
                    raw_image_path.unlink()
                except OSError:
                    pass


_RMBG_STATUS = {
    "running": False,
    "phase": None,
    "detail": None,
    "step": 0,
    "steps": 4,
    "started_at": None,
}
_rmbg_proc = None
_rmbg_cancel_requested = False


def is_rmbg_running() -> bool:
    """Return True if background removal is currently executing."""
    return bool(_RMBG_STATUS.get("running"))


def cancel_rmbg() -> bool:
    """Terminate the active background removal subprocess if running."""
    global _rmbg_cancel_requested
    _rmbg_cancel_requested = True
    proc = _rmbg_proc
    if proc is not None and proc.poll() is None:
        try:
            _terminate_process(proc)
            return True
        except Exception:
            pass
    return False


def get_rmbg_status() -> dict:
    """Return a snapshot of the active background-removal job, if any."""
    snap = dict(_RMBG_STATUS)
    if snap.get("running") and snap.get("started_at"):
        snap["elapsed"] = round(time.time() - snap["started_at"], 1)
    else:
        snap["elapsed"] = 0.0
    return snap


def _resolve_rmbg_model_dir() -> Path | None:
    """Locate the local RMBG-3.0 4-bit model directory if installed."""
    custom = (app_settings.get_setting("model_paths") or {}).get("rmbg-3.0")
    if custom:
        p = Path(custom)
        if (p / "transformer").is_dir():
            return p
    roots = [ASSET_DIR / "models", Path(__file__).resolve().parent / "data" / "models"]
    for root in roots:
        for name in ("rmbg-3.0", "RMBG-3.0-MLX-4bit", "rmbg3-q4"):
            cand = root / name
            if (cand / "transformer").is_dir():
                return cand
    return None


def _rmbg_inference_size(src_w: int, src_h: int, max_side: int | None) -> tuple[int, int]:
    """Compute 16-aligned inference dimensions for the alpha matte."""
    if max_side and max_side > 0 and max(src_w, src_h) > max_side:
        scale = max_side / float(max(src_w, src_h))
        w = max(64, int(round((src_w * scale) / 16.0)) * 16)
        h = max(64, int(round((src_h * scale) / 16.0)) * 16)
        return w, h
    return max(16, (src_w // 16) * 16), max(16, (src_h // 16) * 16)


_RMBG_STRIPPED_PARENT_FIELDS = frozenset({
    "memory_stages",
    "memory_peaks",
    "memory_policy",
    "load_time",
    "denoise_time",
    "encode_time",
    "decode_time",
    "vae_mode",
    "compute_precision",
    "compile_state",
    "timings",
    "steps",
    "guidance",
    "sampler",
    "scheduler",
    "seed",
    "quantization",
    "cache_interval",
    "cache_final_step",
    "fast_vae",
    "mossfet_vae",
    "tiled_vae",
    "tile_vae",
    "clip_skip",
    "loras",
    "engine",
    "modelVersionId",
    "modelId",
    "modelVersionName",
    "reference_images",
    "reference_image",
    "reference_strength",
    "controlnet_image",
    "controlnet_strength",
    "bounding_boxes",
    "spatial_boxes",
    "mask_file",
    "moss_step_lora",
    "adapter_dir",
    "moss_distill",
    "upscale_factor",
    "upscale_method",
})


def _build_rmbg_sidecar_meta(
    parent_meta: dict,
    *,
    image_id: str,
    new_id: str,
    width: int,
    height: int,
    subj_clean: str | None,
    eff_max_side: int | None,
    elapsed: float,
    dest_filename: str,
) -> dict:
    """Build RMBG-3.0 sidecar metadata from parent_meta, purging parent runtime fields."""
    tags = list(dict.fromkeys((parent_meta.get("tags") or []) + ["rmbg-3.0", "transparent"]))
    meta = {
        k: v
        for k, v in (parent_meta or {}).items()
        if k not in _RMBG_STRIPPED_PARENT_FIELDS
    }
    meta.update({
        "id": new_id,
        "model": "rmbg-3.0",
        "model_label": "Bria RMBG-3.0",
        "width": width,
        "height": height,
        "rmbg_from": image_id,
        "rmbg_subject": subj_clean,
        "rmbg_max_side": eff_max_side,
        "generation_time": elapsed,
        "created_at": time.time(),
        "software": "DiffusionBear",
        "generator": "DiffusionBear",
        "artist": _artist_fallback(parent_meta.get("artist")),
        "file": dest_filename,
        "format": "png",
        "transparent": True,
        "tags": tags,
        "hardware": _hardware_summary(),
    })
    return meta


def remove_background_image(image_id: str, subject: str | None = None, max_side: int | None = 512) -> dict:
    """Remove the background of an image using Bria RMBG-3.0 (4-bit MLX)."""
    src_img = GENERATED_DIR / f"{image_id}.png"
    for ext in ("png", "jpeg", "jpg"):
        cand = GENERATED_DIR / f"{image_id}.{ext}"
        if cand.exists():
            src_img = cand
            break
    if not src_img.exists():
        raise FileNotFoundError(f"image not found: {image_id}")

    rmbg_dir = _resolve_rmbg_model_dir()
    if rmbg_dir is None:
        raise FileNotFoundError(
            "RMBG-3.0 model not installed. Download 'Ouinche/RMBG-3.0-MLX-4bit' from the Models tab."
        )

    src_json = GENERATED_DIR / f"{image_id}.json"
    parent_meta = {}
    if src_json.exists():
        try:
            parent_meta = json.loads(src_json.read_text())
        except Exception:
            pass

    with Image.open(src_img) as im:
        src_w, src_h = im.size
    eff_max_side = int(max_side) if max_side is not None and int(max_side) > 0 else None
    width, height = _rmbg_inference_size(src_w, src_h, eff_max_side)

    new_id = uuid.uuid4().hex
    dest_path = GENERATED_DIR / f"{new_id}.png"
    tmp_path = GENERATED_DIR / f".tmp_rmbg_{new_id}.png"
    subj_clean = (subject or "").strip() or None

    with _lock:
        global _rmbg_proc, _rmbg_cancel_requested
        _rmbg_cancel_requested = False
        _evict_other_engines("fibo2")
        _kill_fibo_daemon()
        t0 = time.perf_counter()
        payload = {
            "rmbg": True,
            "subject": subj_clean,
            "ref_paths": [str(src_img)],
            "width": width,
            "height": height,
            "steps": 4,
            "seed": 0,
            "dest": str(tmp_path),
            "model_dir": str(rmbg_dir),
            "compute_precision": _effective_compute_precision(None),
        }
        try:
            _RMBG_STATUS.update({
                "running": True,
                "phase": "preparing",
                "detail": "Starting Bria RMBG-3.0...",
                "step": 0,
                "steps": 4,
                "started_at": time.time(),
            })
            env = _python_subprocess_env({
                "MLX_DIFFUSION_ASSET_DIR": str(ASSET_DIR),
                "DIFFUSIONBEAR_ASSET_DIR": str(ASSET_DIR),
            })
            proc = subprocess.Popen(
                [
                    _find_fibo_python(),
                    str(Path(__file__).resolve().parent / "fibo_engine.py"),
                    json.dumps(payload),
                    "--parent-pid",
                    str(os.getpid()),
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                start_new_session=True,
                env=env,
            )
            proc._mlx_process_group = True
            _rmbg_proc = proc
            tail_lines = []
            if proc.stdout is not None:
                for raw_line in proc.stdout:
                    line = raw_line.strip()
                    if not line:
                        continue
                    tail_lines.append(line)
                    if len(tail_lines) > 40:
                        tail_lines.pop(0)
                    try:
                        evt = json.loads(line)
                    except Exception:
                        continue
                    if isinstance(evt, dict):
                        if "phase" in evt:
                            _RMBG_STATUS["phase"] = evt["phase"]
                        if "detail" in evt:
                            _RMBG_STATUS["detail"] = evt["detail"]
                        if isinstance(evt.get("progress"), dict):
                            _RMBG_STATUS["step"] = int(evt["progress"].get("step") or 0)
                            _RMBG_STATUS["steps"] = int(evt["progress"].get("total") or 4)
            rc = proc.wait(timeout=600)
            if _rmbg_cancel_requested:
                raise GenerationCancelled("RMBG-3.0 cancelled by user")
            if rc != 0 or not tmp_path.exists():
                detail = "\n".join(tail_lines)[-500:] or "RMBG-3.0 failed"
                raise RuntimeError(f"RMBG-3.0 failed: {detail}")

            elapsed = round(time.perf_counter() - t0, 2)
            with Image.open(tmp_path) as out_im:
                cutout = out_im.convert("RGBA")

            meta = _build_rmbg_sidecar_meta(
                parent_meta,
                image_id=image_id,
                new_id=new_id,
                width=cutout.width,
                height=cutout.height,
                subj_clean=subj_clean,
                eff_max_side=eff_max_side,
                elapsed=elapsed,
                dest_filename=dest_path.name,
            )
            stealth = bool(parent_meta.get("stealth", False))
            save_image_with_metadata(
                image=cutout,
                dest_path=dest_path,
                meta=meta,
                output_format="png",
                stealth=stealth,
            )
            cutout.close()
            atomic_write_json(GENERATED_DIR / f"{new_id}.json", meta)
            try:
                thumbnail_path(new_id)
            except Exception:
                pass
            return meta
        finally:
            _rmbg_proc = None
            _rmbg_cancel_requested = False
            _RMBG_STATUS.update({
                "running": False,
                "phase": None,
                "detail": None,
                "step": 0,
                "steps": 4,
                "started_at": None,
            })
            try:
                if tmp_path.exists():
                    tmp_path.unlink()
            except OSError:
                pass


_USVG_STATUS = {
    "running": False,
    "phase": None,
    "detail": None,
    "step": 0,
    "steps": 0,
    "started_at": None,
}
_usvg_proc = None
_usvg_cancel_requested = False


def is_usvg_running() -> bool:
    """Return True when an Unlimited-SVG vectorization is executing."""
    return bool(_USVG_STATUS.get("running"))


def cancel_usvg() -> bool:
    """Terminate the active vectorization subprocess if running."""
    global _usvg_cancel_requested
    _usvg_cancel_requested = True
    proc = _usvg_proc
    if proc is not None and proc.poll() is None:
        try:
            _terminate_process(proc)
            return True
        except Exception:
            pass
    return False


def get_usvg_status() -> dict:
    """Return a snapshot of the active vectorization job, if any."""
    snap = dict(_USVG_STATUS)
    if snap.get("running") and snap.get("started_at"):
        snap["elapsed"] = round(time.time() - snap["started_at"], 1)
    else:
        snap["elapsed"] = 0.0
    return snap


def _resolve_usvg_model_dir() -> Path | None:
    """Locate the local Unlimited-SVG model directory if installed."""
    custom = (app_settings.get_setting("model_paths") or {}).get("unlimited-svg")
    if custom:
        p = Path(custom)
        if (p / "model.safetensors").is_file() or (p / "model.safetensors.index.json").is_file():
            return p
    roots = [ASSET_DIR / "models", Path(__file__).resolve().parent / "data" / "models"]
    for root in roots:
        for name in ("unlimited-svg", "Unlimited-SVG-MLX-q8", "Unlimited-SVG-MLX-q4"):
            cand = root / name
            if (cand / "config.json").is_file() and (
                (cand / "model.safetensors").is_file() or (cand / "model.safetensors.index.json").is_file()
            ):
                return cand
    return None


def _render_svg_png(svg_text: str, width: int, height: int) -> "Image.Image | None":
    """Rasterize an SVG string for the gallery preview.

    svglib + reportlab are pure Python, so they ride in every runtime venv. The
    render is a preview, not a deliverable -- the .svg file is what the user keeps --
    so a renderer failure degrades to no preview rather than a failed vectorization.
    """
    try:
        import io as _io
        from svglib.svglib import svg2rlg
        from reportlab.graphics import renderPM

        drawing = svg2rlg(_io.BytesIO(svg_text.encode("utf-8")))
        if drawing is None:
            return None
        png_bytes = renderPM.drawToString(drawing, fmt="PNG")
        im = Image.open(_io.BytesIO(png_bytes))
        return im.convert("RGBA")
    except Exception:
        pass

    # reportlab 4.x delegates PNG output to rlPyCairo, whose pycairo dependency
    # needs system cairo and therefore cannot ship in the portable runtime. On
    # macOS Quick Look is the practical no-extra-dependency rasterizer; it also
    # tolerates some malformed path data that strict Python renderers reject.
    try:
        with tempfile.TemporaryDirectory(prefix="usvg-preview-") as td:
            tmp = Path(td)
            svg_tmp = tmp / "vector.svg"
            svg_tmp.write_text(svg_text, encoding="utf-8")
            subprocess.run(
                ["qlmanage", "-t", "-s", str(max(width, height, 512)), "-o", str(tmp), str(svg_tmp)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=20,
                check=False,
            )
            png_tmp = tmp / "vector.svg.png"
            if png_tmp.is_file():
                with Image.open(png_tmp) as im:
                    return im.convert("RGBA")
    except Exception:
        pass
    return None


def vectorize_image(
    image_id: str,
    max_tokens: int = 20000,
    temperature: float = 0.0,
    crop: bool = True,
    best_of: int = 3,
    seed: int = 101,
    allow_downloads: bool = False,
) -> dict:
    """Vectorize a gallery image into SVG with Unlimited-SVG (8-bit MLX).

    One-shot subprocess, same isolation rationale as the rdflow/jev engines: the
    vision tower plus MoE decoder peak around 3.5 GB, so nothing stays resident.
    Writes the .svg next to a PNG preview in the gallery; the sidecar carries the
    decode stats (tokens, tok/s) so benchmarks can read them back.
    """
    src_img = None
    for ext in ("png", "jpeg", "jpg", "webp"):
        cand = GENERATED_DIR / f"{image_id}.{ext}"
        if cand.exists():
            src_img = cand
            break
    if src_img is None:
        raise FileNotFoundError(f"image not found: {image_id}")

    usvg_dir = _resolve_usvg_model_dir()
    if usvg_dir is None:
        raise FileNotFoundError(
            "Unlimited-SVG model not installed. Download 'Ouinche/Unlimited-SVG-MLX-q8' from the Models tab."
        )

    src_json = GENERATED_DIR / f"{image_id}.json"
    parent_meta = {}
    if src_json.exists():
        try:
            parent_meta = json.loads(src_json.read_text())
        except Exception:
            pass

    new_id = uuid.uuid4().hex
    svg_path = GENERATED_DIR / f"{new_id}.svg"
    dest_path = GENERATED_DIR / f"{new_id}.png"

    # Pixel-art inputs (hard-edged, few colours, small native canvas) upscale with
    # NEAREST so the vision encoder sees the real pixel grid instead of a bicubic
    # blur; everything else follows the upstream recipe.
    with Image.open(src_img) as src_probe:
        src_colors = src_probe.convert("RGB").getcolors(maxcolors=4096)
        src_w, src_h = src_probe.size
    resample = "nearest" if src_colors is not None and max(src_w, src_h) <= 1024 else "bicubic"

    with _lock:
        global _usvg_proc, _usvg_cancel_requested
        if _USVG_STATUS.get("running"):
            raise RuntimeError("Unlimited-SVG is already running; wait for it to finish or cancel it first")
        _usvg_cancel_requested = False
        _evict_other_engines("usvg")
        _kill_sdxl_daemon()
        _kill_fibo_daemon()
        _cancel_mflux_watchdog()
        _cancel_qwen_watchdog()
        try:
            _drop_mflux_pipeline()
        except Exception:
            pass
        req = {
            "model_path": str(usvg_dir),
            "image_path": str(src_img),
            "dest": str(svg_path),
            "max_tokens": int(max_tokens),
            "temperature": float(temperature or 0.0),
            "resample": resample,
            "crop": bool(crop),
            "best_of": int(best_of),
            "seed": int(seed),
        }
        proc = None
        reader_thread = None
        stderr_thread = None
        t0 = time.perf_counter()
        try:
            _USVG_STATUS.update({
                "running": True,
                "phase": "preparing",
                "detail": "Starting Unlimited-SVG...",
                "step": 0,
                "steps": int(max_tokens),
                "started_at": time.time(),
            })
            _cancel_event.clear()
            engine = Path(__file__).parent / "usvg_engine.py"
            # Use the backend's own interpreter. A stale repo-level venv may exist
            # from an older Python/runtime and must not silently replace the
            # interpreter that passed startup validation.
            python_exe = sys.executable
            stderr_tail: list[str] = []
            proc = subprocess.Popen(
                [python_exe, str(engine)],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=False,
                bufsize=0,
                start_new_session=True,
                cwd=str(Path(__file__).resolve().parent),
                env=_python_subprocess_env(),
            )
            proc._mlx_process_group = True
            _usvg_proc = proc
            messages, reader_done, reader_thread = _start_json_reader(proc)
            stderr_done, stderr_thread = _start_stderr_reader(proc, stderr_tail)
            payload = (json.dumps(req, separators=(",", ":")) + "\n").encode("utf-8")
            timeout_s = float(os.environ.get("USVG_ENGINE_TIMEOUT_S", "3600"))
            _write_process_request(proc, payload, (_cancel_event,), timeout_s)
            try:
                if proc.stdin is not None:
                    proc.stdin.close()
                    proc.stdin = None
            except Exception:
                pass
            result = None
            while True:
                line = _read_engine_message(
                    proc, messages, reader_done,
                    (_cancel_event,), timeout_s,
                    "Unlimited-SVG engine", stderr_tail,
                )
                if line is None:
                    break
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not isinstance(event, dict):
                    continue
                if isinstance(event.get("progress"), dict):
                    _USVG_STATUS["step"] = int(event["progress"].get("step") or 0)
                    _USVG_STATUS["steps"] = int(event["progress"].get("total") or max_tokens)
                if "phase" in event:
                    _USVG_STATUS["phase"] = str(event.get("phase") or "decoding")
                    _USVG_STATUS["detail"] = str(event.get("detail") or "")
                if "status" in event or "error" in event:
                    result = event
                    break
            if _usvg_cancel_requested:
                raise GenerationCancelled("Unlimited-SVG cancelled by user")
            if result is None:
                err = "".join(stderr_tail)[-2000:] or "EOF on stdout"
                raise RuntimeError(f"Unlimited-SVG engine died: {err}")
            if result.get("status") != "success":
                raise RuntimeError(str(result.get("error") or "Unlimited-SVG engine failed"))
            if not svg_path.exists() or svg_path.stat().st_size == 0:
                raise RuntimeError("Unlimited-SVG engine claimed success but wrote no SVG")

            elapsed = round(time.perf_counter() - t0, 2)
            svg_text = svg_path.read_text(encoding="utf-8")
            render = _render_svg_png(svg_text, src_w, src_h)
            if render is not None:
                preview = render
            else:
                # No rasterizer: the source stands in as the gallery preview. The
                # meta marks it so the UI can prefer the real .svg inline.
                with Image.open(src_img) as src_im:
                    preview = src_im.convert("RGBA")

            tags = list(dict.fromkeys((parent_meta.get("tags") or []) + ["unlimited-svg", "vector"]))
            meta = dict(parent_meta)
            meta.update({
                "id": new_id,
                "model": "unlimited-svg",
                "model_label": "Unlimited-SVG q8",
                "engine": "usvg",
                "width": preview.width,
                "height": preview.height,
                "vectorized_from": image_id,
                "svg_file": svg_path.name,
                "svg_bytes": int(result.get("svg_bytes") or svg_path.stat().st_size),
                "svg_tokens": int(result.get("tokens") or 0),
                "svg_tokens_per_second": float(result.get("tokens_per_second") or 0.0),
                "svg_temperature": float(result.get("temperature") or 0.0),
                "svg_resample": resample,
                "prompt": f"Vectorization of {image_id}",
                "steps": 1,
                "generation_time": elapsed,
                "load_time": float(result.get("load_time") or 0.0),
                "created_at": time.time(),
                "software": "DiffusionBear",
                "generator": "DiffusionBear",
                "artist": _artist_fallback(parent_meta.get("artist")),
                "file": dest_path.name,
                "format": "svg",
                "transparent": False,
                "tags": tags,
                "memory_policy": engine_memory.policy_label("usvg", src_w, src_h) + " / one-shot-subprocess",
                "experimental": True,
            })
            if result.get("memory_peaks") is not None:
                meta["memory_peaks"] = result["memory_peaks"]
            stealth = bool(parent_meta.get("stealth", False))
            save_image_with_metadata(
                image=preview,
                dest_path=dest_path,
                meta=meta,
                output_format="png",
                stealth=stealth,
            )
            preview.close()
            atomic_write_json(GENERATED_DIR / f"{new_id}.json", meta)
            try:
                from upscale import thumbnail_path
                thumbnail_path(new_id)
            except Exception:
                pass
            return meta
        finally:
            _usvg_proc = None
            _usvg_cancel_requested = False
            if proc is not None:
                _terminate_process(proc)
            _join_reader(stderr_thread)
            _join_reader(reader_thread)
            _USVG_STATUS.update({
                "running": False,
                "phase": None,
                "detail": None,
                "step": 0,
                "steps": 0,
                "started_at": None,
            })


def _shutdown_engines():
    try:
        _kill_moss_process()
    except Exception:
        pass
    try:
        _kill_qwen_process()
    except Exception:
        pass
    try:
        _kill_sdxl_daemon()
    except Exception:
        pass
    try:
        _kill_fibo_daemon()
    except Exception:
        pass
    try:
        _drop_mflux_pipeline()
    except Exception:
        pass


atexit.register(_shutdown_engines)




try:
    import torch_guard
    torch_guard.release()
except Exception:
    pass
