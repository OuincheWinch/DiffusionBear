import base64
import binascii
import json
import os
import queue
import re
import shutil
import struct
import tempfile
import time
import threading
from pathlib import Path
from typing import Annotated, Literal
from fastapi import HTTPException
from pydantic import BaseModel, ConfigDict, Field, field_serializer, field_validator, model_validator

import generator
import hardware_limits
import civitai_service
import model_families

# Directories & Files
def _ensure_private_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True, mode=0o700)
    try:
        os.chmod(path, 0o700)
    except OSError:
        pass
    return path


DATA_DIR = _ensure_private_dir(generator.DATA_DIR)
ASSET_DIR = _ensure_private_dir(generator.ASSET_DIR)
GENERATED_DIR = _ensure_private_dir(generator.GENERATED_DIR)
LORA_FILES_DIR = _ensure_private_dir(ASSET_DIR / "lora_files")
LORAS_FILE = DATA_DIR / "loras.json"
SDXL_LORA_DIR = _ensure_private_dir(ASSET_DIR / "SDXL")
UPLOADS_DIR = _ensure_private_dir(DATA_DIR / "uploads")

# Validation & Limits
SAFE_ID_RE = re.compile(r"^[A-Za-z0-9_-]+$")
SAFE_REF_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,254}$")
SAFE_LORA_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*(?::[A-Za-z0-9][A-Za-z0-9._/-]*)?$")
MAX_LORA_UPLOAD_BYTES = 8 * (1 << 30)
MAX_REFERENCE_UPLOAD_BYTES = 50 * 1024 * 1024
MAX_RUNTIME_JSON_BYTES = 64 * 1024 * 1024
MAX_METADATA_BYTES = 8 * 1024 * 1024
SUPPORTED_REFERENCE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".webp", ".heic", ".heif")
_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9._-]+")
# The schema cap is a character guard; this byte cap is the real engine contract.
_MAX_PROMPT_BYTES = generator._MAX_PROMPT_BYTES
# Keep the mask under the request-body cap so a mask can never be an impossible body.
_MAX_MASK_BYTES = 8 * 1024 * 1024


def _decode_mask_payload(value: str) -> bytes:
    raw = value.split(",", 1)[1] if value.startswith("data:") else value
    try:
        data = base64.b64decode(raw, validate=True)
    except (ValueError, binascii.Error) as exc:
        raise ValueError("mask must be valid base64 PNG data") from exc
    if not data:
        raise ValueError("mask is empty")
    if len(data) > _MAX_MASK_BYTES:
        raise ValueError(f"mask exceeds the {_MAX_MASK_BYTES}-byte limit")
    return data

_KNOWN_TRIGGERS = {
    "evi@decrepPunk": ["evi@decrepPunk"],
}


def _validate_image_id(image_id: str) -> str:
    if not isinstance(image_id, str) or not SAFE_ID_RE.fullmatch(image_id) or len(image_id) > 128:
        raise HTTPException(400, "invalid id")
    return image_id


def _atomic_write_text(path: Path, text: str):
    _ensure_private_dir(path.parent)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
    try:
        fchmod = getattr(os, "fchmod", None)
        if fchmod is not None:
            try:
                fchmod(fd, 0o600)
            except OSError:
                pass
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
        try:
            dir_fd = os.open(str(path.parent), os.O_RDONLY)
            try:
                os.fsync(dir_fd)
            finally:
                os.close(dir_fd)
        except OSError:
            pass
    except Exception:
        if os.path.exists(tmp):
            try:
                os.unlink(tmp)
            except OSError:
                pass
        raise


def _sanitize_component(value: str) -> str:
    cleaned = _SAFE_NAME_RE.sub("_", str(value or "").strip())
    return cleaned.strip("._")[:80]


def _sanitize_filename(value: str, fallback: str = "download.safetensors") -> str:
    raw = str(value or "").replace("\\", "/").rsplit("/", 1)[-1]
    cleaned = _sanitize_component(raw)
    if not cleaned or cleaned in (".", ".."):
        cleaned = _sanitize_component(fallback) or "download.safetensors"
    if not cleaned.lower().endswith(".safetensors"):
        cleaned = f"{cleaned[:150]}.safetensors"
    return cleaned[:180]


def _validate_lora_path(path: str) -> str | None:
    if not isinstance(path, str) or not path.strip() or len(path) > 4096 or "\x00" in path:
        return "invalid LoRA path"
    value = path.strip()
    try:
        p = Path(value).expanduser()
    except (OSError, RuntimeError):
        return "invalid LoRA path"
    if not p.is_absolute():
        if not SAFE_LORA_ID_RE.fullmatch(value) or any(part in (".", "..") for part in value.replace(":", "/").split("/")):
            return "LoRA must be an existing .safetensors file or a valid Hugging Face repo id"
        return None
    try:
        resolved = p.resolve()
        # Containment: a registered/linked LoRA may live anywhere in the user's
        # home or on a mounted volume (external drives), but never in system
        # paths — otherwise this validator is a local-file-read oracle
        # (existence, sha256 and header inspection of arbitrary files).
        roots = [r for r in (Path.home().resolve(), Path("/Volumes").resolve()) if r.exists()]
        if roots and not any(resolved.is_relative_to(root) for root in roots):
            return "LoRA path must stay inside your home folder or a mounted volume"
        if not resolved.exists():
            return f"LoRA file not found: {value}"
        if not resolved.is_file():
            return "LoRA path is not a file"
        if not resolved.name.lower().endswith(".safetensors"):
            return "only .safetensors files are supported"
        if resolved.stat().st_size > MAX_LORA_UPLOAD_BYTES:
            return "LoRA file exceeds the 8 GB limit"
        if not civitai_service.is_valid_safetensors(resolved):
            return "LoRA file is not a valid .safetensors archive"
        return None
    except OSError:
        return "LoRA file is not readable"


def _validate_reference_images(reference_images: list[str]) -> list[str]:
    if len(reference_images) > 10:
        raise HTTPException(400, "a maximum of 10 reference images is allowed")
    roots = (GENERATED_DIR.resolve(), UPLOADS_DIR.resolve())
    normalized: list[str] = []
    seen: set[str] = set()
    for value in reference_images:
        if not isinstance(value, str) or not value.strip() or len(value) > 4096 or "\x00" in value:
            raise HTTPException(400, "invalid reference image path")
        raw = value.strip()
        try:
            candidate = Path(raw).expanduser()
            if candidate.is_absolute():
                resolved = candidate.resolve()
                if not any(resolved.is_relative_to(root) for root in roots):
                    raise HTTPException(400, "reference image is outside the gallery and uploads directories")
            else:
                if not SAFE_REF_NAME_RE.fullmatch(raw):
                    raise HTTPException(400, "invalid reference image name")
                names = [raw]
                if not Path(raw).suffix:
                    names.extend(f"{raw}{ext}" for ext in SUPPORTED_REFERENCE_EXTENSIONS)
                resolved = None
                for root in roots:
                    for name in names:
                        option = (root / name).resolve()
                        if option.is_file() and option.is_relative_to(root):
                            resolved = option
                            break
                    if resolved:
                        break
                if resolved is None:
                    raise HTTPException(400, f"reference image not found: {raw}")
        except HTTPException:
            raise
        except (OSError, RuntimeError) as e:
            raise HTTPException(400, "invalid reference image path") from e
        if not resolved.is_file() or resolved.suffix.lower() not in SUPPORTED_REFERENCE_EXTENSIONS:
            raise HTTPException(400, f"unsupported reference image: {raw}")
        value = str(resolved)
        if value not in seen:
            normalized.append(value)
            seen.add(value)
    return normalized


# --- Gallery Index ---
_gallery_lock = threading.Lock()
_IMAGE_MUTATION_LOCK = threading.RLock()
_IMAGE_TOMBSTONES: set[str] = set()
GALLERY_INDEX: dict[str, dict] = {}
_GALLERY_INDEX_BUILT_AT: float = 0.0
_GALLERY_INDEX_DIR_MTIME_NS: int | None = None
_GALLERY_FILE_CACHE: dict[str, tuple[int, int, str, dict]] = {}


def _image_is_deleted(image_id: str) -> bool:
    return image_id in _IMAGE_TOMBSTONES


def _mark_image_deleted(image_id: str):
    _IMAGE_TOMBSTONES.add(image_id)


def _unmark_image_deleted(image_id: str):
    _IMAGE_TOMBSTONES.discard(image_id)


def _init_gallery_index() -> int:
    """Rebuild the gallery index from sidecars. Returns how many entries landed.

    The index is a cache, and it is only built at startup. If every read fails --
    which is exactly what happens when the data directory is on an external volume
    and macOS has not yet granted access, so every open() raises -- then the loop
    below skips every file and the app presents an EMPTY gallery indefinitely, with
    no error anywhere. That is not a cosmetic failure: the images are on disk and
    the API answers 200 with an empty list.

    So the result is now returned, and an empty index is treated as suspect rather
    than authoritative. See ensure_gallery_index().
    """
    try:
        resolved_dir = GENERATED_DIR.resolve()
    except OSError:
        return 0
    if not resolved_dir.is_dir():
        return 0
    try:
        scan_dir_mtime_ns = resolved_dir.stat().st_mtime_ns
    except OSError:
        scan_dir_mtime_ns = None

    with _gallery_lock:
        prev_cache = dict(_GALLERY_FILE_CACHE)

    valid_entries = []
    new_file_cache: dict[str, tuple[int, int, str, dict]] = {}
    try:
        scanner = os.scandir(GENERATED_DIR)
    except OSError:
        return 0

    with scanner:
        for entry in scanner:
            name = entry.name
            if not name.endswith(".json"):
                continue
            stem = name[:-5]
            if len(stem) > 128 or not SAFE_ID_RE.fullmatch(stem):
                continue
            try:
                if entry.is_symlink():
                    if not Path(entry.path).resolve().is_relative_to(resolved_dir):
                        continue
                    st = entry.stat()
                else:
                    if not entry.is_file(follow_symlinks=False):
                        continue
                    st = entry.stat(follow_symlinks=False)
                if st.st_size > MAX_METADATA_BYTES:
                    continue
                cached = prev_cache.get(entry.path)
                if cached is not None and cached[0] == st.st_mtime_ns and cached[1] == st.st_size:
                    image_id, data = cached[2], cached[3]
                    new_file_cache[entry.path] = cached
                    valid_entries.append((image_id, data))
                    continue
                with open(entry.path, "rb") as f:
                    data = json.loads(f.read().decode("utf-8"))
                image_id = data.get("id") if isinstance(data, dict) else None
                if image_id != stem:
                    continue
                new_file_cache[entry.path] = (st.st_mtime_ns, st.st_size, image_id, data)
                valid_entries.append((image_id, data))
            except (OSError, UnicodeError, json.JSONDecodeError):
                continue

    global _GALLERY_INDEX_BUILT_AT, _GALLERY_INDEX_DIR_MTIME_NS
    with _gallery_lock:
        _GALLERY_FILE_CACHE.clear()
        _GALLERY_FILE_CACHE.update(new_file_cache)
        GALLERY_INDEX.clear()
        GALLERY_INDEX.update(valid_entries)
        _GALLERY_INDEX_BUILT_AT = time.time()
        _GALLERY_INDEX_DIR_MTIME_NS = scan_dir_mtime_ns
    return len(GALLERY_INDEX)


def ensure_gallery_index(max_age: float = 0.0) -> int:
    """Return the index size, rebuilding if it is empty or older than max_age.

    An empty index next to a non-empty directory is the signature of a failed scan,
    not an empty gallery, so it is retried rather than believed. Retries are rate
    limited so a genuinely empty store cannot turn every request into a full scan.
    """
    now = time.time()
    try:
        current_dir_mtime_ns = GENERATED_DIR.stat().st_mtime_ns
    except OSError:
        current_dir_mtime_ns = None
    with _gallery_lock:
        size = len(GALLERY_INDEX)
        age = now - _GALLERY_INDEX_BUILT_AT if _GALLERY_INDEX_BUILT_AT else None
        indexed_dir_mtime_ns = _GALLERY_INDEX_DIR_MTIME_NS
    changed = (
        current_dir_mtime_ns is not None
        and indexed_dir_mtime_ns is not None
        and current_dir_mtime_ns != indexed_dir_mtime_ns
    )
    if changed:
        return _init_gallery_index()
    stale = size == 0 and any(GENERATED_DIR.glob("*.json"))
    if stale and (age is None or age > 5.0):
        return _init_gallery_index()
    if max_age and (age is None or age > max_age):
        return _init_gallery_index()
    return size



# --- Hard Limits ---
MAX_LORAS = 16
MAX_SAFE_SEED = 9007199254740991
SEED_BATCH_STRIDE = 1024
MAX_QUEUED_IMAGES = 512


# --- Pydantic Request Models ---
class LoRA(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, strict=True)
    path: str = Field(min_length=1, max_length=4096)
    scale: float = Field(default=1.0, ge=0.0, le=10.0)


Coordinate = Annotated[int, Field(ge=0, le=1000)]


class SpatialBox(BaseModel):
    """One typed spatial-box instruction.

    Coordinates are the FLUX/MOSS [ymin, xmin, ymax, xmax] grid on 0..1000.
    Unknown keys are rejected; callers may use ``bbox`` or the explicit
    ``src_bbox``/``tgt_bbox`` pair for edit actions.
    """

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        populate_by_name=True,
    )

    id: str | None = Field(
        default=None, min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_.-]+$"
    )
    kind: Literal["object", "text"] | None = None
    action: Literal["add", "remove", "move", "replace", "object", "text"] | None = None
    desc: str | None = Field(default=None, max_length=500)
    lang: str | None = Field(default=None, max_length=16, pattern=r"^[A-Za-z]{2,8}$")
    from_: str | None = Field(
        default=None,
        alias="from",
        max_length=64,
        pattern=r"^(?:target|ref_image_[0-9]+)$",
    )
    bbox: list[Coordinate] | None = Field(default=None, min_length=4, max_length=4)
    src_bbox: list[Coordinate] | None = Field(default=None, min_length=4, max_length=4)
    tgt_bbox: list[Coordinate] | None = Field(default=None, min_length=4, max_length=4)

    @model_validator(mode="after")
    def _has_valid_box(self):
        boxes = [box for box in (self.bbox, self.src_bbox, self.tgt_bbox) if box is not None]
        if not boxes:
            raise ValueError("each spatial box must specify a bounding box")
        for box in boxes:
            ymin, xmin, ymax, xmax = box
            if ymin > ymax or xmin > xmax:
                raise ValueError(
                    "bounding boxes must satisfy ymin <= ymax and xmin <= xmax"
                )
        return self


class GenerateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, strict=True)
    prompt: str = Field(default="", max_length=100_000, description="Text describing the image to generate.")
    model: str = Field(
        default=generator.DEFAULT_MODEL_ID, min_length=1, max_length=200, description="Model ID from GET /api/models."
    )
    # None means "use the model's own default_width/default_height". The old
    # hardcoded 1024x1024 default was a trap for qwen-image-2.1, whose engine
    # rejects anything above 589824 px, so a minimal API request could only ever
    # fail. Resolved at the request boundary so everything downstream sees ints.
    width: int | None = Field(default=None, ge=128, le=8192, description="Width in pixels; null uses the model default.")
    height: int | None = Field(default=None, ge=128, le=8192, description="Height in pixels; null uses the model default.")
    # Internal request-boundary marker: the caller omitted both dimensions for
    # an Ideogram 4.6 reference edit, so the edit follows upstream auto sizing.
    ideogram46_auto_size: bool = False
    # None means "use the model's own default_steps", resolved in
    # generator.generate(). A hardcoded 4 here was applied to every model: an API
    # caller that omitted steps got 4 steps on juggernaut-xi (default 25),
    # realvis-xl-v5 (25), qwen-image-2.1 (25), z-image-turbo (8) and krea2 (8).
    # The frontend also relies on this while its steps control is still automatic;
    # it only sends a number after the user explicitly overrides the control.
    steps: int | None = Field(
        default=None, ge=1, le=hardware_limits.ABSOLUTE_MAX_STEPS,
        description="Number of sampling steps; null uses the model default.",
    )
    guidance: float | None = Field(default=None, ge=0.0, le=30.0)
    seed: int | None = Field(
        default=None,
        ge=0,
        le=MAX_SAFE_SEED,
        description="Seed for reproducible sampling.",
    )
    quantization: Literal[2, 3, 4, 8] = 4
    loras: list[LoRA] = Field(default_factory=list, max_length=MAX_LORAS, description="LoRA adapters to apply.")
    batch: int = Field(default=1, ge=1, le=16, description="Number of images to generate.")
    negative_prompt: str = Field(default="", max_length=100_000)
    sampler: str | None = Field(default=None, min_length=1, max_length=80)
    cache_interval: int = Field(default=1, ge=1, le=10)
    reference_images: list[str] = Field(default_factory=list, max_length=10)
    magic_prompt: bool = False
    reference_strength: float | None = Field(default=None, gt=0.0, le=1.0)
    unlock_reference_cap: bool = False
    # ControlNet-Union control image for qwen-image-2.1-turbo: a gallery/uploads
    # path (same roots as reference_images). Replaces the reference image.
    controlnet_image: str | None = Field(default=None, max_length=4096)
    controlnet_strength: float | None = Field(default=None, gt=0.0, le=1.0)
    output_format: Literal["png", "jpeg", "jpg"] = "png"
    transparent: bool = False
    num_layers: int | None = Field(
        default=None,
        ge=1,
        le=12,
        description="Optional target layer count (1-12) for layer-decompose models.",
    )
    stealth: bool = False
    fast_vae: bool = True
    mossfet_vae: bool = False
    max_pixels: int | None = Field(default=None, ge=256 * 256, le=8192 * 8192)
    # TeaCache step-skipping (mlx-teacache) for FLUX2, Krea2, Z-Image
    use_teacache: bool = True
    teacache_threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    # KV Cache for FLUX2 img2img
    use_kv_cache: bool = True
    # SDXL CLIP Skip (penultimate layer = 2 by default, 1 = last layer)
    clip_skip: int = Field(default=2, ge=1, le=12)
    bounding_boxes: list[list[int]] | None = Field(default=None, max_length=10)
    spatial_boxes: list[SpatialBox] | None = Field(default=None, max_length=10)
    # Optional mask for inpainting / masked editing (Base64 PNG data URL)
    mask: str | None = Field(default=None, max_length=15_000_000)
    # MOSS step-distillation force mode: "auto" follows the run length
    # (<=4 -> lvladikov, <=8 -> lodestones, above -> stock; darask0 decommissioned
    # in v0.5.1), "dmd4"/"dmd8" force
    # the adapter at any step count, "stock" never auto-selects one.
    moss_distill: Literal["auto", "stock", "dmd4", "dmd8"] = "auto"
    # Off by default: a generation may not contact Hugging Face or fetch an
    # auxiliary file unless the user explicitly ticks the per-run checkbox.
    allow_downloads: bool = False
    # Explicit acknowledgement for a step count above the hardware-safe ceiling.
    # The signed token is issued by /api/generate/steps/preflight and bound to
    # this exact request shape.
    allow_extended_steps: bool = False
    steps_ack: str | None = Field(default=None, max_length=80)
    compute_precision: str | None = None

    @field_validator("compute_precision")
    @classmethod
    def _validate_compute_precision(cls, value: str | None) -> str | None:
        if value is None:
            return None
        if not isinstance(value, str):
            raise ValueError("compute_precision must be a string or null")
        normalized = value.strip().lower()
        if normalized not in ("auto", "bfloat16", "float16"):
            raise ValueError(
                f"invalid compute_precision {value!r}; expected one of: auto, bfloat16, float16"
            )
        return normalized

    @field_validator("prompt", "negative_prompt")
    @classmethod
    def _prompt_within_byte_budget(cls, value: str) -> str:
        if len(value.encode("utf-8")) > _MAX_PROMPT_BYTES:
            raise ValueError(
                f"prompt exceeds the {_MAX_PROMPT_BYTES} UTF-8 byte limit; "
                "shorten it or split the request"
            )
        return value

    @field_validator("mask")
    @classmethod
    def _mask_is_decodable(cls, value: str | None) -> str | None:
        if value is not None:
            _decode_mask_payload(value)
        return value

    @field_validator("steps_ack")
    @classmethod
    def _ack_requires_flag(cls, value: str | None, info) -> str | None:
        if value is not None and info.data.get("allow_extended_steps") is not True:
            raise ValueError("steps_ack requires allow_extended_steps=true")
        return value

    @field_serializer("spatial_boxes")
    def _serialize_spatial_boxes(self, boxes):
        if boxes is None:
            return None
        return [
            box if isinstance(box, dict) else box.model_dump(by_alias=True, exclude_none=True)
            for box in boxes
        ]


class TokenRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    token: str = Field(default="", max_length=4096)


# --- Jobs & Generation Queue ---
_JOBS_LOCK = threading.RLock()
_JOBS_TTL_SECONDS = 3600
_MAX_FINISHED_JOBS = 50

JOBS: dict[str, dict] = {}
_job_queue: queue.Queue = queue.Queue()


def is_generation_active() -> bool:
    """Return True if any job is currently generating or queued."""
    with _JOBS_LOCK:
        return any(j.get("status") in ("generating", "queued") for j in JOBS.values())


def _prune_jobs():
    """Caller must hold _JOBS_LOCK."""
    now = time.time()
    dead = [
        jid
        for jid, j in JOBS.items()
        if j["status"] in ("done", "error", "cancelled")
        and now - j.get("finished_at", now) > _JOBS_TTL_SECONDS
    ]
    for jid in dead:
        del JOBS[jid]
    finished = [jid for jid, j in JOBS.items() if j["status"] in ("done", "error", "cancelled")]
    for jid in finished[:-_MAX_FINISHED_JOBS]:
        JOBS.pop(jid, None)


# --- Queue Recovery & Crash Resilience ---
QUEUE_RECOVERY_FILE = DATA_DIR / "queue_recovery.json"
PENDING_QUEUE_FILE = DATA_DIR / "pending_queue.json"
_RECOVERY_LOCK = threading.RLock()
_MAX_PENDING_RECORDS = 512
_MAX_RECOVERABLE_RECORDS = 100
_RECOVERY_TOMBSTONES: set[str] = set()


def _load_json_list(path: Path) -> list[dict]:
    if path.exists():
        try:
            resolved = path.resolve()
            size = path.stat().st_size
        except OSError:
            return []
        if not resolved.is_relative_to(DATA_DIR.resolve()) or size > MAX_RUNTIME_JSON_BYTES:
            raise ValueError(f"{path.name} exceeds the runtime state size limit")
    try:
        if not path.exists():
            return []
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, list):
            return [item for item in data if isinstance(item, dict)]
    except (OSError, UnicodeError, json.JSONDecodeError) as e:
        print(f"[queue_recovery] warning loading {path.name}: {e}")
    return []


def _save_json_list(path: Path, data: list[dict]):
    payload = json.dumps(data, indent=2, allow_nan=False)
    if len(payload.encode("utf-8")) > MAX_RUNTIME_JSON_BYTES:
        raise ValueError(f"{path.name} exceeds the runtime state size limit")
    _atomic_write_text(path, payload)


def _validated_request(value: object) -> dict | None:
    if not isinstance(value, dict):
        return None
    try:
        # Persisted archives predate the strict HTTP contract; parse them laxly
        # and let the request boundary apply strict rules on the way back in.
        persisted = dict(value)
        seed = persisted.get("seed")
        if isinstance(seed, int) and not isinstance(seed, bool) and seed > MAX_SAFE_SEED:
            persisted["seed"] = seed & MAX_SAFE_SEED
        return GenerateRequest.model_validate(persisted, strict=False).model_dump(by_alias=True)
    except Exception:
        return None


def _validated_pending(items: list[dict]) -> list[dict]:
    valid = []
    seen = set()
    for item in items:
        job_id = item.get("id")
        request = _validated_request(item.get("request"))
        timestamp = item.get("enqueued_at")
        if not isinstance(job_id, str) or not SAFE_ID_RE.fullmatch(job_id) or job_id in seen or request is None:
            continue
        if not isinstance(timestamp, (int, float)) or isinstance(timestamp, bool) or not 0 < timestamp < time.time() + 86400:
            timestamp = time.time()
        batch = request.get("batch", 1)
        if not isinstance(batch, int) or isinstance(batch, bool) or batch < 1:
            batch = 1
        committed_count = item.get("committed_count", 0)
        if not isinstance(committed_count, int) or isinstance(committed_count, bool):
            committed_count = 0
        committed_count = max(0, min(batch, committed_count))
        resolved_base_seed = item.get("resolved_base_seed")
        if (
            not isinstance(resolved_base_seed, int)
            or isinstance(resolved_base_seed, bool)
            or resolved_base_seed < 0
            or resolved_base_seed > MAX_SAFE_SEED
        ):
            resolved_base_seed = None
        seen.add(job_id)
        valid.append({
            "id": job_id,
            "request": request,
            "enqueued_at": float(timestamp),
            "committed_count": committed_count,
            "resolved_base_seed": resolved_base_seed,
        })
    return valid[-_MAX_PENDING_RECORDS:]


def _validated_recoverable(items: list[dict]) -> list[dict]:
    valid = []
    seen = set()
    for item in items:
        job_id = item.get("id")
        request = _validated_request(item.get("request"))
        timestamp = item.get("timestamp")
        if not isinstance(job_id, str) or not SAFE_ID_RE.fullmatch(job_id) or job_id in seen or request is None:
            continue
        if not isinstance(timestamp, (int, float)) or isinstance(timestamp, bool) or not 0 < timestamp < time.time() + 86400:
            timestamp = time.time()
        reason = item.get("reason")
        if not isinstance(reason, str) or not reason or len(reason) > 64:
            reason = "cancelled"
        batch = request.get("batch", 1)
        if not isinstance(batch, int) or isinstance(batch, bool) or batch < 1:
            batch = 1
        committed_count = item.get("committed_count", 0)
        if not isinstance(committed_count, int) or isinstance(committed_count, bool):
            committed_count = 0
        committed_count = max(0, min(batch, committed_count))
        resolved_base_seed = item.get("resolved_base_seed")
        if (
            not isinstance(resolved_base_seed, int)
            or isinstance(resolved_base_seed, bool)
            or resolved_base_seed < 0
            or resolved_base_seed > MAX_SAFE_SEED
        ):
            resolved_base_seed = None
        seen.add(job_id)
        valid.append({
            "id": job_id,
            "reason": reason,
            "timestamp": float(timestamp),
            "request": request,
            "committed_count": committed_count,
            "resolved_base_seed": resolved_base_seed,
        })
    return valid[:_MAX_RECOVERABLE_RECORDS]


def _quarantine_recovery_file(path: Path) -> bool:
    if not path.exists():
        return True
    quarantine = path.with_name(f"{path.name}.invalid.{time.time_ns()}")
    try:
        os.replace(path, quarantine)
        return True
    except OSError as e:
        print(f"[queue_recovery] warning quarantining {path.name}: {e}")
        return False


def record_pending_jobs(records: list[tuple]):
    if not records:
        return
    with _RECOVERY_LOCK:
        raw_items = _load_json_list(PENDING_QUEUE_FILE)
        items = _validated_pending(raw_items)
        if len(items) != len(raw_items) and not _quarantine_recovery_file(PENDING_QUEUE_FILE):
            raise OSError("could not quarantine invalid pending queue data")
        for record in records:
            job_id, request_data = record[:2]
            resume_state = record[2] if len(record) > 2 and isinstance(record[2], dict) else {}
            if not isinstance(job_id, str) or not SAFE_ID_RE.fullmatch(job_id) or len(job_id) > 128:
                raise ValueError("invalid pending job id")
            if job_id in _RECOVERY_TOMBSTONES:
                continue
            previous = next((item for item in items if item["id"] == job_id), None)
            pending = {
                "id": job_id,
                "request": _validated_request(request_data),
                "enqueued_at": previous["enqueued_at"] if previous else time.time(),
                "committed_count": resume_state.get("committed_count", 0),
                "resolved_base_seed": resume_state.get("resolved_base_seed"),
            }
            if pending["request"] is None:
                raise ValueError("invalid pending job request")
            items = [item for item in items if item["id"] != job_id]
            items.append(pending)
        _save_json_list(PENDING_QUEUE_FILE, _validated_pending(items))


def record_pending_job(job_id: str, request_data: dict, resume_state: dict | None = None):
    record_pending_jobs([(job_id, request_data, resume_state or {})])


def remove_pending_jobs(job_ids: set[str]):
    if not job_ids:
        return
    with _RECOVERY_LOCK:
        raw_items = _load_json_list(PENDING_QUEUE_FILE)
        items = _validated_pending(raw_items)
        if len(items) != len(raw_items) and not _quarantine_recovery_file(PENDING_QUEUE_FILE):
            raise OSError("could not quarantine invalid pending queue data")
        new_items = [item for item in items if item["id"] not in job_ids]
        if len(new_items) != len(items):
            _save_json_list(PENDING_QUEUE_FILE, new_items)


def remove_pending_job(job_id: str):
    remove_pending_jobs({job_id})


def record_recoverable_jobs(records: list[tuple]):
    if not records:
        return
    with _RECOVERY_LOCK:
        raw_archive = _load_json_list(QUEUE_RECOVERY_FILE)
        archive = _validated_recoverable(raw_archive)
        if len(archive) != len(raw_archive) and not _quarantine_recovery_file(QUEUE_RECOVERY_FILE):
            raise OSError("could not quarantine invalid recovery data")
        now = time.time()
        for record in records:
            job_id, request_data, reason = record[:3]
            resume_state = record[3] if len(record) > 3 and isinstance(record[3], dict) else {}
            if job_id in _RECOVERY_TOMBSTONES:
                continue
            request = _validated_request(request_data)
            if not isinstance(job_id, str) or not SAFE_ID_RE.fullmatch(job_id) or request is None:
                raise ValueError("invalid recoverable job")
            archive = [item for item in archive if item["id"] != job_id]
            archive.insert(0, {
                "id": job_id,
                "reason": str(reason)[:64],
                "timestamp": now,
                "request": request,
                "committed_count": resume_state.get("committed_count", 0),
                "resolved_base_seed": resume_state.get("resolved_base_seed"),
            })
        _save_json_list(QUEUE_RECOVERY_FILE, _validated_recoverable(archive))
        remove_pending_jobs({record[0] for record in records})


def record_recoverable_job(
    job_id: str,
    request_data: dict,
    reason: str = "cancelled",
    resume_state: dict | None = None,
):
    record_recoverable_jobs([(job_id, request_data, reason, resume_state or {})])


def get_recoverable_jobs() -> list[dict]:
    with _RECOVERY_LOCK:
        return [
            item for item in _validated_recoverable(_load_json_list(QUEUE_RECOVERY_FILE))
            if item.get("id") not in _RECOVERY_TOMBSTONES
        ]


def get_pending_jobs() -> list[dict]:
    with _RECOVERY_LOCK:
        return _validated_pending(_load_json_list(PENDING_QUEUE_FILE))


def delete_recoverable_jobs(job_ids: set[str] | None):
    with _RECOVERY_LOCK:
        raw_records = _load_json_list(QUEUE_RECOVERY_FILE)
        records = _validated_recoverable(raw_records)
        if len(records) != len(raw_records) and not _quarantine_recovery_file(QUEUE_RECOVERY_FILE):
            raise OSError("could not quarantine invalid recovery data")
        if job_ids is None:
            _RECOVERY_TOMBSTONES.update(str(record["id"]) for record in records)
            new_records = []
        else:
            _RECOVERY_TOMBSTONES.update(str(job_id) for job_id in job_ids)
            new_records = [record for record in records if record["id"] not in job_ids]
        if new_records != records or job_ids is None:
            _save_json_list(QUEUE_RECOVERY_FILE, new_records)


def delete_recoverable_job(job_id: str | None = None):
    delete_recoverable_jobs(None if job_id is None else {job_id})


def clear_recoverable_jobs():
    delete_recoverable_job(None)


def clear_recoverable_state():
    with _RECOVERY_LOCK:
        for item in _load_json_list(QUEUE_RECOVERY_FILE) + _load_json_list(PENDING_QUEUE_FILE):
            job_id = item.get("id")
            if isinstance(job_id, str) and SAFE_ID_RE.fullmatch(job_id):
                _RECOVERY_TOMBSTONES.add(job_id)
        _save_json_list(QUEUE_RECOVERY_FILE, [])
        _save_json_list(PENDING_QUEUE_FILE, [])


def _init_queue_recovery_on_startup():
    with _RECOVERY_LOCK:
        raw_pending = _load_json_list(PENDING_QUEUE_FILE)
        pending = _validated_pending(raw_pending)
        if len(pending) != len(raw_pending) and not _quarantine_recovery_file(PENDING_QUEUE_FILE):
            return
        if not pending:
            if raw_pending:
                _save_json_list(PENDING_QUEUE_FILE, [])
            return
        raw_records = _load_json_list(QUEUE_RECOVERY_FILE)
        records = _validated_recoverable(raw_records)
        if len(records) != len(raw_records) and not _quarantine_recovery_file(QUEUE_RECOVERY_FILE):
            return
        for item in pending:
            records = [record for record in records if record["id"] != item["id"]]
            records.insert(0, {
                "id": item["id"],
                "reason": "interrupted",
                "timestamp": item["enqueued_at"],
                "interrupted_at": time.time(),
                "request": item["request"],
                "committed_count": item.get("committed_count", 0),
                "resolved_base_seed": item.get("resolved_base_seed"),
            })
        _save_json_list(QUEUE_RECOVERY_FILE, _validated_recoverable(records))
        _save_json_list(PENDING_QUEUE_FILE, [])
        print(f"[queue_recovery] Restored {len(pending)} interrupted jobs to recovery archive", flush=True)


_init_queue_recovery_on_startup()


def _emit_generation_event(message: str):
    event_log = os.environ.get("DIFFUSIONBEAR_EVENT_LOG", "").strip()
    if not event_log:
        return
    try:
        with open(event_log, "a", encoding="utf-8") as stream:
            stream.write(f"{message}\n")
    except OSError:
        pass


def _generation_text(value: object, limit: int = 180) -> str:
    return " ".join(str(value or "").split())[:limit] or "-"


def _effective_request_steps(req) -> int:
    """Step count a job will actually run.

    GenerateRequest.steps is None when the caller omitted it, leaving the choice
    to the model registry, and a guidance-distilled model clamps a high request
    down to the distilled budget (Juggernaut XL Lightning to 12, for instance).
    Both are resolved through generator._effective_steps so the progress readout,
    the ETA and the engine agree - before this, a 20-step request on a distilled
    model showed "step 12/20" and then the image appeared. Reading anything
    inside the per-step callback crashed the job with
    "unsupported operand type(s) for -: 'NoneType' and 'int'", so it is resolved
    once here instead; log_clamp=False because the engine logs the clamp itself.
    """
    minfo = generator.get_model_info(req.model) or {}
    steps = None if req.steps is None else int(req.steps)
    return generator._effective_steps(
        minfo,
        steps,
        {"reference_images": getattr(req, "reference_images", None)},
        log_clamp=False,
    )


def _image_deadline(max_seconds: int) -> float:
    return time.monotonic() + max(1, int(max_seconds))


def _deadline_exceeded(deadline: float, now: float | None = None) -> bool:
    return (time.monotonic() if now is None else now) > deadline


def _worker():
    while True:
        try:
            job_id = _job_queue.get()
        except BaseException:
            break
        try:
            cancel_event = threading.Event()
            # If a background removal (RMBG) is running, wait for it to complete or be cancelled
            while generator.is_rmbg_running():
                with _JOBS_LOCK:
                    job = JOBS.get(job_id)
                    if job is None or job.get("status") == "cancelled":
                        break
                    job["status"] = "queued"
                    job["phase"] = "preparing"
                    job["phase_detail"] = "Waiting for background removal to finish..."
                time.sleep(0.5)

            with _JOBS_LOCK:
                job = JOBS.get(job_id)
                if job is None or job.get("status") == "cancelled":
                    try:
                        remove_pending_job(job_id)
                        if job is not None:
                            req = job.get("request")
                            request_data = req.model_dump() if hasattr(req, "model_dump") else dict(req or {})
                            record_recoverable_job(
                                job_id,
                                request_data,
                                reason="cancelled",
                                resume_state={
                                    "committed_count": (job.get("last_saved") or {}).get("index", 0),
                                    "resolved_base_seed": job.get("resolved_base_seed"),
                                },
                            )
                    except Exception as e:
                        print(f"[queue_recovery] error finalizing cancelled job {job_id}: {e}", flush=True)
                    continue
                req = job["request"]
                ref_imgs = list(req.reference_images)
                variant = "edit" if (req.model in ("flux2-klein-4b", "flux2-klein-9b") and ref_imgs) else "standard"
                is_loaded = generator.is_pipeline_loaded(
                    model_id=req.model,
                    quantization=req.quantization,
                    loras=[lora.model_dump() for lora in req.loras],
                    variant=variant,
                )
                job["status"] = "generating"
                job["phase"] = "preparing" if is_loaded else "loading_model"
                job["phase_detail"] = "Preparing prompt conditioning & latents..." if is_loaded else "Loading model weights into Apple Silicon unified memory..."
                job["cancel_event"] = cancel_event

            generation_started = time.monotonic()
            generation_started_at = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
            lora_summary = ",".join(Path(lora.path).name for lora in req.loras if lora.path) or "none"
            _emit_generation_event(
                f"[generation] START date={generation_started_at} job={job_id} model={req.model} "
                f"size={req.width}x{req.height} steps={req.steps} seed={req.seed if req.seed is not None else 'auto'} "
                f"batch={req.batch} guidance={req.guidance if req.guidance is not None else 'auto'} "
                f"sampler={req.sampler or 'default'} quantization={req.quantization} "
                f"loras={_generation_text(lora_summary, 240)} prompt={_generation_text(req.prompt)}"
            )
            results = []
            status = "generating"
            try:
                req = job["request"]
                batch = max(1, req.batch)
                base_seed = req.seed if req.seed is not None else int(time.time())
                with _JOBS_LOCK:
                    job["resolved_base_seed"] = base_seed
                    job["committed_count"] = int((job.get("last_saved") or {}).get("index", 0))
                try:
                    record_pending_job(
                        job_id,
                        req.model_dump(),
                        {"committed_count": 0, "resolved_base_seed": base_seed},
                    )
                except Exception as exc:
                    print(f"[queue_recovery] warning persisting job seed: {exc}", flush=True)
                # req.steps is None when the caller omitted it, so the model owns
                # the default. Resolved once for the progress readout rather
                # than read inside the per-step callback.
                req_steps = _effective_request_steps(req)
                policy = hardware_limits.step_policy(
                    generator.get_model_info(req.model) or {},
                    pixels=req.width * req.height,
                )
                max_image_seconds = policy.max_generation_seconds
                for i in range(batch):
                    img_start_time = time.time()
                    image_deadline = _image_deadline(max_image_seconds)
                    if i > 0:
                        with _JOBS_LOCK:
                            job["phase"] = "preparing"
                            job["phase_detail"] = f"Preparing image {i + 1}/{batch}..."

                    def on_step(t, _total=req_steps, _deadline=image_deadline):
                        if _deadline_exceeded(_deadline):
                            cancel_event.set()
                            raise generator.GenerationCancelled()
                        done = t + 1
                        elapsed = time.time() - img_start_time
                        eta = elapsed / done * (_total - done) if done else None
                        with _JOBS_LOCK:
                            job["phase"] = "generating"
                            job["phase_detail"] = f"Denoising step {done}/{_total}..."
                            job["progress"] = {
                                "step": done,
                                "steps": _total,
                                "elapsed": round(elapsed, 1),
                                "eta_seconds": round(eta, 1) if eta is not None else None,
                                "image_index": i + 1,
                                "saved_index": int((job.get("last_saved") or {}).get("index", 0)),
                                "batch": batch,
                            }

                    def on_phase(phase, detail=""):
                        with _JOBS_LOCK:
                            job["phase"] = phase
                            if detail:
                                job["phase_detail"] = detail

                    with _JOBS_LOCK:
                        if job["status"] == "cancelled":
                            raise generator.GenerationCancelled()

                    ref_imgs = list(req.reference_images)

                    mask_path = None
                    if getattr(req, "mask", None):
                        try:
                            mask_bytes = _decode_mask_payload(req.mask)
                        except ValueError as exc:
                            # The request boundary validates this; a failure here is
                            # corruption or a bypass, never a reason to render unmasked.
                            raise ValueError("mask could not be decoded at generation time") from exc
                        # In dev/beta: keep masks visible in data/uploads/ for inspection
                        mask_filename = f"mask_{job_id[:8]}_{i}_{int(time.time())}.png"
                        saved_mask_file = UPLOADS_DIR / mask_filename
                        saved_mask_file.write_bytes(mask_bytes)
                        generator._strip_macos_quarantine(saved_mask_file)
                        mask_path = saved_mask_file

                    watchdog_stop = threading.Event()

                    def _image_watchdog(_deadline=image_deadline):
                        while not watchdog_stop.wait(2.0):
                            if _deadline_exceeded(_deadline):
                                cancel_event.set()
                                return

                    watchdog = threading.Thread(
                        target=_image_watchdog, name="generation-deadline", daemon=True
                    )
                    watchdog.start()
                    try:
                        meta = generator.generate(
                            prompt=req.prompt,
                            model=req.model,
                            width=req.width,
                            height=req.height,
                            steps=req.steps,
                            guidance=req.guidance,
                            seed=base_seed + 1024 * i,
                            quantization=req.quantization,
                            loras=[lora.model_dump() for lora in req.loras],
                            progress_cb=on_step,
                            phase_cb=on_phase,
                            cancel_event=cancel_event,
                            negative_prompt=req.negative_prompt,
                            sampler=req.sampler,
                            cache_interval=req.cache_interval,
                            reference_images=ref_imgs,
                            magic_prompt=getattr(req, "magic_prompt", False),
                            image_strength=req.reference_strength,
                            output_format=req.output_format,
                            transparent=getattr(req, "transparent", False),
                            num_layers=getattr(req, "num_layers", None),
                            stealth=req.stealth,
                            fast_vae=req.fast_vae,
                            mossfet_vae=getattr(req, "mossfet_vae", False),
                            max_pixels=req.max_pixels,
                            use_teacache=req.use_teacache,
                            teacache_threshold=req.teacache_threshold,
                            use_kv_cache=req.use_kv_cache,
                            clip_skip=getattr(req, "clip_skip", 2),
                            bounding_boxes=getattr(req, "bounding_boxes", None),
                            spatial_boxes=getattr(req, "spatial_boxes", None),
                            moss_distill=getattr(req, "moss_distill", "auto"),
                            allow_downloads=getattr(req, "allow_downloads", False),
                            mask_path=mask_path,
                            allow_extended_steps=getattr(req, "allow_extended_steps", False),
                            unlock_reference_cap=getattr(req, "unlock_reference_cap", False),
                            controlnet_image_path=getattr(req, "controlnet_image", None),
                            controlnet_strength=getattr(req, "controlnet_strength", None),
                            compute_precision=getattr(req, "compute_precision", None),
                            ideogram46_auto_size=getattr(req, "ideogram46_auto_size", False),
                        )
                    finally:
                        watchdog_stop.set()
                        watchdog.join(timeout=1.0)
                        # In dev/beta: preserve mask files in data/uploads/ for inspection
                        pass

                    if mask_path and mask_path.exists() and meta.get("id"):
                        try:
                            # Save a direct sidecar copy next to the generated image in data/generated/
                            sidecar_mask = GENERATED_DIR / f"{meta['id']}_mask.png"
                            shutil.copyfile(mask_path, sidecar_mask)
                            generator._strip_macos_quarantine(sidecar_mask)
                            meta["mask_file"] = mask_path.name
                        except Exception as e:
                            print(f"[state] Failed to copy mask to generated dir: {e}", flush=True)
                    results.append(meta)
                    with _gallery_lock:
                        GALLERY_INDEX[meta["id"]] = meta
                    with _JOBS_LOCK:
                        job["phase"] = "saving"
                        job["phase_detail"] = "Finalizing and saving image..."
                        job["last_saved"] = {"id": meta["id"], "index": i + 1, "batch": batch}
                        job["committed_count"] = i + 1
                        job["last_result"] = meta
                        job["partial_results"] = list(results)
                    try:
                        record_pending_job(
                            job_id,
                            req.model_dump(),
                            {"committed_count": i + 1, "resolved_base_seed": base_seed},
                        )
                    except Exception as exc:
                        print(f"[queue_recovery] warning persisting progress: {exc}", flush=True)

                if len(results) == batch and results:
                    status = "done"
                else:
                    status = "error"
            except generator.GenerationCancelled:
                status = "cancelled"
            except Exception as e:
                import traceback
                traceback.print_exc()
                status = "error"
                with _JOBS_LOCK:
                    err_text = str(e)
                    if isinstance(e, KeyError) or not err_text.strip() or err_text.strip().isdigit():
                        job["error"] = f"{type(e).__name__}: {err_text}" if err_text else type(e).__name__
                    else:
                        job["error"] = str(e)
                    # Structured error codes (e.g. LayoutMismatchError.error_code)
                    # ride along on the job so the UI can offer a repair/reinstall
                    # instead of a bare message.
                    _code = getattr(e, "error_code", None)
                    if _code:
                        job["error_code"] = _code
                        _mid = getattr(e, "model_id", None)
                        if _mid:
                            job["error_model_id"] = _mid
                generator._drop_mflux_pipeline()
            except BaseException as be:
                import traceback
                traceback.print_exc()
                status = "error"
                with _JOBS_LOCK:
                    job["error"] = f"Interrupted: {type(be).__name__}"
                generator._drop_mflux_pipeline()
            finally:
                hardware_limits.release_metal_cache()
                try:
                    remove_pending_job(job_id)
                except Exception as e:
                    print(f"[queue_recovery] error clearing pending job {job_id}: {e}", flush=True)
                recovery_data = None
                with _JOBS_LOCK:
                    job.pop("cancel_event", None)
                    if job.get("status") == "cancelled" or status == "cancelled":
                        job["status"] = "cancelled"
                        if results:
                            job["partial_results"] = results
                        req_data = job["request"].model_dump() if hasattr(job.get("request"), "model_dump") else dict(job.get("request") or {})
                        recovery_data = req_data
                        recovery_state = {
                            "committed_count": int((job.get("last_saved") or {}).get("index", 0)),
                            "resolved_base_seed": job.get("resolved_base_seed"),
                        }
                    elif status == "done" and results:
                        job["status"] = "done"
                        job["phase"] = "done"
                        job["phase_detail"] = "Complete"
                        job["result"] = results[-1]
                        job["results"] = results
                        total_gen_time = round(sum(r.get("generation_time", 0) for r in results), 1)
                        if "progress" in job and isinstance(job["progress"], dict):
                            job["progress"]["elapsed"] = total_gen_time
                            job["progress"]["eta_seconds"] = 0
                    else:
                        job["status"] = "error"
                        if "error" not in job:
                            job["error"] = "Generation stopped or failed before producing an image"
                        if results:
                            job["partial_results"] = results
                    job["finished_at"] = time.time()
                    _prune_jobs()
                    final_status = str(job.get("status") or status)
                    error = str(job.get("error") or "").replace("\n", " ").strip()
                    error_suffix = f" error={error[:160]}" if error else ""
                    output_links = []
                    generation_seconds = 0.0
                    for result in results:
                        if not isinstance(result, dict):
                            continue
                        try:
                            generation_seconds += float(result.get("generation_time") or 0)
                        except (TypeError, ValueError):
                            pass
                        filename = result.get("file")
                        if filename:
                            try:
                                output_links.append((Path(generator.GENERATED_DIR) / str(filename)).resolve().as_uri())
                            except (OSError, ValueError):
                                pass
                    output_summary = ",".join(output_links) or "none"
                    _emit_generation_event(
                        f"[generation] END date={time.strftime('%Y-%m-%d %H:%M:%S', time.localtime())} "
                        f"job={job_id} model={req.model} status={final_status} "
                        f"elapsed={time.monotonic() - generation_started:.1f}s generation_time={generation_seconds:.1f}s "
                        f"images={len(results)} output={output_summary}{error_suffix}"
                    )
                if recovery_data is not None:
                    try:
                        record_recoverable_job(
                            job_id,
                            recovery_data,
                            reason="cancelled",
                            resume_state=recovery_state,
                        )
                    except Exception as e:
                        print(f"[queue_recovery] error archiving job {job_id}: {e}", flush=True)
        except Exception as outer_be:
            print(f"[worker] critical job loop error: {outer_be}", flush=True)
            with _JOBS_LOCK:
                if job_id in JOBS and JOBS[job_id].get("status") == "generating":
                    JOBS[job_id]["status"] = "error"
                    JOBS[job_id]["error"] = f"Fatal worker error: {outer_be}"
                    JOBS[job_id]["finished_at"] = time.time()
        finally:
            _job_queue.task_done()


# Start background worker daemon
threading.Thread(target=_worker, daemon=True).start()


# --- LoRA Registry State & Helpers ---
_loras_lock = threading.RLock()


_MAX_LICENSE_KEYS = {"identifier", "url", "source_url", "permissions", "fetched_at"}


def _valid_license_block(value: object) -> bool:
    """Bound the licence metadata a LoRA registry row may carry.

    The block is source-supplied and is stored verbatim, so it must not be able
    to grow into an unbounded object inside loras.json.
    """
    if value is None:
        return True
    if not isinstance(value, dict) or len(value) > len(_MAX_LICENSE_KEYS):
        return False
    if set(value) - _MAX_LICENSE_KEYS:
        return False
    for key in ("identifier", "url", "source_url"):
        item = value.get(key)
        if item is not None and (not isinstance(item, str) or len(item) > 2048):
            return False
    permissions = value.get("permissions")
    if permissions is not None:
        if not isinstance(permissions, dict) or len(permissions) > 16:
            return False
        for name, item in permissions.items():
            if not isinstance(name, str) or len(name) > 64:
                return False
            if isinstance(item, bool) or item is None:
                continue
            if isinstance(item, list):
                if len(item) > 16 or any(not isinstance(x, str) or len(x) > 64 for x in item):
                    return False
            elif not isinstance(item, str):
                return False
    fetched = value.get("fetched_at")
    if fetched is not None and not isinstance(fetched, (int, float)):
        return False
    return True


def _valid_registry_entry(entry: object) -> bool:
    if not isinstance(entry, dict):
        return False
    name = entry.get("name")
    path = entry.get("path")
    valid = (
        isinstance(name, str)
        and 0 < len(name) <= 200
        and isinstance(path, str)
        and 0 < len(path) <= 4096
        and "\x00" not in path
    )
    if not valid:
        return False
    sha256 = entry.get("sha256")
    if sha256 is not None and (not isinstance(sha256, str) or not sha256 or len(sha256) > 128 or any(ord(char) < 32 for char in sha256)):
        return False
    if not _valid_license_block(entry.get("license")):
        return False
    triggers = entry.get("triggers")
    if triggers is not None:
        if not isinstance(triggers, list) or len(triggers) > 16:
            return False
        if any(
            not isinstance(trigger, str)
            or len(trigger) > 200
            or any(ord(char) < 32 or ord(char) == 127 for char in trigger)
            for trigger in triggers
        ):
            return False
    base_model = entry.get("base_model")
    if base_model is not None and (not isinstance(base_model, str) or len(base_model) > 32):
        return False
    return True


def _loras_signature():
    try:
        st = LORAS_FILE.stat()
    except OSError:
        return None
    try:
        resolved = str(LORAS_FILE.resolve())
    except OSError:
        resolved = ""
    return (st.st_mtime_ns, st.st_size, resolved)


# (signature, validated registry) for the last successful _read_loras(). Every
# caller holds _loras_lock, so no extra locking is needed here.
_loras_cache: dict = {}

# One family re-inspection per process. The rows most likely to be wrong are the
# ones an old detector stored as flux2, qwen or sdxl; conclusive header evidence
# fixes them in place, and duplicate rows survive because nothing is keyed by name.
_families_migrated = False
_suspect_bases = {None, "sdxl", "flux2", "qwen"}


def _backfill_legacy_family_pins(entries: list[dict]) -> int:
    """Protect pre-0.4.6 manual pins without freezing stale auto-labels.

    Rows predate ``family_pinned``. For a suspect legacy label (``sdxl`` or
    ``flux2``), the safetensors header is consulted first: when it conclusively
    names a different family, the row is an old auto-label and is left unpinned
    so migration can correct it. A non-suspect label, an unreadable header, or a
    header that agrees is treated as an explicit historical choice and pinned.
    """
    changed = 0
    for entry in entries:
        if "family_pinned" in entry:
            continue
        base_model = entry.get("base_model")
        if not isinstance(base_model, str) or not base_model.strip():
            continue
        if base_model in _suspect_bases:
            path_value = entry.get("path")
            resolved = None
            if isinstance(path_value, str) and path_value:
                resolved = _inspect_safetensors_resolved(
                    Path(path_value), allow_name_fallback=False
                )
            if (
                resolved is not None
                and not resolved.unsupported
                and resolved.family != base_model
            ):
                continue
        entry["family_pinned"] = True
        changed += 1
    return changed


def _has_flux2_bfl_structure(path: Path) -> bool:
    header = _read_safetensors_header(path)
    if not isinstance(header, dict):
        return False
    keys = [str(key) for key in header if key != "__metadata__"]
    return model_families.flux2_bfl_structure(keys) is not None


def _correct_lora_families(entries: list[dict], only_suspect: bool = True) -> int:
    changed = 0
    for entry in entries:
        current = entry.get("base_model")
        if only_suspect and current not in _suspect_bases:
            continue
        path_value = entry.get("path")
        if not isinstance(path_value, str) or not path_value:
            continue
        # Header evidence only: a filename must not silently relabel a row that
        # the user may have pinned explicitly.
        resolved = _inspect_safetensors_resolved(Path(path_value), allow_name_fallback=False)
        if (
            resolved is None
            or resolved.unsupported
            or not model_families.is_lora_supported(resolved.family)
        ):
            continue
        if entry.get("family_pinned"):
            # The old detector called FLUX.2 BFL adapters "qwen" because both
            # vocabularies contain img_mlp, then the legacy-pin migration froze
            # that false label. Full FLUX.2 block coverage is conclusive enough
            # to repair even a pinned row; other manual pins stay authoritative.
            if not (
                current == "qwen"
                and resolved.family == "flux2"
                and _has_flux2_bfl_structure(Path(path_value))
            ):
                continue
        if current != resolved.family:
            entry["base_model"] = resolved.family
            changed += 1
        if resolved.subtype and entry.get("family_subtype") != resolved.subtype:
            entry["family_subtype"] = resolved.subtype
            changed += 1
    return changed


def migrate_lora_families(force: bool = False) -> dict:
    """Re-inspect registry rows and correct wrong family labels.

    Rows are edited in place; the registry is never rebuilt from a name-keyed map,
    because names are not unique and that pattern has silently dropped rows.
    """
    global _families_migrated, _migration_suppressed
    with _loras_lock:
        _migration_suppressed = True
        try:
            entries = _read_loras()
        finally:
            _migration_suppressed = False
        changed = _correct_lora_families(entries, only_suspect=not force)
        if changed:
            _write_loras(entries)
        _families_migrated = True
    return {"status": "ok", "total": len(entries), "updated": changed}


_migration_suppressed = False


def _read_loras() -> list[dict]:
    with _loras_lock:
        signature = _loras_signature()
        cached = _loras_cache.get("loras")
        if cached is not None and _loras_cache.get("signature") == signature:
            return [dict(entry) for entry in cached]
        try:
            if signature is None:
                return []
            if not LORAS_FILE.resolve().is_relative_to(DATA_DIR.resolve()) or signature[1] > MAX_RUNTIME_JSON_BYTES:
                raise ValueError("LoRA registry exceeds the runtime state size limit")
            data = json.loads(LORAS_FILE.read_text(encoding="utf-8"))
        except ValueError:
            raise
        except (OSError, UnicodeError, json.JSONDecodeError):
            return []
        if not isinstance(data, list):
            return []
        valid = [dict(entry) for entry in data[:512] if _valid_registry_entry(entry)]
        global _families_migrated, _migration_suppressed
        if not _families_migrated and not _migration_suppressed:
            original = [dict(entry) for entry in valid]
            changed = _backfill_legacy_family_pins(valid)
            changed += _correct_lora_families(valid)
            if changed:
                try:
                    _ensure_private_dir(LORAS_FILE.parent)
                    _atomic_write_text(
                        LORAS_FILE, json.dumps(valid, indent=2, allow_nan=False)
                    )
                except Exception as exc:
                    # Do not mark the migration done and do not cache the
                    # unpersisted mutation: the next read must retry it.
                    print(
                        f"[loras] family migration write failed: {exc}",
                        flush=True,
                    )
                    _loras_cache.clear()
                    return [dict(entry) for entry in original]
                _families_migrated = True
                signature = _loras_signature()
            else:
                _families_migrated = True
        _loras_cache["signature"] = signature
        _loras_cache["loras"] = valid
        return [dict(entry) for entry in valid]


def _write_loras(loras: list[dict]):
    with _loras_lock:
        valid = [dict(entry) for entry in loras[:512] if _valid_registry_entry(entry)]
        _ensure_private_dir(LORAS_FILE.parent)
        _atomic_write_text(LORAS_FILE, json.dumps(valid, indent=2, allow_nan=False))
        _loras_cache.clear()


def _upsert_lora_entries(entries: list[dict]):
    with _loras_lock:
        loras = _read_loras()
        for entry in entries:
            if not _valid_registry_entry(entry):
                raise ValueError("invalid LoRA registry entry")
            loras = [
                item
                for item in loras
                if item.get("name") != entry.get("name") and item.get("path") != entry.get("path")
            ]
            loras.append(dict(entry))
        _write_loras(loras)


def _remove_lora_entries(names: set[str] | None = None, paths: set[str] | None = None):
    names = names or set()
    paths = paths or set()
    if not names and not paths:
        return []
    with _loras_lock:
        loras = _read_loras()
        removed = [entry for entry in loras if entry.get("name") in names or entry.get("path") in paths]
        removed_ids = {id(entry) for entry in removed}
        remaining = [entry for entry in loras if id(entry) not in removed_ids]
        if removed:
            _write_loras(remaining)
        return removed


def _read_safetensors_header(path: Path) -> dict | None:
    return civitai_service.read_valid_safetensors_header(path)


def _inspect_safetensors_resolved(
    path: Path, *, allow_name_fallback: bool = True
) -> model_families.Resolved | None:
    header = _read_safetensors_header(path)
    if header is None:
        return None
    return model_families.resolve_safetensors(
        header, path.name, allow_name_fallback=allow_name_fallback
    )


def _inspect_safetensors(path: Path) -> tuple[str | None, list[str]]:
    """Fast inspection of the safetensors header: canonical family and triggers.

    The family comes from the shared resolver. An inconclusive layout returns None;
    it is never guessed as SDXL or FLUX.2.
    """
    header = _read_safetensors_header(path)
    if header is None:
        return None, []
    try:
        meta = header.get("__metadata__", {})
        resolved = model_families.resolve_safetensors(header, path.name)
        base_model = (
            resolved.family
            if resolved is not None and not resolved.unsupported
            else None
        )

        triggers = []
        if base_model == "ideogram":
            for key in ("modelspec.trigger_phrase", "instance_prompt", "trigger_words", "trigger_word", "trigger"):
                value = meta.get(key)
                if not isinstance(value, str):
                    continue
                for part in value.split(",") if key == "trigger_words" else [value]:
                    word = " ".join(part.split())
                    if word and len(word) <= 200 and all(ord(char) >= 32 and ord(char) != 127 for char in word):
                        triggers.append(word)
            return base_model, list(dict.fromkeys(triggers))[:3]
        if "ss_tag_frequency" in meta:
            try:
                tf = json.loads(meta["ss_tag_frequency"])
                for cat, tags in tf.items():
                    for tag, count in tags.items():
                        if count >= 10 and len(tag) > 2 and tag.lower() not in (
                            "simple background", "white background", "no humans", "1girl", "solo", "looking at viewer"
                        ):
                            if tag not in triggers:
                                triggers.append(tag)
            except Exception:
                pass
        if "modelspec.trigger_phrase" in meta:
            phrase = meta["modelspec.trigger_phrase"]
            if phrase and phrase not in triggers:
                triggers.append(phrase)

        return base_model, triggers[:3]
    except Exception:
        return None, []


def sync_lora_entry_with_civitai(entry: dict, force: bool = False) -> bool:
    """Enrich single LoRA entry with SHA256 and Civitai metadata. Returns True if changed."""
    changed = False
    p = Path(entry.get("path", ""))
    if not p.is_file():
        return False

    # The tensor layout is authoritative. Civitai's baseModel is user-supplied
    # metadata on the upload and has been wrong for MOSS adapters before.
    detected_base, _ = _inspect_safetensors(p)
    if not entry.get("family_pinned") and detected_base and entry.get("base_model") != detected_base:
        entry["base_model"] = detected_base
        changed = True

    if not entry.get("sha256") or force:
        try:
            entry["sha256"] = civitai_service.compute_file_sha256(p)
            changed = True
        except Exception:
            return changed

    if (not entry.get("civitai_version_id") or force) and entry.get("sha256"):
        try:
            civitai_data = civitai_service.fetch_by_hash(entry["sha256"])
            if civitai_data:
                cm = civitai_service.extract_civitai_metadata(civitai_data)
                if cm.get("civitai_version_id"):
                    entry["civitai_version_id"] = cm["civitai_version_id"]
                    changed = True
                if cm.get("civitai_model_id"):
                    entry["civitai_model_id"] = cm["civitai_model_id"]
                    changed = True
                if cm.get("civitai_model_name"):
                    entry["civitai_model_name"] = cm["civitai_model_name"]
                    changed = True
                if cm.get("civitai_version_name"):
                    entry["civitai_version_name"] = cm["civitai_version_name"]
                    changed = True
                if cm.get("base_model") and not detected_base and not entry.get("base_model"):
                    entry["base_model"] = cm["base_model"]
                    changed = True
                current_triggers = list(entry.get("triggers", []))
                for t in cm.get("triggers", []):
                    if t and t not in current_triggers:
                        current_triggers.append(t)
                        changed = True
                entry["triggers"] = current_triggers
        except Exception as e:
            print(f"[civitai] Failed querying Civitai for {entry.get('name')}: {e}", flush=True)

    return changed


def refresh_licenses() -> dict:
    """Fetch licence blocks for registry entries that name a Civitai model.

    Deliberately NOT called from any read path. `GET /api/loras` is polled by the
    frontend, so a licence fetch inside it would make rendering depend on a third
    party and stall every list view while that party is slow. Licences arrive because
    the user asked for them, not because a list was rendered.

    The lock discipline is the same one `_discover_local_loras` documents: hold
    `_loras_lock` for each read and each write, never across the network call. Each
    fetch is individually bounded inside `licensing`, and a failure returns None, which
    costs the badge and nothing else -- an unreachable source must never cost the entry.

    Only entries carrying a `civitai_model_id` are considered. A LoRA the user built
    themselves has no Civitai model, and there is no licence to fetch for it; writing
    an empty block would suggest one had been checked and found.
    """
    import licensing

    updated = 0
    skipped = 0
    failed = 0

    for entry in _read_loras():
        model_id = entry.get("civitai_model_id")
        if not model_id:
            skipped += 1
            continue
        info = licensing.fetch_civitai_license(model_id)
        if info is None:
            # Keep whatever is stored. A transient outage must not erase a licence
            # that was fetched successfully once.
            failed += 1
            continue
        payload = info.to_dict()
        if _same_license(entry.get("license"), payload):
            skipped += 1
            continue
        if _write_license(entry.get("name"), entry.get("path"), payload):
            updated += 1
        else:
            # The entry went away underneath us -- deleted from another tab while the
            # fetch was in flight. Counted as skipped so the three counters still add
            # up to the registry size, which is the only way the UI can explain itself.
            skipped += 1

    return {"updated": updated, "skipped": skipped, "failed": failed}


def _same_license(stored, payload) -> bool:
    """True when a fetch returned what is already stored.

    `fetched_at` is excluded. It is stamped at the fetch boundary, so two fetches are
    never byte-equal and the comparison would never match -- every refresh would report
    `updated` and rewrite `loras.json`, bumping its mtime and invalidating the read
    cache for every other caller.

    The timestamp records when we last *checked*. That is useful on its own, but the
    question this branch asks is "do we already know the answer", and the answer has not
    changed just because we asked again.
    """
    if not isinstance(stored, dict):
        return False
    a = {k: v for k, v in stored.items() if k != "fetched_at"}
    b = {k: v for k, v in payload.items() if k != "fetched_at"}
    return a == b


def _write_license(name, path, payload) -> bool:
    """Set `license` on one registry entry, matched on name AND path.

    Matching on both is not redundant. The registry has no unique key: `_upsert_lora_
    entries` treats an entry as the same one when either its name OR its path matches, so
    two entries may share a name. An earlier version collected the registry into a dict
    keyed on `name` and wrote the values back, which silently dropped every duplicate but
    the last -- so pressing the refresh button deleted a LoRA.

    Editing the entry in place also means entries this function did not touch are written
    back byte-identical, rather than rebuilt from a lossy intermediate.
    """
    with _loras_lock:
        loras = _read_loras()
        found = False
        for entry in loras:
            if entry.get("name") == name and entry.get("path") == path:
                entry["license"] = payload
                found = True
                break
        if not found:
            return False
        _write_loras(loras)
        return True


def _discover_local_loras():
    """Register safetensors dropped into lora_files/ or SDXL/. Runs at startup and after uploads.

    Deliberately does NOT hold _loras_lock for the duration. The slow parts here
    are reading every safetensors header, streaming a full-file SHA-256 for any
    registry entry that lacks one, and a Civitai HTTP lookup (8s timeout) per
    entry needing metadata. That used to all happen inside the lock, so a single
    entry missing its sha256 stalled /api/loras and /api/gallery/loras - both of
    which need that same lock - for the length of a 4-12s hash plus the HTTP
    round trip, on a background thread, at every startup.

    _read_loras() and _upsert_lora_entries() each take the lock only for the
    duration of their own read or write, so the registry merge stays atomic.
    """
    loras = _read_loras()
    changed = False

    for lora in loras:
        path = Path(lora.get("path", ""))
        if path.is_absolute() and (not path.is_file() or not civitai_service.is_valid_safetensors(path)):
            print(f"[loras] Retaining unavailable LoRA entry: {lora.get('name')} ({path})", flush=True)

    for lora in loras:
        lora.setdefault("triggers", [])
        if not lora["triggers"]:
            lora["triggers"] = next(
                (trigger for key, trigger in _KNOWN_TRIGGERS.items() if key in lora["name"]), [])
            if lora["triggers"]:
                changed = True
        if not lora.get("civitai_version_id") or not lora.get("sha256"):
            if sync_lora_entry_with_civitai(lora):
                changed = True

    known_paths = {lora["path"] for lora in loras}
    known_names = {lora["name"] for lora in loras}
    for folder in (LORA_FILES_DIR, SDXL_LORA_DIR):
        for f in sorted(folder.glob("*.safetensors")):
            if not f.resolve().is_relative_to(folder.resolve()):
                continue
            if "f42SDXL" in f.name or "Juggernaut" in f.name:
                continue
            try:
                if f.stat().st_size > 2 * (1 << 30):
                    continue
            except OSError:
                pass
            resolved = str(f.resolve())
            if resolved in known_paths:
                continue
            name = f.stem.split("__", 1)[-1]
            if name in known_names:
                continue
            base, triggers = _inspect_safetensors(f)
            if not base:
                continue
            entry = {
                "name": name,
                "path": resolved,
                "scale": 1.0,
                "triggers": triggers or next((t for k, t in _KNOWN_TRIGGERS.items() if k in name), []),
                "base_model": base,
            }
            old = next((lora for lora in loras if lora["name"] == entry["name"]), None)
            if old and old.get("base_model"):
                entry["base_model"] = old["base_model"]
            sync_lora_entry_with_civitai(entry)
            loras = [lora for lora in loras if lora["name"] != entry["name"]]
            loras.append(entry)
            known_paths.add(resolved)
            changed = True
    if changed:
        # _write_loras, not _upsert: upsert dedupes by name-or-path and would
        # silently collapse duplicate rows the migration is required to keep.
        _write_loras(loras)



# --- Async Downloads State ---
DOWNLOAD_TASKS: dict[str, dict] = {}
_DOWNLOAD_LOCK = threading.RLock()

# --- Async Model (weights) Download State ---
MODEL_DOWNLOAD_TASKS: dict[str, dict] = {}
_MODEL_DOWNLOAD_LOCK = threading.RLock()


def refresh_model_licenses() -> dict:
    """Fetch a licence for every registry model that names a Hugging Face repo.

    The model-side counterpart to `refresh_licenses`. They are deliberately separate:
    the LoRA registry asks Civitai and keys on `civitai_model_id`, while models come
    from Hugging Face and key on the repo id in `generator.MODELS`.

    This exists because the Models inventory has a Licence column that was always
    empty. The button wired to it called the LoRA endpoint, so pressing "refresh" on a
    table full of models did nothing to it -- it refreshed a different registry, found
    nothing to change, and reported it.

    Written back through `app_settings` rather than into the LoRA registry: models are
    not LoRAs, and `model_defaults` already establishes that a per-model dict belongs
    in settings.
    """
    import app_settings
    import generator
    import licensing

    stored = dict(app_settings.get_setting("model_licenses") or {})
    updated = skipped = failed = 0

    for model in generator.MODELS.values():
        model_id = model.get("id")
        repo = model.get("repo")
        if not model_id or not repo:
            skipped += 1
            continue
        info = licensing.fetch_hf_license(repo)
        if info is None:
            # Leave whatever is cached. A transient outage must not blank a licence
            # that was fetched successfully once.
            failed += 1
            continue
        payload = info.to_dict()
        if _same_license(stored.get(model_id), payload):
            skipped += 1
            continue
        stored[model_id] = payload
        updated += 1

    if updated:
        app_settings.update_settings({"model_licenses": stored})
    return {"updated": updated, "skipped": skipped, "failed": failed}
