import asyncio
import json
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import uuid
import zipfile
from collections import Counter
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

import generator
import app_settings
import hardware_limits
import prompt_enhancer
import security_pro
import state
from prompt_enhancer import EnhancementCancelled, enhance_prompt, list_engine_system_prompts
from state import (
    GENERATED_DIR,
    UPLOADS_DIR,
    _gallery_lock,
    _IMAGE_MUTATION_LOCK,
    _image_is_deleted,
    _mark_image_deleted,
    _unmark_image_deleted,
    GALLERY_INDEX,
    ensure_gallery_index,
    _validate_image_id,
    _atomic_write_text,
    _read_loras,
    _validate_lora_path,
    LoRA,
)

router = APIRouter(tags=["gallery"])

# Live progress for in-flight fills, keyed by the client-supplied token.
#
# Deliberately NOT state.JOBS. That registry drives the text-to-image queue, which is
# persistent and survives restarts because a queued generation must not be lost; a fill
# is a foreground request on an HTTP connection that dies with its tab, so persisting it
# would leave phantom entries after a crash. In memory, and pruned in the route's
# finally, is the right lifetime.
_FILL_PROGRESS: dict[str, dict] = {}
_FILL_PROGRESS_LOCK = threading.Lock()


def _fill_progress_put(token: str, value: dict) -> None:
    with _FILL_PROGRESS_LOCK:
        _FILL_PROGRESS[token] = value

# Image bytes are written once under a unique id and never mutated, but
# delete_image() unlinks them permanently. A long `immutable` window would keep a
# deleted image visible in any browser that already fetched it, so this trades a
# little staleness for the refetch win: fresh for an hour (covers all tab
# switching and reloads), then served stale while revalidating, so a delete
# surfaces within about an hour instead of never.
_IMAGE_BYTES_HEADERS = {
    "Cache-Control": "public, max-age=3600, stale-while-revalidate=86400",
}
_SAFE_LAYER_FILENAME_RE = re.compile(r"\A[A-Za-z0-9][A-Za-z0-9._-]{0,127}\.png\Z")


def _matches_lora_filter(item: dict, lora_filter: str) -> bool:
    if not lora_filter or lora_filter.strip().lower() in ("", "all", "*"):
        return True
    loras = item.get("loras")
    if isinstance(loras, (dict, str)):
        loras = [loras]
    elif not isinstance(loras, list):
        loras = []
    clean = lora_filter.strip().lower()
    if clean in ("__none__", "none", "no-lora", "no_lora", "without-lora", "without_lora"):
        return len(loras) == 0
    if clean in ("__any__", "any", "has-lora", "has_lora", "with-lora", "with_lora"):
        return len(loras) > 0
    for lora in loras:
        if isinstance(lora, dict):
            name = (lora.get("name") or "").strip().lower()
            path = (lora.get("path") or "").strip().lower()
            stem = Path(path).stem.lower() if path else ""
            filename = Path(path).name.lower() if path else ""
            version_id = str(lora.get("modelVersionId") or lora.get("civitai_version_id") or "").lower()
            source_id = str(lora.get("modelId") or lora.get("civitai_model_id") or "").lower()
            if clean in (name, stem, filename, version_id, source_id) or clean in name or (stem and clean in stem):
                return True
        elif isinstance(lora, str):
            value = lora.strip().lower()
            stem = Path(value).stem.lower()
            if clean in (value, stem) or clean in value:
                return True
    return False


def _has_reference_input(item: dict) -> bool:
    """True when an image was generated from a reference, mask, or fill source."""
    refs = item.get("reference_images")
    if isinstance(refs, (list, tuple)):
        if any(str(value or "").strip() for value in refs):
            return True
    elif str(refs or "").strip():
        return True
    for key in ("reference_image", "mask_file", "mask_image", "mask_path", "filled_from"):
        if str(item.get(key) or "").strip():
            return True
    return False


def _resolve_under(path: Path, root: Path) -> Path | None:
    try:
        resolved = path.resolve()
    except (OSError, RuntimeError, ValueError):
        return None
    return resolved if resolved != root and resolved.is_relative_to(root) else None


def _load_image_meta(image_id: str) -> dict:
    _validate_image_id(image_id)
    path = _resolve_under(GENERATED_DIR / f"{image_id}.json", GENERATED_DIR.resolve())
    if path is None or not path.is_file():
        raise HTTPException(404, "not found")
    try:
        if path.stat().st_size > 8 * 1024 * 1024:
            raise ValueError("metadata is too large")
        data = json.loads(path.read_text("utf-8"))
    except (OSError, UnicodeError, ValueError, json.JSONDecodeError) as e:
        raise HTTPException(500, "image metadata is invalid") from e
    if not isinstance(data, dict) or data.get("id") != image_id:
        raise HTTPException(500, "image metadata does not match its id")
    return data


def _created_at_ts(item: dict) -> float:
    """Coerce created_at (Unix float or ISO-8601 string) to a sortable float."""
    val = item.get("created_at", 0)
    if isinstance(val, (int, float)):
        return float(val)
    if isinstance(val, str):
        try:
            from datetime import datetime
            return datetime.fromisoformat(val.replace("Z", "+00:00")).timestamp()
        except Exception:
            return 0.0
    return 0.0


@router.get("/api/gallery")
@router.get(
    "/api/images",
    summary="List gallery images",
    description="Returns paginated image metadata with optional filters. /api/gallery also serves this listing.",
)
def gallery(
    query: str = "",
    tags: str = "",
    sort: str = "newest",
    page: int = 1,
    limit: int = 24,
    model: str = "",
    lora: str = "",
    favorite: bool = False,
    reference: bool = False,
):
    if len(query) > 200 or len(tags) > 1000 or len(model) > 120 or len(lora) > 4096:
        raise HTTPException(400, "gallery filter is too long")
    # Self-heal an index that came up empty because the scan could not read the
    # data directory at startup. Without this the gallery stays empty until the app
    # is restarted, which is indistinguishable from having no images.
    ensure_gallery_index()
    if sort not in ("newest", "oldest"):
        raise HTTPException(400, "invalid sort order")
    if model and not generator.get_model_info(model):
        raise HTTPException(400, "unknown model")
    page = max(1, page)
    limit = min(max(1, limit), 100)
    with _gallery_lock:
        items = [item for item in GALLERY_INDEX.values() if isinstance(item, dict)]
    if query:
        clean_query = query.lower().strip()
        items = [item for item in items if clean_query in str(item.get("prompt", "")).lower() or clean_query in str(item.get("seed", ""))]
    tag_list = list(dict.fromkeys(tag.strip().lower() for tag in tags.split(",") if tag.strip()))
    if any(len(tag) > 64 for tag in tag_list):
        raise HTTPException(400, "tag filter is too long")
    if tag_list:
        items = [item for item in items if all(tag in item.get("tags", []) for tag in tag_list)]
    if model:
        m_info = generator.get_model_info(model)
        repo = m_info.get("repo") if m_info else None
        target_model = repo or (m_info.get("id") if m_info else model)
        items = [item for item in items if item.get("model", generator.DEFAULT_MODEL) in (repo, target_model, model)]
    if lora:
        items = [item for item in items if _matches_lora_filter(item, lora)]
    if favorite:
        items = [item for item in items if bool(item.get("favorite"))]
    if reference:
        items = [item for item in items if _has_reference_input(item)]
    items.sort(key=_created_at_ts, reverse=(sort == "newest"))
    start = (page - 1) * limit
    page_items = [dict(item) for item in items[start:start + limit]]

    # The on-disk location of each image, so the shell can start a real file drag without
    # a round-trip mid-gesture. A drag begins in mouseDown and the shell cannot call back
    # into JavaScript in time, so it needs this up front; fetching it per image on hover
    # meant the *first* drag of a session had nothing to use.
    #
    # Only for the page being returned, not the whole index -- as_uri() on thousands of
    # paths to serve 24 of them would make the list call the slow thing it was optimised to
    # avoid.
    for item in page_items:
        file_url = _file_url_for(item.get("id"))
        if file_url:
            item["file_url"] = file_url
    return {"total": len(items), "page": page, "items": page_items}


def _file_url_for(image_id) -> str | None:
    """file:// URL of an image's full-resolution file, or None if it is not there.

    Percent-encoded by as_uri(), which matters: the data dir can sit on a volume whose name
    contains a space, and an unencoded space truncates the path for anything that does not
    decode it.
    """
    if not isinstance(image_id, str):
        return None
    try:
        generated_root = GENERATED_DIR.resolve()
        for suffix in (".png", ".jpeg", ".jpg"):
            path = (GENERATED_DIR / f"{image_id}{suffix}").resolve()
            if path.is_relative_to(generated_root) and path.is_file():
                return path.as_uri()
    except OSError:
        return None
    return None


class GalleryExportRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    ids: list[str] = Field(min_length=1, max_length=500)


@router.post("/api/images/export.zip")
def export_gallery_images(req: GalleryExportRequest):
    ids = list(dict.fromkeys(_validate_image_id(image_id) for image_id in req.ids))
    try:
        generated_root = GENERATED_DIR.resolve()
    except OSError:
        raise HTTPException(500, "gallery storage is unavailable")

    archive = tempfile.SpooledTemporaryFile(max_size=8 * 1024 * 1024, mode="w+b")
    exported = []
    unknown = []
    try:
        with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as bundle:
            for image_id in ids:
                image_path = None
                for suffix in (".png", ".jpeg", ".jpg"):
                    candidate = (GENERATED_DIR / f"{image_id}{suffix}").resolve()
                    if candidate.is_relative_to(generated_root) and candidate.is_file():
                        image_path = candidate
                        break
                if image_path is None:
                    unknown.append(image_id)
                    continue
                bundle.write(image_path, image_path.name)
                sidecar = (GENERATED_DIR / f"{image_id}.json").resolve()
                if sidecar.is_relative_to(generated_root) and sidecar.is_file():
                    bundle.write(sidecar, sidecar.name)
                exported.append(image_id)
            bundle.writestr(
                "export-report.json",
                json.dumps({"exported_ids": exported, "unknown_ids": unknown}, indent=2),
            )
        archive.seek(0)
    except Exception:
        archive.close()
        raise

    def chunks():
        try:
            while chunk := archive.read(1024 * 1024):
                yield chunk
        finally:
            archive.close()

    return StreamingResponse(
        chunks(),
        media_type="application/zip",
        headers={
            "Content-Disposition": 'attachment; filename="diffusionbear-images.zip"',
            "X-Export-Unknown-Count": str(len(unknown)),
            "X-Exported-Count": str(len(exported)),
        },
    )


@router.get("/api/gallery/loras")
def gallery_loras(model: str = ""):
    if len(model) > 120 or (model and not generator.get_model_info(model)):
        raise HTTPException(400, "unknown model")
    with _gallery_lock:
        items = [item for item in GALLERY_INDEX.values() if isinstance(item, dict)]
    if model:
        m_info = generator.get_model_info(model)
        repo = m_info.get("repo") if m_info else None
        target_model = repo or (m_info.get("id") if m_info else model)
        items = [item for item in items if item.get("model", generator.DEFAULT_MODEL) in (repo, target_model, model)]
    registry = _read_loras()
    by_name = {str(entry.get("name", "")).lower(): entry for entry in registry}
    by_stem = {Path(str(entry.get("path", ""))).stem.lower(): entry for entry in registry}
    counts = Counter()
    details = {}
    with_lora = 0
    without_lora = 0
    for item in items:
        loras = item.get("loras")
        if isinstance(loras, (dict, str)):
            loras = [loras]
        elif not isinstance(loras, list):
            loras = []
        if not loras:
            without_lora += 1
            continue
        with_lora += 1
        seen = set()
        for lora in loras:
            if isinstance(lora, dict):
                raw_name = str(lora.get("name") or (Path(lora["path"]).stem if lora.get("path") else "") or "Unknown").strip()
            else:
                raw_name = Path(str(lora)).stem.strip()
            match = by_name.get(raw_name.lower()) or by_stem.get(raw_name.lower())
            canonical = match.get("name") if match else raw_name
            if canonical.lower() in seen:
                continue
            seen.add(canonical.lower())
            counts[canonical] += 1
            details.setdefault(canonical, {"name": canonical, "base_model": match.get("base_model") if match else None})
    return {
        "total": len(items),
        "with_lora": with_lora,
        "without_lora": without_lora,
        "loras": [{"name": name, "count": count, "base_model": details[name]["base_model"]} for name, count in counts.most_common()],
    }


@router.get("/api/images/{image_id}")
def image_meta(image_id: str):
    _validate_image_id(image_id)
    with _gallery_lock:
        indexed = GALLERY_INDEX.get(image_id)
        if isinstance(indexed, dict) and indexed.get("id") == image_id:
            return dict(indexed)
    data = _load_image_meta(image_id)
    with _gallery_lock:
        GALLERY_INDEX[image_id] = data
    return data


@router.get(
    "/api/images/{image_id}/file",
    summary="Download an image",
    description="Serves the image bytes or a thumbnail when requested and available.",
)
def image_file(image_id: str, thumb: bool = False):
    _validate_image_id(image_id)
    if _image_is_deleted(image_id):
        raise HTTPException(404, "not found")
    generated_root = GENERATED_DIR.resolve()
    uploads_root = UPLOADS_DIR.resolve()

    if thumb:
        # Fast path: the thumb is already on disk, so no mutation lock is needed.
        # A 24-cell gallery page used to serialize here on the global RLock.
        source = None
        for suffix in (".png", ".jpeg", ".jpg", ".webp"):
            source = _resolve_under(GENERATED_DIR / f"{image_id}{suffix}", generated_root)
            if source is None or source.exists():
                break
        cached_thumb = _resolve_under(GENERATED_DIR / f"{image_id}_thumb.png", generated_root)
        if source is None or not source.is_file():
            cached_thumb = None
        if cached_thumb is not None and not cached_thumb.is_file() and suffix != ".webp":
            with _IMAGE_MUTATION_LOCK:
                if _image_is_deleted(image_id):
                    raise HTTPException(404, "not found")
                sidecar = _resolve_under(GENERATED_DIR / f"{image_id}.json", generated_root)
                cached_thumb = None
                if sidecar is not None:
                    try:
                        cached_thumb = generator.thumbnail_path(image_id)
                    except (OSError, ValueError):
                        pass
        if cached_thumb is not None:
            thumbnail = _resolve_under(cached_thumb, generated_root)
            if thumbnail is not None and thumbnail.is_file():
                return FileResponse(
                    thumbnail,
                    media_type="image/png",
                    headers=_IMAGE_BYTES_HEADERS | {
                        "Content-Disposition": f'inline; filename="{image_id}_thumb.png"',
                        "Access-Control-Expose-Headers": "Content-Disposition",
                    },
                )
        for suffix, media_type in ((".png", "image/png"), (".jpeg", "image/jpeg"), (".jpg", "image/jpeg"), (".webp", "image/webp")):
            path = _resolve_under(GENERATED_DIR / f"{image_id}{suffix}", generated_root)
            if path is not None and path.is_file():
                return FileResponse(
                    path,
                    media_type=media_type,
                    headers=_IMAGE_BYTES_HEADERS | {
                        "Content-Disposition": f'inline; filename="{path.name}"',
                        "Access-Control-Expose-Headers": "Content-Disposition",
                    },
                )
        # Fallback for uploaded references queried as image IDs
        for suffix, media_type in ((".png", "image/png"), (".jpeg", "image/jpeg"), (".jpg", "image/jpeg"), (".webp", "image/webp")):
            path = _resolve_under(UPLOADS_DIR / f"{image_id}{suffix}", uploads_root)
            if path is not None and path.is_file():
                return FileResponse(
                    path,
                    media_type=media_type,
                    headers=_IMAGE_BYTES_HEADERS | {
                        "Content-Disposition": f'inline; filename="{path.name}"',
                        "Access-Control-Expose-Headers": "Content-Disposition",
                    },
                )
        raise HTTPException(404, "not found")

    for suffix, media_type in ((".png", "image/png"), (".jpeg", "image/jpeg"), (".jpg", "image/jpeg"), (".webp", "image/webp"), (".svg", "image/svg+xml")):
        path = _resolve_under(GENERATED_DIR / f"{image_id}{suffix}", generated_root)
        if path is not None and path.is_file():
            return FileResponse(
                path,
                media_type=media_type,
                headers=_IMAGE_BYTES_HEADERS | {
                    "Content-Disposition": f'inline; filename="{path.name}"',
                    "Access-Control-Expose-Headers": "Content-Disposition",
                },
            )
    # Fallback for uploaded references queried as image IDs
    for suffix, media_type in ((".png", "image/png"), (".jpeg", "image/jpeg"), (".jpg", "image/jpeg"), (".webp", "image/webp")):
        path = _resolve_under(UPLOADS_DIR / f"{image_id}{suffix}", uploads_root)
        if path is not None and path.is_file():
            return FileResponse(
                path,
                media_type=media_type,
                headers=_IMAGE_BYTES_HEADERS | {
                    "Content-Disposition": f'inline; filename="{path.name}"',
                    "Access-Control-Expose-Headers": "Content-Disposition",
                },
            )
    raise HTTPException(404, "not found")


@router.get("/api/images/{image_id}/layers.zip")
def image_layers_zip(image_id: str):
    _validate_image_id(image_id)
    if _image_is_deleted(image_id):
        raise HTTPException(404, "not found")
    metadata = _load_image_meta(image_id)
    if metadata.get("task") != "layer-decompose":
        raise HTTPException(404, "not a layer decomposition result")
    generated_root = GENERATED_DIR.resolve()
    filename = str(metadata.get("layers_zip") or f"{image_id}.layers.zip")
    if filename != f"{image_id}.layers.zip":
        raise HTTPException(500, "invalid layer bundle metadata")
    path = (GENERATED_DIR / filename).resolve()
    if not path.is_relative_to(generated_root) or not path.is_file():
        raise HTTPException(404, "layer bundle not found")
    return FileResponse(
        path,
        media_type="application/zip",
        headers=_IMAGE_BYTES_HEADERS | {
            "Content-Disposition": f'attachment; filename="{filename}"',
            "Access-Control-Expose-Headers": "Content-Disposition",
        },
    )


@router.get("/api/images/{image_id}/layers/{filename}")
def image_layer_file(image_id: str, filename: str):
    """Serve one composite/layer PNG from a Ming decomposition.

    The allowlist comes from the image sidecar rather than from user-controlled
    path segments, so a crafted filename cannot leave the layer directory.
    """
    _validate_image_id(image_id)
    if _image_is_deleted(image_id):
        raise HTTPException(404, "not found")
    metadata = _load_image_meta(image_id)
    if metadata.get("task") != "layer-decompose":
        raise HTTPException(404, "not a layer decomposition result")
    layer_files = metadata.get("layer_files")
    if not isinstance(layer_files, list):
        layer_files = []
    allowed = {"composite.png", str(metadata.get("composite_file") or "composite.png")}
    allowed.update(str(name) for name in layer_files)
    if filename not in allowed or not _SAFE_LAYER_FILENAME_RE.fullmatch(filename):
        raise HTTPException(404, "layer not found")
    layer_dir_name = str(metadata.get("layer_dir") or f"{image_id}.layers")
    if layer_dir_name != f"{image_id}.layers":
        raise HTTPException(500, "invalid layer directory metadata")
    generated_root = GENERATED_DIR.resolve()
    layer_dir = (GENERATED_DIR / layer_dir_name).resolve()
    path = (layer_dir / filename).resolve()
    if not (layer_dir.is_relative_to(generated_root) and path.is_relative_to(layer_dir) and path.is_file()):
        raise HTTPException(404, "layer not found")
    return FileResponse(
        path,
        media_type="image/png",
        headers=_IMAGE_BYTES_HEADERS | {
            "Content-Disposition": f'inline; filename="{filename}"',
            "Access-Control-Expose-Headers": "Content-Disposition",
        },
    )


@router.get("/api/images/{image_id}/layers.zip/file-url")
def image_layers_zip_file_url(image_id: str):
    _validate_image_id(image_id)
    if _image_is_deleted(image_id):
        raise HTTPException(404, "not found")
    metadata = _load_image_meta(image_id)
    if metadata.get("task") != "layer-decompose":
        raise HTTPException(404, "not a layer decomposition result")
    generated_root = GENERATED_DIR.resolve()
    filename = f"{image_id}.layers.zip"
    if metadata.get("layers_zip") != filename:
        raise HTTPException(404, "layer bundle not found")
    path = (GENERATED_DIR / filename).resolve()
    if not path.is_relative_to(generated_root) or not path.is_file():
        raise HTTPException(404, "layer bundle not found")
    generator._strip_macos_quarantine(path)
    return {"file_url": path.as_uri(), "filename": path.name, "path": str(path)}


@router.get("/api/images/{image_id}/file-url")
def image_file_url(image_id: str):
    """A file:// URL for the full-resolution image, for drag-out to Finder.

    macOS decides what a drag *is* from the URL scheme. An `http://127.0.0.1:8001/...`
    DownloadURL is treated as a web link, so dropping a gallery card on the Desktop
    wrote a link stub pointing back at the backend rather than the picture -- and a stub
    whose target dies with the app. A `file://` URL is a file, and Finder copies it.

    The loopback route still works for everything browser-shaped (a tab, a web dropzone,
    an <img>), which is why this is an addition and not a replacement.

    Exposes only a path inside GENERATED_DIR, so it discloses nothing the SPA could not
    already fetch by id. Percent-encoded, because the data dir can sit on a volume whose
    name contains a space -- an unencoded space truncates the path at the first one.
    """
    _validate_image_id(image_id)
    if _image_is_deleted(image_id):
        raise HTTPException(404, "not found")
    generated_root = GENERATED_DIR.resolve()
    for suffix in (".png", ".jpeg", ".jpg", ".svg"):
        path = (GENERATED_DIR / f"{image_id}{suffix}").resolve()
        if path.is_relative_to(generated_root) and path.is_file():
            return {"file_url": path.as_uri(), "filename": path.name, "path": str(path)}
    raise HTTPException(404, "not found")


@router.post("/api/images/{image_id}/reveal")
def reveal_image(image_id: str):
    _validate_image_id(image_id)
    if sys.platform != "darwin":
        raise HTTPException(400, "reveal is only available on macOS")
    generated_root = GENERATED_DIR.resolve()
    for suffix in (".png", ".jpeg", ".jpg"):
        path = (GENERATED_DIR / f"{image_id}{suffix}").resolve()
        if path.is_relative_to(generated_root) and path.is_file():
            try:
                subprocess.run(["open", "-R", str(path)], check=False, timeout=10)
            except (OSError, subprocess.SubprocessError) as e:
                raise HTTPException(500, "failed to reveal image") from e
            return {"ok": True, "path": str(path)}
    raise HTTPException(404, "not found")


class TagsRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    tags: list[str] = Field(max_length=32)


@router.post("/api/images/{image_id}/tags")
def set_tags(image_id: str, req: TagsRequest):
    if any(not isinstance(tag, str) or not tag.strip() or len(tag.strip()) > 64 for tag in req.tags):
        raise HTTPException(400, "invalid tag")
    with _IMAGE_MUTATION_LOCK:
        if _image_is_deleted(image_id):
            raise HTTPException(404, "not found")
        metadata = _load_image_meta(image_id)
        metadata["tags"] = sorted({tag.strip().lower() for tag in req.tags if tag.strip()})
        path = _resolve_under(GENERATED_DIR / f"{image_id}.json", GENERATED_DIR.resolve())
        if path is None:
            raise HTTPException(404, "not found")
        _atomic_write_text(path, json.dumps(metadata, indent=2, allow_nan=False))
        with _gallery_lock:
            GALLERY_INDEX[image_id] = metadata
    return metadata


class ImageFlagsRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    favorite: bool | None = None
    blurred: bool | None = None


@router.post("/api/images/{image_id}/flags")
def set_image_flags(image_id: str, req: ImageFlagsRequest):
    _validate_image_id(image_id)
    if req.favorite is None and req.blurred is None:
        raise HTTPException(400, "at least one flag must be specified")
    with _IMAGE_MUTATION_LOCK:
        if _image_is_deleted(image_id):
            raise HTTPException(404, "not found")
        metadata = _load_image_meta(image_id)
        if req.favorite is not None:
            metadata["favorite"] = bool(req.favorite)
        if req.blurred is not None:
            metadata["blurred"] = bool(req.blurred)
        path = _resolve_under(GENERATED_DIR / f"{image_id}.json", GENERATED_DIR.resolve())
        if path is None:
            raise HTTPException(404, "not found")
        _atomic_write_text(path, json.dumps(metadata, indent=2, allow_nan=False))
        with _gallery_lock:
            GALLERY_INDEX[image_id] = metadata
    return metadata


class UpscaleRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    scale: Literal[2, 4] = 2


def _default_fill_engine() -> str:
    """Resolved lazily so importing this router does not import the engine registry."""
    import fill as fill_mod
    return fill_mod.DEFAULT_FILL_ENGINE


class FillRequest(BaseModel):
    """A generative fill: regenerate the masked region of an existing image.

    The mask arrives as a base64 PNG data URL rather than a stored file. It is a
    transient instruction, not an artifact: writing it into generated/ would add a
    non-image to the gallery and to the storage manifest for every fill ever done.
    """

    model_config = ConfigDict(extra="forbid", strict=True)

    # White = regenerate. Sent by the browser as a PNG data URL.
    mask: str = Field(min_length=16, max_length=24 * 1024 * 1024)
    prompt: str = Field(default="", max_length=4000)
    # The default comes from fill.DEFAULT_FILL_ENGINE, not a literal. It used to be
    # hardcoded to "z-image-turbo" here, which is an engine that accepts references
    # but cannot spatially fill -- so a request that omitted `model` failed with a
    # 400 about an engine the caller never asked for.
    model: str = Field(default_factory=_default_fill_engine, max_length=80)
    seed: int | None = Field(default=None, ge=0, le=state.MAX_SAFE_SEED)
    steps: int | None = Field(
        default=None, ge=1, le=hardware_limits.ABSOLUTE_MAX_STEPS
    )
    width: int | None = Field(default=None, ge=64, le=8192)
    height: int | None = Field(default=None, ge=64, le=8192)
    guidance: float | None = Field(default=None, ge=0.0, le=20.0)
    loras: list[LoRA] | None = None
    allow_extended_steps: bool = False
    steps_ack: str | None = Field(default=None, max_length=80)
    # Names this fill so the UI can poll its progress and cancel it. Optional: a caller
    # that does not want either still works, the server just makes one up.
    token: str | None = Field(default=None, min_length=8, max_length=64, pattern=r"^[A-Za-z0-9_-]+$")

    @field_validator("prompt")
    @classmethod
    def _strip_prompt(cls, v: str) -> str:
        return v.strip()

    @model_validator(mode="after")
    def _validate_mode(self):
        import fill as fill_mod

        if self.model == fill_mod.ERASE_ENGINE:
            if (self.prompt or self.loras or self.guidance is not None
                    or self.steps not in (None, fill_mod.ERASE_STEPS)
                    or self.width is not None or self.height is not None):
                raise ValueError("Moebius Erase uses only a painted mask and an optional seed")
        elif not self.prompt:
            raise ValueError("a prompt describing what to add is required")
        return self

    @field_validator("steps_ack")
    @classmethod
    def _ack_requires_flag(cls, v: str | None, info) -> str | None:
        if v is not None and info.data.get("allow_extended_steps") is not True:
            raise ValueError("steps_ack requires allow_extended_steps=true")
        return v

    @field_validator("model")
    @classmethod
    def _known_engine(cls, v: str) -> str:
        import fill as fill_mod
        if v not in fill_mod.FILL_ENGINES and v != fill_mod.ERASE_ENGINE:
            raise ValueError(
                f"{v} cannot be used for fill; allowed: "
                f"{', '.join(sorted(fill_mod.FILL_ENGINES))}"
            )
        return v


class PromptEnhanceRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    prompt: str = Field(min_length=1, max_length=16 * 1024)
    model: str = Field(default="flux2-klein-4b", min_length=1, max_length=120)
    loras: list[LoRA] = Field(default_factory=list, max_length=16)
    format: Literal["text", "json"] = "text"
    allow_downloads: bool = False
    width: int | None = Field(default=None, ge=1, le=8192)
    height: int | None = Field(default=None, ge=1, le=8192)

    @field_validator("prompt")
    @classmethod
    def _prompt_within_enhancer_budget(cls, value: str) -> str:
        limit = 16 * 1024
        if len(value.encode("utf-8")) > limit:
            raise ValueError(
                f"prompt exceeds the {limit}-byte prompt-enhancer budget"
            )
        return value


@router.post("/api/prompt/enhance")
async def enhance_prompt_route(req: PromptEnhanceRequest, request: Request):
    model_info = generator.get_model_info(req.model)
    if model_info is None:
        raise HTTPException(400, "unknown model")
    seen_paths: set[str] = set()
    for lora in req.loras:
        err = _validate_lora_path(lora.path)
        if err:
            raise HTTPException(400, err)
        if lora.path in seen_paths:
            raise HTTPException(400, "duplicate LoRA path")
        seen_paths.add(lora.path)
    if not req.allow_downloads and not prompt_enhancer.model_cached(prompt_enhancer.selected_model_id()):
        raise HTTPException(
            428,
            "Prompt enhancer model is not downloaded. Download it in Parameters → Prompt Enhancer, "
            "or tick Allow required downloads in Generate → Advanced Settings.",
        )
    cancel_event = threading.Event()
    result = {}

    def worker():
        try:
            result["res"] = enhance_prompt(
                req.prompt,
                engine=model_info.get("family") or model_info["id"],
                loras=[lora.model_dump() for lora in req.loras],
                output_format=req.format,
                cancel_event=cancel_event,
                allow_downloads=req.allow_downloads,
                width=req.width,
                height=req.height,
            )
        except EnhancementCancelled:
            result["cancelled"] = True

    task = asyncio.get_running_loop().run_in_executor(None, worker)
    while not task.done():
        if await request.is_disconnected():
            print("[prompt_enhancer] client disconnected — cancelling enhancement", file=sys.stderr)
            cancel_event.set()
            break
        await asyncio.sleep(0.2)
    try:
        await task
    except EnhancementCancelled:
        return {"cancelled": True, "original": req.prompt}
    except Exception as e:
        raise HTTPException(500, "prompt enhancement failed") from e
    if result.get("cancelled"):
        return {"cancelled": True, "original": req.prompt}
    response = result.get("res") or {}
    if response.get("error"):
        raise HTTPException(500, "prompt enhancement failed")
    return response


class SystemPromptUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    engine_key: str = Field(min_length=1, max_length=32)
    instructions: str = Field(max_length=8000)
    mode: Literal["text", "json"] = "text"


@router.get("/api/prompt/enhancer/system-prompts")
def list_system_prompts():
    try:
        return {"engines": list_engine_system_prompts()}
    except Exception as e:
        raise HTTPException(500, "failed to load enhancer profiles") from e


class EnhancerModelDownloadRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    id: str = Field(min_length=1, max_length=32)


@router.get("/api/prompt/enhancer/models")
def list_enhancer_models():
    """Both backends with live cached state, for the picker UI."""
    import prompt_enhancer

    try:
        return {"models": prompt_enhancer.list_models()}
    except Exception as e:
        raise HTTPException(500, "failed to list enhancer models") from e


@router.post("/api/prompt/enhancer/download")
def download_enhancer_model(req: EnhancerModelDownloadRequest):
    """Fetch a backend's weights. Blocking; the UI shows a spinner while it
    runs. Weights are never bundled, so first use downloads."""
    import prompt_enhancer

    try:
        path = prompt_enhancer.download_model(req.id)
    except ValueError as e:
        raise HTTPException(400, str(e)) from e
    except Exception as e:
        raise HTTPException(500, f"enhancer download failed: {e}") from e
    return {"status": "downloaded", "id": req.id, "path": path}


@router.post("/api/prompt/enhancer/system-prompts")
def update_system_prompt(req: SystemPromptUpdate):
    if req.engine_key not in app_settings.PROMPT_ENHANCER_KEYS:
        raise HTTPException(400, f"unknown engine '{req.engine_key}'")
    settings_key = "prompt_enhancer_json" if req.mode == "json" else "prompt_enhancer"
    try:
        app_settings.update_settings({settings_key: {req.engine_key: req.instructions}})
    except ValueError as e:
        raise HTTPException(400, str(e))
    return {"engines": list_engine_system_prompts()}


@router.post("/api/images/{image_id}/upscale")
def upscale(image_id: str, req: UpscaleRequest):
    _validate_image_id(image_id)
    _load_image_meta(image_id)
    try:
        metadata = generator.upscale_image(image_id, scale=req.scale)
        with _gallery_lock:
            GALLERY_INDEX[metadata["id"]] = metadata
        return metadata
    except FileNotFoundError as e:
        raise HTTPException(404, "image not found") from e
    except Exception as e:
        raise HTTPException(500, "upscale failed") from e


class RemoveBackgroundRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    subject: str | None = Field(default=None, max_length=200)
    max_side: int | None = Field(default=512, ge=64, le=4096)

    @field_validator("subject")
    @classmethod
    def _blank_subject_means_auto(cls, value: str | None) -> str | None:
        if value is None:
            return None
        value = value.strip()
        return value or None


class VectorizeRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    # Decode budget: complex scenes pass 10k tokens, upstream runs to 30k.
    max_tokens: int = Field(default=20000, ge=256, le=32768)
    # 0 = greedy (exact line work); upstream suggests 0.5-0.8 for natural scenes.
    temperature: float = Field(default=0.0, ge=0.0, le=1.5)
    crop: bool = Field(default=True)
    # Sampling noise is the dominant quality failure at temperature decoding;
    # 3 seeded candidates with palette-match selection cost ~3x decode time.
    best_of: int = Field(default=3, ge=1, le=8)
    seed: int = Field(default=101, ge=0, le=state.MAX_SAFE_SEED)
    allow_downloads: bool = False


@router.get("/api/images/vectorize/status")
def vectorize_status():
    return generator.get_usvg_status()


@router.post("/api/images/vectorize/cancel")
def cancel_vectorize():
    if not generator.is_usvg_running():
        return {"status": "not_running"}
    stopped = generator.cancel_usvg()
    return {"status": "cancelled", "stopped": stopped}


@router.get("/api/images/remove-background/status")
def remove_background_status():
    return generator.get_rmbg_status()


@router.post("/api/images/remove-background/cancel")
def cancel_remove_background():
    if not generator.is_rmbg_running():
        return {"status": "not_running"}
    stopped = generator.cancel_rmbg()
    return {"status": "cancelled", "stopped": stopped}


_IMPORT_MAX_BYTES = 50 * 1024 * 1024
_IMPORT_ALLOWED_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".heic", ".heif"}


@router.post("/api/images/import")
async def import_gallery_image(file: UploadFile = File(...)):
    import io
    from PIL import Image, ImageOps
    from image_meta import _artist_fallback, atomic_write_json, save_image_with_metadata

    ext = Path(file.filename or "image.png").suffix.lower()
    if ext not in _IMPORT_ALLOWED_EXTS:
        raise HTTPException(400, f"unsupported image format: {ext or 'unknown'}")

    raw_chunks = []
    total_bytes = 0
    while chunk := await file.read(min(4 * 1024 * 1024, _IMPORT_MAX_BYTES + 1 - total_bytes)):
        raw_chunks.append(chunk)
        total_bytes += len(chunk)
        if total_bytes > _IMPORT_MAX_BYTES:
            raise HTTPException(413, "image exceeds 50 MB limit")
    raw = b"".join(raw_chunks)
    if not raw:
        raise HTTPException(400, "empty file")

    try:
        with Image.open(io.BytesIO(raw)) as src:
            img = ImageOps.exif_transpose(src)
            has_alpha = img.mode in ("RGBA", "LA", "PA") or "transparency" in img.info
            img = img.convert("RGBA" if has_alpha else "RGB")
    except Exception as e:
        raise HTTPException(400, f"invalid image: {e}") from e

    new_id = uuid.uuid4().hex
    dest_path = generator.GENERATED_DIR / f"{new_id}.png"
    meta = {
        "id": new_id,
        "model": "imported",
        "model_label": "Imported",
        "prompt": "",
        "width": img.width,
        "height": img.height,
        "created_at": time.time(),
        "software": "DiffusionBear",
        "generator": "DiffusionBear",
        "artist": _artist_fallback(None),
        "file": dest_path.name,
        "format": "png",
        "transparent": bool(has_alpha),
        "tags": ["imported"],
    }
    try:
        save_image_with_metadata(
            image=img,
            dest_path=dest_path,
            meta=meta,
            output_format="png",
            stealth=False,
        )
    finally:
        try:
            img.close()
        except Exception:
            pass
    atomic_write_json(generator.GENERATED_DIR / f"{new_id}.json", meta)
    try:
        from upscale import thumbnail_path
        thumbnail_path(new_id)
    except Exception:
        pass
    with _gallery_lock:
        GALLERY_INDEX[new_id] = meta
    return meta


@router.post("/api/images/{image_id}/remove-background")
def remove_background(image_id: str, req: RemoveBackgroundRequest = RemoveBackgroundRequest()):
    _validate_image_id(image_id)
    _load_image_meta(image_id)
    if state.is_generation_active():
        raise HTTPException(409, "A generation job is currently in progress; please wait for it to finish.")
    try:
        metadata = generator.remove_background_image(
            image_id,
            subject=req.subject,
            max_side=req.max_side,
        )
        with _gallery_lock:
            GALLERY_INDEX[metadata["id"]] = metadata
        return metadata
    except FileNotFoundError as e:
        msg = str(e)
        if "not installed" in msg:
            # Structured so the UI can offer the download button instead of a
            # bare text error (e.detail survives api() as an object).
            raise HTTPException(404, detail={
                "code": "model_not_installed",
                "model_id": "rmbg-3.0",
                "message": msg,
            }) from e
        raise HTTPException(404, msg) from e
    except Exception as e:
        raise HTTPException(500, f"remove-background failed: {e}") from e


@router.get("/api/images/{image_id}/svg")
def image_svg(image_id: str, download: bool = False):
    """The vectorized SVG document itself, inline for <img>/<object> or as a download.

    The PNG preview keeps the default /file route; this one is keyed off the
    sidecar's svg_file rather than extension probing so the two never collide.
    """
    _validate_image_id(image_id)
    if _image_is_deleted(image_id):
        raise HTTPException(404, "not found")
    meta = _load_image_meta(image_id)
    name = str(meta.get("svg_file") or f"{image_id}.svg")
    if "/" in name or ".." in name:
        raise HTTPException(400, "invalid svg_file in metadata")
    generated_root = GENERATED_DIR.resolve()
    path = (GENERATED_DIR / name).resolve()
    if not (path.is_relative_to(generated_root) and path.is_file()):
        raise HTTPException(404, "not found")
    disposition = "attachment" if download else "inline"
    return FileResponse(
        path,
        media_type="image/svg+xml",
        headers=_IMAGE_BYTES_HEADERS | {
            "Content-Disposition": f'{disposition}; filename="{path.name}"',
            "Access-Control-Expose-Headers": "Content-Disposition",
            # SVG is active content when opened as a document. Keep it renderable
            # but deny scripts, network fetches and plugin execution under our origin.
            "Content-Security-Policy": "default-src 'none'; img-src data:; style-src 'unsafe-inline'",
            "X-Content-Type-Options": "nosniff",
        },
    )


@router.post("/api/images/{image_id}/vectorize")
def vectorize(image_id: str, req: VectorizeRequest = VectorizeRequest()):
    """Vectorize a gallery image into SVG with Unlimited-SVG.

    Blocking like /upscale and /remove-background: a complex scene decodes for
    minutes (10k+ tokens), and the generation queue is typed to GenerateRequest.
    """
    _validate_image_id(image_id)
    _load_image_meta(image_id)
    if state.is_generation_active():
        raise HTTPException(409, "A generation job is currently in progress; please wait for it to finish.")
    if generator.is_usvg_running():
        raise HTTPException(409, "Unlimited-SVG is already running; wait for it to finish or cancel it first.")
    try:
        metadata = generator.vectorize_image(
            image_id,
            max_tokens=req.max_tokens,
            temperature=req.temperature,
            crop=req.crop,
            best_of=req.best_of,
            seed=req.seed,
            allow_downloads=req.allow_downloads,
        )
        with _gallery_lock:
            GALLERY_INDEX[metadata["id"]] = metadata
        return metadata
    except FileNotFoundError as e:
        msg = str(e)
        if "not installed" in msg:
            raise HTTPException(404, detail={
                "code": "model_not_installed",
                "model_id": "unlimited-svg",
                "message": msg,
            }) from e
        raise HTTPException(404, msg) from e
    except Exception as e:
        raise HTTPException(500, f"vectorize failed: {e}") from e


@router.post("/api/images/{image_id}/fill")
def fill(image_id: str, req: FillRequest):
    """Regenerate the masked region of an image.

    Blocking, like /upscale, and serialised on a single slot. That is a deliberate
    limitation rather than an oversight: the generation queue is typed to
    GenerateRequest, and a fill carries an image id and a mask rather than a prompt
    and a sampler, so joining that queue means reshaping it. A fill is also a
    30-280s render, so this request holds a connection for its whole duration --
    acceptable for a local desktop app talking to its own loopback backend, and the
    thing to revisit if fills ever need cancelling or queueing behind each other.

    A semaphore rather than the global generation lock, so a fill does not wedge
    text-to-image behind it for the duration of a composite.
    """
    _validate_image_id(image_id)
    meta = _load_image_meta(image_id)
    for lora in req.loras or ():
        error = _validate_lora_path(lora.path)
        if error:
            raise HTTPException(400, error)
    import fill as fill_mod

    info = generator.get_model_info(req.model) or {}
    erase = req.model == fill_mod.ERASE_ENGINE
    source_w = fill_mod.ERASE_SIZE if erase else int(req.width or meta.get("width") or info.get("default_width") or 1024)
    source_h = fill_mod.ERASE_SIZE if erase else int(req.height or meta.get("height") or info.get("default_height") or 768)
    policy = hardware_limits.step_policy(info, pixels=source_w * source_h)
    requested_steps = (
        req.steps if req.steps is not None else int(info.get("default_steps") or 4)
    )
    if not erase and requested_steps > policy.hard_max_steps:
        raise HTTPException(
            400,
            detail={
                "code": "steps_above_hard_max",
                "steps": requested_steps,
                "hard_max_steps": policy.hard_max_steps,
                "message": (
                    f"{req.model} is limited to {policy.hard_max_steps} steps "
                    "for a fill on this machine"
                ),
            },
        )
    if not erase and requested_steps > policy.safe_max_steps:
        if not req.allow_extended_steps:
            raise HTTPException(
                422,
                detail={
                    "code": "steps_requires_ack",
                    "steps": requested_steps,
                    "safe_max_steps": policy.safe_max_steps,
                    "hard_max_steps": policy.hard_max_steps,
                    "message": (
                        f"{requested_steps} fill steps exceeds the no-warning "
                        f"ceiling of {policy.safe_max_steps}"
                    ),
                },
            )
        if not hardware_limits.verify_steps_ack(
            req.steps_ack,
            info.get("id", req.model),
            requested_steps,
            source_w,
            source_h,
            1,
            policy.hard_max_steps,
        ):
            raise HTTPException(
                422,
                detail={"code": "steps_ack_invalid", "message": "invalid fill steps_ack"},
            )
    req.steps = requested_steps

    # The engine allowlist is enforced in exactly one place: fill_image(), before it
    # touches the engine. An earlier version also checked it here, which was dead
    # code twice over -- the request model rejects a disallowed engine with 422
    # before the handler runs, and the image lookup runs first regardless. No test
    # could observe the handler's own check, so removing it changed nothing
    # observable; keeping it would have been untested code implying a guarantee.
    # A client-supplied token names this fill so a second request can cancel it, and
    # so a stale Cancel from a previous fill cannot reach this one.
    token = req.token or uuid.uuid4().hex
    cancel_event = threading.Event()
    started = time.monotonic()
    fill_mod.register_fill(token, cancel_event)
    # Publish before taking the slot. Until then a fast progress poll sees 404 even
    # though the fill exists, and if another fill holds the slot the UI otherwise sits
    # on the generic preparing state with no explanation.
    _fill_progress_put(token, {
        "token": token,
        "image_id": image_id,
        "phase": "queued",
        "phase_detail": "Waiting for another fill to finish...",
    })
    try:
        with fill_mod._FILL_SLOT:
            # A fill's step count comes from the ENGINE's default when the caller
            # omitted `steps` (4 for FLUX.2-klein), so req.steps is None here. The
            # readout showed "Denoising step 2/?" and eta_seconds was dead, because
            # there was no total to divide by. Resolve it once, the same way the
            # text-to-image worker does, so the progress bar and ETA are real.
            total_steps = fill_mod.effective_steps(req.model, req.steps)

            def on_step(t, _total=total_steps):
                done = t + 1
                elapsed = time.monotonic() - started
                eta = elapsed / done * (_total - done) if done and _total else None
                _fill_progress_put(token, {
                    "token": token,
                    "image_id": image_id,
                    "phase": "generating",
                    "phase_detail": f"Denoising step {done}/{_total or '?'}...",
                    "step": done,
                    "steps": _total,
                    "elapsed": round(elapsed, 1),
                    "eta_seconds": round(eta, 1) if eta is not None else None,
                })

            def on_phase(phase, detail=""):
                with _FILL_PROGRESS_LOCK:
                    previous = _FILL_PROGRESS.get(token, {})
                _fill_progress_put(token, {
                    **previous,
                    "token": token,
                    "image_id": image_id,
                    "phase": phase,
                    "phase_detail": detail,
                })

            _fill_progress_put(token, {
                "token": token,
                "image_id": image_id,
                "phase": "preparing",
                "phase_detail": "Preparing mask...",
            })
            metadata = fill_mod.fill_image(
                image_id,
                mask_b64=req.mask,
                prompt=req.prompt,
                model=req.model,
                seed=req.seed,
                steps=req.steps,
                width=req.width,
                height=req.height,
                guidance=req.guidance,
                loras=[lora.model_dump() for lora in (req.loras or [])],
                allow_extended_steps=req.allow_extended_steps,
                progress_cb=on_step,
                phase_cb=on_phase,
                cancel_event=cancel_event,
            )
    except fill_mod.FillCancelled:
        # Not an error. 409 rather than 400 or 500: the request was well-formed, the
        # server simply declined to finish it, at the user's request.
        print(f"[fill] {image_id} cancelled by the user", flush=True)
        raise HTTPException(409, "fill cancelled") from None
    except fill_mod.FillError as e:
        # A FillError is a request the user can correct -- wrong dimensions, empty
        # mask, no prompt. 400 with the reason, not a generic 500, so the UI can
        # say what is actually wrong.
        #
        # FillError subclasses ValueError, so the two handlers below used to be
        # redundant: the bare `except ValueError` shadowed this one, which meant
        # this branch had no behaviour a test could observe. They are now one
        # handler, and the 400-on-ValueError behaviour is asserted directly.
        raise HTTPException(400, str(e)) from e
    except FileNotFoundError as e:
        raise HTTPException(404, "image not found") from e
    except Exception as e:
        # The response must not carry str(e) -- an engine or filesystem error can
        # hold a local path -- but swallowing it in the log as well made this
        # undiagnosable: a 500 read only "fill failed: ValueError" with nothing on
        # disk to explain it, and I ended up reproducing a *successful* fill twice
        # trying to guess the cause. The traceback goes to the log; the client gets
        # the class name.
        import traceback
        print(f"[fill] {image_id} failed: {type(e).__name__}: {e}", flush=True)
        traceback.print_exc()
        raise HTTPException(500, f"fill failed: {type(e).__name__}") from e
    finally:
        # Unconditional. A leaked entry would let a later Cancel signal a finished
        # fill, and the progress record would outlive the request that made it.
        fill_mod.unregister_fill(token)
        with _FILL_PROGRESS_LOCK:
            _FILL_PROGRESS.pop(token, None)

    with _gallery_lock:
        GALLERY_INDEX[metadata["id"]] = metadata
    try:
        generator.thumbnail_path(metadata["id"])
    except Exception:
        # A missing thumbnail is cosmetic; the file route builds one on demand.
        pass
    return metadata


_FILL_TOKEN_RE = re.compile(r"^[A-Za-z0-9_-]{8,64}$")


def _validate_fill_token(token: str) -> str:
    """Reject a token before it is used as a dict key or echoed back.

    The path parameter is unvalidated by FastAPI, so without this a token of any shape
    reaches the registry lookup. Rejecting it here also keeps the two fill endpoints
    consistent with FillRequest.token, which is pattern-validated by pydantic -- without
    this, `/api/fill/x/progress` and a submitted token disagree about what a token is.
    """
    if not isinstance(token, str) or not _FILL_TOKEN_RE.fullmatch(token):
        raise HTTPException(422, "invalid fill token")
    return token


@router.get("/api/fill/{token}/progress")
def fill_progress(token: str):
    """Live progress for a running fill.

    Polled rather than streamed deliberately. A fill is 30-280s and the interesting
    granularity is a denoising step, ~12s apart on this hardware, so an SSE stream
    would hold a connection open to deliver about twenty messages. Polling every
    500ms is simple, survives a dropped connection, and needs no cleanup when the tab
    closes.

    404 once the fill is gone, which is also how the UI learns it finished -- there is
    no separate "is it still running" endpoint, and a completed fill returns its image
    from the POST that started it.
    """
    _validate_fill_token(token)
    with _FILL_PROGRESS_LOCK:
        record = _FILL_PROGRESS.get(token)
    if record is None:
        raise HTTPException(404, "no such fill in progress")
    return record


@router.post("/api/fill/{token}/cancel")
def cancel_fill(token: str):
    """Ask a running fill to stop.

    Best-effort and immediate: the event is set here, and the fill notices at its next
    checkpoint -- at most one denoising step away, plus whatever the composite takes.
    Returns as soon as the signal is delivered rather than waiting for the render to
    unwind, because the UI needs to leave the busy state at once.
    """
    import fill as fill_mod

    _validate_fill_token(token)
    if not fill_mod.cancel_fill(token):
        # Either it never existed or it already finished. Idempotent on purpose: a
        # Cancel that arrives just after completion is a race the user cannot win or
        # lose, and reporting failure for it would be a lie about a normal outcome.
        return {"status": "not_running", "token": token}
    return {"status": "cancelling", "token": token}


@router.get("/api/fill/engines")
def fill_engines():
    """Engines a fill can use, with the default and the reason each is offered.

    Server-authoritative so the picker cannot offer something the backend will
    refuse. Kept in step with the registry by test_fill.
    """
    import fill as fill_mod
    import generator as gen_mod

    engines = []
    for engine_id in sorted(fill_mod.FILL_ENGINES):
        info = gen_mod.MODELS.get(engine_id, {})
        default_steps = info.get("default_steps")
        if engine_id == "qwen-image-edit":
            # The Lightning 4-step adapter is auto-added at <=4 steps
            # (generator._with_qwen_edit_lightning), so 4 is the advertised fill
            # default, not the txt2img-quality 25.
            default_steps = 4
        if engine_id == "flux3-klein":
            # FLUX.3-klein distilled: 4 steps are enough for a fill (measured on
            # DEV), the txt2img default of 16 is wasted time here.
            default_steps = 4
        engines.append({
            "id": engine_id,
            "label": info.get("label", engine_id),
            "is_default": engine_id == fill_mod.DEFAULT_FILL_ENGINE,
            "default_steps": default_steps,
            "supports_loras": bool(info.get("supports_loras")),
        })
    return {
        "engines": engines,
        "default": fill_mod.DEFAULT_FILL_ENGINE,
        "erase": {
            "id": fill_mod.ERASE_ENGINE,
            "installed": gen_mod.is_model_cached(fill_mod.ERASE_ENGINE),
        },
    }


@router.delete(
    "/api/images/{image_id}",
    summary="Delete a gallery image",
    description="Removes the image and its associated artifacts. Requires a loopback connection.",
)
def delete_image(image_id: str, request: Request = None):
    if request is not None:
        security_pro.require_local_loopback(
            request,
            detail="Image deletion is restricted to local sessions on the host Mac.",
        )
    _validate_image_id(image_id)
    with _IMAGE_MUTATION_LOCK:
        if _image_is_deleted(image_id):
            raise HTTPException(404, "not found")
        _mark_image_deleted(image_id)
        generated_root = GENERATED_DIR.resolve()
        removed = False
        errors = []
        for suffix in (".png", ".jpeg", ".jpg", ".webp", ".json", ".layers.zip"):
            path = _resolve_under(GENERATED_DIR / f"{image_id}{suffix}", generated_root)
            if path is None:
                continue
            try:
                path.unlink()
                removed = True
            except FileNotFoundError:
                continue
            except OSError as e:
                errors.append(str(e))
        layer_dir = _resolve_under(GENERATED_DIR / f"{image_id}.layers", generated_root)
        if layer_dir is not None and layer_dir.is_dir():
            try:
                shutil.rmtree(layer_dir)
            except OSError as e:
                errors.append(str(e))
        for extra_suffix in ("_thumb.png", "_mask.png"):
            aux_path = _resolve_under(GENERATED_DIR / f"{image_id}{extra_suffix}", generated_root)
            if aux_path is not None:
                try:
                    aux_path.unlink()
                except FileNotFoundError:
                    pass
                except OSError as e:
                    errors.append(str(e))
        with _gallery_lock:
            GALLERY_INDEX.pop(image_id, None)
        if errors or not removed:
            _unmark_image_deleted(image_id)
        if errors:
            raise HTTPException(500, "image could not be completely deleted")
        if not removed:
            raise HTTPException(404, "not found")
    return {"deleted": image_id}
