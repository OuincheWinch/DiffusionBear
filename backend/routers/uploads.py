import os
import re
import subprocess
import tempfile
import uuid
from pathlib import Path

from fastapi import APIRouter, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel
from PIL import Image, ImageOps

import app_settings
import civitai_service
import lora_compat
import security_keys
import state
from image_meta import strip_macos_quarantine
from state import (
    GENERATED_DIR,
    LORA_FILES_DIR,
    SDXL_LORA_DIR,
    UPLOADS_DIR,
    MAX_LORA_UPLOAD_BYTES,
    MAX_REFERENCE_UPLOAD_BYTES,
    SUPPORTED_REFERENCE_EXTENSIONS,
    _sanitize_component,
    _inspect_safetensors,
    _read_loras,
    _upsert_lora_entries,
    JOBS,
    _JOBS_LOCK,
    sync_lora_entry_with_civitai,
)

router = APIRouter(tags=["uploads"])

_MAX_IMAGE_PIXELS = 100_000_000
_MAX_IMAGE_SIDE = 16_384


def _safe_image_name(value: str) -> str:
    if not isinstance(value, str) or not value or len(value) > 200 or "\x00" in value or "/" in value or "\\" in value:
        raise HTTPException(400, "invalid filename")
    if any(ord(char) < 32 or ord(char) == 127 for char in value):
        raise HTTPException(400, "invalid filename")
    if Path(value).name != value:
        raise HTTPException(400, "invalid filename")
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("._")[:180]
    if not cleaned or cleaned in (".", ".."):
        raise HTTPException(400, "invalid filename")
    return cleaned


def _create_private_file(path: Path) -> None:
    fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    os.close(fd)


def _validate_image_file(path: Path):
    try:
        with Image.open(path) as image:
            if image.width <= 0 or image.height <= 0 or image.width > _MAX_IMAGE_SIDE or image.height > _MAX_IMAGE_SIDE:
                raise HTTPException(400, "invalid image dimensions")
            if image.width * image.height > _MAX_IMAGE_PIXELS:
                raise HTTPException(400, "image is too large")
            image.verify()
        with Image.open(path) as image:
            image.load()
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(400, "uploaded file is corrupted or not a valid image") from e


def _stream_upload(upload: UploadFile, destination: Path, limit: int, error_message: str):
    total = 0
    try:
        with destination.open("wb") as output:
            while chunk := upload.file.read(4 * 1024 * 1024):
                total += len(chunk)
                if total > limit:
                    raise HTTPException(413, error_message)
                output.write(chunk)
            output.flush()
            os.fsync(output.fileno())
    finally:
        try:
            destination.chmod(0o600)
        except OSError:
            pass
    return total


def _unique_nested_upload(filename: str) -> Path | None:
    """Resolve a legacy nested upload only when its basename identifies one file.

    Benchmark references were historically staged under uploads/benchmark_v054/, while
    gallery sidecars retain only the basename. Never guess between same-named files:
    doing so could show one job's reference in another job's gallery modal.
    """
    root = UPLOADS_DIR.resolve()
    matches: set[Path] = set()
    try:
        candidates = root.rglob(filename)
        for candidate in candidates:
            try:
                path = candidate.resolve()
            except (OSError, RuntimeError, ValueError):
                continue
            if path != root and path.is_relative_to(root) and path.is_file():
                matches.add(path)
    except (OSError, RuntimeError, ValueError):
        return None
    return matches.pop() if len(matches) == 1 else None


@router.get("/api/uploads/{filename}")
def get_uploaded_image(filename: str):
    safe = _safe_image_name(filename)
    if not safe.lower().endswith(SUPPORTED_REFERENCE_EXTENSIONS):
        raise HTTPException(404, "upload not found")
    path = (UPLOADS_DIR / safe).resolve()
    if not (path.is_relative_to(UPLOADS_DIR.resolve()) and path.is_file()):
        # Fallback to GENERATED_DIR so gallery-derived reference images resolve seamlessly
        gen_path = (GENERATED_DIR / safe).resolve()
        if gen_path.is_relative_to(GENERATED_DIR.resolve()) and gen_path.is_file():
            path = gen_path
        else:
            path = _unique_nested_upload(safe)
            if path is None:
                raise HTTPException(404, "upload not found")
    media_type = "image/png"
    if safe.lower().endswith((".jpg", ".jpeg")):
        media_type = "image/jpeg"
    elif safe.lower().endswith(".webp"):
        media_type = "image/webp"
    elif safe.lower().endswith((".heic", ".heif")):
        media_type = "image/heic"
    return FileResponse(
        path,
        media_type=media_type,
        headers={
            "Content-Disposition": f'inline; filename="{safe}"',
            "Access-Control-Expose-Headers": "Content-Disposition",
        },
    )


@router.post("/api/uploads")
def upload_reference_image(file: UploadFile):
    if file.filename is None:
        raise HTTPException(400, "image filename is required")
    safe_name = _safe_image_name(file.filename)
    if not safe_name.lower().endswith(SUPPORTED_REFERENCE_EXTENSIONS):
        raise HTTPException(400, f"only {', '.join(SUPPORTED_REFERENCE_EXTENSIONS)} images are supported")
    prefix = uuid.uuid4().hex[:12]
    is_heic = safe_name.lower().endswith((".heic", ".heif"))
    if is_heic:
        raw_path = UPLOADS_DIR / f".raw-{prefix}-{safe_name}"
        final_path = UPLOADS_DIR / f"{prefix}_{Path(safe_name).stem}.png"
        convert_path = UPLOADS_DIR / f".convert-{prefix}.png"
        _create_private_file(raw_path)
        try:
            _stream_upload(file, raw_path, MAX_REFERENCE_UPLOAD_BYTES, "image file exceeds 50 MB limit")
            _validate_image_file(raw_path)
            _create_private_file(convert_path)
            converted = False
            try:
                with Image.open(raw_path) as image:
                    image.load()
                    if image.width > _MAX_IMAGE_SIDE or image.height > _MAX_IMAGE_SIDE or image.width * image.height > _MAX_IMAGE_PIXELS:
                        raise ValueError("image is too large")
                    converted_image = ImageOps.exif_transpose(image) or image
                    if converted_image.mode not in ("RGB", "RGBA"):
                        converted_image = converted_image.convert("RGB")
                    converted_image.save(convert_path, format="PNG")
                    strip_macos_quarantine(convert_path)
                    converted = True
            except Exception:
                try:
                    convert_path.unlink(missing_ok=True)
                    result = subprocess.run(
                        ["/usr/bin/sips", "-s", "format", "png", str(raw_path), "--out", str(convert_path)],
                        capture_output=True,
                        timeout=15,
                    )
                    converted = result.returncode == 0 and convert_path.is_file()
                    if converted:
                        strip_macos_quarantine(convert_path)
                except Exception:
                    converted = False
            if not converted:
                raise HTTPException(400, "failed to decode or convert HEIC/HEIF image")
            try:
                convert_path.chmod(0o600)
            except OSError:
                pass
            _validate_image_file(convert_path)
            os.replace(convert_path, final_path)
            return {"path": str(final_path.resolve()), "url": f"/api/uploads/{final_path.name}", "name": final_path.name}
        finally:
            for path in (raw_path, convert_path):
                try:
                    path.unlink()
                except FileNotFoundError:
                    pass
                except OSError:
                    pass
    destination = UPLOADS_DIR / f"{prefix}_{safe_name}"
    _create_private_file(destination)
    try:
        _stream_upload(file, destination, MAX_REFERENCE_UPLOAD_BYTES, "image file exceeds 50 MB limit")
        _validate_image_file(destination)
    except Exception:
        try:
            destination.unlink()
        except OSError:
            pass
        raise
    return {"path": str(destination.resolve()), "url": f"/api/uploads/{destination.name}", "name": destination.name}


def _active_job_uses_lora_path(path: Path) -> bool:
    with _JOBS_LOCK:
        for job in JOBS.values():
            if job.get("status") not in ("queued", "generating"):
                continue
            request = job.get("request")
            for lora in (getattr(request, "loras", []) or []) if request is not None else []:
                raw_path = lora.get("path") if isinstance(lora, dict) else getattr(lora, "path", "")
                if raw_path:
                    try:
                        if Path(str(raw_path)).expanduser().resolve() == path:
                            return True
                    except (OSError, RuntimeError):
                        return True
    return False


def _settings_reference_lora_path(value, path: Path) -> bool:
    if isinstance(value, dict):
        for key, child in value.items():
            if key in ("path", "lora_path") and isinstance(child, str):
                try:
                    if Path(child).expanduser().resolve() == path:
                        return True
                except (OSError, RuntimeError):
                    return True
            if _settings_reference_lora_path(child, path):
                return True
    elif isinstance(value, list):
        return any(_settings_reference_lora_path(child, path) for child in value)
    return False


def _queued_job_uses_lora_path(path: Path) -> bool:
    try:
        records = [*state.get_recoverable_jobs(), *state.get_pending_jobs()]
    except Exception:
        return True
    for record in records:
        request = record.get("request")
        if not isinstance(request, dict):
            continue
        for lora in request.get("loras", []) or []:
            raw_path = lora.get("path") if isinstance(lora, dict) else None
            if not isinstance(raw_path, str) or not raw_path:
                continue
            try:
                if Path(raw_path).expanduser().resolve() == path:
                    return True
            except (OSError, RuntimeError):
                return True
    return False


def _remove_replaced_lora_file(old_path: Path | None, new_path: Path) -> None:
    if old_path is None or old_path == new_path:
        return
    roots = (LORA_FILES_DIR.resolve(), SDXL_LORA_DIR.resolve())
    if not old_path.is_relative_to(roots[0]) and not old_path.is_relative_to(roots[1]):
        return
    try:
        settings = app_settings.get_settings()
    except Exception:
        return
    with _JOBS_LOCK:
        if _active_job_uses_lora_path(old_path):
            return
        if _queued_job_uses_lora_path(old_path):
            return
        if _settings_reference_lora_path(settings, old_path):
            return
        if any(
            entry.get("path") and Path(entry["path"]).expanduser().resolve() == old_path
            for entry in _read_loras()
        ):
            return
        try:
            old_path.unlink(missing_ok=True)
        except OSError:
            pass


@router.post("/api/loras/upload")
def upload_lora(name: str, file: UploadFile, replace: bool = False):
    if file.filename is None or not file.filename.lower().endswith(".safetensors"):
        raise HTTPException(400, "only .safetensors files are supported")
    safe_name = _sanitize_component(file.filename)
    if not safe_name.lower().endswith(".safetensors") or len(safe_name) > 180:
        raise HTTPException(400, "invalid filename")
    display_name = _sanitize_component(name) or Path(safe_name).stem[:80]
    if not display_name:
        raise HTTPException(400, "invalid LoRA name")
    previous = next((entry for entry in _read_loras() if entry.get("name") == display_name), None)
    if previous and not replace:
        raise HTTPException(
            409,
            detail={
                "code": "lora_replace_required",
                "message": f"A LoRA named {display_name} already exists.",
            },
        )
    previous_path = (
        Path(previous["path"]).expanduser().resolve()
        if previous and previous.get("path")
        else None
    )
    if previous_path and _active_job_uses_lora_path(previous_path):
        raise HTTPException(409, "LoRA is used by an active generation")
    fd, tmp_name = tempfile.mkstemp(dir=str(LORA_FILES_DIR), prefix=".upload-", suffix=".part")
    tmp_path = Path(tmp_name)
    dest = None
    try:
        with os.fdopen(fd, "wb") as output:
            fd = None
            written = 0
            while chunk := file.file.read(8 * 1024 * 1024):
                written += len(chunk)
                if written > MAX_LORA_UPLOAD_BYTES:
                    raise HTTPException(413, "file too large (max 8 GB)")
                output.write(chunk)
            output.flush()
            os.fsync(output.fileno())
        if not civitai_service.is_valid_safetensors(tmp_path):
            raise HTTPException(400, "uploaded file is not a valid .safetensors archive")
        try:
            lora_compat.validate_lora_pairs(tmp_path)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        detected_base, detected_triggers = _inspect_safetensors(tmp_path)
        if not detected_base:
            raise HTTPException(400, "could not inspect LoRA architecture")
        target_dir = SDXL_LORA_DIR if detected_base == "sdxl" else LORA_FILES_DIR
        dest = (target_dir.resolve() / f"{display_name}__{safe_name}").resolve()
        if not dest.is_relative_to(target_dir.resolve()):
            raise HTTPException(400, "invalid LoRA destination")
        with _JOBS_LOCK:
            if previous_path and _active_job_uses_lora_path(previous_path):
                raise HTTPException(409, "LoRA is used by an active generation")
            os.replace(tmp_path, dest)
        tmp_path = None
    finally:
        if fd:
            try:
                os.close(fd)
            except OSError:
                pass
        if tmp_path is not None:
            try:
                tmp_path.unlink()
            except OSError:
                pass
    try:
        os.chmod(dest, 0o600)
    except OSError:
        pass
    resolved_path = str(dest.resolve())
    existing = previous or next(
        (entry for entry in _read_loras() if entry.get("path") == resolved_path),
        {},
    )
    entry = {
        **existing,
        "name": display_name,
        "path": resolved_path,
        "scale": existing.get("scale", 1.0),
        "base_model": detected_base,
        "triggers": detected_triggers,
        "source": existing.get("source", "upload"),
        "sha256": civitai_service.compute_file_sha256(dest),
    }
    sync_lora_entry_with_civitai(entry)
    _upsert_lora_entries([entry])
    _remove_replaced_lora_file(previous_path, dest.resolve())
    return entry


# --- import by path ---------------------------------------------------------
# WKWebView (the standalone app's window) cannot hand a web page a File: dropping a
# file from Finder produces a text/plain path string, so dataTransfer.files comes
# back empty and WebKit inserts the path into the focused text field instead of
# firing a usable drop. Chromium in a normal browser does populate files, which is
# why drag-and-drop works on localhost but not in the app.
#
# Letting the backend read a client-supplied path is a local-file-read primitive on
# an otherwise loopback-only API, so it is fenced on every axis: absolute paths
# only, resolved (so .. and symlinks cannot climb out), regular files only, inside
# the user's home or a mounted volume, and the same extension and size limits as the
# upload endpoints. It only ever copies into the app's own directories.
_IMPORT_ROOTS = (Path.home(), Path("/Volumes"))
_IMPORTABLE_SUFFIXES = SUPPORTED_REFERENCE_EXTENSIONS + (".safetensors",)


def _resolve_import_path(raw) -> Path:
    if not isinstance(raw, str):
        raise HTTPException(400, "path must be a string")
    text = raw.strip()
    if not text or "\x00" in text or len(text) > 4096:
        raise HTTPException(400, "invalid path")
    candidate = Path(text).expanduser()
    if not candidate.is_absolute():
        raise HTTPException(400, "path must be absolute")
    try:
        resolved = candidate.resolve(strict=True)
    except (OSError, RuntimeError):
        raise HTTPException(404, "file not found")
    if not resolved.is_file():
        raise HTTPException(400, "not a regular file")
    roots = [root for root in _IMPORT_ROOTS if root.exists()]
    if not any(resolved.is_relative_to(root) for root in roots):
        raise HTTPException(403, "path is outside your home folder and mounted volumes")
    if resolved.suffix.lower() not in _IMPORTABLE_SUFFIXES:
        raise HTTPException(400, f"unsupported file type: {resolved.suffix or 'none'}")
    return resolved


def _import_image_from_path(source: Path):
    size = source.stat().st_size
    if size > MAX_REFERENCE_UPLOAD_BYTES:
        raise HTTPException(413, "image file exceeds 50 MB limit")
    prefix = uuid.uuid4().hex[:12]
    destination = UPLOADS_DIR / f"{prefix}_{_safe_image_name(source.name)}"
    try:
        with open(source, "rb") as src, open(destination, "xb") as dst:
            os.chmod(destination, 0o600)
            written = 0
            while chunk := src.read(8 * 1024 * 1024):
                written += len(chunk)
                if written > MAX_REFERENCE_UPLOAD_BYTES:
                    raise HTTPException(413, "image file exceeds 50 MB limit")
                dst.write(chunk)
        _validate_image_file(destination)
    except Exception:
        destination.unlink(missing_ok=True)
        raise
    return {"path": str(destination.resolve()), "url": f"/api/uploads/{destination.name}", "name": destination.name}


def _import_lora_from_path(source: Path, replace: bool = False):
    size = source.stat().st_size
    if size > MAX_LORA_UPLOAD_BYTES:
        raise HTTPException(413, "file too large (max 8 GB)")
    if not civitai_service.is_valid_safetensors(source):
        raise HTTPException(400, "not a valid .safetensors archive")
    detected_base, detected_triggers = _inspect_safetensors(source)
    if not detected_base:
        raise HTTPException(400, "could not inspect LoRA architecture")
    display_name = Path(source.name).stem[:80] or "imported-lora"
    safe_name = _sanitize_component(source.name)
    if not safe_name.lower().endswith(".safetensors") or len(safe_name) > 180:
        raise HTTPException(400, "invalid filename")
    target_dir = SDXL_LORA_DIR if detected_base == "sdxl" else LORA_FILES_DIR
    dest = (target_dir.resolve() / f"{display_name}__{safe_name}").resolve()
    if not dest.is_relative_to(target_dir.resolve()):
        raise HTTPException(400, "invalid LoRA destination")
    # Same replacement contract as upload_lora: never silently overwrite a
    # registered LoRA, and never replace weights an active job is using.
    # (The old code os.replace()d unconditionally and merged the registry
    # entry afterwards — a registered LoRA kept its entry while its bytes
    # were silently replaced.)
    resolved_path = str(dest.resolve())
    existing = next(
        (
            entry
            for entry in _read_loras()
            if entry.get("path") == resolved_path or entry.get("name") == display_name
        ),
        None,
    )
    if existing and not replace:
        raise HTTPException(
            409,
            detail={
                "code": "lora_replace_required",
                "message": f"A LoRA named {display_name} already exists.",
            },
        )
    previous_path = (
        Path(existing["path"]).expanduser().resolve()
        if existing and existing.get("path")
        else None
    )
    if (previous_path and _active_job_uses_lora_path(previous_path)) or _active_job_uses_lora_path(dest):
        raise HTTPException(409, "LoRA is used by an active generation")
    # Copy rather than link: the source may be on an external volume that is not
    # there on the next launch, and a stale registry entry is worse than a copy.
    fd, tmp_name = tempfile.mkstemp(dir=str(target_dir), prefix=".import-", suffix=".part")
    try:
        with os.fdopen(fd, "wb") as dst, open(source, "rb") as src:
            written = 0
            while chunk := src.read(8 * 1024 * 1024):
                written += len(chunk)
                if written > MAX_LORA_UPLOAD_BYTES:
                    raise HTTPException(413, "file too large (max 8 GB)")
                dst.write(chunk)
            dst.flush()
            os.fsync(dst.fileno())
        # Validate the copy itself, like upload_lora validates its upload tmp.
        if not civitai_service.is_valid_safetensors(Path(tmp_name)):
            raise HTTPException(400, "imported file is not a valid .safetensors archive")
        try:
            lora_compat.validate_lora_pairs(Path(tmp_name))
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        with _JOBS_LOCK:
            # Re-check under the lock: a job may have started during the copy.
            if _active_job_uses_lora_path(dest) or (
                previous_path and _active_job_uses_lora_path(previous_path)
            ):
                raise HTTPException(409, "LoRA is used by an active generation")
            os.replace(tmp_name, dest)
        tmp_name = None
    finally:
        if tmp_name is not None:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
    try:
        os.chmod(dest, 0o600)
    except OSError:
        pass
    existing = existing or {}
    entry = {
        **existing,
        "name": display_name,
        "path": resolved_path,
        # Same replacement semantics as upload_lora: a re-import keeps the
        # user's tuned scale instead of silently resetting it to 1.0.
        "scale": existing.get("scale", 1.0),
        "base_model": detected_base,
        "triggers": detected_triggers or existing.get("triggers", []),
        "source": existing.get("source", "import-path"),
    }
    sync_lora_entry_with_civitai(entry)
    _upsert_lora_entries([entry])
    return entry


class ImportPathRequest(BaseModel):
    path: str
    replace: bool = False


@router.post("/api/import-path")
def import_from_path(payload: ImportPathRequest):
    """Import a dropped file that the web view could only give us as a path."""
    if security_keys.api_mode_enabled():
        raise HTTPException(
            403,
            "path import is local-only; use /api/uploads while API mode is enabled",
        )
    source = _resolve_import_path(payload.path)
    if source.suffix.lower() == ".safetensors":
        return _import_lora_from_path(source, replace=payload.replace)
    return _import_image_from_path(source)
