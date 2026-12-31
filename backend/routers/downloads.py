import hashlib
import errno
import fnmatch
import logging
import os
import re
import shutil
import socket
import tempfile
import threading
import time
import uuid
from collections import Counter
from email.message import Message
from pathlib import Path
from urllib.parse import unquote, urlsplit, urlunsplit

from fastapi import APIRouter, HTTPException
from huggingface_hub import HfApi, file_download
from pydantic import BaseModel, ConfigDict, Field

import civitai_service
import custom_models
import generator
import hf_service
import hf_browse
import civitai_browse
import model_families
import resumable_download
import sdxl_convert
import sources
import state
from .models import _model_is_fully_cached
from state import (
    LORA_FILES_DIR,
    SDXL_LORA_DIR,
    DOWNLOAD_TASKS,
    _DOWNLOAD_LOCK,
    MODEL_DOWNLOAD_TASKS,
    _MODEL_DOWNLOAD_LOCK,
    MAX_LORA_UPLOAD_BYTES,
    _inspect_safetensors,
    _read_loras,
    _remove_lora_entries,
    _sanitize_filename,
    _upsert_lora_entries,
)

router = APIRouter(tags=["downloads"])
_BASE_MODELS = set(model_families.LORA_FAMILIES)
_CIVITAI_HOSTS = {"civitai.com", "www.civitai.com", "civitai.red", "www.civitai.red"}
_MODEL_DOWNLOAD_THREAD_TASKS: dict[int, str] = {}
_MODEL_DOWNLOAD_THREAD_LOCK = threading.Lock()


class CivitaiImportRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, strict=True)
    url_or_id: str = Field(min_length=1, max_length=8192)
    name: str | None = Field(default=None, max_length=200)
    api_key: str | None = Field(default=None, max_length=8192)
    base_model: str | None = Field(default=None, max_length=32)


class HFImportRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, strict=True)
    url_or_repo: str = Field(min_length=1, max_length=4096)
    name: str | None = Field(default=None, max_length=200)
    token: str | None = Field(default=None, max_length=8192)


class DirectUrlImportRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, strict=True)
    url: str = Field(min_length=1, max_length=8192)
    name: str | None = Field(default=None, max_length=200)
    triggers: list[str] | None = Field(default=None, max_length=16)
    base_model: str | None = Field(default=None, max_length=32)


class UnifiedDownloadRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, strict=True)
    url_or_id: str = Field(min_length=1, max_length=8192)
    name: str | None = Field(default=None, max_length=200)
    token: str | None = Field(default=None, max_length=8192)
    api_key: str | None = Field(default=None, max_length=8192)
    triggers: list[str] | None = Field(default=None, max_length=16)
    base_model: str | None = Field(default=None, max_length=32)
    license_accepted: bool = Field(default=False)


def _validated_lora_base(value: str | None) -> str | None:
    if value is None:
        return None
    resolved = model_families.resolve_civitai_base(value)
    if resolved is None:
        raise HTTPException(400, f"Unknown base model '{value}'.")
    if resolved.unsupported or not model_families.is_lora_supported(resolved.family):
        label = model_families.FAMILIES[resolved.family].label if resolved.family in model_families.FAMILIES else resolved.family
        raise HTTPException(400, f"No engine in DiffusionBear can load {label} LoRAs.")
    return resolved.family


def make_download_progress_cb(task_id: str):
    def on_progress(progress_data):
        with _DOWNLOAD_LOCK:
            task = DOWNLOAD_TASKS.get(task_id)
            if not task or task.get("status") != "downloading":
                return
            if isinstance(progress_data, dict):
                task["status_text"] = str(progress_data.get("status", task.get("status_text", "")))[:500]
                for key in ("progress", "downloaded_bytes", "total_bytes", "speed_mb_s"):
                    if key in progress_data:
                        task[key] = progress_data[key]
            else:
                task["status_text"] = str(progress_data)[:500]
    return on_progress


def _fail_task(
    task_id: str,
    error: Exception | str,
    auth: bool = False,
    auth_msg: str = "",
    code: str | None = None,
    page_url: str | None = None,
    status_text: str = "",
):
    with _DOWNLOAD_LOCK:
        task = DOWNLOAD_TASKS.get(task_id)
        if not task:
            return False
        if task.get("status") != "downloading":
            if task.get("status") == "cancelled":
                task["worker_active"] = False
            return False
        message = civitai_service.redact_secrets(error)
        cancelled = isinstance(error, civitai_service.DownloadCancelled) or "cancelled by user" in message.lower()
        error_code = code or ("AUTH_REQUIRED" if auth else None)
        if error_code:
            task["status"] = "error"
            task["worker_active"] = False
            task["error"] = f"{error_code}: {message}"[:2000]
            task["error_code"] = error_code
            if page_url:
                task["page_url"] = page_url
            task["status_text"] = status_text or auth_msg or message[:500]
        else:
            task["status"] = "cancelled" if cancelled else "error"
            task["worker_active"] = False
            task["error"] = message[:2000]
            task["status_text"] = "Download cancelled" if cancelled else f"Download failed: {message}"[:500]
        task["finished_at"] = time.time()
        task.pop("cancel_event", None)
        return True


def _finish_task(task_id: str, entry: dict, status_text: str):
    with _DOWNLOAD_LOCK:
        task = DOWNLOAD_TASKS.get(task_id)
        if not task:
            return False
        if task.get("status") != "downloading":
            if task.get("status") == "cancelled":
                task["worker_active"] = False
            return False
        task["status"] = "done"
        task["worker_active"] = False
        task["progress"] = 1.0
        task["finished_at"] = time.time()
        task["status_text"] = status_text[:500]
        task["result"] = entry
        if "base_model" in entry:
            task["base_model"] = entry["base_model"]
        task.pop("cancel_event", None)
        return True


def _cleanup_registered_entry(entry: dict | None, fallback_path: Path | None = None):
    if entry:
        name = entry.get("name")
        path = entry.get("path")
        _remove_lora_entries(names={name} if isinstance(name, str) else None, paths={path} if isinstance(path, str) else None)
        remaining_paths = {item.get("path") for item in _read_loras()}
        if isinstance(path, str) and path not in remaining_paths:
            try:
                resolved = Path(path).expanduser().resolve()
                roots = (LORA_FILES_DIR.resolve(), SDXL_LORA_DIR.resolve())
                if any(resolved.is_relative_to(root) for root in roots) and resolved.is_file():
                    resolved.unlink()
            except OSError:
                pass
    elif fallback_path is not None:
        try:
            resolved = Path(fallback_path).expanduser().resolve()
            roots = (LORA_FILES_DIR.resolve(), SDXL_LORA_DIR.resolve())
            if any(resolved.is_relative_to(root) for root in roots) and resolved.is_file():
                resolved.unlink()
        except OSError:
            pass


def _check_cancelled(cancel_event: threading.Event):
    if cancel_event.is_set():
        raise civitai_service.DownloadCancelled("Download cancelled by user")


def _display_name(value: object, fallback: str) -> str:
    text = str(value or fallback).strip()
    text = "".join("_" if ord(char) < 32 or ord(char) == 127 or char in "/\\" else char for char in text)
    text = text.strip()[:200] or fallback[:200]
    return text


def _run_civitai_download(task_id: str, req: CivitaiImportRequest, version_id: int, cancel_event: threading.Event):
    entry = None
    dest_path: Path | None = None
    registered = False
    try:
        meta = civitai_service.extract_civitai_metadata(
            civitai_service.fetch_by_version_id(version_id, api_key=req.api_key) or {},
            base_model_override=req.base_model,
        )
        target_dir = SDXL_LORA_DIR if meta["base_model"] == "sdxl" else LORA_FILES_DIR
        dest_path, enriched_meta = civitai_service.download_civitai_lora(
            version_id=version_id,
            dest_dir=target_dir,
            custom_name=req.name,
            api_key=req.api_key,
            progress_cb=make_download_progress_cb(task_id),
            cancel_event=cancel_event,
            base_model_override=req.base_model,
        )
        _check_cancelled(cancel_event)
        detected_base, detected_triggers = _inspect_safetensors(dest_path)
        triggers = list(enriched_meta.get("triggers", []))
        triggers.extend(trigger for trigger in detected_triggers if trigger not in triggers)
        display_name = _display_name(req.name or enriched_meta.get("civitai_model_name") or dest_path.stem, "Civitai LoRA")
        entry = {
            "name": display_name,
            "path": str(dest_path.resolve()),
            "scale": 1.0,
            "triggers": triggers[:16],
            "base_model": enriched_meta.get("base_model") or detected_base,
            "family_pinned": bool(req.base_model),
            "sha256": enriched_meta.get("sha256"),
            "hash_verified": enriched_meta.get("hash_verified"),
            "source": "civitai",
            "civitai_version_id": enriched_meta.get("civitai_version_id") or version_id,
            "civitai_model_id": enriched_meta.get("civitai_model_id"),
            "civitai_model_name": enriched_meta.get("civitai_model_name"),
            "civitai_version_name": enriched_meta.get("civitai_version_name"),
        }
        _upsert_lora_entries([entry])
        registered = True
        if not _finish_task(task_id, entry, f"Installed {entry['name']} successfully!"):
            _cleanup_registered_entry(entry, fallback_path=dest_path)
    except civitai_service.CivitaiPaidAccessError as e:
        if not registered:
            _cleanup_registered_entry(entry, fallback_path=dest_path)
        _fail_task(
            task_id,
            e,
            code="CIVITAI_PAID_ACCESS",
            page_url=e.page_url,
            status_text="Civitai requires Buzz or paid access",
        )
    except civitai_service.CivitaiAuthError as e:
        if not registered:
            _cleanup_registered_entry(entry, fallback_path=dest_path)
        _fail_task(task_id, e, auth=True, auth_msg="Authentication required")
    except Exception as e:
        if not registered:
            _cleanup_registered_entry(entry, fallback_path=dest_path)
        _fail_task(task_id, e)


def _run_hf_download(task_id: str, req: HFImportRequest, meta: dict, cancel_event: threading.Event):
    target_dir = SDXL_LORA_DIR if (meta.get("base_model_override") or meta.get("base_model")) == "sdxl" else LORA_FILES_DIR
    entry = None
    dest_path: Path | None = None
    registered = False
    try:
        dest_path, enriched_meta = hf_service.download_hf_lora(
            repo_id=meta["repo_id"],
            filename=meta["filename"],
            dest_dir=target_dir,
            revision=meta.get("revision", "main"),
            custom_name=req.name,
            token=req.token,
            progress_cb=make_download_progress_cb(task_id),
            cancel_event=cancel_event,
        )
        _check_cancelled(cancel_event)
        detected_base, detected_triggers = _inspect_safetensors(dest_path)
        triggers = list(enriched_meta.get("triggers", []))
        triggers.extend(trigger for trigger in detected_triggers if trigger not in triggers)
        display_name = _display_name(req.name or enriched_meta.get("model_name") or dest_path.stem, "Hugging Face LoRA")
        entry = {
            "name": display_name,
            "path": str(dest_path.resolve()),
            "scale": 1.0,
            "triggers": triggers[:16],
            "base_model": meta.get("base_model_override") or detected_base or enriched_meta.get("base_model"),
            "family_pinned": bool(meta.get("base_model_override")),
            "sha256": enriched_meta.get("sha256"),
            "hash_verified": enriched_meta.get("hash_verified"),
            "source": "huggingface",
            "hf_repo_id": enriched_meta.get("repo_id"),
            "hf_filename": enriched_meta.get("filename"),
            "hf_revision": enriched_meta.get("revision"),
            "hf_resolved_revision": enriched_meta.get("resolved_revision"),
            "hf_commit_sha": enriched_meta.get("commit_sha"),
        }
        if enriched_meta.get("sha256"):
            try:
                civitai_data = civitai_service.fetch_by_hash(enriched_meta["sha256"])
                if civitai_data:
                    metadata = civitai_service.extract_civitai_metadata(civitai_data)
                    for key in ("civitai_version_id", "civitai_model_id", "civitai_model_name", "civitai_version_name"):
                        if metadata.get(key):
                            entry[key] = metadata[key]
            except Exception:
                pass
        _check_cancelled(cancel_event)
        _upsert_lora_entries([entry])
        registered = True
        if not _finish_task(task_id, entry, f"Installed {entry['name']} successfully!"):
            _cleanup_registered_entry(entry, fallback_path=dest_path)
    except hf_service.HFGatedError as e:
        if not registered:
            _cleanup_registered_entry(entry, fallback_path=dest_path)
        _fail_task(
            task_id,
            e,
            code="HF_GATED",
            page_url=e.repo_url,
            status_text="Hugging Face gated model",
        )
    except hf_service.HFAuthError as e:
        if not registered:
            _cleanup_registered_entry(entry, fallback_path=dest_path)
        _fail_task(task_id, e, auth=True, auth_msg="Hugging Face authentication required")
    except Exception as e:
        if not registered:
            _cleanup_registered_entry(entry, fallback_path=dest_path)
        _fail_task(task_id, e)


def _start_hf_download_task(
    url_or_repo: str,
    custom_name: str | None = None,
    token: str | None = None,
    base_model: str | None = None,
) -> dict:
    parsed = hf_service.parse_hf_input(url_or_repo)
    if not parsed:
        raise HTTPException(400, "Invalid Hugging Face URL or Repo ID")
    retry_input = (
        f"{parsed['repo_id']}:{parsed['filename']}"
        if parsed.get("filename")
        else parsed["repo_id"]
    )
    try:
        meta = hf_service.fetch_hf_metadata(
            repo_id=parsed["repo_id"],
            filename=parsed.get("filename"),
            revision=parsed.get("revision", "main"),
            token=token,
        )
    except hf_service.HFGatedError as e:
        task_id = uuid.uuid4().hex[:12]
        model_name = _display_name(custom_name or parsed["repo_id"], "Hugging Face LoRA")
        task = {
            "id": task_id,
            "source": "huggingface",
            "repo_id": parsed["repo_id"],
            "filename": parsed.get("filename"),
            "retry_input": retry_input,
            "model_name": model_name,
            "base_model": None,
            "status": "error",
            "progress": 0,
            "downloaded_bytes": 0,
            "total_bytes": 0,
            "speed_mb_s": 0.0,
            "status_text": "Hugging Face gated model",
            "started_at": time.time(),
            "finished_at": time.time(),
            "error": f"HF_GATED: {e}",
            "error_code": "HF_GATED",
            "page_url": e.repo_url,
            "result": None,
            "worker_active": False,
        }
        with _DOWNLOAD_LOCK:
            DOWNLOAD_TASKS[task_id] = task
        return {
            "task_id": task_id,
            "status": "error",
            "model_name": model_name,
            "base_model": None,
            "source": "huggingface",
        }
    except hf_service.HFAuthError as e:
        raise HTTPException(401, str(e))
    except ValueError as e:
        raise HTTPException(404, str(e))
    except Exception as e:
        raise HTTPException(400, str(e))
    meta["base_model_override"] = base_model
    identity = (meta["repo_id"], meta["filename"], meta.get("resolved_revision") or meta.get("revision"), base_model)
    task_id = uuid.uuid4().hex[:12]
    cancel_event = threading.Event()
    task = {
        "id": task_id,
        "source": "huggingface",
        "repo_id": meta["repo_id"],
        "filename": meta["filename"],
        "retry_input": retry_input,
        "revision": meta.get("revision"),
        "resolved_revision": meta.get("resolved_revision"),
        "identity": identity,
        "model_name": _display_name(custom_name or meta.get("model_name") or meta["repo_id"], "Hugging Face LoRA"),
        "base_model": base_model or meta.get("base_model"),
        "status": "downloading",
        "progress": 0.05,
        "downloaded_bytes": 0,
        "total_bytes": meta.get("expected_bytes") or 0,
        "speed_mb_s": 0.0,
        "status_text": f"Connecting to Hugging Face for {_display_name(meta.get('model_name'), 'LoRA')}...",
        "started_at": time.time(),
        "finished_at": None,
        "error": None,
        "result": None,
        "worker_active": True,
        "cancel_event": cancel_event,
    }
    with _DOWNLOAD_LOCK:
        for existing_id, existing in DOWNLOAD_TASKS.items():
            if existing.get("worker_active") and existing.get("source") == "huggingface" and existing.get("identity") == identity:
                return {
                    "task_id": existing_id,
                    "status": existing.get("status", "downloading"),
                    "model_name": existing.get("model_name"),
                    "base_model": existing.get("base_model"),
                    "source": "huggingface",
                    "already_running": True,
                }
        DOWNLOAD_TASKS[task_id] = task
    req = HFImportRequest(url_or_repo=url_or_repo, name=custom_name, token=token)
    threading.Thread(target=_run_hf_download, args=(task_id, req, meta, cancel_event), daemon=True).start()
    return {"task_id": task_id, "status": "downloading", "model_name": task["model_name"], "base_model": task["base_model"], "source": "huggingface"}


def _content_disposition_filename(value: str) -> str | None:
    if not value:
        return None
    message = Message()
    message["Content-Disposition"] = value
    try:
        return message.get_filename()
    except Exception:
        return None


def _public_url(value: str) -> str:
    parsed = urlsplit(value)
    return urlunsplit((parsed.scheme, parsed.netloc, "", "", ""))


def _run_direct_url_download(task_id: str, req: DirectUrlImportRequest, cancel_event: threading.Event):
    url = req.url.strip()
    fd = None
    tmp_path = None
    final_path = None
    entry = None
    registered = False
    downloaded = 0
    total_bytes = 0
    deadline = time.monotonic() + civitai_service.download_deadline_seconds()
    try:
        _check_cancelled(cancel_event)
        on_progress = make_download_progress_cb(task_id)
        on_progress({"status": f"Connecting to {urlsplit(url).hostname}...", "progress": 0.05, "downloaded_bytes": 0, "total_bytes": 0, "speed_mb_s": 0.0})
        response, final_url = civitai_service.open_public_https_stream(
            url,
            headers={"User-Agent": civitai_service.DEFAULT_USER_AGENT, "Accept": "application/octet-stream"},
            cancel_event=cancel_event,
            deadline=deadline,
        )
        with response:
            if response.status_code != 200:
                raise RuntimeError(f"Download failed with HTTP {response.status_code}")
            content_type = str(response.headers.get("Content-Type", "")).lower()
            if content_type.startswith(("text/html", "application/json", "text/xml")):
                raise ValueError("Download server returned a non-binary response")
            detected_name = _content_disposition_filename(str(response.headers.get("Content-Disposition", "")))
            if not detected_name:
                detected_name = Path(unquote(urlsplit(final_url).path)).name
            if not detected_name and req.name:
                detected_name = f"{req.name}.safetensors"
            detected_name = _sanitize_filename(detected_name or f"direct_lora_{task_id}.safetensors", f"direct_lora_{task_id}.safetensors")
            if not detected_name.lower().endswith(".safetensors"):
                raise ValueError("Downloaded filename is not a .safetensors file")
            total_bytes = civitai_service._content_length(response.headers)
            if total_bytes > MAX_LORA_UPLOAD_BYTES:
                raise ValueError("download exceeds the 8 GB limit")
            fd, tmp_name = tempfile.mkstemp(dir=str(LORA_FILES_DIR), prefix=".direct-", suffix=".download")
            tmp_path = Path(tmp_name)
            with os.fdopen(fd, "wb") as output:
                fd = None
                start_time = time.monotonic()
                last_speed_time = start_time
                last_speed_bytes = 0
                current_speed_mb = 0.0
                for chunk in response.iter_content(chunk_size=1024 * 1024):
                    _check_cancelled(cancel_event)
                    if time.monotonic() >= deadline:
                        raise TimeoutError("Download deadline exceeded")
                    if not chunk:
                        continue
                    downloaded += len(chunk)
                    if downloaded > MAX_LORA_UPLOAD_BYTES:
                        raise ValueError("download exceeds the 8 GB limit")
                    output.write(chunk)
                    now = time.monotonic()
                    dt = now - last_speed_time
                    if dt >= 0.5:
                        current_speed_mb = ((downloaded - last_speed_bytes) / (1 << 20)) / dt
                        last_speed_time = now
                        last_speed_bytes = downloaded
                    fraction = min(0.95, downloaded / total_bytes) if total_bytes else 0.5
                    status = (
                        f"Downloading: {downloaded >> 20}MB / {total_bytes >> 20}MB ({fraction * 100:.0f}%) - {current_speed_mb:.1f} MB/s"
                        if total_bytes
                        else f"Downloading: {downloaded >> 20}MB - {current_speed_mb:.1f} MB/s"
                    )
                    on_progress({"status": status, "progress": fraction, "downloaded_bytes": downloaded, "total_bytes": total_bytes, "speed_mb_s": current_speed_mb})
                output.flush()
                os.fsync(output.fileno())
        if total_bytes and downloaded != total_bytes:
            raise ValueError("Download ended before the expected byte count")
        if not civitai_service.is_valid_safetensors(tmp_path):
            raise ValueError("Downloaded file is not a valid .safetensors archive")
        _check_cancelled(cancel_event)
        on_progress({"status": "Inspecting model architecture...", "progress": 0.96, "downloaded_bytes": downloaded, "total_bytes": total_bytes, "speed_mb_s": 0.0})
        detected_base, detected_triggers = _inspect_safetensors(tmp_path)
        final_base = req.base_model or detected_base
        final_triggers = req.triggers if req.triggers is not None else detected_triggers
        if final_base not in _BASE_MODELS:
            raise ValueError("invalid LoRA base model")
        if any(not isinstance(trigger, str) or not trigger.strip() or len(trigger) > 200 or any(ord(char) < 32 or ord(char) == 127 for char in trigger) for trigger in final_triggers):
            raise ValueError("invalid LoRA trigger")
        target_dir = SDXL_LORA_DIR if final_base == "sdxl" else LORA_FILES_DIR
        target_root = target_dir.resolve()
        final_path = (target_root / detected_name).resolve()
        if not final_path.is_relative_to(target_root):
            raise ValueError("invalid LoRA destination")
        if final_path.exists():
            final_path = (target_root / f"{final_path.stem}_{task_id}.safetensors").resolve()
            if not final_path.is_relative_to(target_root):
                raise ValueError("invalid LoRA destination")
        shutil.move(str(tmp_path), str(final_path))
        tmp_path = None
        try:
            os.chmod(final_path, 0o600)
        except OSError:
            pass
        on_progress({"status": "Computing SHA-256 digest...", "progress": 0.98, "downloaded_bytes": downloaded, "total_bytes": total_bytes, "speed_mb_s": 0.0})
        sha = civitai_service.compute_file_sha256(final_path, cancel_event=cancel_event)
        _check_cancelled(cancel_event)
        display_name = _display_name(req.name or final_path.stem, "Direct LoRA")
        entry = {
            "name": display_name,
            "path": str(final_path),
            "scale": 1.0,
            "triggers": final_triggers,
            "base_model": final_base,
            "sha256": sha,
            "source": "direct_url",
            "url": _public_url(url),
        }
        try:
            civitai_data = civitai_service.fetch_by_hash(sha)
            if civitai_data:
                metadata = civitai_service.extract_civitai_metadata(civitai_data)
                for key in ("civitai_version_id", "civitai_model_id", "civitai_model_name", "civitai_version_name"):
                    if metadata.get(key):
                        entry[key] = metadata[key]
                if not entry.get("triggers") and metadata.get("triggers"):
                    entry["triggers"] = metadata["triggers"]
        except Exception:
            pass
        _check_cancelled(cancel_event)
        _upsert_lora_entries([entry])
        registered = True
        if not _finish_task(task_id, entry, f"Installed {entry['name']} successfully!"):
            _cleanup_registered_entry(entry)
    except Exception as e:
        if not registered:
            _cleanup_registered_entry(entry)
            if final_path is not None:
                try:
                    resolved = final_path.resolve()
                    if any(resolved.is_relative_to(root) for root in (LORA_FILES_DIR.resolve(), SDXL_LORA_DIR.resolve())) and resolved.is_file():
                        resolved.unlink()
                except OSError:
                    pass
        _fail_task(task_id, e)
    finally:
        if fd is not None:
            try:
                os.close(fd)
            except OSError:
                pass
        if tmp_path is not None:
            try:
                tmp_path.unlink()
            except OSError:
                pass


def _start_civitai_download_task(req: CivitaiImportRequest):
    cleaned = req.url_or_id.strip()
    if hf_service.parse_hf_input(cleaned):
        return _start_hf_download_task(
            cleaned, custom_name=req.name, token=req.api_key, base_model=req.base_model
        )
    try:
        version_id = civitai_service.parse_civitai_input(cleaned, api_key=req.api_key)
    except ValueError as e:
        raise HTTPException(400, str(e)) from e
    if not version_id:
        raise HTTPException(400, "Invalid Civitai or Hugging Face URL / ID")
    try:
        meta = civitai_service.extract_civitai_metadata(
            civitai_service.fetch_by_version_id(version_id, api_key=req.api_key) or {},
            base_model_override=req.base_model,
        )
    except ValueError as e:
        raise HTTPException(400, str(e))
    task_id = uuid.uuid4().hex[:12]
    cancel_event = threading.Event()
    task = {
        "id": task_id,
        "source": "civitai",
        "version_id": version_id,
        "identity": ("civitai", version_id, req.base_model),
        "model_name": _display_name(req.name or meta.get("civitai_model_name") or f"LoRA #{version_id}", f"LoRA #{version_id}"),
        "base_model": meta.get("base_model"),
        "status": "downloading",
        "progress": 0.05,
        "downloaded_bytes": 0,
        "total_bytes": meta.get("expected_bytes") or 0,
        "speed_mb_s": 0.0,
        "status_text": f"Connecting to Civitai for {_display_name(meta.get('civitai_model_name'), 'LoRA')}...",
        "started_at": time.time(),
        "finished_at": None,
        "error": None,
        "result": None,
        "worker_active": True,
        "cancel_event": cancel_event,
    }
    with _DOWNLOAD_LOCK:
        for existing_id, existing in DOWNLOAD_TASKS.items():
            if existing.get("worker_active") and existing.get("source") == "civitai" and existing.get("identity") == task["identity"]:
                return {"task_id": existing_id, "status": existing.get("status", "downloading"), "model_name": existing.get("model_name"), "base_model": existing.get("base_model"), "source": "civitai", "already_running": True}
        DOWNLOAD_TASKS[task_id] = task
    threading.Thread(target=_run_civitai_download, args=(task_id, req, version_id, cancel_event), daemon=True).start()
    return {"task_id": task_id, "status": "downloading", "model_name": task["model_name"], "base_model": task["base_model"], "source": "civitai"}


def _start_direct_url_download_task(req: DirectUrlImportRequest):
    url = req.url.strip()
    if hf_service.parse_hf_input(url):
        return _start_hf_download_task(url, custom_name=req.name)
    try:
        validated_url = civitai_service.validate_public_https_url(url)
    except ValueError as e:
        raise HTTPException(400, str(e))
    url_identity = hashlib.sha256(validated_url.encode("utf-8")).hexdigest()
    task_id = uuid.uuid4().hex[:12]
    cancel_event = threading.Event()
    path_stem = Path(urlsplit(validated_url).path).stem
    safe_stem = civitai_service._safe_filename(path_stem, f"direct_lora_{task_id}.safetensors").removesuffix(".safetensors")[:80]
    task = {
        "id": task_id,
        "source": "direct_url",
        "url": _public_url(validated_url),
        "identity": ("direct_url", url_identity),
        "model_name": _display_name(req.name or safe_stem, f"Direct LoRA #{task_id}"),
        "base_model": req.base_model,
        "status": "downloading",
        "progress": 0.05,
        "downloaded_bytes": 0,
        "total_bytes": 0,
        "speed_mb_s": 0.0,
        "status_text": f"Connecting to {urlsplit(validated_url).hostname}...",
        "started_at": time.time(),
        "finished_at": None,
        "error": None,
        "result": None,
        "worker_active": True,
        "cancel_event": cancel_event,
    }
    with _DOWNLOAD_LOCK:
        for existing_id, existing in DOWNLOAD_TASKS.items():
            if existing.get("worker_active") and existing.get("identity") == task["identity"]:
                return {"task_id": existing_id, "status": existing.get("status", "downloading"), "model_name": existing.get("model_name"), "base_model": existing.get("base_model"), "source": "direct_url", "already_running": True}
        DOWNLOAD_TASKS[task_id] = task
    threading.Thread(target=_run_direct_url_download, args=(task_id, req, cancel_event), daemon=True).start()
    return {"task_id": task_id, "status": "downloading", "model_name": task["model_name"], "base_model": task["base_model"], "source": "direct_url"}


def _validate_import_options(name: str | None, triggers: list[str] | None):
    if name is not None and (not name.strip() or any(ord(char) < 32 or ord(char) == 127 for char in name)):
        raise HTTPException(400, "invalid download name")
    if triggers is not None and any(not isinstance(trigger, str) or not trigger.strip() or len(trigger) > 200 for trigger in triggers):
        raise HTTPException(400, "invalid download trigger")


@router.post("/api/loras/download")
def download_lora_unified(req: UnifiedDownloadRequest):
    if not req.license_accepted:
        raise HTTPException(428, "license acceptance required before download")
    _validate_import_options(req.name, req.triggers)
    base_model = _validated_lora_base(req.base_model)
    raw = req.url_or_id.strip()
    if hf_service.parse_hf_input(raw):
        return _start_hf_download_task(raw, custom_name=req.name, token=req.token, base_model=base_model)
    try:
        host = (urlsplit(raw).hostname or "").lower() if raw.lower().startswith(("http://", "https://")) else ""
    except ValueError:
        host = ""
    if host in _CIVITAI_HOSTS or (raw.isdigit() and len(raw) <= 10):
        return _start_civitai_download_task(CivitaiImportRequest(url_or_id=raw, name=req.name, api_key=req.api_key or req.token, base_model=base_model))
    if raw.lower().startswith(("http://", "https://")):
        return _start_direct_url_download_task(DirectUrlImportRequest(url=raw, name=req.name, triggers=req.triggers, base_model=base_model))
    if civitai_service.parse_civitai_input(raw):
        return _start_civitai_download_task(CivitaiImportRequest(url_or_id=raw, name=req.name, api_key=req.api_key or req.token, base_model=base_model))
    raise HTTPException(400, "Could not identify download source")


@router.get("/api/loras/downloads")
def get_lora_downloads():
    hidden_keys = {"cancel_event", "worker_active", "identity", "url", "repo_id", "filename", "revision", "resolved_revision", "_last_progress_at", "_speed_t", "_speed_b"}
    with _DOWNLOAD_LOCK:
        now = time.time()
        for task_id in [
            task_id
            for task_id, task in DOWNLOAD_TASKS.items()
            if task.get("status") in ("done", "error", "cancelled") and not task.get("worker_active") and task.get("finished_at") and now - task["finished_at"] > 600
        ]:
            DOWNLOAD_TASKS.pop(task_id, None)
        result = [{key: value for key, value in task.items() if key not in hidden_keys} for task in DOWNLOAD_TASKS.values()]
    result.sort(key=lambda item: item.get("started_at", 0), reverse=True)
    return result


@router.delete("/api/loras/downloads/{task_id}")
def cancel_lora_download(task_id: str):
    with _DOWNLOAD_LOCK:
        task = DOWNLOAD_TASKS.get(task_id)
        if not task:
            raise HTTPException(404, "Download task not found")
        if task.get("status") == "downloading":
            cancel_event = task.get("cancel_event")
            if cancel_event:
                cancel_event.set()
            task["status"] = "cancelled"
            task["status_text"] = "Download cancelled by user"
            task["finished_at"] = time.time()
            task.pop("cancel_event", None)
        return {"status": "ok", "task_id": task_id}


class ModelDownloadRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    model_id: str = Field(min_length=1, max_length=120)
    # Added for the Models tab. The registry (generator.MODELS) used to be the only way in,
    # so the HF browser could list a repo it could not install. These two let an arbitrary
    # `org/name` be fetched into ASSET_DIR/models/<install_name>; model_id then becomes just
    # the task label. Both are optional so existing callers are unaffected.
    repo_id: str | None = Field(default=None, max_length=200)
    install_name: str | None = Field(default=None, max_length=120)
    # Task 5: unlisted-model declaration. Required exactly when the repo is
    # outside generator.MODELS (the route synthesizes minfo); registry-known
    # repos ignore these fields entirely. The worker tail turns them into the
    # verify_and_register declaration on download completion.
    family: str | None = Field(default=None, max_length=20)
    variant: str | None = Field(default=None, max_length=20)
    license_accepted: bool = Field(default=False)


class _ModelDownloadTqdm:
    def __init__(self, task_id: str, cancel_event: threading.Event):
        self._task_id = task_id
        self._cancel_event = cancel_event

    def __call__(self, *args, **kwargs):
        from tqdm import tqdm

        return _ReportingTqdm(tqdm, self._task_id, self._cancel_event, *args, **kwargs)


class _ReportingTqdm:
    def __init__(self, base, task_id, cancel_event, *args, **kwargs):
        self._base = base(*args, **kwargs)
        self._task_id = task_id
        self._cancel_event = cancel_event

    def __getattr__(self, item):
        return getattr(self._base, item)

    def __enter__(self):
        self._base.__enter__()
        return self

    def __exit__(self, *exc):
        if self._cancel_event.is_set():
            raise civitai_service.DownloadCancelled("Download cancelled by user")
        return self._base.__exit__(*exc)

    def update(self, n=1):
        if self._cancel_event.is_set():
            raise civitai_service.DownloadCancelled("Download cancelled by user")
        with _MODEL_DOWNLOAD_LOCK:
            task = MODEL_DOWNLOAD_TASKS.get(self._task_id)
            if task and task.get("status") == "downloading":
                total = task.get("total_bytes") or 0
                # Clamp to the known total. tqdm is constructed once per file, so its
                # cumulative counts get summed across files and can overshoot: a 99.6MB
                # repo reported 194.3MB downloaded against a 99.7MB total, which made
                # every progress bar read over 100%. The exact upstream double-report is
                # not worth chasing here; clamping keeps the displayed number true.
                previous = task.get("downloaded_bytes", 0)
                bumped = previous + int(n)
                task["downloaded_bytes"] = min(bumped, total) if total else bumped
                retry_resumed = False
                if n > 0:
                    task.pop("_stream_retry_attempt", None)
                    retry_resumed = task.pop("retrying", None) is not None
                task["progress"] = min(0.99, task["downloaded_bytes"] / total) if total else 0.5
                # Heartbeat for the stall watchdog. huggingface_hub can stop writing
                # without raising, so liveness has to be inferred from byte movement.
                task["_last_progress_at"] = time.monotonic()
                now = time.monotonic()
                speed_t = task.get("_speed_t")
                if speed_t is None:
                    task["_speed_t"] = now
                    task["_speed_b"] = task["downloaded_bytes"]
                else:
                    elapsed = now - speed_t
                    if elapsed >= 0.4:
                        delta_b = max(0, task["downloaded_bytes"] - task.get("_speed_b", 0))
                        task["speed_mb_s"] = round((delta_b / (1 << 20)) / elapsed, 2)
                        task["_speed_t"] = now
                        task["_speed_b"] = task["downloaded_bytes"]
                if total and "retrying" not in task:
                    task["status_text"] = f"Downloading {task['downloaded_bytes'] >> 20}/{total >> 20} MB ({task['progress'] * 100:.0f}%)"
                elif retry_resumed:
                    task["status_text"] = f"Downloading {task['downloaded_bytes'] >> 20} MB"
        return self._base.update(n)


def _model_download_error_class(error: Exception | str) -> str:
    """Stable failure class for a model download: unavailable / network / disk / unknown.

    The UI keys its translated, actionable message off this code instead of parsing
    raw Hugging Face exceptions, whose text is both unactionable and misleading (a
    401 on a not-yet-public repo reads "Invalid username or password").
    """
    message = civitai_service.redact_secrets(error)
    type_name = type(error).__name__.lower()
    lowered = f"{type_name} {message}".lower()
    error_number = getattr(error, "errno", None)

    if (
        error_number in (errno.ENOSPC, errno.EACCES, errno.EPERM, errno.EROFS)
        or "errno 28" in lowered
        or "no space left on device" in lowered
        or "permission denied" in lowered
        or "read-only file system" in lowered
    ):
        return "disk"

    status = getattr(getattr(error, "response", None), "status_code", None)
    if (
        status in (401, 403, 404)
        or "repositorynotfound" in type_name
        or "gatedrepo" in type_name
        or "entrynotfound" in type_name
        or "repository not found" in lowered
        or "invalid username or password" in lowered
        or "gated" in lowered
        or re.search(r"\b401\b|\b403\b|\b404\b", message)
    ):
        return "unavailable"

    if (
        isinstance(error, (socket.gaierror, TimeoutError, ConnectionError))
        or "timeout" in type_name
        or "timed out" in lowered
        or "timeout" in lowered
        or "gaierror" in lowered
        or "nameresolution" in lowered
        or "nodename nor servname" in lowered
        or "connection reset" in lowered
        or "connection refused" in lowered
        or "network is unreachable" in lowered
        or "ssl" in type_name
    ):
        return "network"

    return "unknown"


def _model_download_error_hint(error: Exception | str, task: dict) -> str | None:
    message = civitai_service.redact_secrets(error)
    lowered = f"{type(error).__name__} {message}".lower()
    error_number = getattr(error, "errno", None)

    if (
        error_number == errno.ENOSPC
        or "errno 28" in lowered
        or "no space left on device" in lowered
    ):
        hint = (
            "Not enough disk space to finish the download. Free space, then Retry — "
            "the download resumes where it stopped."
        )
    elif (
        isinstance(error, socket.gaierror)
        or ("errno 8" in lowered and ("nodename" in lowered or "servname" in lowered))
        or "nodename nor servname" in lowered
        or "name resolution" in lowered
        or "nameresolutionerror" in lowered
        or "gaierror" in lowered
    ):
        hint = (
            "Network unavailable: couldn't reach huggingface.co (DNS lookup failed). "
            "Check your connection, then Retry — the download resumes where it stopped."
        )
    elif (
        isinstance(error, TimeoutError)
        or "timeout" in type(error).__name__.lower()
        or "timed out" in lowered
        or "timeout" in lowered
    ):
        hint = (
            "The connection to Hugging Face timed out. Retry — the download resumes "
            "where it stopped."
        )
    else:
        return None

    downloaded = int(task.get("downloaded_bytes") or 0)
    total = int(task.get("total_bytes") or 0)
    if total:
        hint += f" ({downloaded >> 20} / {total >> 20} MB downloaded.)"
    elif downloaded:
        hint += f" ({downloaded >> 20} MB downloaded.)"
    return hint


class _HuggingFaceRetryHandler(logging.Handler):
    # The pinned huggingface_hub http_get starts (and refills on bytes) with 5 retries.
    _stream_retry_max = 5
    _retry_pattern = re.compile(
        r"Retrying in\s+([\d.]+)s\s+\[Retry\s+(\d+)/(\d+)\]"
    )
    _rate_limit_pattern = re.compile(
        r"Rate limited\. Waiting\s+([\d.]+)s before retry\s+\[Retry\s+(\d+)/(\d+)\]"
    )

    def emit(self, record):
        with _MODEL_DOWNLOAD_THREAD_LOCK:
            task_id = _MODEL_DOWNLOAD_THREAD_TASKS.get(record.thread)
        if not task_id:
            return
        message = record.getMessage()
        match = self._retry_pattern.search(message)
        rate_limit_match = self._rate_limit_pattern.search(message)
        stream_retry = (
            record.name == file_download.__name__
            and "Trying to resume download..." in message
        )
        if match:
            delay, attempt, maximum = match.groups()
            status_text = (
                f"Connection lost — retrying automatically "
                f"({attempt}/{maximum}, next try in {delay}s)…"
            )
            retrying = {"attempt": int(attempt), "max": int(maximum)}
        elif rate_limit_match:
            delay, attempt, maximum = rate_limit_match.groups()
            status_text = (
                f"Hugging Face rate limit — retrying automatically "
                f"({attempt}/{maximum}, next try in {delay}s)…"
            )
            retrying = {"attempt": int(attempt), "max": int(maximum)}
        elif not stream_retry:
            return
        with _MODEL_DOWNLOAD_LOCK:
            task = MODEL_DOWNLOAD_TASKS.get(task_id)
            if not task or task.get("status") != "downloading":
                return
            if stream_retry:
                maximum = self._stream_retry_max
                attempt = min(task.get("_stream_retry_attempt", 0) + 1, maximum)
                task["_stream_retry_attempt"] = attempt
                status_text = f"Connection lost — resuming download automatically ({attempt}/{maximum})…"
                retrying = {"attempt": attempt, "max": maximum}
            task["status_text"] = status_text
            task["retrying"] = retrying
            task["_last_progress_at"] = time.monotonic()


def _register_model_download_thread(thread_id: int, task_id: str) -> None:
    with _MODEL_DOWNLOAD_THREAD_LOCK:
        _MODEL_DOWNLOAD_THREAD_TASKS[thread_id] = task_id


def _unregister_model_download_thread(thread_id: int) -> None:
    with _MODEL_DOWNLOAD_THREAD_LOCK:
        _MODEL_DOWNLOAD_THREAD_TASKS.pop(thread_id, None)


def _install_huggingface_retry_handler() -> None:
    logger = logging.getLogger("huggingface_hub")
    if not any(getattr(handler, "_diffusionbear_retry_handler", False) for handler in logger.handlers):
        handler = _HuggingFaceRetryHandler()
        handler._diffusionbear_retry_handler = True
        logger.addHandler(handler)


_install_huggingface_retry_handler()


# huggingface_hub gives up on nothing: a stalled transfer leaves the task in
# "downloading" for ever, which is what a fresh flux2-klein-4b install did -- one
# 2 GB shard sat at 575 MB with zero bytes of progress while the UI read "99%".
# No timeout means no error, so the user gets a bar that never moves and no
# explanation. This bounds the silence: past the limit the task fails with a
# message that says what happened and what to do.
# Base stall limit, scaled by file size: small files get base, large files get more time.
_DOWNLOAD_STALL_LIMIT_BASE_S = float(os.environ.get("DIFFUSIONBEAR_DOWNLOAD_STALL_BASE_SECONDS", "180"))
# Per-MB allowance: additional seconds per MB of the current file being downloaded
_DOWNLOAD_STALL_MB_PER_S = float(os.environ.get("DIFFUSIONBEAR_DOWNLOAD_STALL_MB_PER_S", "0.5"))
# Absolute cap so a single 10GB file doesn't wait forever
_DOWNLOAD_STALL_MAX_S = float(os.environ.get("DIFFUSIONBEAR_DOWNLOAD_STALL_MAX_SECONDS", "3600"))

# Backward compatibility: tests and old code expect this name
_DOWNLOAD_STALL_LIMIT_S = _DOWNLOAD_STALL_LIMIT_BASE_S

# Allow tests to override the base limit via the old name
def _get_stall_base() -> float:
    return _DOWNLOAD_STALL_LIMIT_BASE_S


def _set_stall_base(val: float) -> None:
    global _DOWNLOAD_STALL_LIMIT_BASE_S, _DOWNLOAD_STALL_LIMIT_S
    _DOWNLOAD_STALL_LIMIT_BASE_S = val
    _DOWNLOAD_STALL_LIMIT_S = val


def _estimate_current_file_mb(task: dict) -> float:
    """Estimate the size of the file currently being downloaded."""
    total = task.get("total_bytes") or 0
    done = task.get("downloaded_bytes") or 0
    # Heuristic: assume files are roughly equal size, estimate remaining / files_left
    # But we don't know file count here. Use a simple approach:
    # If we have total and progress, estimate current file as total / (10 * progress + 1)
    # Better: use speed to estimate - if speed is known, current file ~ speed * time_per_file
    # Simplest: cap at total size, minimum 100MB
    return max(100.0, (total - done) / (1 << 20))


def _stall_limit_for_task(task: dict) -> float:
    """Dynamic stall limit based on file size."""
    # Test mode: if base limit is set very low (< 10s), use it directly
    # This allows tests to force a specific timeout without file-size scaling
    if _DOWNLOAD_STALL_LIMIT_BASE_S < 10:
        return _DOWNLOAD_STALL_LIMIT_BASE_S
    current_file_mb = _estimate_current_file_mb(task)
    limit = _DOWNLOAD_STALL_LIMIT_BASE_S + (current_file_mb * _DOWNLOAD_STALL_MB_PER_S)
    return min(limit, _DOWNLOAD_STALL_MAX_S)


_INITIAL_CONNECT_TIMEOUT = 180.0


def _stalled_model_task_ids() -> list[str]:
    """Download tasks whose byte counter has not moved within the limit."""
    now = time.monotonic()
    out = []
    with _MODEL_DOWNLOAD_LOCK:
        for task_id, task in MODEL_DOWNLOAD_TASKS.items():
            if task.get("status") != "downloading" or not task.get("worker_active"):
                continue
            if task.get("phase") == "copying":
                # Snapshot copy to destination is I/O bound on local disk, not network download
                continue
            last = task.get("_last_progress_at")
            if last is None:
                continue
            total = task.get("total_bytes") or 0
            done = task.get("downloaded_bytes") or 0
            # Only meaningful once some bytes exist: a slow start on a big repo is
            # not a stall, and the very first file can take a while to appear.
            if done <= 0:
                continue
            limit = _stall_limit_for_task(task)
            if now - last > limit and (total == 0 or done < total):
                out.append(task_id)
    return out


def _enforce_download_stall_watchdog() -> None:
    for task_id in _stalled_model_task_ids():
        with _MODEL_DOWNLOAD_LOCK:
            task = MODEL_DOWNLOAD_TASKS.get(task_id, {})
            label = task.get("model_name") or task.get("model_id") or "model"
            got = (task.get("downloaded_bytes") or 0) >> 20
            total = (task.get("total_bytes") or 0) >> 20
            limit = _stall_limit_for_task(task)
        _fail_model_task(
            task_id,
            f"stalled: no data received for {limit:.0f}s while "
            f"downloading {label} ({got} MB of {total} MB). The transfer hung rather "
            f"than failed. Check the network, then start the download again -- it "
            f"resumes from what already arrived.",
        )

def _fail_model_task(task_id: str, error: Exception | str):
    with _MODEL_DOWNLOAD_LOCK:
        task = MODEL_DOWNLOAD_TASKS.get(task_id)
        if not task:
            return False
        if task.get("status") != "downloading":
            return False
        cancel_event = task.get("cancel_event")
        if cancel_event is not None:
            cancel_event.set()
        message = civitai_service.redact_secrets(error)
        cancelled = isinstance(error, civitai_service.DownloadCancelled) or "cancelled by user" in message.lower()
        task["status"] = "cancelled" if cancelled else "error"
        if not cancelled:
            error_class = _model_download_error_class(error)
            task["error_class"] = error_class
            # The raw exception stays in the backend log; the UI keys its translated
            # message off error_class. "unavailable" errors are actively misleading
            # raw (a 401 on a not-yet-public repo reads "Invalid username or
            # password"), so the task record itself carries no detail for them.
            print(
                f"[downloads] model download failed ({error_class}) for "
                f"{task.get('model_id')}: {type(error).__name__}: {message}",
                flush=True,
            )
        if cancelled:
            task["error"] = message[:2000]
            task["status_text"] = "Download cancelled"
        elif error_class == "unavailable" and not isinstance(error, (hf_service.HFGatedError, hf_service.HFAuthError)):
            # Raw HF errors are misleading here (a 401 on a not-yet-public repo reads
            # "Invalid username or password"), so the record carries no detail. Curated
            # hf_service errors are exempt: their message IS the recovery instruction
            # ("Accept its licence on Hugging Face, then retry") and must survive.
            task["error"] = f"unavailable: {type(error).__name__}"[:2000]
            task["status_text"] = "Download failed: weights unavailable"
        elif error_class == "unavailable":
            task["error"] = message[:2000]
            task["status_text"] = f"Download failed: {message}"[:500]
        else:
            task["error"] = message[:2000]
            task["status_text"] = f"Download failed: {message}"[:500]
        if not cancelled:
            error_hint = _model_download_error_hint(error, task)
            if error_hint:
                task["error_hint"] = error_hint
        task["finished_at"] = time.time()
        task["cancel_requested"] = True
        # worker_active stays true until _run_model_download's finally block.
        # Letting a retry start now would put a second writer in install_dir,
        # and the old worker's cleanup snapshot could delete its files.
        return True


def _finish_model_task(task_id: str, status_text: str):
    with _MODEL_DOWNLOAD_LOCK:
        task = MODEL_DOWNLOAD_TASKS.get(task_id)
        if not task:
            return False
        if task.get("status") != "downloading":
            if task.get("status") == "cancelled":
                task["worker_active"] = False
            return False
        task["status"] = "done"
        task["worker_active"] = False
        task["progress"] = 1.0
        task["finished_at"] = time.time()
        task["status_text"] = status_text[:500]
        task["result"] = {"model_id": task.get("model_id")}
        task.pop("cancel_event", None)
        return True


def _valid_model_filename(value: object) -> str | None:
    if not isinstance(value, str) or not value or len(value) > 1024 or value.startswith("/") or "\\" in value or "\x00" in value:
        return None
    normalized = value
    parts = normalized.split("/")
    if any(part in ("", ".", "..") for part in parts):
        return None
    return normalized


def _incomplete_paths(target_dir: Path | None, repo: str) -> set[Path]:
    root = target_dir / ".cache" / "huggingface" / "download" if target_dir else Path.home() / ".cache" / "huggingface" / "hub" / f"models--{repo.replace('/', '--')}" / "blobs"
    try:
        return {
            path.resolve()
            for path in root.rglob("*")
            if path.is_file() and path.name.endswith((".incomplete", ".part"))
        } if root.is_dir() else set()
    except OSError:
        return set()


def _snapshot_files(root: Path | None) -> set[Path]:
    if root is None:
        return set()
    try:
        return {path for path in root.rglob("*") if path.is_file()}
    except OSError:
        return set()


def _drop_orphan_partials(target_dir: Path | None) -> tuple[int, int]:
    """Delete partial downloads no future run can resume. Returns (files, bytes).

    huggingface_hub uses a fresh temp name per download attempt, so a partial
    left behind by a killed run is never resumed -- yet it fails every later
    layout verification forever (seen: an 18-day-old 13 MB orphan failing a
    fresh 28-file download). Anything still partial after this run's own files
    completed cannot be live state: a failed file raises before this point.
    `.lock`/`.metadata` sidecars are left alone; only data partials go.
    """
    if target_dir is None:
        return 0, 0
    dropped = 0
    reclaimed = 0
    # Some download paths leave `<file>.part` at the model root, which the
    # cache-only sweep cannot see and which makes is_model_cached() report a
    # valid install as incomplete forever. Only old partials are touched.
    for path in list(target_dir.glob("*.part")):
        try:
            if path.is_file() and time.time() - path.stat().st_mtime > 3600:
                size = path.stat().st_size
                path.unlink()
                dropped += 1
                reclaimed += size
        except OSError:
            pass
    root = target_dir / ".cache" / "huggingface" / "download"
    if not root.is_dir():
        return dropped, reclaimed
    try:
        candidates = sorted(
            path
            for path in root.rglob("*")
            if path.is_file() and path.name.endswith((".incomplete", ".part"))
        )
    except OSError:
        return 0, 0
    for path in candidates:
        try:
            reclaimed += path.stat().st_size
            path.unlink()
            dropped += 1
        except OSError:
            continue
    return dropped, reclaimed


def _link_tokenizer_to_target(target_dir: Path, shared_tok: Path, is_qwen: bool = False) -> None:
    try:
        tok_dir = target_dir / "tokenizer"
        if not (tok_dir.exists() or tok_dir.is_symlink()):
            tok_dir.symlink_to(shared_tok)
        if is_qwen:
            proc_dir = target_dir / "processor"
            if not (proc_dir.exists() or proc_dir.is_symlink()):
                proc_dir.symlink_to(shared_tok)
            elif proc_dir.is_dir() and not proc_dir.is_symlink():
                # processor/ already holds non-tokenizer files (preprocessor
                # config): link the skipped tokenizer files into it so the
                # integrity check finds processor/tokenizer.json. Copied, not
                # linked: shared_tok may live in another model's folder, and
                # uninstalling that model must not break Qwen.
                for src in Path(shared_tok).iterdir():
                    dst = proc_dir / src.name
                    if src.is_file() and generator.is_tokenizer_sibling(src.name) and not (dst.exists() or dst.is_symlink()):
                        shutil.copy2(src, dst)
    except OSError as err:
        print(f"[downloads] WARN could not symlink tokenizer: {err}", flush=True)


def _register_downloaded_qwen_tokenizer(target_dir: Path) -> None:
    """Register newly downloaded Qwen/FLUX tokenizer into central models/tokenizers/qwen2."""
    try:
        central_tok = generator.ASSET_DIR / "models" / "tokenizers" / "qwen2"
        if not (central_tok / "tokenizer_config.json").exists():
            source_tok = None
            for cand in (target_dir / "tokenizer", target_dir / "text_encoder", target_dir / "processor", target_dir):
                if generator.qwen_flux_tokenizer_family(cand) == generator.QWEN_IMAGE_TOKENIZER_FAMILY:
                    source_tok = cand
                    break
            if source_tok:
                central_tok.parent.mkdir(parents=True, exist_ok=True, mode=0o755)
                if not (central_tok.exists() or central_tok.is_symlink()):
                    central_tok.symlink_to(source_tok)
    except Exception as err:
        print(f"[downloads] WARN failed to register downloaded tokenizer: {err}", flush=True)


def _is_kromoss_required_sibling(filename: str) -> bool:
    """Keep only Diffusers files needed by MLX MOSS + DMD2 LoRA (skip 80+ GB duplicates & .py)."""
    if filename.endswith(".py"):
        return False
    if filename in (
        "model_index.json",
        "LICENSE",
        "NOTICE",
        "README.md",
        "8-steps-dmd2-lora.safetensors",
        "scheduler/scheduler_config.json",
        "vae/config.json",
        "vae/diffusion_pytorch_model.safetensors",
    ):
        return True
    return filename.startswith(("transformer/", "tokenizer/", "text_encoder/"))


def _link_dir_if_absent(link_path: Path, source_dir: Path, label: str) -> None:
    try:
        if not (link_path.exists() or link_path.is_symlink()):
            link_path.symlink_to(source_dir)
    except OSError as err:
        print(f"[downloads] WARN could not symlink {label}: {err}", flush=True)


def _cleanup_resumable_model_staging(
    staging: Path | None,
    error: Exception | None = None,
) -> None:
    if staging is None or (
        error is not None and not isinstance(error, civitai_service.DownloadCancelled)
    ):
        return
    shutil.rmtree(staging, ignore_errors=True)


def _place_staged_model_files(
    files: list[tuple[str, int]],
    staged_files: dict[str, tuple[Path, str]],
    *,
    repo: str,
    revision: str,
    local_dir: Path | None,
    use_cache: bool,
    cancel_event: threading.Event,
    placed_files: list[tuple[Path, str]],
) -> None:
    remaining_etags = Counter(etag for _, etag in staged_files.values())
    for filename, _ in files:
        _check_cancelled(cancel_event)
        staged = staged_files.get(filename)
        if staged is None:
            continue
        ready, etag = staged
        final_path = resumable_download.place_staged_file(
            ready,
            repo=repo,
            filename=filename,
            revision=revision,
            etag=etag,
            local_dir=local_dir,
            keep_ready=remaining_etags[etag] > 1,
        )
        if not use_cache:
            placed_files.append((final_path, etag))
        remaining_etags[etag] -= 1


def _extract_lfs_sha256(sibling) -> str | None:
    """Return a normalized 64-hex LFS SHA-256 string from an HF RepoSibling, if present."""
    lfs = getattr(sibling, "lfs", None)
    if lfs is None:
        return None
    sha = lfs.get("sha256") if isinstance(lfs, dict) else getattr(lfs, "sha256", None)
    if isinstance(sha, str) and re.fullmatch(r"[A-Fa-f0-9]{64}", sha):
        return sha.lower()
    return None


def _filter_unchanged_promoted_subdir_files(
    files: list[tuple[str, int]],
    *,
    repo_subdir: str,
    target_dir: Path,
    lfs_sha256_by_file: dict[str, str],
) -> tuple[list[tuple[str, int]], list[tuple[str, int]]]:
    """Skip ``repo_subdir/`` LFS files already promoted to ``target_dir`` with identical SHA-256."""
    prefix = f"{repo_subdir.strip('/')}/"
    kept: list[tuple[str, int]] = []
    skipped: list[tuple[str, int]] = []
    for filename, size in files:
        if not filename.startswith(prefix):
            kept.append((filename, size))
            continue
        expected_sha = lfs_sha256_by_file.get(filename)
        if not expected_sha or size <= 0:
            kept.append((filename, size))
            continue
        rel_path = filename[len(prefix):]
        existing = target_dir / rel_path
        if existing.is_file() and not existing.is_symlink():
            try:
                if existing.stat().st_size == size:
                    with existing.open("rb") as stream:
                        actual_sha = hashlib.file_digest(stream, "sha256").hexdigest()
                    if actual_sha == expected_sha:
                        skipped.append((filename, size))
                        continue
            except OSError:
                pass
        kept.append((filename, size))
    return kept, skipped


def _promote_repo_subdir(
    sub_root: Path,
    target_dir: Path,
    *,
    expected_rel_files: set[str] | None = None,
) -> None:
    """Move files from ``sub_root`` into ``target_dir`` file-by-file without wiping skipped siblings."""
    if not sub_root.is_dir():
        return
    promoted_safetensors_dirs: set[str] = set()
    for item in sorted(sub_root.rglob("*")):
        if not (item.is_file() or item.is_symlink()):
            continue
        rel = item.relative_to(sub_root)
        dest = target_dir / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists() or dest.is_symlink():
            if dest.is_dir() and not dest.is_symlink():
                shutil.rmtree(dest)
            else:
                dest.unlink()
        shutil.move(str(item), str(dest))
        if item.suffix == ".safetensors" and len(rel.parts) > 1:
            promoted_safetensors_dirs.add(rel.parts[0])

    if expected_rel_files is not None:
        for comp_dir_name in sorted(promoted_safetensors_dirs):
            comp_dir = target_dir / comp_dir_name
            if not comp_dir.is_dir():
                continue
            for existing_file in list(comp_dir.rglob("*.safetensors")):
                rel_posix = existing_file.relative_to(target_dir).as_posix()
                if rel_posix not in expected_rel_files:
                    try:
                        existing_file.unlink()
                    except OSError:
                        pass

    if sub_root.is_dir():
        has_files = any(p.is_file() or p.is_symlink() for p in sub_root.rglob("*"))
        if not has_files:
            shutil.rmtree(sub_root, ignore_errors=True)


def _required_model_download_space(total: int, staged: int, use_cache: bool) -> int:
    return max(0, total - (0 if use_cache else staged)) * 3 // 2


def _run_model_download(
    task_id: str,
    model_id: str,
    minfo: dict,
    cancel_event: threading.Event,
    repo_override: str | None = None,
    install_dir: Path | None = None,
    allow_linked_dir: bool = False,
):
    worker_thread_id = threading.get_ident()
    _register_model_download_thread(worker_thread_id, task_id)
    target_dir = None
    te_target = None
    te_before_files = set()
    repo = ""
    before_incomplete = set()
    before_files = set()
    cleanup_root = None
    download_staging = None
    placed_files: list[tuple[Path, str]] = []
    try:
        try:
            resumable_download.sweep_stale_staging()
        except Exception as sweep_error:
            print(
                f"[downloads] WARN could not sweep stale download staging: {sweep_error}",
                flush=True,
            )
        _check_cancelled(cancel_event)
        if repo_override:
            repo = repo_override
        else:
            candidate_repo = generator.model_download_repo(model_id, minfo)
            if hf_service._valid_repo_id(candidate_repo) is None or str(candidate_repo).startswith("local:"):
                _fail_model_task(task_id, f"{minfo.get('label', model_id)} has no downloadable Hugging Face repository")
                return
            repo = str(candidate_repo)
        if hf_service._valid_repo_id(repo) is None:
            _fail_model_task(task_id, f"Invalid Hugging Face repository: {repo}")
            return
        if install_dir is not None:
            # HF-browser downloads: a plain directory under ASSET_DIR/models, not the
            # HF cache and not a registry model_dir. Containment is checked against
            # models/, NOT ASSET_DIR: safe_install_name permits dots, so ".."
            # resolves to ASSET_DIR and passes an ASSET_DIR-level check, which once
            # allowed model files into the asset root. The non-empty-parts rule
            # also rejects "." (models/ itself). Same invariant as
            # _resolve_inside_models, which guards the route above; this is the
            # last line before mkdir, so no future caller can bypass it by
            # building an install_dir another way.
            target_dir = install_dir
            if not allow_linked_dir:
                models_root = (generator.ASSET_DIR / "models").resolve()
                try:
                    inside = target_dir.resolve().relative_to(models_root)
                except ValueError:
                    raise ValueError("install path must stay inside the models directory")
                if not inside.parts:
                    raise ValueError("install path must stay inside the models directory")
            target_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
            try:
                os.chmod(target_dir, 0o700)
            except OSError:
                pass
        elif minfo.get("engine") == "sdxl":
            configured_dir = minfo.get("model_dir")
            if not configured_dir:
                raise ValueError("model download directory is not configured")
            target_dir = Path(configured_dir)
            target_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
            try:
                os.chmod(target_dir, 0o700)
            except OSError:
                pass
        use_cache = minfo.get("engine") == "sdxl" and target_dir is not None
        cleanup_root = target_dir if target_dir is not None else generator._hf_repo_cache_dir(repo)
        before_files = _snapshot_files(cleanup_root)
        before_incomplete = _incomplete_paths(target_dir, repo)
        token = hf_service.get_hf_token()
        requested_revision = str(minfo.get("repo_revision") or "").strip() or None
        info = HfApi(token=token).model_info(repo, revision=requested_revision, files_metadata=True, token=token)
        revision = str(getattr(info, "sha", "") or "")
        if not re.fullmatch(r"[A-Fa-f0-9]{40,64}", revision):
            raise ValueError("Hugging Face did not return a revision identity")
        files = []
        lfs_sha256_by_file: dict[str, str] = {}
        total = 0
        for sibling in getattr(info, "siblings", []) or []:
            filename = _valid_model_filename(getattr(sibling, "rfilename", None))
            if not filename:
                continue
            size = int(getattr(sibling, "size", 0) or 0)
            if size < 0:
                raise ValueError("invalid Hugging Face file size")
            files.append((filename, size))
            lfs_sha = _extract_lfs_sha256(sibling)
            if lfs_sha is not None:
                lfs_sha256_by_file[filename] = lfs_sha
            total += size
        if not files or len(files) > 10000:
            raise ValueError("Hugging Face model file list is invalid")

        moebius = model_id == "moebius-erase"
        if moebius:
            from moebius_assets import UNET_FILE, UNET_REPO, UNET_REV, VAE_FILE, VAE_REPO, VAE_REV
            if target_dir is None or repo != UNET_REPO or revision != UNET_REV:
                raise ValueError("Invalid Moebius download source")
            files = [(f, s) for f, s in files if f == UNET_FILE]
            if not files:
                raise ValueError("Pinned Moebius UNet is missing")
            files.append((VAE_FILE, 334643238))
            total = sum(size for _, size in files)

        if model_id == "kromoss" or repo.strip().lower() in ("ouinche/kromoss-mlx-q4", "lodestones/kromoss"):
            kept_kromoss = [(f, s) for f, s in files if _is_kromoss_required_sibling(f)]
            if kept_kromoss:
                files = kept_kromoss
                total = sum(s for _, s in files)

        repo_subdir = str(minfo.get("repo_subdir") or "").strip("/")
        mp_subdir = str(minfo.get("magic_prompt_subdir") or "").strip("/")
        mp_sibling = str(minfo.get("magic_prompt_sibling") or "").strip("/")
        include_mp = bool(
            mp_subdir
            and mp_sibling
            and target_dir is not None
            and not (target_dir.parent / mp_sibling).is_dir()
        )
        expected_subdir_rel_files: set[str] | None = None
        if repo_subdir:
            prefix = f"{repo_subdir}/"
            mp_prefix = f"{mp_subdir}/" if include_mp else None
            kept_sub = [
                (f, s)
                for f, s in files
                if f.startswith(prefix)
                or (mp_prefix and f.startswith(mp_prefix))
                or ("/" not in f and (f == "NOTICE" or f.startswith("LICENSE")))
            ]
            if not any(f.startswith(prefix) for f, _ in kept_sub):
                raise ValueError(f"Repository {repo} has no files under {prefix}")
            expected_subdir_rel_files = {
                f[len(prefix):] for f, _ in kept_sub if f.startswith(prefix)
            }
            files = kept_sub
            if target_dir is not None and not use_cache and target_dir.is_dir():
                files, skipped_sub = _filter_unchanged_promoted_subdir_files(
                    files,
                    repo_subdir=repo_subdir,
                    target_dir=target_dir,
                    lfs_sha256_by_file=lfs_sha256_by_file,
                )
                if skipped_sub:
                    saved_mb = sum(s for _, s in skipped_sub) / (1024 * 1024)
                    print(
                        f"[downloads] {model_id}: skipping {len(skipped_sub)} unchanged promoted LFS file(s) "
                        f"under {prefix} ({saved_mb:.1f} MB saved).",
                        flush=True,
                    )
            total = sum(s for _, s in files)

        # De-duplicate tokenizer download only when the existing tokenizer has the exact
        # contract required by this model. FLUX.3 is deliberately excluded: its Qwen3-VL
        # tokenizer/chat template is not interchangeable with Qwen-Image or FLUX.2, and
        # skipping the files shipped in its own repository produced black images.
        is_qwen_flux = generator.is_qwen_flux_tokenizer_model(model_id, minfo, repo)
        tokenizer_family = generator.qwen_flux_tokenizer_family_for_model(model_id, minfo, repo)
        shared_tok = None
        if (
            is_qwen_flux
            and target_dir is not None
            and tokenizer_family != generator.FLUX3_QWEN3VL_TOKENIZER_FAMILY
        ):
            shared_tok = generator._find_local_qwen_tokenizer_path(
                exclude_dir=target_dir,
                required_family=tokenizer_family,
                require_reference_image_tokens=generator.qwen_flux_model_requires_reference_image_tokens(model_id, minfo, repo),
            )

        tokenizer_files_skipped = []
        if shared_tok is not None:
            filtered_files = []
            for filename, size in files:
                if generator.is_tokenizer_sibling(filename):
                    tokenizer_files_skipped.append((filename, size))
                    total -= size
                else:
                    filtered_files.append((filename, size))
            if tokenizer_files_skipped:
                files = filtered_files
                saved_kb = sum(s for _, s in tokenizer_files_skipped) // 1024
                print(
                    f"[downloads] Found compatible tokenizer already installed at {shared_tok}. "
                    f"Skipping download of {len(tokenizer_files_skipped)} tokenizer files ({saved_kb} KB) for {model_id}.",
                    flush=True,
                )

        # MOSS text-encoder substitution (see generator MODELS for the rationale):
        # upstream bf16 text_encoder/ is stripped from the download and our
        # pre-converted MLX q8-g64 encoder is fetched into a sibling directory
        # instead, which moss_engine._mlx_te_dir auto-detects. The engine's
        # snappy path uses the MLX encoder; the torch bf16 fallback needs the
        # full upstream snapshot, not this install.
        te_mlx_repo = minfo.get("te_mlx_repo")
        te_mlx_sibling = minfo.get("te_mlx_sibling")
        if te_mlx_repo and te_mlx_sibling and target_dir is not None:
            if hf_service._valid_repo_id(te_mlx_repo) is None:
                raise ValueError(f"Invalid Hugging Face text-encoder repository: {te_mlx_repo}")
            te_candidate = target_dir.parent / te_mlx_sibling
            import moss_paths
            kept, te_files_skipped = [], []
            for filename, size in files:
                if filename.startswith("text_encoder/"):
                    te_files_skipped.append((filename, size))
                    total -= size
                else:
                    kept.append((filename, size))
            if te_files_skipped:
                files = kept
                saved_mb = sum(s for _, s in te_files_skipped) // (1 << 20)
                print(
                    f"[downloads] MOSS {model_id}: skipping upstream bf16 text_encoder "
                    f"({saved_mb} MB, {len(te_files_skipped)} files); using MLX encoder in {te_mlx_sibling}.",
                    flush=True,
                )
            if moss_paths.has_complete_moss_te(te_candidate):
                print(
                    f"[downloads] Reusing existing MLX text encoder at {te_candidate}; skipping 10 GB TE download.",
                    flush=True,
                )
            else:
                te_target = te_candidate
                te_before_files = _snapshot_files(te_target) if te_target.is_dir() else set()
                te_info = HfApi(token=token).model_info(te_mlx_repo, files_metadata=True, token=token)
                def _te_size(sibling) -> int:
                    name = getattr(sibling, "rfilename", "")
                    if any(fnmatch.fnmatch(name, p) for p in ("*.json", "*.safetensors")):
                        return int(getattr(sibling, "size", 0) or 0)
                    return 0

                total += sum(_te_size(sibling) for sibling in getattr(te_info, "siblings", []) or [])

        shared_fibo_components: dict[str, Path] = {}
        if minfo.get("engine") == "fibo2" and target_dir is not None:
            models_dir = generator.ASSET_DIR / "models"
            fibo_candidates = [
                models_dir / name
                for name in ("fibo2-turbo", "FIBO2-Edit-Turbo-MLX-4bit", "rmbg-3.0", "RMBG-3.0-MLX-4bit")
            ]
            target_resolved = target_dir.resolve()
            for cand in fibo_candidates:
                if not cand.is_dir():
                    continue
                try:
                    if cand.resolve() == target_resolved:
                        continue
                except OSError:
                    continue
                for comp in ("text_encoder", "vae", "processor", "fonts", "scheduler"):
                    if comp in shared_fibo_components:
                        continue
                    comp_dir = cand / comp
                    if not comp_dir.is_dir():
                        continue
                    if comp in ("text_encoder", "vae"):
                        if not ((comp_dir / "config.json").is_file() and any(comp_dir.glob("*.safetensors"))):
                            continue
                    elif not any(comp_dir.iterdir()):
                        continue
                    shared_fibo_components[comp] = comp_dir.resolve()

            if shared_fibo_components:
                prefixes = tuple(f"{comp}/" for comp in shared_fibo_components)
                kept_fibo, skipped_fibo = [], []
                for filename, size in files:
                    if filename.startswith(prefixes):
                        skipped_fibo.append((filename, size))
                        total -= size
                    else:
                        kept_fibo.append((filename, size))
                if skipped_fibo:
                    files = kept_fibo
                    saved_mb = sum(s for _, s in skipped_fibo) // (1 << 20)
                    print(
                        f"[downloads] Reusing existing FIBO2 components ({', '.join(sorted(shared_fibo_components))}) "
                        f"for {model_id}; skipping {len(skipped_fibo)} files ({saved_mb} MB).",
                        flush=True,
                    )

        # Share existing sibling MOSS VAE & tokenizer on SSD instead of redownloading them
        shared_moss_vae = None
        shared_moss_tok = None
        if minfo.get("engine") == "moss" and target_dir is not None:
            import moss_paths
            models_dir = generator.ASSET_DIR / "models"
            shared_moss_vae = moss_paths.find_shared_moss_vae_dir(
                exclude_dir=target_dir,
                models_dir=models_dir,
            )
            shared_moss_tok = moss_paths.find_shared_moss_tokenizer_dir(
                exclude_dir=target_dir,
                models_dir=models_dir,
                include_repo_data=False,
            )
            if shared_moss_vae is not None or shared_moss_tok is not None:
                kept_moss = []
                skipped_vae = 0
                skipped_tok = 0
                for filename, size in files:
                    if shared_moss_vae is not None and filename.startswith("vae/"):
                        skipped_vae += size
                        total -= size
                    elif shared_moss_tok is not None and filename.startswith("tokenizer/"):
                        skipped_tok += size
                        total -= size
                    else:
                        kept_moss.append((filename, size))
                files = kept_moss
                if skipped_vae:
                    print(
                        f"[downloads] Reusing sibling MOSS VAE at {shared_moss_vae} "
                        f"({skipped_vae // (1 << 20)} MB saved).",
                        flush=True,
                    )
                if skipped_tok:
                    print(
                        f"[downloads] Reusing sibling MOSS tokenizer at {shared_moss_tok} "
                        f"({skipped_tok // (1 << 20)} MB saved).",
                        flush=True,
                    )

        download_staging = resumable_download.staging_dir(repo)
        staged_size = resumable_download.staged_bytes(download_staging)
        # Pre-flight disk space check: require 1.5x remaining size for safety margin
        try:
            stat = os.statvfs(target_dir if target_dir else generator.ASSET_DIR)
            free_bytes = stat.f_bavail * stat.f_frsize
            required = _required_model_download_space(total, staged_size, use_cache)
            if free_bytes < required:
                raise ValueError(
                    f"Insufficient disk space: need {required >> 30} GB (1.5x model size), "
                    f"have {free_bytes >> 30} GB free"
                )
        except OSError:
            pass  # Best effort; if statvfs fails, proceed anyway
        with _MODEL_DOWNLOAD_LOCK:
            task = MODEL_DOWNLOAD_TASKS.get(task_id)
            if task and task.get("status") == "downloading":
                task["total_bytes"] = total
                task["revision"] = revision
                task["status_text"] = f"Downloading {minfo.get('label', model_id)} weights..."
        from huggingface_hub import hf_hub_download

        # For SDXL: download to HF cache first (so files persist on failure), then copy to target_dir
        # For non-SDXL: download directly to target_dir via local_dir
        staged_files: dict[str, tuple[Path, str]] = {}

        def _on_resume_bytes(amount: int):
            with _MODEL_DOWNLOAD_LOCK:
                task = MODEL_DOWNLOAD_TASKS.get(task_id)
                if not task or task.get("status") != "downloading":
                    return
                downloaded = int(task.get("downloaded_bytes") or 0) + amount
                total_bytes = int(task.get("total_bytes") or 0)
                task["downloaded_bytes"] = (
                    min(downloaded, total_bytes) if total_bytes else downloaded
                )
                task["_last_progress_at"] = time.monotonic()

        def _heartbeat(status_text: str):
            with _MODEL_DOWNLOAD_LOCK:
                task = MODEL_DOWNLOAD_TASKS.get(task_id)
                if task and task.get("status") == "downloading":
                    task["status_text"] = status_text[:500]
                    task["_last_progress_at"] = time.monotonic()

        for index, (filename, _) in enumerate(files, start=1):
            _check_cancelled(cancel_event)
            with _MODEL_DOWNLOAD_LOCK:
                task = MODEL_DOWNLOAD_TASKS.get(task_id)
                if task and task.get("status") == "downloading":
                    task.pop("_stream_retry_attempt", None)
                    task.pop("retrying", None)
                    task["status_text"] = (
                        f"Downloading {minfo.get('label', model_id)} weights: "
                        f"{filename} ({index}/{len(files)})"
                    )
            # Moebius stores its VAE in a different public repo at a different
            # revision. This prefetch is pinned to the main repo, so requesting
            # the VAE here would query the UNet repo and fail before the direct
            # download below can use VAE_REPO / VAE_REV / token=False.
            if moebius and filename == VAE_FILE:
                continue
            staged = resumable_download.prefetch_lfs_file(
                repo=repo,
                filename=filename,
                revision=revision,
                token=token,
                staging=download_staging,
                local_dir=None if use_cache else target_dir,
                tqdm_class=_ModelDownloadTqdm(task_id, cancel_event),
                cancel_event=cancel_event,
                on_resume_bytes=_on_resume_bytes,
                heartbeat=_heartbeat,
            )
            if staged is not None:
                staged_files[filename] = staged

        _place_staged_model_files(
            files,
            staged_files,
            repo=repo,
            revision=revision,
            local_dir=None if use_cache else target_dir,
            use_cache=use_cache,
            cancel_event=cancel_event,
            placed_files=placed_files,
        )

        for index, (filename, _) in enumerate(files, start=1):
            _check_cancelled(cancel_event)
            with _MODEL_DOWNLOAD_LOCK:
                task = MODEL_DOWNLOAD_TASKS.get(task_id)
                if task and task.get("status") == "downloading":
                    task.pop("_stream_retry_attempt", None)
                    task.pop("retrying", None)
                    task["status_text"] = f"Downloading {minfo.get('label', model_id)} weights: {filename} ({index}/{len(files)})"
            hf_hub_download(
                repo_id=VAE_REPO if moebius and filename == VAE_FILE else repo,
                filename=filename,
                revision=VAE_REV if moebius and filename == VAE_FILE else revision,
                token=False if moebius and filename == VAE_FILE else token,
                local_dir=None if use_cache else (str(target_dir) if target_dir else None),
                resume_download=True,
                tqdm_class=_ModelDownloadTqdm(task_id, cancel_event),
            )
        if moebius:
            import hashlib
            import model_integrity
            expected = model_integrity.load_manifests()["models"][model_id]["files"]
            for filename, metadata in expected.items():
                _check_cancelled(cancel_event)
                with (target_dir / filename).open("rb") as stream:
                    if hashlib.file_digest(stream, "sha256").hexdigest() != metadata["sha256"]:
                        raise ValueError(f"Moebius integrity check failed: {filename}")

        # Promote nested repo_subdir (e.g. image-model/ in Ouinche Ideogram 4.6 Q4)
        # up into target_dir once all files have downloaded, so layout validators
        # and mflux loaders see model_index.json / transformer / vae at the root.
        if repo_subdir and target_dir is not None and not use_cache:
            if include_mp:
                mp_src = target_dir / mp_subdir
                mp_dest = target_dir.parent / mp_sibling
                if mp_src.is_dir():
                    if mp_dest.exists() or mp_dest.is_symlink():
                        if mp_dest.is_dir() and not mp_dest.is_symlink():
                            shutil.rmtree(mp_dest)
                        else:
                            mp_dest.unlink()
                    shutil.move(str(mp_src), str(mp_dest))
            sub_root = target_dir / repo_subdir
            _promote_repo_subdir(
                sub_root,
                target_dir,
                expected_rel_files=expected_subdir_rel_files,
            )

        # For Qwen / FLUX models: link existing shared tokenizer if skipped, or register newly downloaded tokenizer
        if is_qwen_flux and target_dir is not None:
            if shared_tok is not None:
                _link_tokenizer_to_target(target_dir, shared_tok, is_qwen=("qwen" in str(model_id).lower()))
            else:
                generator._ensure_flux_tokenizer_available(target_dir, allow_downloads=True, model_id=model_id, repo=repo)
                _register_downloaded_qwen_tokenizer(target_dir)

        if target_dir is not None:
            if shared_moss_vae is not None:
                _link_dir_if_absent(target_dir / "vae", shared_moss_vae, "MOSS VAE")
            if shared_moss_tok is not None:
                _link_dir_if_absent(target_dir / "tokenizer", shared_moss_tok, "MOSS tokenizer")
            for comp, src_dir in shared_fibo_components.items():
                _link_dir_if_absent(target_dir / comp, src_dir, f"FIBO2 {comp}")

        # MOSS MLX text encoder: shipped separately (Ouinche repo) next to the
        # model dir, so the engine's sibling auto-detect finds it with no
        # second download at first generation. Skipped entirely when a
        # previous install already put the files there (shared sibling).
        if te_target is not None:
            with _MODEL_DOWNLOAD_LOCK:
                task = MODEL_DOWNLOAD_TASKS.get(task_id)
                if task and task.get("status") == "downloading":
                    task["status_text"] = f"Downloading MLX text encoder from {te_mlx_repo}..."
                    task["_last_progress_at"] = time.monotonic()
            _check_cancelled(cancel_event)
            te_target.mkdir(parents=True, exist_ok=True, mode=0o700)
            try:
                os.chmod(te_target, 0o700)
            except OSError:
                pass
            from huggingface_hub import snapshot_download
            snapshot_download(
                repo_id=te_mlx_repo,
                local_dir=str(te_target),
                allow_patterns=["*.json", "*.safetensors"],
                token=token,
                resume_download=True,
                tqdm_class=_ModelDownloadTqdm(task_id, cancel_event),
            )
            print(f"[downloads] MLX text encoder installed at {te_target}", flush=True)

        # For SDXL: copy from HF cache snapshot to target_dir
        if use_cache:
            cache_dir = generator._hf_repo_cache_dir(repo)
            snapshot = generator._newest_hf_snapshot(cache_dir)
            if snapshot is None or not snapshot.is_dir():
                raise ValueError(f"Download completed but no valid snapshot found in HF cache for {repo}")
            print(f"[downloads] Copying {snapshot} -> {target_dir}", flush=True)
            with _MODEL_DOWNLOAD_LOCK:
                task = MODEL_DOWNLOAD_TASKS.get(task_id)
                if task:
                    task["phase"] = "copying"
                    task["status_text"] = f"Installing {minfo.get('label', model_id)} from cache..."
                    task["_last_progress_at"] = time.monotonic()
            # Stage the copy beside the live directory and keep the old
            # directory until the new one is complete. rmtree-then-copy used to
            # leave no model at all when a copy failed or the process died.
            staging = target_dir.with_name(f"{target_dir.name}.new-{os.getpid()}")
            backup = target_dir.with_name(f"{target_dir.name}.old-{os.getpid()}")
            for old in (staging, backup):
                if old.exists():
                    shutil.rmtree(old, ignore_errors=True)
            staging.mkdir(parents=True, exist_ok=True, mode=0o700)
            try:
                for item in snapshot.iterdir():
                    dest = staging / item.name
                    with _MODEL_DOWNLOAD_LOCK:
                        task = MODEL_DOWNLOAD_TASKS.get(task_id)
                        if task:
                            task["_last_progress_at"] = time.monotonic()
                            task["status_text"] = f"Installing {item.name}..."
                    if item.is_dir():
                        shutil.copytree(item, dest, dirs_exist_ok=True)
                    else:
                        shutil.copy2(item, dest)
                    with _MODEL_DOWNLOAD_LOCK:
                        task = MODEL_DOWNLOAD_TASKS.get(task_id)
                        if task:
                            task["_last_progress_at"] = time.monotonic()
                if target_dir.exists():
                    os.replace(target_dir, backup)
                os.replace(staging, target_dir)
                shutil.rmtree(backup, ignore_errors=True)
            except Exception:
                shutil.rmtree(staging, ignore_errors=True)
                if backup.exists() and not target_dir.exists():
                    os.replace(backup, target_dir)
                raise
            try:
                os.chmod(target_dir, 0o700)
            except OSError:
                pass
            with _MODEL_DOWNLOAD_LOCK:
                task = MODEL_DOWNLOAD_TASKS.get(task_id)
                if task:
                    task.pop("phase", None)

        # An SDXL engine can only load a diffusers directory. Verifying HERE means a
        # partial download is reported as a failure with a reason, instead of being
        # marked installed and then failing at generation with a traceback -- which is
        # what happened on a second machine, where an interrupted 9.5 GB shard left
        # an empty unet/ behind an INSTALLED badge.
        #
        # Orphaned partials from killed runs are dropped first: each attempt uses a
        # fresh temp name, so they are never resumed and would otherwise fail this
        # verification on every retry forever.
        if target_dir is not None:
            dropped, freed = _drop_orphan_partials(target_dir)
            if dropped:
                print(
                    f"[downloads] dropped {dropped} orphaned partial download(s), "
                    f"reclaimed {freed // (1 << 20)} MB",
                    flush=True,
                )
        if is_sdxl_engine(model_id):
            ok, why = sdxl_layout_report(target_dir)
            if not ok:
                # Check if it's the .bin files issue - auto-convert
                if "holds .bin files" in why and target_dir is not None:
                    print(f"[downloads] Detected .bin files in {model_id}, auto-converting to .safetensors...", flush=True)
                    try:
                        import sdxl_convert
                        def conv_progress(frac, stage):
                            with _MODEL_DOWNLOAD_LOCK:
                                task = MODEL_DOWNLOAD_TASKS.get(task_id)
                                if task and task.get("status") == "downloading":
                                    task["status_text"] = f"Converting {model_id}: {stage} ({frac*100:.0f}%)"
                                    task["progress"] = max(0.95, frac)
                        sdxl_convert.convert_bin_to_safetensors(
                            target_dir,
                            cancel_event=cancel_event,
                            on_progress=conv_progress,
                        )
                        # Re-check layout after conversion
                        ok, why = sdxl_layout_report(target_dir)
                        if not ok:
                            raise ValueError(why)
                        print(f"[downloads] Conversion successful for {model_id}", flush=True)
                    except Exception as conv_err:
                        raise ValueError(f"Auto-conversion from .bin to .safetensors failed: {conv_err}")
                else:
                    raise ValueError(why)
        elif is_fibo2_engine(model_id):
            ok, why = fibo2_layout_report(target_dir)
            if not ok:
                raise ValueError(why)

        # Auto-quantize Krea 2 text encoder on download completion & prune 7.5GB BF16 shards
        is_krea = model_id == "krea2-turbo" or (minfo and minfo.get("family") == "krea")
        if (
            is_krea
            and target_dir is not None
            and not generator.krea_text_encoder_is_quantized(target_dir)
        ):
            try:
                def _krea_conv_cb(text: str):
                    with _MODEL_DOWNLOAD_LOCK:
                        t = MODEL_DOWNLOAD_TASKS.get(task_id)
                        if t and t.get("status") == "downloading":
                            t["status_text"] = text
                generator.ensure_krea_text_encoder_quantized(target_dir, task_progress_cb=_krea_conv_cb)
            except Exception as _k_exc:
                print(f"[downloads] WARN Krea 2 post-download text-encoder quantization failed: {_k_exc}", flush=True)

        # Auto-quantize Kromoss Diffusers BF16 transformer to MLX Q4 and prune BF16 shards
        is_kromoss = model_id == "kromoss" or repo.strip().lower() in ("ouinche/kromoss-mlx-q4", "lodestones/kromoss")
        if is_kromoss and target_dir is not None and (target_dir / "transformer").is_dir():
            try:
                from moss_mlx import loader as _moss_loader

                def _kromoss_quant_cb(done_idx: int, total_shards: int):
                    with _MODEL_DOWNLOAD_LOCK:
                        t = MODEL_DOWNLOAD_TASKS.get(task_id)
                        if t and t.get("status") == "downloading":
                            t["status_text"] = f"Quantizing Kromoss transformer to MLX Q4 ({done_idx}/{total_shards})..."
                            t["_last_progress_at"] = time.monotonic()

                with _MODEL_DOWNLOAD_LOCK:
                    t = MODEL_DOWNLOAD_TASKS.get(task_id)
                    if t and t.get("status") == "downloading":
                        t["status_text"] = "Quantizing Kromoss transformer to MLX Q4..."
                        t["_last_progress_at"] = time.monotonic()
                _moss_loader.ensure_moss_transformer_quantized(
                    target_dir,
                    bits=4,
                    group_size=64,
                    prune_bf16=True,
                    progress_cb=_kromoss_quant_cb,
                )
            except Exception as _kr_exc:
                print(f"[downloads] WARN Kromoss post-download Q4 quantization failed: {_kr_exc}", flush=True)

        # Task 5 tail: an unlisted download (the route stashed a
        # declaration) verifies and registers through the same
        # verify_and_register the onboard route uses -- same function, not a
        # copy. No declaration: old behavior exactly. A refusal fails the
        # task with the reason instead of finishing: never mark installed
        # what did not verify.
        with _MODEL_DOWNLOAD_LOCK:
            _tail_task = MODEL_DOWNLOAD_TASKS.get(task_id)
            _tail_declaration = dict(_tail_task.get("declaration")) if _tail_task and _tail_task.get("declaration") is not None else None
        if _tail_declaration is not None:
            if target_dir is not None:
                _tail_declaration["local_path"] = str(target_dir)
            import custom_models
            _tail_ok, _tail_reason, _tail_entry = custom_models.verify_and_register(_tail_declaration)
            if not _tail_ok:
                _fail_model_task(task_id, _tail_reason or "onboard verification failed")
                return
        try:
            import mini_vae_assets

            mini_vae_assets.prefetch_for_model(model_id, minfo)
        except Exception as _mini_exc:
            print(f"[mini-vae] prefetch not started: {_mini_exc}", flush=True)
        if not _finish_model_task(task_id, f"{minfo.get('label', model_id)} installed successfully!"):
            if cancel_event.is_set():
                _cleanup_resumable_model_staging(
                    download_staging,
                    civitai_service.DownloadCancelled("Download cancelled by user"),
                )
            for path in _snapshot_files(cleanup_root) - before_files:
                try:
                    path.unlink()
                except OSError:
                    pass
            return
        _cleanup_resumable_model_staging(download_staging)
        generator.invalidate_model_caches(model_id)
        # Auto-register HF Browser downloads so they appear in Generate dropdown
        if install_dir is not None:
            # Identity marker for the auto-bind scan: an unbound install must
            # remain discoverable even if this settings write ever fails or is
            # undone (manifest/config tokens also work; this is the cheapest).
            try:
                (target_dir / "DIFFUSIONBEAR_MODEL_ID").write_text(
                    model_id, encoding="utf-8")
            except OSError as _marker_err:
                print(f"[downloads] WARN identity marker write failed: {_marker_err}", flush=True)
            try:
                import app_settings
                app_settings.update_settings({"model_paths": {model_id: str(install_dir.resolve())}})
            except Exception as e:
                print(f"[downloads] auto-register failed: {e}", flush=True)
    except Exception as e:
        if not isinstance(e, civitai_service.DownloadCancelled):
            resumable_download.restage_placed_files(placed_files, download_staging)
        _cleanup_resumable_model_staging(download_staging, e)
        if repo:
            # For SDXL with cache strategy: keep HF cache files (don't delete on failure)
            # Only clean up target_dir partials, not the HF cache
            use_cache = minfo.get("engine") == "sdxl" and target_dir is not None
            if not use_cache:
                for path in _snapshot_files(cleanup_root) - before_files:
                    try:
                        path.unlink()
                    except OSError:
                        pass
            # Same for the MOSS MLX text-encoder sibling, but never touch files
            # a previous install already had (te_before_files snapshot).
            if te_target is not None:
                for path in _snapshot_files(te_target) - te_before_files:
                    try:
                        path.unlink()
                    except OSError:
                        pass
            # Always clean up incomplete files in target_dir
            for path in _incomplete_paths(target_dir, repo) - before_incomplete:
                try:
                    path.unlink()
                except OSError:
                    pass
            # Also drop orphaned partials in target_dir (failed downloads leave them)
            if target_dir is not None:
                _drop_orphan_partials(target_dir)
        _fail_model_task(task_id, e)
    finally:
        _unregister_model_download_thread(worker_thread_id)
        with _MODEL_DOWNLOAD_LOCK:
            task = MODEL_DOWNLOAD_TASKS.get(task_id)
            if task is not None:
                task["worker_active"] = False
                task.pop("cancel_event", None)
                task.pop("cancel_requested", None)


def recover_model_install_staging(models_root: Path | None = None) -> None:
    """Finish or roll back a model copy interrupted between rename steps."""
    root = models_root or (generator.ASSET_DIR / "models")
    if not root.is_dir():
        return
    for child in list(root.iterdir()):
        if not child.is_dir():
            continue
        match = re.fullmatch(r"(.+)\.(new|old)-(\d+)", child.name)
        if match is None:
            continue
        base, marker = match.group(1), match.group(2)
        target = root / base
        try:
            if marker == "new":
                shutil.rmtree(child, ignore_errors=True)
            elif target.exists():
                shutil.rmtree(child, ignore_errors=True)
            else:
                os.replace(child, target)
        except OSError:
            pass


def _krea_upgrade_source() -> Path | None:
    """Legacy Krea bundle that still uses a bf16 TE and needs the prequantized one."""
    legacy = generator._krea_legacy_install_path()
    preferred = generator._krea_preferred_install_path()
    if not legacy.is_dir():
        return None
    if generator.krea_text_encoder_is_quantized(legacy):
        return None
    if preferred.is_dir() and generator.krea_text_encoder_is_quantized(preferred):
        return None
    return legacy


def _run_krea_te_upgrade(task_id: str, source: Path, cancel_event: threading.Event):
    worker_thread_id = threading.get_ident()
    _register_model_download_thread(worker_thread_id, task_id)
    staging = None
    backup = None
    try:
        target = generator._krea_preferred_install_path()
        staging = target.with_name(f"{target.name}.new-{os.getpid()}")
        backup = target.with_name(f"{target.name}.old-{os.getpid()}")
        for old in (staging, backup):
            if old.exists():
                shutil.rmtree(old, ignore_errors=True)
        staging.mkdir(parents=True, exist_ok=True, mode=0o700)

        def _link_or_copy(src, dst):
            try:
                os.link(src, dst)
            except OSError:
                shutil.copy2(src, dst)

        for item in source.iterdir():
            if item.name in {"text_encoder", ".cache", ".DS_Store"}:
                continue
            dest = staging / item.name
            if item.is_dir():
                shutil.copytree(item, dest, dirs_exist_ok=True, copy_function=_link_or_copy)
            elif item.is_file():
                _link_or_copy(item, dest)

        from huggingface_hub import hf_hub_download

        token = hf_service.get_hf_token()
        files = [
            ("text_encoder/0.safetensors", 2263036677),
            ("text_encoder/model.safetensors.index.json", 70305),
        ]
        total = sum(size for _, size in files)
        done = 0
        for filename, size in files:
            _check_cancelled(cancel_event)
            with _MODEL_DOWNLOAD_LOCK:
                task = MODEL_DOWNLOAD_TASKS.get(task_id)
                if task and task.get("status") == "downloading":
                    task["total_bytes"] = total
                    task["downloaded_bytes"] = done
                    task["status_text"] = f"Upgrading Krea 2 text encoder: {filename}"
                    task["_last_progress_at"] = time.monotonic()
            hf_hub_download(
                repo_id=generator.KREA2_FULL_REPO,
                filename=filename,
                token=token,
                local_dir=str(staging),
                resume_download=True,
            )
            done += size
        if not generator.krea_text_encoder_is_quantized(staging):
            raise ValueError("downloaded Krea 2 text encoder has no quantized scales")

        if target.exists():
            os.replace(target, backup)
        os.replace(staging, target)
        shutil.rmtree(backup, ignore_errors=True)
        _finish_model_task(task_id, "Krea 2 upgraded to the prequantized model")
    except Exception as exc:
        if staging is not None:
            shutil.rmtree(staging, ignore_errors=True)
        if backup is not None and backup.exists() and not generator._krea_preferred_install_path().exists():
            os.replace(backup, generator._krea_preferred_install_path())
        _fail_model_task(task_id, exc)
    finally:
        _unregister_model_download_thread(worker_thread_id)
        with _MODEL_DOWNLOAD_LOCK:
            task = MODEL_DOWNLOAD_TASKS.get(task_id)
            if task is not None:
                task["worker_active"] = False
                task.pop("cancel_event", None)
                task.pop("cancel_requested", None)


def _start_krea_te_upgrade(minfo: dict) -> dict:
    source = _krea_upgrade_source()
    if source is None:
        return {"status": "already_installed", "model_id": "krea2-turbo"}
    with generator._model_maintenance_lock:
        with _MODEL_DOWNLOAD_LOCK:
            for task_id, task in MODEL_DOWNLOAD_TASKS.items():
                if task.get("model_id") == "krea2-turbo" and task.get("worker_active"):
                    return {
                        "task_id": task_id,
                        "status": task.get("status", "downloading"),
                        "model_name": task.get("model_name"),
                        "already_running": True,
                    }
        task_id = uuid.uuid4().hex[:12]
        cancel_event = threading.Event()
        task = {
            "id": task_id,
            "source": "model",
            "model_id": "krea2-turbo",
            "repo_id": generator.KREA2_FULL_REPO,
            "model_name": minfo.get("label", "Krea 2 Turbo 13B"),
            "engine": "mflux",
            "status": "downloading",
            "progress": 0.0,
            "downloaded_bytes": 0,
            "total_bytes": 2263106982,
            "speed_mb_s": 0.0,
            "status_text": "Upgrading Krea 2 to the prequantized text encoder...",
            "started_at": time.time(),
            "_last_progress_at": time.monotonic(),
            "finished_at": None,
            "error": None,
            "result": None,
            "install_dir": str(generator._krea_preferred_install_path()),
            "worker_active": True,
            "cancel_event": cancel_event,
        }
        MODEL_DOWNLOAD_TASKS[task_id] = task
    threading.Thread(
        target=_run_krea_te_upgrade,
        args=(task_id, source, cancel_event),
        daemon=True,
    ).start()
    return {"task_id": task_id, "status": "downloading", "model_name": task["model_name"], "source": "model"}


def _unlisted_enum_refusal(family: str, variant: str | None) -> str | None:
    """Family/variant enum gate for unlisted-download POSTs.

    The worker tail enforces these through custom_models.verify_and_register,
    which runs minutes and gigabytes after the user clicked. Refuse here with
    the exact helper custom_models.validate_entry uses on the onboard route
    so a typo fails fast, before any download starts.
    """
    return custom_models.validate_family_variant(family, variant)


@router.post("/api/models/download")
def download_model(req: ModelDownloadRequest):
    if not req.license_accepted:
        raise HTTPException(428, "license acceptance required before download")
    model_id = req.model_id.strip()
    minfo = generator.MODELS.get(model_id)
    install_dir = None

    if (
        not req.repo_id
        and model_id == "krea2-turbo"
        and minfo is not None
        and _krea_upgrade_source() is not None
    ):
        return _start_krea_te_upgrade(minfo)

    if req.repo_id:
        # HF-browser path: any repo the Models tab listed, not just a registry entry.
        repo_id = hf_service._valid_repo_id(req.repo_id)
        if repo_id is None:
            raise HTTPException(400, "Invalid Hugging Face repository id")
        name = hf_browse.safe_install_name(repo_id)
        if req.install_name:
            name = hf_browse.safe_install_name(req.install_name)
        unlisted = generator.MODELS.get(model_id) is None
        declaration = None
        if unlisted:
            # The declaration is required exactly here (minfo is synthesized,
            # not registry): the worker tail registers the download through
            # verify_and_register. Registry-known repos ignore family/variant.
            family = (req.family or "").strip()
            if not family:
                raise HTTPException(400, f"family is required for repos outside the model registry (one of {custom_models._FAMILIES_HELP})")
            refusal = _unlisted_enum_refusal(family, req.variant)
            if refusal is not None:
                raise HTTPException(400, refusal)
            declaration = {
                "id": None,
                "label": (req.model_id or "").strip() or None,
                "family": family,
                "variant": req.variant,
                "source": "hf",
                "hf_repo": repo_id,
            }
        if minfo is None:
            minfo = {"id": model_id, "label": name, "engine": "mflux"}
        # Contained against models/, not ASSET_DIR: safe_install_name permits
        # dots, so ".." survives it and ASSET_DIR/models/.. IS ASSET_DIR.
        # _resolve_inside_models also rejects "." (models/ itself) via the
        # non-empty-parts rule. Raises 400 here, before any task, thread or
        # directory exists.
        install_dir = _resolve_inside_models(name)
        if not (install_dir.is_dir() and _has_weights(install_dir)):
            if install_dir.exists():
                shutil.rmtree(install_dir, ignore_errors=True)
            with generator._model_maintenance_lock:
                with _MODEL_DOWNLOAD_LOCK:
                    for task_id, task in MODEL_DOWNLOAD_TASKS.items():
                        if task.get("repo_id") == repo_id and task.get("worker_active"):
                            return {"task_id": task_id, "status": task.get("status", "downloading"), "model_name": task.get("model_name"), "already_running": True}
            task_id = uuid.uuid4().hex[:12]
            cancel_event = threading.Event()
            task = {
                "id": task_id,
                "source": "model",
                "model_id": model_id,
                "repo_id": repo_id,
                "model_name": minfo.get("label", model_id),
                "engine": minfo.get("engine", "mflux"),
                "status": "downloading",
                "progress": 0.0,
                "downloaded_bytes": 0,
                "total_bytes": 0,
                "speed_mb_s": 0.0,
                "status_text": f"Preparing download of {minfo.get('label', model_id)}...",
                "started_at": time.time(),
                "_last_progress_at": time.monotonic(),
                "finished_at": None,
                "error": None,
                "result": None,
                "install_dir": str(install_dir),
                "worker_active": True,
                "cancel_event": cancel_event,
                "declaration": declaration,
            }
            with _MODEL_DOWNLOAD_LOCK:
                for existing_id, existing in MODEL_DOWNLOAD_TASKS.items():
                    if existing.get("repo_id") == repo_id and existing.get("worker_active"):
                        return {"task_id": existing_id, "status": existing.get("status", "downloading"), "model_name": existing.get("model_name"), "already_running": True}
                MODEL_DOWNLOAD_TASKS[task_id] = task
            threading.Thread(
                target=_run_model_download,
                args=(task_id, model_id, minfo, cancel_event),
                kwargs={"repo_override": repo_id, "install_dir": install_dir},
                daemon=True,
            ).start()
            return {"task_id": task_id, "status": "downloading", "model_name": task["model_name"], "source": "model"}
        # Fall through: the directory exists, so treat it like an already-installed model.
        return {"status": "already_installed", "model_id": model_id, "model_name": minfo.get("label", model_id)}

    if minfo is None:
        raise HTTPException(404, f"Unknown model: {model_id}")
    repo_id = generator.model_download_repo(model_id, minfo)
    if hf_service._valid_repo_id(repo_id) is None or str(repo_id).startswith("local:"):
        raise HTTPException(400, f"{minfo.get('label', model_id)} has no downloadable Hugging Face repository")
    with generator._model_maintenance_lock:
        with _MODEL_DOWNLOAD_LOCK:
            for task_id, task in MODEL_DOWNLOAD_TASKS.items():
                if task.get("repo_id") == repo_id and task.get("worker_active"):
                    return {"task_id": task_id, "status": task.get("status", "downloading"), "model_name": task.get("model_name"), "already_running": True}
        if generator.is_model_cached(model_id):
            return {"status": "already_installed", "model_id": model_id, "model_name": minfo.get("label", model_id)}
        task_id = uuid.uuid4().hex[:12]
        cancel_event = threading.Event()
        install_dir = generator.ASSET_DIR / "models" / model_id
        task = {
            "id": task_id,
            "source": "model",
            "model_id": model_id,
            "repo_id": repo_id,
            "model_name": minfo.get("label", model_id),
            "engine": minfo.get("engine", "mflux"),
            "status": "downloading",
            "progress": 0.0,
            "downloaded_bytes": 0,
            "total_bytes": 0,
            "speed_mb_s": 0.0,
            "status_text": f"Preparing download of {minfo.get('label', model_id)}...",
            "started_at": time.time(),
            "_last_progress_at": time.monotonic(),
            "finished_at": None,
            "error": None,
            "result": None,
            "install_dir": str(install_dir),
            "worker_active": True,
            "cancel_event": cancel_event,
        }
        with _MODEL_DOWNLOAD_LOCK:
            for existing_id, existing in MODEL_DOWNLOAD_TASKS.items():
                if existing.get("repo_id") == repo_id and existing.get("worker_active"):
                    return {"task_id": existing_id, "status": existing.get("status", "downloading"), "model_name": existing.get("model_name"), "already_running": True}
            MODEL_DOWNLOAD_TASKS[task_id] = task
        threading.Thread(target=_run_model_download, args=(task_id, model_id, minfo, cancel_event), kwargs={"install_dir": install_dir}, daemon=True).start()
        return {"task_id": task_id, "status": "downloading", "model_name": task["model_name"], "source": "model"}



@router.post("/api/models/ideogram-4.6-magic-prompt/download")
def download_ideogram46_magic_prompt():
    """Explicit user-triggered download of the Ideogram 4.6 Magic Prompt Q4 VLM (~5.8 GB)."""
    base_info = generator.MODELS.get("ideogram-4.6-dev-fp8") or {}
    repo_id = str(base_info.get("repo") or "Ouinche/Ideogram-4.6-dev-MLX-4bit")
    mp_subdir = str(base_info.get("magic_prompt_subdir") or "magic-prompt")
    mp_sibling = str(base_info.get("magic_prompt_sibling") or "ideogram-4.6-magic-prompt-q4")
    install_dir = (generator.ASSET_DIR / "models" / mp_sibling).resolve()
    try:
        model_root = generator.resolve_local_model_path("ideogram-4.6-dev-fp8")
        if model_root:
            from ideogram46_magic_prompt import converted_model_path
            candidate = converted_model_path(model_root)
            models_root = (generator.ASSET_DIR / "models").resolve()
            candidate.resolve().relative_to(models_root)
            install_dir = candidate.resolve()
    except Exception:
        pass
    if install_dir.is_dir() and any(install_dir.glob("*.safetensors")):
        return {"status": "already_installed", "model_id": mp_sibling, "model_name": "Ideogram 4.6 Magic Prompt Q4"}
    mp_minfo = {
        "id": mp_sibling,
        "label": "Ideogram 4.6 Magic Prompt Q4",
        "engine": "mflux",
        "repo": repo_id,
        "repo_revision": base_info.get("repo_revision"),
        "repo_subdir": mp_subdir,
    }
    task_id = uuid.uuid4().hex[:12]
    cancel_event = threading.Event()
    task = {
        "id": task_id,
        "source": "model",
        "model_id": mp_sibling,
        "repo_id": f"{repo_id}:{mp_subdir}",
        "model_name": mp_minfo["label"],
        "engine": "mflux",
        "status": "downloading",
        "progress": 0.0,
        "downloaded_bytes": 0,
        "total_bytes": 0,
        "speed_mb_s": 0.0,
        "status_text": "Preparing download of Ideogram 4.6 Magic Prompt Q4...",
        "started_at": time.time(),
        "_last_progress_at": time.monotonic(),
        "finished_at": None,
        "error": None,
        "result": None,
        "install_dir": str(install_dir),
        "worker_active": True,
        "cancel_event": cancel_event,
    }
    with _MODEL_DOWNLOAD_LOCK:
        for existing_id, existing in MODEL_DOWNLOAD_TASKS.items():
            if existing.get("model_id") == mp_sibling and existing.get("worker_active"):
                return {
                    "task_id": existing_id,
                    "status": existing.get("status", "downloading"),
                    "model_name": existing.get("model_name"),
                    "already_running": True,
                }
        MODEL_DOWNLOAD_TASKS[task_id] = task
    threading.Thread(
        target=_run_model_download,
        args=(task_id, mp_sibling, mp_minfo, cancel_event),
        kwargs={"repo_override": repo_id, "install_dir": install_dir},
        daemon=True,
    ).start()
    return {"task_id": task_id, "status": "downloading", "model_name": task["model_name"], "source": "model"}


class CivitaiModelDownloadRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    model_id: int = Field(ge=1)
    model_version_id: int = Field(ge=1)
    name: str | None = Field(default=None, max_length=120)
    token: str | None = Field(default=None, max_length=8192)
    # Task 5: unlisted-model declaration. This route serves versions no
    # registry entry claims, so family is always required here (value
    # verified by the worker tail, not the route).
    family: str | None = Field(default=None, max_length=20)
    variant: str | None = Field(default=None, max_length=20)
    license_accepted: bool = Field(default=False)


def _run_civitai_model_download(task_id: str, version_id: int, name: str, token: str | None,
                                cancel_event: threading.Event):
    """Stream a Civitai model file into ASSET_DIR/models/<name>/.

    Civitai's /api/download/models/{versionId} answers with a 302 to a pre-signed URL on
    third-party storage. civitai_service.open_public_https_stream already follows that
    redirect, re-validates the host as public on every hop, and -- importantly -- strips
    the Authorization header once the redirect leaves civitai.com, so the token is never
    handed to the storage provider.
    """
    target_dir = generator.ASSET_DIR / "models" / name
    try:
        _check_cancelled(cancel_event)
        auth = civitai_service._valid_token(token) or civitai_service.get_civitai_api_key()
        headers = {"Authorization": f"Bearer {auth}"} if auth else {}
        url = f"{civitai_browse.API_BASE.replace('/api/v1', '')}/api/download/models/{version_id}?type=Model&format=SafeTensor"
        with _MODEL_DOWNLOAD_LOCK:
            task = MODEL_DOWNLOAD_TASKS.get(task_id)
            if task and task.get("status") == "downloading":
                task["status_text"] = f"Downloading {name} from Civitai..."
        deadline = time.monotonic() + civitai_service.download_deadline_seconds()
        response, final_url = civitai_service.open_public_https_stream(
            url, headers=headers, auth_hosts=civitai_service._CIVITAI_AUTH_HOSTS,
            cancel_event=cancel_event, deadline=deadline,
        )
        with response:
            disposition = response.headers.get("Content-Disposition") or ""
            filename = civitai_service._safe_filename(
                _content_disposition_filename(disposition),
                fallback=f"{name}.safetensors",
            )
            target_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
            destination = target_dir / filename
            expected = int(response.headers.get("Content-Length") or 0)
            with _MODEL_DOWNLOAD_LOCK:
                task = MODEL_DOWNLOAD_TASKS.get(task_id)
                if task and task.get("status") == "downloading" and expected:
                    task["total_bytes"] = expected
            written = 0
            started = time.monotonic()
            last = started
            # Atomic download: stream into a same-directory temp file opened ONCE
            # in "wb", validate it, then os.replace() onto the destination. The
            # old loop opened "ab" per chunk: a retry appended onto a cancelled
            # partial (corrupt safetensors kept as "installed"), and cancel or
            # error left the partial behind for the next attempt to append to.
            # Same-directory temp keeps the replace atomic (no cross-filesystem
            # EXDEV), "wb" truncates any temp a crashed run left behind, and
            # the ".part" suffix is what the existing orphan sweeps already
            # reclaim, so even a kill -9 cannot leave worse than that.
            tmp_destination = destination.with_name(destination.name + ".part")
            try:
                with tmp_destination.open("wb") as fh:
                    for chunk in response.iter_content(chunk_size=1 << 20):
                        if cancel_event.is_set():
                            raise civitai_service.DownloadCancelled("Download cancelled by user")
                        if time.monotonic() > deadline:
                            raise TimeoutError("Civitai checkpoint download timed out")
                        if not chunk:
                            continue
                        fh.write(chunk)
                        written += len(chunk)
                        now = time.monotonic()
                        if now - last >= 0.4:
                            with _MODEL_DOWNLOAD_LOCK:
                                task = MODEL_DOWNLOAD_TASKS.get(task_id)
                                if task and task.get("status") == "downloading":
                                    task["downloaded_bytes"] = min(written, expected) if expected else written
                                    task["progress"] = min(0.99, task["downloaded_bytes"] / expected) if expected else 0.5
                                    task["speed_mb_s"] = (task["downloaded_bytes"] / (1 << 20)) / max(now - started, 1e-6)
                            last = now
                if not civitai_service.is_valid_safetensors(tmp_destination):
                    raise ValueError("downloaded file is not a valid safetensors checkpoint")
                os.replace(tmp_destination, destination)
            finally:
                tmp_destination.unlink(missing_ok=True)
        # Task 5 tail: same verify+register as the HF path (same function,
        # not a copy). No declaration: old behavior exactly. A refusal fails
        # the task with the reason instead of finishing.
        with _MODEL_DOWNLOAD_LOCK:
            _tail_task = MODEL_DOWNLOAD_TASKS.get(task_id)
            _tail_declaration = dict(_tail_task.get("declaration")) if _tail_task and _tail_task.get("declaration") is not None else None

        # If the model is SDXL and currently a single-file checkpoint, convert it to
        # the diffusers layout before registering so the engine can load it.
        if _tail_declaration and _tail_declaration.get("family") == "sdxl":
            if not (target_dir / "model_index.json").is_file() and any(target_dir.glob("*.safetensors")):
                # native converter handles common layouts without torch; errors surface below
                with _MODEL_DOWNLOAD_LOCK:
                    task = MODEL_DOWNLOAD_TASKS.get(task_id)
                    if task and task.get("status") == "downloading":
                        task["status_text"] = f"Converting {name} to diffusers layout..."
                        task["progress"] = 0.0

                def _on_convert_progress(fraction: float, stage: str) -> None:
                    with _MODEL_DOWNLOAD_LOCK:
                        t = MODEL_DOWNLOAD_TASKS.get(task_id)
                        if t and t.get("status") == "downloading":
                            t["progress"] = max(0.0, min(0.99, fraction))
                            t["status_text"] = f"Converting {name}: {stage or 'working'}"

                source_ckpt = destination if destination.is_file() else next(target_dir.glob("*.safetensors"))
                sdxl_convert.convert(source_ckpt, target_dir, cancel_event=cancel_event, on_progress=_on_convert_progress, purge_source=True)

        if _tail_declaration is not None:
            _tail_declaration["local_path"] = str(target_dir)
            import custom_models
            _tail_ok, _tail_reason, _tail_entry = custom_models.verify_and_register(_tail_declaration)
            if not _tail_ok:
                _fail_model_task(task_id, _tail_reason or "onboard verification failed")
                return
        if target_dir is not None and generator.is_qwen_flux_tokenizer_model(name, {}, ""):
            generator._ensure_flux_tokenizer_available(target_dir, allow_downloads=True, model_id=name)
        _finish_model_task(task_id, f"{name} installed successfully!")
    except civitai_service.DownloadCancelled:
        _fail_model_task(task_id, "Download cancelled by user")
    except Exception as exc:
        _fail_model_task(task_id, exc)



class ConversionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    install_name: str = Field(min_length=1, max_length=120)
    custom_id: str | None = Field(default=None)
    label: str | None = Field(default=None)
    local_path: str | None = Field(default=None)
    register_on_finish: bool = Field(default=True)


def _run_sdxl_conversion(task_id: str, install_name: str, cancel_event: threading.Event,
                         custom_id: str | None = None, label: str | None = None,
                         local_path: str | None = None, register_on_finish: bool = True):
    """Convert a downloaded single-file checkpoint into a diffusers directory.

    Runs the real work in a subprocess (see sdxl_convert) so a hung or crashing
    conversion cannot take the backend down. On success the directory lands where the SDXL
    engine can find it, and only then is the task marked done -- a half-written diffusers
    folder would read as "installed" and then fail at generation time.
    """
    models_root = (generator.ASSET_DIR / "models").resolve()
    if local_path:
        root = Path(local_path).expanduser().resolve()
    else:
        root = generator.ASSET_DIR / "models" / install_name
    source = None
    if root.is_file() and root.suffix.lower() == ".safetensors":
        source = root
        root = root.parent
    elif root.is_dir():
        for candidate in sorted(root.glob("*.safetensors")):
            source = candidate
            break
    if source is None:
        _fail_model_task(task_id, f"no .safetensors checkpoint found in {install_name}")
        return

    def on_progress(fraction: float, stage: str) -> None:
        with _MODEL_DOWNLOAD_LOCK:
            task = MODEL_DOWNLOAD_TASKS.get(task_id)
            if task and task.get("status") == "downloading":
                task["progress"] = max(0.0, min(0.99, fraction))
                task["status_text"] = f"Converting {install_name}: {stage or 'working'}"

    try:
        _check_cancelled(cancel_event)
        sdxl_convert.convert(
            source,
            root,
            cancel_event=cancel_event,
            on_progress=on_progress,
            purge_source=root.is_relative_to(models_root),
        )
        if register_on_finish:
            import custom_models
            declaration = {
                "id": custom_id or custom_models._slugify_folder_name(root.name),
                "label": label or root.name,
                "family": "sdxl",
                "local_path": str(root),
                "source": "local",
            }
            reg_ok, reg_reason, _ = custom_models.verify_and_register(declaration)
            if not reg_ok and "already registered" not in (reg_reason or ""):
                _fail_model_task(task_id, reg_reason or "registration failed")
                return
        _finish_model_task(task_id, f"{install_name} converted and ready to use")
    except Exception as exc:
        _fail_model_task(task_id, exc)


@router.get("/api/sdxl/convert/available")
def sdxl_conversion_available():
    """Lets the UI disable the Convert action with a reason, instead of failing on click."""
    available = sdxl_convert.conversion_available()
    return {
        "available": available,
        "reason": None if available else sdxl_convert.missing_dependency_message(),
    }


@router.post("/api/sdxl/convert")
def start_sdxl_conversion(req: ConversionRequest):
    install_name = hf_browse.safe_install_name(req.install_name)
    if install_name != req.install_name.strip():
        raise HTTPException(400, "invalid install name")
    if req.local_path:
        root = Path(req.local_path).expanduser().resolve()
        # A request-supplied path must stay inside the user's home or a mounted
        # volume; otherwise this endpoint becomes an arbitrary-directory writer
        # (conversion drops model_index.json and component folders at root).
        if not (root.is_relative_to(Path.home()) or root.is_relative_to(Path("/Volumes"))):
            raise HTTPException(403, "local_path outside allowed roots")
        if root.is_file() and root.suffix.lower() == ".safetensors":
            root = root.parent
    else:
        root = _resolve_inside_models(install_name)
    if not root.is_dir():
        raise HTTPException(404, f"{install_name} is not in the model store")
    if (root / "model_index.json").is_file():
        if req.register_on_finish:
            import custom_models
            declaration = {
                "id": req.custom_id or custom_models._slugify_folder_name(root.name),
                "label": req.label or root.name,
                "family": "sdxl",
                "local_path": str(root),
                "source": "local",
            }
            custom_models.verify_and_register(declaration)
        return {"status": "already_converted", "install_name": install_name}
    if not sdxl_convert.conversion_available():
        raise HTTPException(503, sdxl_convert.missing_dependency_message())
    task_id = uuid.uuid4().hex[:12]
    cancel_event = threading.Event()
    task = {
        "id": task_id, "source": "convert", "model_id": f"convert-{install_name}",
        "repo_id": f"local/{install_name}", "model_name": install_name, "engine": "sdxl",
        "status": "downloading", "progress": 0.0, "downloaded_bytes": 0, "total_bytes": 0,
        "speed_mb_s": 0.0, "status_text": f"Preparing to convert {install_name}...",
        "started_at": time.time(), "finished_at": None, "error": None, "result": None,
        "install_dir": str(root), "worker_active": True, "cancel_event": cancel_event,
    }
    with _MODEL_DOWNLOAD_LOCK:
        MODEL_DOWNLOAD_TASKS[task_id] = task
    threading.Thread(
        target=_run_sdxl_conversion,
        args=(task_id, install_name, cancel_event),
        kwargs={
            "custom_id": req.custom_id,
            "label": req.label,
            "local_path": str(root),
            "register_on_finish": req.register_on_finish,
        },
        daemon=True,
    ).start()
    return {"task_id": task_id, "status": "downloading", "model_name": install_name, "source": "convert"}


@router.get("/api/civitai/models")
def search_civitai_models(
    query: str | None = None,
    types: str | None = None,
    sort: str = "Most Downloaded",
    limit: int = 40,
):
    source = sources.SOURCES["civitai"]()
    try:
        return source.search_raw(query=query, types=types, sort=sort, limit=limit)
    except RuntimeError as exc:
        raise HTTPException(502, str(exc))


@router.post("/api/civitai/models/download")
def download_civitai_model(req: CivitaiModelDownloadRequest):
    if not req.license_accepted:
        raise HTTPException(428, "license acceptance required before download")
    # Task 5: every call on this route is unlisted (no registry entry claims
    # a Civitai version), so the family declaration is always required; the
    # worker tail registers the download through verify_and_register.
    family = (req.family or "").strip()
    if not family:
        raise HTTPException(400, f"family is required for Civitai versions outside the model registry (one of {custom_models._FAMILIES_HELP})")
    refusal = _unlisted_enum_refusal(family, req.variant)
    if refusal is not None:
        raise HTTPException(400, refusal)
    name = hf_browse.safe_install_name(req.name or f"civitai-{req.model_id}")
    # Same dots hole as the HF path (safe_install_name permits "..", which
    # resolves to ASSET_DIR itself): contain against models/, not the tree.
    install_dir = _resolve_inside_models(name)
    repo_id = f"civitai/{req.model_id}/{req.model_version_id}"
    declaration = {
        "id": None,
        "label": (req.name or "").strip() or None,
        "family": family,
        "variant": req.variant,
        "source": "civitai",
        "civitai_ids": [req.model_version_id],
        "civitai_model_id": req.model_id,
        "civitai_version_id": req.model_version_id,
    }
    with _MODEL_DOWNLOAD_LOCK:
        for task_id, task in MODEL_DOWNLOAD_TASKS.items():
            if task.get("repo_id") == repo_id and task.get("worker_active"):
                return {"task_id": task_id, "status": task.get("status", "downloading"),
                        "model_name": task.get("model_name"), "already_running": True}
    task_id = uuid.uuid4().hex[:12]
    cancel_event = threading.Event()
    task = {
        "id": task_id, "source": "civitai", "model_id": f"civitai-{req.model_version_id}",
        "repo_id": repo_id, "model_name": name,
        "engine": custom_models._ENGINE_BY_FAMILY.get(family, "mflux"),
        "status": "downloading", "progress": 0.0, "downloaded_bytes": 0,
        "total_bytes": 0, "speed_mb_s": 0.0,
        "status_text": f"Preparing Civitai download of {name}...",
        "started_at": time.time(), "finished_at": None, "error": None, "result": None,
        "install_dir": str(install_dir), "worker_active": True, "cancel_event": cancel_event,
        "declaration": declaration,
    }
    with _MODEL_DOWNLOAD_LOCK:
        MODEL_DOWNLOAD_TASKS[task_id] = task
    threading.Thread(target=_run_civitai_model_download,
                     args=(task_id, req.model_version_id, name, req.token, cancel_event), daemon=True).start()
    return {"task_id": task_id, "status": "downloading", "model_name": name, "source": "civitai"}


@router.get("/api/civitai/models/version/{version_id}/prefill")
def civitai_version_prefill(version_id: int):
    """Suggest (never decide) the onboard family for a Civitai version.

    Returns {suggested_family, model_name, version_name, model_id}. The UI pre-selects
    the suggestion and the user can override it; declare+verify still
    decides. An unsupported architecture suggests None; a missing version
    is 404.
    """
    info = civitai_service.fetch_by_version_id(version_id)
    if not info:
        raise HTTPException(404, f"Civitai model version {version_id} not found")
    try:
        return civitai_service.prefill_for_version(info)
    except ValueError as e:
        raise HTTPException(400, str(e))


@router.get("/api/hf/models")
def search_hf_models(
    search: str | None = None,
    author: str | None = None,
    architecture: str | None = None,
    quantization: str | None = None,
    kind: str | None = None,
    limit: int = 40,
    sort: str = "downloads",
    all_kinds: bool = False,
):
    """Search one Hugging Face org for downloadable models.

    Architecture and quantisation filters are applied by `hf_browse`, not here, because
    both only exist as substrings of the repo id -- there is no structured field for
    either anywhere in the HF API or in this app's model registry.

    The route owns nothing source-specific: it resolves "huggingface" from the source
    registry and forwards. Which module answers a Hugging Face query is not this file's
    business, and pinning it here is what made the previous split worthwhile.
    """
    source = sources.SOURCES["huggingface"]()
    try:
        return source.search_raw(
            search=search,
            author=author,
            architecture=architecture,
            quantization=quantization,
            kind=kind,
            limit=limit,
            sort=sort,
            models_only=not all_kinds,
        )
    except RuntimeError as exc:
        raise HTTPException(502, str(exc))


class ModelRegistrationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    repo_id: str = Field(min_length=1, max_length=200)
    model_id: str = Field(min_length=1, max_length=120)


def _known_model_dirs() -> set[str]:
    """Directory names in the model store that belong to a registry model.

    Comparing directory names against generator.MODELS *keys* is wrong: the keys are model
    ids ("krea2-turbo", "juggernaut-xl-lightning" is an id too) while the directories are
    bundles ("krea2-turbo-q4") or model_dir basenames. Getting this wrong made the
    detection route report juggernaut-xl-lightning as an unknown leftover with "no engine
    can run this architecture", for a model the app can obviously run.
    """
    names: set[str] = set()
    for model_id, minfo in generator.MODELS.items():
        model_dir = minfo.get("model_dir")
        if model_dir:
            names.add(Path(str(model_dir)).name)
        repo = str(minfo.get("repo") or "")
        if repo.startswith("local:"):
            names.add(repo.split(":", 1)[1].strip("/"))
        try:
            if generator.model_download_repo(model_id, minfo) is None:
                label = str(minfo.get("label") or "")
                if label:
                    names.add(label.replace(" ", "").lower())
        except Exception:
            continue
    return names


def _resolve_inside_models(name: str) -> Path:
    """Resolve ASSET_DIR/models/<name> and prove it really is inside models/.

    Containment must be checked against models/, NOT against ASSET_DIR. safe_install_name
    permits dots, so ".." passes untouched; ASSET_DIR/models/.. resolves to ASSET_DIR,
    which is trivially "inside" ASSET_DIR. On the delete route that let a single
    `DELETE /api/hf/models/..` rmtree the entire asset directory -- every model, the
    LoRA store and hf_token.txt -- failing only on the final rmdir, i.e. a 500 returned
    after the damage. Requiring a non-empty relative path also rejects ".".

    Shared by the delete and register routes so the two cannot drift apart again.
    """
    models_root = (generator.ASSET_DIR / "models").resolve()
    target = generator.ASSET_DIR / "models" / name
    try:
        inside = target.resolve().relative_to(models_root)
    except ValueError:
        raise HTTPException(400, "path must stay inside the asset directory")
    if not inside.parts:
        raise HTTPException(400, "path must stay inside the asset directory")
    return target


def _dir_size(directory: Path) -> int:
    total = 0
    for path in directory.rglob("*"):
        try:
            if path.is_file():
                total += path.stat().st_size
        except OSError:
            continue
    return total


def _model_dir_for_repo(repo_id: str) -> Path | None:
    """Locate an already-downloaded repo's directory, or None if it is not there."""
    try:
        target = _resolve_inside_models(hf_browse.safe_install_name(repo_id))
    except (ValueError, HTTPException):
        return None
    return target if target.is_dir() else None


# The SDXL layout check lives in backend/sdxl_layout.py, not here. It is needed in
# three places that cannot import each other cleanly: this router (download worker
# and adopt route) and generator.py, on the generation path -- and routers/downloads.py
# already imports generator, so importing it back would be a cycle. Re-exported so
# existing callers and tests keep working.
from sdxl_layout import (  # noqa: E402,F401
    SDXL_REQUIRED,
    SDXL_WEIGHT_DIR,
    is_sdxl_engine,
    sdxl_layout_report,
)
from fibo2_layout import (  # noqa: E402,F401
    is_fibo2_engine,
    fibo2_layout_report,
)


def _has_weights(directory: Path) -> bool:
    return any(
        p.suffix in (".safetensors", ".npz", ".gguf") or p.name.endswith(".index.json")
        for p in directory.rglob("*")
        if p.is_file()
    )


@router.post("/api/hf/models/register")
def register_downloaded_model(req: ModelRegistrationRequest):
    """Point an existing engine at a downloaded repo, so the download becomes selectable.

    Deliberately reuses the app's existing `model_paths` override instead of extending
    generator.MODELS. Every generator build already does `model_path=local_arg` where
    local_arg comes from that override, so binding a repo is a settings write -- no
    generation code changes, and unbinding restores the registry default for free.
    """
    import app_settings

    model_id = req.model_id.strip()
    if model_id not in generator.MODELS:
        raise HTTPException(404, f"Unknown engine: {model_id}")

    # Two kinds of source reach here: a Hugging Face repo id, and a LOCAL directory name --
    # which is what a converted Civitai checkpoint is. Demanding an "org/repo" id made the
    # converted model impossible to bind at all.
    raw = (req.repo_id or "").strip()
    repo_id = hf_service._valid_repo_id(raw)
    if repo_id is not None:
        expected = hf_browse.usable_as(repo_id, "diffusion")[0]
        if expected != model_id:
            raise HTTPException(400, f"{repo_id} is a {expected or 'non-runnable'} model, not {model_id}")
        directory = _model_dir_for_repo(repo_id)
    else:
        name = hf_browse.safe_install_name(raw)
        if name != raw:
            raise HTTPException(400, "invalid local model name")
        # Same containment as the delete route: ".." would otherwise resolve to
        # ASSET_DIR itself and bind an override to the whole asset directory.
        candidate = _resolve_inside_models(name)
        directory = candidate if candidate.is_dir() else None

    if directory is None:
        raise HTTPException(404, f"{raw} is not in the model store")
    if not _has_weights(directory):
        raise HTTPException(400, f"{directory.name} contains no weights")

    # _has_weights searches recursively, so it is satisfied by a single-file
    # checkpoint -- which is how almost every SDXL checkpoint is published on
    # Hugging Face. An SDXL engine needs the diffusers folder layout, and finding
    # that out at generation time surfaced as a forty-line traceback in the UI
    # ending in "No .safetensors files in .../unet". Refuse here, and name the
    # missing part instead.
    if is_sdxl_engine(model_id):
        ok, reason = sdxl_layout_report(directory)
        if not ok:
            raise HTTPException(400, reason)
    elif is_fibo2_engine(model_id):
        ok, reason = fibo2_layout_report(directory)
        if not ok:
            raise HTTPException(400, reason)
    elif generator.is_qwen_flux_tokenizer_model(model_id):
        generator._ensure_flux_tokenizer_available(directory, allow_downloads=True, model_id=model_id, repo=repo_id)

    updated = app_settings.update_settings({"model_paths": {model_id: str(directory)}})
    generator.invalidate_model_caches(model_id)
    from routers.models import invalidate_models_cache

    invalidate_models_cache(model_id)
    paths = updated.get("model_paths") or {}
    return {
        "status": "registered",
        "model_id": model_id,
        "repo_id": repo_id or str(directory),
        "local_path": str(directory),
        "model_paths": paths,
    }


# Architecture key -> (frontend key, human label). Module level so the vocabulary can be
# tested against generator.detect_architecture; they drifted apart once already, which
# silently mislabelled every FLUX checkpoint as SDXL-derived.
ARCHITECTURE_LABELS = {
    "sdxl": ("sdxl", "SDXL"),
    "mflux": ("flux-2", "FLUX.2"),
    "flux1": ("flux-1", "FLUX.1"),
    "flux2": ("flux-2", "FLUX.2"),
    "flux3": ("flux-3", "FLUX.3"),
    "krea2": ("krea", "Krea"),
    "z-image": ("z-image", "Z-Image"),
    "qwen": ("qwen", "Qwen-Image"),
    "moss": ("moss", "MOSS"),
    "fibo2": ("fibo", "FIBO 2.0"),
    "dreamlite": ("dreamlite", "DreamLite"),
    "anima": ("anima", "Anima"),
    "ideogram": ("ideogram", "Ideogram 4"),
}


@router.delete("/api/hf/models/register/{model_id}")
def unregister_downloaded_model(model_id: str):
    """Drop the override so the engine falls back to its registry default."""
    import app_settings

    if generator.get_model_info(model_id) is None:
        raise HTTPException(404, f"Unknown engine: {model_id}")
    settings_now = app_settings.get_settings()
    paths = dict(settings_now.get("model_paths") or {})
    if model_id not in paths:
        return {"status": "not_registered", "model_id": model_id, "cleared": True}
    # An empty string is how app_settings deletes a model_paths entry, same as clearing a
    # model_defaults override. Passing the whole map minus the key does NOT delete it, which
    # is why unregistering used to report success while leaving the override in place and
    # silently hijacking that engine.
    updated = app_settings.update_settings({"model_paths": {model_id: ""}})
    generator.invalidate_model_caches(model_id)
    from routers.models import invalidate_models_cache

    invalidate_models_cache(model_id)
    remaining = updated.get("model_paths") or {}
    return {
        "status": "unregistered",
        "model_id": model_id,
        "model_paths": remaining,
        "cleared": model_id not in remaining,
    }


class DeleteDetectedRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    confirm: bool


@router.delete("/api/hf/models/{install_name}")
def delete_detected_model(install_name: str, req: DeleteDetectedRequest):
    """Delete a model downloaded via HF Browser or Civitai from ASSET_DIR/models/.

    Removes the directory and clears any model_paths override pointing to it.

    `confirm: true` is required. shutil.rmtree on a model store is unrecoverable --
    there is no trash, no undo, and no second copy -- and until this gate existed the
    only confirmation was a window.confirm in the UI, which any other caller (a
    script, curl, a future panel) skipped entirely. The 409 body names the directory
    and its size so a caller can see the blast radius before committing.
    """
    import app_settings

    safe_name = hf_browse.safe_install_name(install_name)
    if safe_name != install_name:
        raise HTTPException(400, "invalid model name")

    # Containment rationale lives in _resolve_inside_models. It matters here because
    # this route then rmtree's whatever it resolves to.
    target_dir = _resolve_inside_models(safe_name)

    if not target_dir.is_dir():
        raise HTTPException(404, f"{safe_name} not found in model store")

    # Measured before the confirmation gate so the 409 can report it, and reused
    # afterwards so the success response reports what was really removed.
    size_mb = _dir_size(target_dir) / (1024 * 1024)
    if req.confirm is not True:
        raise HTTPException(
            409,
            f"deleting {safe_name} would permanently remove {target_dir.resolve()} "
            f"({size_mb:.1f} MB) and cannot be undone. "
            f"Re-send with confirm: true to delete it.",
        )

    # The guarded uninstall path refuses while a job or fill is active. This
    # route is the HF-browser shortcut and used to skip that guard entirely.
    # Hold the maintenance lock through the delete, not just the checks.
    try:
        import fill

        if fill.active_fill_tokens():
            raise HTTPException(409, "a fill is active; wait for it to finish before deleting models")
    except HTTPException:
        raise
    except Exception:
        pass

    try:
        with generator._model_maintenance_lock:
            with state._JOBS_LOCK:
                active = [
                    job for job in state.JOBS.values()
                    if job.get("status") in ("generating", "queued")
                ]
                if active:
                    raise HTTPException(409, "a generation is active; wait for it to finish before deleting models")
            with state._MODEL_DOWNLOAD_LOCK:
                for task in state.MODEL_DOWNLOAD_TASKS.values():
                    if task.get("worker_active") and Path(str(task.get("install_dir") or "")).resolve().is_relative_to(target_dir.resolve()):
                        raise HTTPException(409, "this model is still downloading")

            settings_now = app_settings.get_settings()
            paths = dict(settings_now.get("model_paths") or {})
            cleared = False
            for model_id, path in list(paths.items()):
                if path and Path(path).resolve() == target_dir.resolve():
                    app_settings.update_settings({"model_paths": {model_id: ""}})
                    cleared = True

            shutil.rmtree(target_dir, ignore_errors=False)
            generator.invalidate_model_caches()
            from routers.models import invalidate_models_cache

            invalidate_models_cache()
    except OSError as e:
        raise HTTPException(500, f"failed to delete model directory: {e}")

    return {
        "status": "deleted",
        "install_name": safe_name,
        "cleared_overrides": cleared,
        "deleted_mb": round(size_mb, 1),
    }


class ConvertDetectedRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    install_name: str = Field(min_length=1, max_length=120)


@router.post("/api/hf/models/convert")
def convert_detected_model(req: ConvertDetectedRequest):
    """Convert a detected model's .bin files to .safetensors (SDXL only)."""
    import sdxl_convert

    safe_name = hf_browse.safe_install_name(req.install_name)
    if safe_name != req.install_name:
        raise HTTPException(400, "invalid model name")

    target_dir = _resolve_inside_models(safe_name)

    if not target_dir.is_dir():
        raise HTTPException(404, f"{safe_name} not found in model store")

    # Check if it needs conversion: must be a diffusers directory with .bin files
    has_bin = any(target_dir.rglob("*.bin"))
    if not has_bin:
        raise HTTPException(400, f"{safe_name} has no .bin files to convert")

    # Verify it's a diffusers layout (model_index.json + unet/)
    if not (target_dir / "model_index.json").is_file():
        raise HTTPException(400, f"{safe_name} is not a diffusers model directory")
    if not (target_dir / "unet").is_dir():
        raise HTTPException(400, f"{safe_name} has no unet/ directory")

    # Run conversion
    try:
        result = sdxl_convert.convert_bin_to_safetensors(target_dir)
    except Exception as e:
        raise HTTPException(500, f"Conversion failed: {e}")

    return {
        "status": "converted",
        "install_name": safe_name,
        "result": result,
    }


def _detected_model_rows(include_registered: bool = False) -> list[dict]:
    """Scan the model store and return one row per directory that holds weights.

    The body below is the original `list_detected_downloads` scan, moved here verbatim
    so `/api/models/inventory` can merge the same rows into one list. Two copies of
    this scan would drift, and the drift would surface as a model visible in one tab and
    missing from the other -- which is the bug the merged inventory exists to remove.
    """
    import app_settings

    root = generator.ASSET_DIR / "models"
    known = _known_model_dirs()
    paths = app_settings.get_settings().get("model_paths") or {}
    bound = {str(Path(v).name) for v in paths.values() if v}

    out = []
    if root.is_dir():
        for directory in sorted(p for p in root.iterdir() if p.is_dir()):
            if directory.name in bound or not _has_weights(directory):
                continue
            if directory.name in known and not include_registered:
                continue
            # Inspect actual checkpoint to determine architecture (fixes Civitai models)
            arch_key, arch_label = hf_browse.guess_architecture(directory.name)
            quant = hf_browse.guess_quantization(directory.name)
            kind = hf_browse.guess_kind(directory.name)
            
            # Try to determine true architecture:
            # 1. Check model_index.json for diffusers models (most reliable)
            # 2. Fall back to inspecting safetensors for single-file checkpoints
            # One authority, shared with the tests: read what the checkpoint declares.
            # The old inline copy lowercased _class_name and substring-matched "krea" or
            # "z-image", so it invented architectures for pipelines we do not have and
            # could not tell "unknown" from "flux".
            inspected_arch = generator.detect_architecture(directory)
            
            # Fall back to safetensors inspection for single-file checkpoints
            if not inspected_arch:
                for ckpt in directory.rglob("*.safetensors"):
                    base, _ = _inspect_safetensors(ckpt)
                    if base:
                        inspected_arch = base
                        break
            
            if inspected_arch and inspected_arch in ARCHITECTURE_LABELS:
                arch_key, arch_label = ARCHITECTURE_LABELS[inspected_arch]
                kind = "diffusion"  # Checkpoints are diffusion models
            
            # Pass inspected architecture as hint for executable rules matching
            arch_hint = arch_label if inspected_arch else None
            usable, reason = hf_browse.usable_as(directory.name, kind, arch_hint=arch_hint)
            out.append(
                {
                    "name": directory.name,
                    "path": str(directory),
                    "architecture": arch_key,
                    "architecture_label": arch_label,
                    "quantization": quant,
                    "kind": kind,
                    "bytes": _dir_size(directory),
                    "usable_as": usable,
                    "usable_as_label": reason,
                    "registered": directory.name in known,
                }
            )
    return out


@router.get("/api/hf/models/detected")
def list_detected_downloads(include_registered: bool = False):
    """Directories in the model store that the registry does not know about.

    Without this, a repo downloaded from the browser is invisible: it is in neither
    MODELS nor /api/models, so the Models tab would show nothing and the user would have
    no idea the weights are on disk.

    Registered models are excluded by default. They are in the store, but the registry
    already owns them, so listing them here as "detected" is noise -- and it was actively
    misleading, reporting juggernaut-xl-lightning as an unknown leftover when it is the
    SDXL engine the app has always run. Pass include_registered=true to see everything.

    The scan itself is `_detected_model_rows`, shared with `/api/models/inventory`.
    """
    return {"items": _detected_model_rows(include_registered),
            "asset_dir": str(generator.ASSET_DIR / "models")}


@router.get("/api/models/downloads")
def get_model_downloads():
    # Also the heartbeat for the stall watchdog: the download worker can be blocked
    # inside hf_hub_download indefinitely, so this poller is the only place that
    # still gets to run and notice.
    #
    # A failure here used to be swallowed, which defeats the entire mechanism: this
    # poll is the only thing that can expire a wedged download, so an exception meant
    # the task hung forever with no error and no timeout. The endpoint still returns the
    # task list -- degrading beats failing here -- but the failure is recorded on the
    # task and logged, rather than vanishing.
    try:
        _enforce_download_stall_watchdog()
    except Exception as exc:
        print(f"[downloads] stall watchdog failed: {type(exc).__name__}: {exc}", flush=True)
        with _MODEL_DOWNLOAD_LOCK:
            for task_id, task in MODEL_DOWNLOAD_TASKS.items():
                if task.get("worker_active"):
                    task["watchdog_error"] = f"{type(exc).__name__}: {exc}"
                    break
    hidden_keys = {"cancel_event", "worker_active", "_speed_t", "_speed_b", "_last_progress_at", "_stream_retry_attempt", "watchdog_error", "declaration"}
    with _MODEL_DOWNLOAD_LOCK:
        now = time.time()
        for task_id in [
            task_id
            for task_id, task in MODEL_DOWNLOAD_TASKS.items()
            if task.get("status") in ("done", "error", "cancelled") and not task.get("worker_active") and task.get("finished_at") and now - task["finished_at"] > 600
        ]:
            MODEL_DOWNLOAD_TASKS.pop(task_id, None)
        result = [{key: value for key, value in task.items() if key not in hidden_keys} for task in MODEL_DOWNLOAD_TASKS.values()]
    result.sort(key=lambda item: item.get("started_at", 0), reverse=True)
    return result


@router.delete("/api/models/downloads/{task_id}")
def cancel_model_download(task_id: str):
    with _MODEL_DOWNLOAD_LOCK:
        task = MODEL_DOWNLOAD_TASKS.get(task_id)
        if not task:
            raise HTTPException(404, "Download task not found")
        if task.get("status") == "downloading":
            cancel_event = task.get("cancel_event")
            if cancel_event:
                cancel_event.set()
            task["status"] = "cancelled"
            task["status_text"] = "Download cancelled by user"
            task["finished_at"] = time.time()
            task.pop("cancel_event", None)
        return {"status": "ok", "task_id": task_id}


class ModelRepairRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    mode: str = Field(default="partial", pattern="^(partial|full)$")
    license_accepted: bool = False


def _manifest_repair_items(
    manifest_entry: dict,
    main_files: dict,
    te_files: dict,
    te_repo: str | None,
    *,
    force: bool = False,
) -> list[dict]:
    main_rev = manifest_entry.get("revision")
    items = [
        {
            "path": rel,
            "size": int(m.get("size") or 0),
            "target": "main",
            "repo": m.get("repo") or manifest_entry["repo"],
            "revision": m.get("revision") or main_rev,
            "force": force,
        }
        for rel, m in main_files.items()
    ]
    if te_files and te_repo:
        items.extend(
            {
                "path": rel,
                "size": int(m.get("size") or 0),
                "target": "te",
                "repo": te_repo,
                "force": False if not force else True,
            }
            for rel, m in te_files.items()
        )
    return items


def _foreign_tokenizer_link_items(
    model_id: str, minfo: dict, manifest_entry: dict, main_dir: Path, items_to_fetch: list[dict]
) -> list[dict]:
    """Every manifest file of a tokenizer dir that repair will unlink (see _run_model_repair).

    Verification only queues the files that differ from the linked foreign tokenizer, so
    the matching ones would be lost with the link.
    """
    if generator.is_qwen_flux_tokenizer_model(model_id, minfo, minfo.get("repo")):
        return []
    import model_integrity

    queued = {str(i.get("path", "")) for i in items_to_fetch}
    main_files, _te = model_integrity._expected_files_for_model(model_id, manifest_entry, minfo)
    extra: dict = {}
    for tok_dir in ("tokenizer", "processor"):
        prefix = f"{tok_dir}/"
        if (main_dir / tok_dir).is_symlink() and any(p.startswith(prefix) for p in queued):
            extra.update({r: m for r, m in main_files.items() if r.startswith(prefix) and r not in queued})
    return _manifest_repair_items(manifest_entry, extra, {}, None, force=True) if extra else []


def _path_is_managed_model_dir(path: Path, model_id: str) -> bool:
    import app_settings

    try:
        resolved = path.expanduser().resolve()
        models_root = (Path(app_settings.ASSET_DIR) / "models").resolve()
        return resolved == (models_root / model_id)
    except OSError:
        return False


def _path_is_hf_cache_layout(path: Path) -> bool:
    """True for paths inside a Hugging Face hub cache.

    Cache snapshots are content-addressed shared storage: repairing in place would
    corrupt every other consumer of the snapshot, so those keep redirecting to the
    app-managed copy. A user-linked directory outside the cache is the user's own
    weights and must be repaired in place instead.
    """
    try:
        parts = path.expanduser().resolve().parts
    except OSError:
        parts = path.expanduser().parts
    return any(part.startswith("models--") for part in parts) or (
        "huggingface" in parts and "hub" in parts
    )


def _user_linked_model_dir(model_id: str) -> Path | None:
    """The install location of a model the user explicitly linked, or None.

    Two shapes: a ``settings.model_paths`` override pointing outside the HF cache,
    or ``models/<id>`` itself being a symlink to a user folder. Auto-detected foreign
    paths (HF cache snapshots, repo dev checkouts) are not user links.
    """
    import app_settings

    configured = app_settings.configured_model_local_path(model_id)
    if configured:
        candidate = Path(configured).expanduser()
        if not _path_is_hf_cache_layout(candidate):
            return candidate
    default_dir = Path(app_settings.ASSET_DIR) / "models" / model_id
    if default_dir.is_symlink():
        return default_dir
    return None


def _validate_linked_repair_target(path: Path, model_id: str) -> None:
    """Fail loudly when a linked model folder cannot be repaired in place.

    Silent redirection to the managed copy would replace the user's link with an
    app-owned duplicate, which is exactly the behavior repair must not have.
    """
    if not path.exists():
        raise HTTPException(
            409,
            f"Linked folder for {model_id} is missing: {path}. "
            "Use Download to fetch a managed copy or Unlink to detach it.",
        )
    if not path.is_dir():
        raise HTTPException(409, f"Linked path for {model_id} is not a directory: {path}")
    if not os.access(path, os.W_OK):
        raise HTTPException(
            409,
            f"Linked folder for {model_id} is not writable: {path}. "
            "Fix its permissions, or use Download/Unlink instead.",
        )


def _run_model_repair(
    task_id: str,
    model_id: str,
    mode: str,
    items_to_fetch: list[dict],
    main_dir: Path,
    te_dir: Path | None,
    cancel_event: threading.Event,
    clear_override: bool = False,
):
    import app_settings
    import model_integrity
    from huggingface_hub import hf_hub_download

    try:
        _check_cancelled(cancel_event)
        token = hf_service.get_hf_token()
        minfo = generator.MODELS[model_id]
        label = minfo.get("label", model_id)
        main_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        if te_dir is not None:
            te_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        # Legacy installs linked tokenizer/ to another model's Qwen tokenizer; downloading
        # through that link would overwrite the other model's files.
        if not generator.is_qwen_flux_tokenizer_model(model_id, minfo, minfo.get("repo")):
            for tok_dir in ("tokenizer", "processor"):
                link = main_dir / tok_dir
                if link.is_symlink() and any(str(i.get("path", "")).startswith(f"{tok_dir}/") for i in items_to_fetch):
                    link.unlink()

        need_bytes = sum(int(item.get("size") or 0) for item in items_to_fetch)
        if need_bytes > 0:
            try:
                stat = os.statvfs(main_dir)
                free_bytes = stat.f_bavail * stat.f_frsize
                required = int(need_bytes * 1.2)
                if free_bytes < required:
                    raise ValueError(
                        f"Insufficient disk space for repair: need ~{max(1, required >> 30)} GB free, "
                        f"have {free_bytes >> 30} GB free"
                    )
            except OSError:
                pass

        total_files = len(items_to_fetch)
        for idx, item in enumerate(items_to_fetch, start=1):
            _check_cancelled(cancel_event)
            rel_path = item["path"]
            repo_id = item["repo"]
            target_root = te_dir if item.get("target") == "te" and te_dir is not None else main_dir
            force = bool(item.get("force", False))
            revision = item.get("revision")
            with _MODEL_DOWNLOAD_LOCK:
                task = MODEL_DOWNLOAD_TASKS.get(task_id)
                if task and task.get("status") == "downloading":
                    task["status_text"] = f"Repairing {label}: {rel_path} ({idx}/{total_files})"
                    task["_last_progress_at"] = time.monotonic()
            dl_kwargs = {
                "repo_id": repo_id,
                "filename": rel_path,
                "token": token,
                "local_dir": str(target_root),
                "force_download": force,
                "resume_download": not force,
                "tqdm_class": _ModelDownloadTqdm(task_id, cancel_event),
            }
            if revision:
                dl_kwargs["revision"] = revision
            hf_hub_download(**dl_kwargs)

        _drop_orphan_partials(main_dir)
        if te_dir is not None:
            _drop_orphan_partials(te_dir)

        if is_sdxl_engine(model_id):
            ok, why = sdxl_layout_report(main_dir)
            if not ok and "holds .bin files" in why:
                import sdxl_convert

                sdxl_convert.convert_bin_to_safetensors(main_dir, cancel_event=cancel_event)
        elif (model_id == "krea2-turbo" or minfo.get("family") == "krea") and not generator.krea_text_encoder_is_quantized(main_dir):
            try:
                generator.ensure_krea_text_encoder_quantized(main_dir)
            except Exception as _k_exc:
                print(f"[downloads] WARN Krea 2 post-repair TE quantization failed: {_k_exc}", flush=True)

        if clear_override:
            app_settings.clear_model_local_path(model_id)
        generator.invalidate_model_caches(model_id)
        with _MODEL_DOWNLOAD_LOCK:
            task = MODEL_DOWNLOAD_TASKS.get(task_id)
            if task and task.get("status") == "downloading":
                task["status_text"] = f"Verifying {label}..."
                task["_last_progress_at"] = time.monotonic()
        integrity_res = model_integrity.verify_model(model_id, update_state=True)
        with _MODEL_DOWNLOAD_LOCK:
            task = MODEL_DOWNLOAD_TASKS.get(task_id)
            if task and task.get("status") == "downloading":
                task["status"] = "done"
                task["progress"] = 1.0
                task["status_text"] = f"{label} repaired"
                task["finished_at"] = time.time()
                task["result"] = {"model_id": model_id, "mode": mode, "integrity": integrity_res}
    except civitai_service.DownloadCancelled:
        _fail_model_task(task_id, "Download cancelled by user")
    except Exception as exc:
        _fail_model_task(task_id, f"Repair failed for {model_id}: {exc}")
    finally:
        with _MODEL_DOWNLOAD_LOCK:
            task = MODEL_DOWNLOAD_TASKS.get(task_id)
            if task:
                task["worker_active"] = False
                task.pop("cancel_event", None)


@router.post("/api/models/{model_id}/repair")
def repair_model(model_id: str, req: ModelRepairRequest):
    import app_settings
    import model_integrity

    model_id = model_id.strip()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", model_id):
        raise HTTPException(400, "invalid model id")
    minfo = generator.MODELS.get(model_id)
    if minfo is None:
        raise HTTPException(404, "Repair only supports built-in registry models")
    if not req.license_accepted:
        raise HTTPException(428, "license acceptance required before repair")
    manifests = model_integrity.load_manifests()
    manifest_entry = (manifests.get("models") or {}).get(model_id)
    default_main_dir = Path(app_settings.ASSET_DIR) / "models" / model_id
    mode = req.mode
    if not manifest_entry:
        candidate_repo = generator.model_download_repo(model_id, minfo)
        if hf_service._valid_repo_id(candidate_repo) is None or str(candidate_repo).startswith("local:"):
            raise HTTPException(404, f"No embedded manifest found for {model_id}")
        install_dir = default_main_dir
        allow_linked_dir = False
        configured_path = app_settings.configured_model_local_path(model_id)
        if configured_path:
            linked = Path(configured_path).expanduser()
            if not _path_is_hf_cache_layout(linked):
                _validate_linked_repair_target(linked, model_id)
                install_dir = linked
                allow_linked_dir = True
        elif default_main_dir.is_symlink():
            _validate_linked_repair_target(default_main_dir, model_id)
            install_dir = default_main_dir.resolve()
            allow_linked_dir = True

        with _MODEL_DOWNLOAD_LOCK:
            for tid, existing in MODEL_DOWNLOAD_TASKS.items():
                if existing.get("model_id") == model_id and existing.get("worker_active"):
                    return {
                        "task_id": tid,
                        "status": existing.get("status", "downloading"),
                        "model_name": existing.get("model_name"),
                        "already_running": True,
                    }
            task_id = uuid.uuid4().hex[:12]
            cancel_event = threading.Event()
            task = {
                "id": task_id,
                "source": "model",
                "model_id": model_id,
                "repo_id": candidate_repo,
                "model_name": minfo.get("label", model_id),
                "engine": minfo.get("engine", "mflux"),
                "status": "downloading",
                "progress": 0.0,
                "downloaded_bytes": 0,
                "total_bytes": 0,
                "speed_mb_s": 0.0,
                "status_text": f"Preparing incremental {mode} repair for {minfo.get('label', model_id)}...",
                "started_at": time.time(),
                "_last_progress_at": time.monotonic(),
                "finished_at": None,
                "error": None,
                "result": None,
                "install_dir": str(install_dir),
                "worker_active": True,
                "cancel_event": cancel_event,
            }
            MODEL_DOWNLOAD_TASKS[task_id] = task

        threading.Thread(
            target=_run_model_download,
            args=(task_id, model_id, minfo, cancel_event),
            kwargs={"install_dir": install_dir, "allow_linked_dir": allow_linked_dir},
            daemon=True,
        ).start()
        return {
            "task_id": task_id,
            "status": "downloading",
            "mode": mode,
            "total_bytes": 0,
            "model_name": minfo.get("label", model_id),
        }

    te_sibling = manifest_entry.get("te_mlx_sibling") or minfo.get("te_mlx_sibling")
    te_repo = manifest_entry.get("te_mlx_repo") or minfo.get("te_mlx_repo")
    clear_override = False
    main_rev = manifest_entry.get("revision")

    if mode == "full":
        main_dir = default_main_dir
        configured_full = app_settings.configured_model_local_path(model_id)
        if configured_full:
            linked = Path(configured_full).expanduser()
            if _path_is_hf_cache_layout(linked):
                # Content-addressed cache snapshots must never be mutated in place.
                clear_override = True
            else:
                # User-linked directory: re-download in place and keep the link.
                _validate_linked_repair_target(linked, model_id)
                main_dir = linked
        elif default_main_dir.is_symlink():
            # models/<id> symlinks to a user folder: writing through the link repairs
            # the linked target in place, so the link itself survives the repair.
            _validate_linked_repair_target(default_main_dir, model_id)
        te_dir = (main_dir.parent / te_sibling) if te_sibling else None
        main_files, te_files = model_integrity._expected_files_for_model(model_id, manifest_entry, minfo)
        # Re-fetch cleanly via force_download instead of deleting existing weights up front
        # so a cancelled or failed repair never leaves the user with an empty directory.
        items_to_fetch = _manifest_repair_items(manifest_entry, main_files, te_files, te_repo, force=True)
    else:
        integrity = model_integrity.verify_model(model_id, update_state=True)
        if integrity is None:
            configured_missing = app_settings.configured_model_local_path(model_id)
            if configured_missing and not _path_is_hf_cache_layout(Path(configured_missing)):
                _validate_linked_repair_target(Path(configured_missing).expanduser(), model_id)
            dangling = default_main_dir.is_symlink() and not default_main_dir.exists()
            if dangling:
                _validate_linked_repair_target(default_main_dir, model_id)
            main_dir = default_main_dir
            te_dir = (main_dir.parent / te_sibling) if te_sibling else None
            main_files, te_files = model_integrity._expected_files_for_model(model_id, manifest_entry, minfo)
            items_to_fetch = _manifest_repair_items(manifest_entry, main_files, te_files, te_repo, force=False)
        elif integrity.get("status") == "ok":
            return {"status": "already_ok", "model_id": model_id, "integrity": integrity}
        else:
            existing_dir = Path(integrity["local_path"])
            redirected_to_default = False
            linked_dir = _user_linked_model_dir(model_id)
            linked_matches = False
            if linked_dir is not None:
                try:
                    linked_resolved = linked_dir.expanduser().resolve()
                    existing_resolved = existing_dir.expanduser().resolve()
                    linked_matches = (
                        existing_resolved == linked_resolved
                        or existing_resolved.is_relative_to(linked_resolved)
                        or linked_resolved.is_relative_to(existing_resolved)
                    )
                except OSError:
                    linked_matches = True
            if linked_matches:
                # User-linked directory: repair in place in every non-ok state and keep
                # the link -- never replace it with an app-managed copy.
                _validate_linked_repair_target(existing_dir, model_id)
                main_dir = existing_dir
            elif integrity.get("status") == "legacy_incompatible" or not _path_is_managed_model_dir(existing_dir, model_id):
                # Never mutate an external user path or HF cache snapshot in place.
                main_dir = default_main_dir
                redirected_to_default = True
                if app_settings.configured_model_local_path(model_id):
                    clear_override = True
            else:
                main_dir = existing_dir
            te_dir = (main_dir.parent / te_sibling) if te_sibling else None
            if redirected_to_default:
                main_files, te_files = model_integrity._expected_files_for_model(model_id, manifest_entry, minfo)
                items_to_fetch = _manifest_repair_items(manifest_entry, main_files, te_files, te_repo, force=False)
            else:
                items_to_fetch = [
                    {
                        **item,
                        "force": False,
                        **({"revision": main_rev} if not item.get("revision") and item.get("target") != "te" and main_rev else {}),
                    }
                    for item in (integrity.get("missing_files") or [])
                    if item.get("path")
                ] + [
                    {
                        **item,
                        "force": True,
                        **({"revision": main_rev} if not item.get("revision") and item.get("target") != "te" and main_rev else {}),
                    }
                    for item in (integrity.get("mismatched_files") or [])
                    if item.get("path")
                ]
                if not items_to_fetch:
                    main_files, te_files = model_integrity._expected_files_for_model(model_id, manifest_entry, minfo)
                    items_to_fetch = _manifest_repair_items(manifest_entry, main_files, te_files, te_repo, force=True)
                items_to_fetch += _foreign_tokenizer_link_items(model_id, minfo, manifest_entry, main_dir, items_to_fetch)

    total_bytes = sum(int(item.get("size") or 0) for item in items_to_fetch)
    with _MODEL_DOWNLOAD_LOCK:
        for tid, existing in MODEL_DOWNLOAD_TASKS.items():
            if existing.get("model_id") == model_id and existing.get("worker_active"):
                return {
                    "task_id": tid,
                    "status": existing.get("status", "downloading"),
                    "model_name": existing.get("model_name"),
                    "already_running": True,
                }
        task_id = uuid.uuid4().hex[:12]
        cancel_event = threading.Event()
        task = {
            "id": task_id,
            "source": "model",
            "model_id": model_id,
            "repo_id": manifest_entry["repo"],
            "model_name": minfo.get("label", model_id),
            "engine": minfo.get("engine", "mflux"),
            "status": "downloading",
            "progress": 0.0,
            "downloaded_bytes": 0,
            "total_bytes": total_bytes,
            "speed_mb_s": 0.0,
            "status_text": f"Preparing {mode} repair for {minfo.get('label', model_id)}...",
            "started_at": time.time(),
            "_last_progress_at": time.monotonic(),
            "finished_at": None,
            "error": None,
            "result": None,
            "worker_active": True,
            "cancel_event": cancel_event,
        }
        MODEL_DOWNLOAD_TASKS[task_id] = task

    threading.Thread(
        target=_run_model_repair,
        args=(task_id, model_id, mode, items_to_fetch, main_dir, te_dir, cancel_event, clear_override),
        daemon=True,
    ).start()
    return {
        "task_id": task_id,
        "status": "downloading",
        "mode": mode,
        "total_bytes": total_bytes,
        "model_name": minfo.get("label", model_id),
    }
