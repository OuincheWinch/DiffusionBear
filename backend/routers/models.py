"""Model inventory, installation and onboarding.

Split out of routers/loras.py (C7): model listing, inventory, licence
refresh, uninstallation, local installation and the custom-model onboard
route lived there beside the LoRA registry, giving model management three
homes and no owner. LoRA endpoints stay in routers/loras.py; anything under
/api/models/* lives here.
"""
from pathlib import Path
import time
import json

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, ConfigDict, Field

import generator
import app_settings
import custom_models
import state
import hardware_limits
import model_integrity

router = APIRouter(tags=["models"])


def _has_incomplete_files(path: Path) -> bool:
    try:
        return any(
            candidate.name.endswith((".incomplete", ".part"))
            for candidate in path.rglob("*")
            if candidate.is_file()
        )
    except (OSError, ValueError):
        return True


def _complete_weight_directory(path: Path) -> bool:
    if not path.is_dir() or _has_incomplete_files(path):
        return False
    index_files = list(path.rglob("*.safetensors.index.json"))
    if index_files:
        from weight_layout import weight_index_satisfied

        return all(weight_index_satisfied(index_file) for index_file in index_files)
    return any(path.rglob("*.safetensors"))


def _complete_sdxl_directory(path: Path) -> bool:
    model_index = path / "model_index.json"
    if not model_index.is_file() or _has_incomplete_files(path):
        return False
    try:
        data = json.loads(model_index.read_text("utf-8"))
        components = [
            key
            for key, value in data.items()
            if isinstance(value, list)
            and len(value) >= 2
            and isinstance(value[0], str)
            and isinstance(value[1], str)
        ]
        if not components:
            return False
        for component in components:
            if not (path / component).is_dir():
                return False
        return _complete_weight_directory(path)
    except (OSError, UnicodeError, json.JSONDecodeError):
        return False


def _complete_hf_snapshot(repo: str) -> bool:
    snapshots = generator._hf_repo_cache_dir(repo) / "snapshots"
    if not snapshots.is_dir():
        return False
    try:
        candidates = sorted((path for path in snapshots.iterdir() if path.is_dir()), key=lambda path: path.stat().st_mtime, reverse=True)
    except OSError:
        return False
    for candidate in candidates:
        try:
            if _complete_weight_directory(candidate) and any(candidate.rglob("*.json")):
                return True
        except OSError:
            continue
    return False


_fully_cached_ttl_s = 5.0
_fully_cached_cache: dict = {}


def invalidate_models_cache(model_id: str | None = None) -> None:
    if model_id is None:
        _fully_cached_cache.clear()
        return
    for k in [k for k in _fully_cached_cache if k[0] == model_id]:
        _fully_cached_cache.pop(k, None)


def _model_is_fully_cached(model_id: str, minfo: dict | None = None, local_path: Path | None = None) -> bool:
    # /api/models calls this 9 times per request and the frontend calls that 3-6
    # times per page load, so a single failed directory walk was enough to make
    # the UI report an installed model as missing and offer a full re-download.
    # Short TTL keeps the answer stable across that burst.
    key = (model_id, str(local_path) if local_path else None)
    now = time.monotonic()
    cached = _fully_cached_cache.get(key)
    if cached is not None and now - cached[0] < _fully_cached_ttl_s:
        return cached[1]
    result = _model_is_fully_cached_uncached(model_id, minfo, local_path)
    _fully_cached_cache[key] = (now, result)
    return result


def _model_is_fully_cached_uncached(model_id: str, minfo: dict | None = None, local_path: Path | None = None) -> bool:
    minfo = minfo or generator.get_model_info(model_id)
    if not minfo:
        return False
    if model_id == "moebius-erase":
        from moebius_assets import complete
        local = local_path or generator.resolve_local_model_path(model_id)
        return local is not None and complete(local)
    local = local_path or generator.resolve_local_model_path(model_id)
    if local is None:
        # Custom entries own their directory via local_path, not via the
        # settings override resolve_local_model_path reads: without this a
        # verified local-source custom always reads as not-installed and the
        # listing strips the path the Generate button needs.
        entry_path = (minfo or {}).get("local_path")
        if entry_path:
            try:
                local = generator.resolve_local_model_path(model_id, entry_path)
            except (OSError, ValueError):
                local = None
    if local is not None:
        if minfo.get("engine") == "sdxl":
            return _complete_sdxl_directory(local)
        try:
            return not _has_incomplete_files(local) and any(local.rglob("*.safetensors"))
        except OSError:
            return False
    if minfo.get("engine") == "sdxl":
        model_dir = minfo.get("model_dir")
        return bool(model_dir and _complete_sdxl_directory(Path(model_dir)))
    if model_id == "krea2-turbo":
        path = generator.ASSET_DIR / "models" / "krea2-turbo-q4"
        try:
            return path.is_dir() and not _has_incomplete_files(path) and any(path.rglob("*.safetensors"))
        except OSError:
            return False
    # For other models (FLUX, etc.), check the model directory in ASSET_DIR/models first
    model_dir = generator.ASSET_DIR / "models" / model_id
    if model_dir.is_dir():
        try:
            return not _has_incomplete_files(model_dir) and any(model_dir.rglob("*.safetensors"))
        except OSError:
            return False
    # Fall back to HF cache check (current repo and legacy aliases)
    repo = generator.model_download_repo(model_id, minfo) or ""
    for check_repo in (repo, *generator.legacy_hf_repos_for_model(model_id)):
        if "/" in str(check_repo or "") and _complete_hf_snapshot(check_repo):
            return True
    return False


def _dir_has_safetensors(path_str: str | None) -> bool:
    if not path_str:
        return False
    try:
        p = Path(path_str).expanduser()
        return p.is_dir() and any(p.rglob("*.safetensors"))
    except OSError:
        return False


def _sort_models_for_picker(items: list[dict]) -> list[dict]:
    """Installed models first, then alphabetical by label.

    Sorted here rather than in each view because one list feeds the Generate
    dropdown, the Models tab and the defaults section, and sorting per view is
    how they drift apart.

    Installed before not-installed because the list is long and the model you
    can actually run is nearly always the one you want. Alphabetical within
    each group so the order does not jump around when a download starts.
    Adopted local models sort by their display name like any other, so a hand
    installed checkpoint appears in its natural place rather than at the end.
    """
    def key(entry: dict) -> tuple:
        label = str(entry.get("label") or entry.get("id") or "")
        return (0 if entry.get("installed") else 1, label.casefold(), label)

    return sorted(items, key=key)



@router.get(
    "/api/models",
    summary="List available models",
    description="Returns model IDs and metadata, including which models are installed.",
)
def list_models():
    items = []
    models = list(generator.MODELS.values())
    for entry in custom_models.read_custom_models():
        if entry.get("id") in generator.MODELS:
            continue
        minfo = generator.get_model_info(entry["id"])
        if minfo is not None:
            models.append(minfo)
    current_settings = app_settings.get_settings()
    for model in models:
        entry = app_settings.apply_model_defaults(model["id"], model, settings=current_settings)
        configured_path = app_settings.configured_model_local_path(model["id"], settings=current_settings)
        # A saved binding can outlive its weights (or a disconnected external disk).
        entry["local_path_configured"] = bool(configured_path)
        entry["configured_path_exists"] = bool(configured_path and Path(configured_path).is_dir())
        if configured_path and not entry["configured_path_exists"]:
            generator.invalidate_model_caches(model["id"])
        # User-declared samplers ride the model's own sampler list so the
        # generation page offers them without a separate picker; the engine
        # still validates and still owns the fallback.
        try:
            import samplers_store
            extra = samplers_store.custom_ids_for_engine(str(model.get("engine") or "").lower())
            if extra:
                entry["samplers"] = list(entry.get("samplers") or []) + [
                    sid for sid in extra if sid not in (entry.get("samplers") or [])
                ]
        except Exception:
            pass
        is_builtin = model["id"] in generator.MODELS
        local_resolved = generator.resolve_local_model_path(model["id"])
        integrity = model_integrity.get_cached_model_integrity(model["id"]) if is_builtin else None
        if integrity and not model_integrity.cached_integrity_applies(model["id"], integrity):
            integrity = None
        installed = _model_is_fully_cached_uncached(model["id"], model, local_resolved)
        integrity_status = integrity.get("status") if integrity else None
        repair_required = bool(
            integrity_status and integrity_status not in ("ok", "legacy_incompatible")
        )
        if (
            model["id"] != "moebius-erase"
            and integrity_status
            and integrity_status != "ok"
            and not installed
        ):
            # Legacy or repair-needed installs still present on disk remain runnable.
            local_path = Path(str(integrity.get("local_path") or ""))
            installed = _dir_has_safetensors(local_path)
        entry["installed"] = installed
        if not installed:
            entry.pop("local_path", None)
        entry["download_repo"] = generator.model_download_repo(model["id"], model)
        entry["raw_max_reference_images"] = int(model.get("max_reference_images") or 1)
        entry["max_reference_images"] = generator.effective_max_reference_images(entry)
        entry["supports_painted_mask"] = generator.supports_painted_mask(entry)
        if model["id"] == "krea2-turbo":
            entry["krea_needs_upgrade"] = bool(
                local_resolved is not None
                and not generator.krea_text_encoder_is_quantized(local_resolved)
            )
            entry["krea_prequantized"] = bool(
                local_resolved is not None
                and generator.krea_text_encoder_is_quantized(local_resolved)
            )
        size_gb = model.get("size_gb")
        if model["id"] == "ideogram-4.6-dev-fp8":
            magic_prompt_sibling = str(model.get("magic_prompt_sibling") or "")
            sibling_size_gb = float(model.get("magic_prompt_sibling_size_gb") or 0)
            sibling_path = generator.ASSET_DIR / "models" / magic_prompt_sibling
            if magic_prompt_sibling and sibling_size_gb > 0 and not sibling_path.is_dir():
                model_size_gb = float(size_gb or 0)
                size_gb = round(model_size_gb + sibling_size_gb, 1)
                entry["download_size_breakdown"] = {
                    "model": model_size_gb,
                    "magicPrompt": sibling_size_gb,
                }
        if model["id"] == "kromoss" and not installed and isinstance(size_gb, (int, float)):
            import moss_paths
            models_dir = generator.ASSET_DIR / "models"
            te_dir = models_dir / str(model.get("te_mlx_sibling") or moss_paths.TE_DIRNAME)
            remaining = float(size_gb)
            if moss_paths.has_complete_moss_te(te_dir):
                remaining -= 10.0
            if moss_paths.find_shared_moss_vae_dir(exclude_dir=models_dir / "kromoss", models_dir=models_dir) is not None:
                remaining -= 0.25
            if moss_paths.find_shared_moss_tokenizer_dir(
                exclude_dir=models_dir / "kromoss", models_dir=models_dir, include_repo_data=False
            ) is not None:
                remaining -= 0.02
            size_gb = round(max(4.0, remaining), 1)
        entry["size_gb"] = size_gb
        entry["disk_usage_bytes"] = generator.model_disk_usage(model["id"], model, local_path=local_resolved)
        hardware_max_pixels = generator.safe_max_pixels_for_model(entry)
        entry["safe_max_pixels"] = hardware_max_pixels
        entry["max_pixels"] = min(
            int(entry.get("max_pixels") or hardware_max_pixels), hardware_max_pixels
        )
        if entry.get("presets"):
            entry["presets"] = [
                preset for preset in entry["presets"]
                if not preset.get("width") or not preset.get("height")
                or int(preset["width"]) * int(preset["height"]) <= entry["max_pixels"]
            ]
        if entry.get("is_distilled"):
            # Unchanged contract: this is the distilled/trained cap, not the
            # hardware ceiling.
            entry["max_steps"] = entry.get("max_steps") or generator._DISTILLED_MAX_STEPS
        policy = hardware_limits.step_policy(
            entry,
            pixels=int(entry.get("default_width") or 512)
            * int(entry.get("default_height") or 768),
        )
        entry["steps_policy"] = policy.to_dict()
        entry["extended_max_steps"] = policy.hard_max_steps
        entry["extended_steps_allowed"] = policy.hard_max_steps > policy.safe_max_steps
        entry["max_step_seconds"] = policy.max_generation_seconds
        entry["is_builtin"] = is_builtin
        storage = generator.classify_model_storage(model["id"], model, settings=current_settings)
        entry["remove_action"] = storage["remove_action"]
        entry["is_symlink"] = storage["is_symlink"]
        entry["is_external_path"] = storage["is_external"]
        if integrity:
            entry["integrity_status"] = integrity_status
            entry["repair_bytes"] = integrity.get("repair_bytes", 0)
            entry["valid_bytes"] = integrity.get("valid_bytes", 0)
            entry["missing_count"] = integrity.get("missing_count", 0)
            entry["mismatched_count"] = integrity.get("mismatched_count", 0)
            entry["repair_required"] = repair_required
            entry["repair_code"] = (
                "model_integrity_repair_required"
                if entry["repair_required"]
                else None
            )
        entry["readiness"] = (
            "repair_required"
            if entry.get("repair_required")
            else "ready"
            if installed
            else "not_installed"
        )
        items.append(entry)
    return _sort_models_for_picker(items)


class IntegrityVerifyRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    model_id: str | None = Field(default=None, max_length=200)


@router.get("/api/models/integrity")
def get_models_integrity():
    return model_integrity.get_integrity_snapshot()


@router.post("/api/models/integrity/verify")
def trigger_models_integrity_verify(req: IntegrityVerifyRequest | None = None):
    target = req.model_id.strip() if req and req.model_id else None
    if target is not None and target not in generator.MODELS:
        raise HTTPException(400, f"Integrity verification only applies to built-in registry models, not {target!r}")
    started = model_integrity.start_verification(target_model_id=target, mark_version_done=(target is None))
    return {"started": started, "snapshot": model_integrity.get_integrity_snapshot()}


@router.get("/api/models/inventory")
def list_model_inventory(include_registered: bool = False):
    """One list of every model the app can see, each entry marked by origin.

    The Models tab used to render the built-in registry and the on-disk detection
    list as two unrelated things, so a repo downloaded from the browser was invisible
    beside a built-in model -- it was in neither list by id. This merges them and tags
    each entry `origin: registry | detected`, so the frontend can label them without
    comparing ids itself.

    `include_registered` is the same escape hatch `/api/hf/models/detected` has: by
    default a directory the registry already owns is not repeated as a leftover, which
    is what made juggernaut-xl-lightning look like an unknown stray.
    """
    from routers.downloads import _detected_model_rows

    items = []
    seen = set()

    cached = app_settings.get_setting("model_licenses") or {}
    for model in generator.MODELS.values():
        entry = app_settings.apply_model_defaults(model["id"], model)
        entry["origin"] = "registry"
        entry["name"] = model["id"]
        # The licence is a CACHE of what Hugging Face last told us, not a record of
        # fact. Absent until the user refreshes it -- the column is not guessed at.
        entry["license"] = cached.get(model["id"])
        items.append(entry)
        seen.add(model["id"])

    for row in _detected_model_rows(include_registered=include_registered):
        name = row["name"]
        # Whether a row belongs to the registry is a property the scan already computed
        # and reported as `registered`.
        #
        # This used to build `known` from `_detected_model_rows(include_registered=True)`
        # and ask whether each row of the False list was in it. Those two are in a subset
        # relation -- one `continue` is the only difference -- so every row matched and
        # every row was dropped, and the endpoint returned zero detected entries by
        # default. The invisibility it exists to remove was still there.
        if not include_registered and row.get("registered"):
            # Already listed above under its model id; repeating it under a directory
            # name is how one model came to appear twice in the same list.
            continue
        if name in seen:
            continue
        row["origin"] = "detected"
        row.setdefault("license", None)
        items.append(row)
        seen.add(name)

    return {"items": items}


@router.post("/api/models/refresh-licenses")
def refresh_model_licenses():
    """Fetch licence blocks for the registry models.

    Separate from `POST /api/loras/refresh-licenses` on purpose: LoRAs come from
    Civitai and key on `civitai_model_id`, models come from Hugging Face and key on a
    repo id. The button on this table used to call the LoRA one, so it refreshed a
    different registry, found nothing to change, and appeared to do nothing here.
    """
    return state.refresh_model_licenses()


@router.delete("/api/models/{model_id}")
def remove_model(model_id: str, force: bool = False):
    if model_id not in generator.MODELS:
        raise HTTPException(404, "unknown model")
    ok, reason = generator.uninstall_model(model_id, force=force)
    if not ok:
        raise HTTPException(409, reason or "model is in use")
    invalidate_models_cache(model_id)
    generator.invalidate_model_caches(model_id)
    model_integrity.clear_model_result(model_id)
    return {"status": "unlinked" if reason and "unlinked" in reason else "removed", "model_id": model_id}


@router.delete("/api/custom-models/{model_id}")
def unlink_custom_model(model_id: str):
    """Unregister a custom / sideloaded model from custom_models.json without touching disk."""
    with custom_models._custom_models_lock:
        entries = custom_models.read_custom_models()
        remaining = [e for e in entries if e.get("id") != model_id]
        if len(remaining) == len(entries):
            raise HTTPException(404, "unknown custom model")
        custom_models.write_custom_models(remaining)
    invalidate_models_cache(model_id)
    generator.invalidate_model_caches(model_id)
    return {"status": "unlinked", "model_id": model_id}


class LocalInstallRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    model_id: str = Field(min_length=1, max_length=120)
    path: str = Field(min_length=1, max_length=4096)


@router.get("/api/models/local-sources")
def list_local_sources(model_id: str | None = None):
    if model_id is not None and not generator.get_model_info(model_id):
        raise HTTPException(404, "unknown model")
    return {"sources": generator.list_local_model_sources(model_id)}


@router.post("/api/models/install-local")
def install_local_model(req: LocalInstallRequest):
    minfo = generator.get_model_info(req.model_id)
    if not minfo:
        raise HTTPException(404, "unknown model")
    try:
        expanded_path = Path(req.path).expanduser()
    except (OSError, RuntimeError) as e:
        raise HTTPException(400, "invalid model path") from e
    if "\x00" in req.path or not expanded_path.is_absolute():
        raise HTTPException(400, "model path must be absolute")
    ok, reason = generator.validate_local_model_dir(req.model_id, req.path)
    if not ok:
        raise HTTPException(400, reason or "invalid model directory")
    resolved = generator.resolve_local_model_path(req.model_id, req.path)
    if resolved is None or not resolved.is_dir():
        raise HTTPException(400, "path does not exist")
    if not _model_is_fully_cached(req.model_id, minfo, resolved):
        raise HTTPException(400, "model directory is incomplete")
    try:
        app_settings.update_settings({"model_paths": {req.model_id: str(resolved.resolve())}})
    except ValueError as e:
        raise HTTPException(400, str(e))
    invalidate_models_cache(req.model_id)
    generator.invalidate_model_caches(req.model_id)
    return {"status": "installed", "model_id": req.model_id, "local_path": str(resolved.resolve())}


class OnboardRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str | None = Field(default=None)
    label: str | None = Field(default=None)
    family: str = Field()
    variant: str | None = Field(default=None)
    local_path: str = Field()
    convert_if_single_file: bool = Field(default=False)
    is_distilled: bool | None = Field(default=None)


@router.post("/api/models/onboard")
def onboard_model(req: OnboardRequest):
    declaration = {
        "id": req.id,
        "label": req.label,
        "family": req.family,
        "variant": req.variant,
        "local_path": req.local_path,
        "source": "local",
    }
    if req.is_distilled is not None:
        declaration["is_distilled"] = req.is_distilled
    try:
        candidate_dir = Path(req.local_path).expanduser().resolve()
    except (OSError, RuntimeError) as e:
        raise HTTPException(400, "invalid model path") from e
    target_dir = candidate_dir.parent if candidate_dir.is_file() else candidate_dir
    is_single_sdxl = (
        candidate_dir.is_file() and candidate_dir.suffix.lower() == ".safetensors"
    ) or (
        candidate_dir.is_dir()
        and not (candidate_dir / "model_index.json").is_file()
        and any(candidate_dir.glob("*.safetensors"))
    )
    if req.family == "sdxl" and req.convert_if_single_file and is_single_sdxl:
        from routers.downloads import start_sdxl_conversion, ConversionRequest
        convert_res = start_sdxl_conversion(ConversionRequest(
            install_name=target_dir.name,
            custom_id=req.id,
            label=req.label,
            local_path=str(candidate_dir),
            register_on_finish=True,
        ))
        return {
            "status": "converting",
            "task_id": convert_res.get("task_id"),
            "install_name": target_dir.name,
        }
    ok, reason, entry = custom_models.verify_and_register(declaration)
    if not ok:
        raise HTTPException(400, reason or "invalid model directory")
    if isinstance(entry, dict) and entry.get("id"):
        invalidate_models_cache(entry["id"])
        generator.invalidate_model_caches(entry["id"])
    return entry
