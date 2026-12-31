"""Shared safetensors layout rules for validation and local-model resolution."""

import json
from pathlib import Path

_INDEX_SUFFIX = ".safetensors.index.json"
_INDEX_TRAILER = ".index.json"


def consolidated_weight_path(index_path: Path) -> Path | None:
    """Consolidated single-file sibling represented by ``index_path``."""
    name = index_path.name
    if not name.endswith(_INDEX_SUFFIX):
        return None
    return index_path.with_name(name[: -len(_INDEX_TRAILER)])


def read_weight_map(index_path: Path) -> dict:
    """Read a non-empty weight map, raising ValueError when unusable."""
    data = json.loads(index_path.read_text("utf-8"))
    weight_map = data.get("weight_map") if isinstance(data, dict) else None
    if not isinstance(weight_map, dict) or not weight_map:
        raise ValueError("weight index has no weight_map entries")
    if not all(isinstance(name, str) and name for name in weight_map.values()):
        raise ValueError("weight index names a non-string shard")
    return weight_map


def missing_index_shards(index_path: Path) -> list[str]:
    """Local shards named by an index but absent beside it.

    Names that are not plain filenames (absolute paths, ".." segments) count
    as missing: an index that escapes its component directory must never make
    an incomplete snapshot pass the completeness gates, and the is_file probe
    must never reach outside it (same rule as redundant_index_shard_paths).
    """
    weight_map = read_weight_map(index_path)
    missing = []
    for name in sorted(set(weight_map.values()), key=str):
        if not isinstance(name, str) or not name or Path(name).name != name:
            missing.append(str(name))
            continue
        if not (index_path.parent / name).is_file():
            missing.append(name)
    return missing


def weight_index_satisfied(index_path: Path) -> bool:
    """True when an index is complete or its consolidated sibling is usable.

    Some HF snapshots intentionally ship a consolidated ``model.safetensors``
    together with the upstream shard index while omitting the shards. The
    consolidated file contains the same tensors and is the loadable artifact;
    treating the absent shard names as fatal makes a valid snapshot look
    incomplete. Missing shards remain fatal when no consolidated sibling exists.
    """
    try:
        missing = missing_index_shards(index_path)
    except (OSError, UnicodeError, TypeError, ValueError, json.JSONDecodeError):
        return False
    if not missing:
        return True
    consolidated = consolidated_weight_path(index_path)
    # Only diffusers-style component directories can be loaded through their
    # consolidated sibling.  An mflux checkpoint root index is still consumed
    # by mflux WeightLoader itself, so a sibling single-file weight there does
    # not make absent indexed shards loadable.
    component_dirs = {"text_encoder", "text_encoder_2", "transformer", "unet", "vae"}
    return bool(
        index_path.parent.name in component_dirs
        and consolidated is not None
        and consolidated.is_file()
    )


def redundant_index_shard_paths(root: Path) -> set[str]:
    """Shard paths made redundant by a consolidated sibling, relative to ``root``.

    Only complete local filenames are considered; an index that escapes its
    component directory never suppresses validation.
    """
    redundant: set[str] = set()
    try:
        indexes = list(root.rglob(f"*{_INDEX_SUFFIX}"))
    except OSError:
        return redundant
    for index_path in indexes:
        consolidated = consolidated_weight_path(index_path)
        if consolidated is None or not consolidated.is_file():
            continue
        try:
            weight_map = read_weight_map(index_path)
        except (OSError, UnicodeError, TypeError, ValueError, json.JSONDecodeError):
            continue
        for name in set(weight_map.values()):
            if not isinstance(name, str) or not name or Path(name).name != name:
                continue
            try:
                redundant.add((index_path.parent / name).relative_to(root).as_posix())
            except ValueError:
                continue
    return redundant
