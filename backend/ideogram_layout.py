"""Ideogram 4/4.x diffusers-layout validation.

The upstream release is a component layout, not an mflux pack:
transformer/, unconditional_transformer/, text_encoder/, tokenizer/ and vae/.
A scheduler/ directory exists in upstream diffusers exports, but mflux derives the
schedule in code and its Q4 saver does not write one, so it is optional here.
Validation stays filename/shape oriented because Ideogram 4.6 exact sizes are not
public yet.
"""
from __future__ import annotations

import json
from pathlib import Path

BASE_REQUIRED_DIRS = ("transformer", "text_encoder", "tokenizer", "vae")
OPTIONAL_DIRS = ("scheduler",)
# The large FP8 components and every mflux-save shard set carry an index. Requiring it
# here is what keeps a half-copied snapshot from looking like a valid checkpoint.
INDEXED_WEIGHT_DIRS = ("transformer", "unconditional_transformer", "text_encoder")


def _weights_present(d: Path) -> bool:
    try:
        return any(not f.name.startswith("._") for f in d.glob("*.safetensors")) or any(
            not f.name.startswith("._") for f in d.glob("*.safetensors.index.json")
        )
    except OSError:
        return False


def ideogram_layout_report(path: str | Path) -> tuple[bool, str | None, dict]:
    p = Path(path).expanduser()
    if not p.exists():
        return False, "path does not exist", {}
    if not p.is_dir():
        return False, "path is not a directory", {}
    model_index = {}
    try:
        model_index = json.loads((p / "model_index.json").read_text(encoding="utf-8")) if (p / "model_index.json").is_file() else {}
    except (OSError, ValueError):
        model_index = {}
    is_46 = "Ideogram46" in str(model_index.get("_class_name", ""))
    required = list(BASE_REQUIRED_DIRS)
    if not is_46:
        required.insert(1, "unconditional_transformer")
    missing = [name for name in required if not (p / name).is_dir()]
    if missing:
        return False, "missing Ideogram component dirs: " + ", ".join(missing), {}
    weight_dirs = ["transformer", "text_encoder", "vae"] if is_46 else ["transformer", "unconditional_transformer", "text_encoder", "vae"]
    for name in weight_dirs:
        component_dir = p / name
        if not _weights_present(component_dir):
            return False, f"{name}/ has no .safetensors weights in directory", {}
        index_files = sorted(
            f for f in component_dir.glob("*.safetensors.index.json") if not f.name.startswith("._")
        )
        if name in INDEXED_WEIGHT_DIRS and not index_files:
            return False, f"{name}/ has no .safetensors.index.json shard index", {}
        for index_file in index_files:
            try:
                weight_map = json.loads(index_file.read_text(encoding="utf-8")).get("weight_map")
            except (OSError, ValueError):
                return False, f"{index_file} is not readable JSON", {}
            if not isinstance(weight_map, dict) or not weight_map:
                return False, f"{index_file} has no valid weight_map", {}
            shard_names = {str(shard) for shard in weight_map.values() if isinstance(shard, str) and shard}
            missing_shards = sorted(shard for shard in shard_names if not (component_dir / shard).is_file())
            if missing_shards:
                return False, f"{name}/ is missing indexed shard(s): " + ", ".join(missing_shards[:3]), {}
    if not ((p / "tokenizer" / "tokenizer_config.json").is_file() or (p / "tokenizer" / "tokenizer.json").is_file()):
        return False, "tokenizer/ has no tokenizer_config.json or tokenizer.json", {}
    components = required + [name for name in OPTIONAL_DIRS if (p / name).is_dir()]
    meta = {"layout": "ideogram-diffusers", "components": components, "ideogram_version": "4.6" if is_46 else "4"}
    for rel in ("model_index.json", "transformer/config.json", "unconditional_transformer/config.json", "text_encoder/config.json"):
        fp = p / rel
        if fp.is_file():
            try:
                meta[rel] = json.loads(fp.read_text(encoding="utf-8"))
            except Exception:
                pass
    return True, None, meta
