"""Is this LoRA built for the model you are about to generate with?

The failure this exists to prevent arrives at the END of a generation:

    44 of the 144 layers named by Logo.Redmond__Logo_Lora__FLUX.2.Klein... could not
    be applied (single_transformer_blocks.23.attn.to_out, ... and 39 more); each
    reason is printed above. The adapter and this model do not match.

That is a true statement, arrived at far too late, phrased in terms nobody can act on.
It also says "144" -- the total the adapter plus the model happened to add up to -- as
though that number meant something. It does not. What means something is WHICH layers
could not be applied, grouped by block family, said before the generation starts.

So this answers the same question the loader answers, earlier, and specifically.

HOW IT ANSWERS IT WITHOUT LOADING ANYTHING
------------------------------------------
mflux resolves an adapter by string-matching its keys against a per-model list of
patterns, each naming a module path in the transformer. Whether a target resolves
depends on two facts, both of which are readable without weights:

  1. which patterns the model's mapping class provides, and
  2. which module paths actually exist in the model.

Rather than restate either, this borrows mflux's own `_build_pattern_mappings` and
`_match_pattern`. A hand-rolled comparison is exactly the trap recorded in AGENTS.md --
a key checked against a vocabulary that can agree with itself while both are wrong.
Here the vocabulary is the same object the loader will use, so a verdict cannot drift
from the behaviour it predicts.

Module paths come from the weight index in the local Hugging Face cache, so no network
call is needed: a check that required the internet would be useless exactly when it
matters. The model's weights are never loaded, so this is cheap enough to run on every
LoRA toggle rather than at generation time.

Deliberately conservative: "unknown" is never reported as compatible. A model whose
weights are absent cannot be verified, and quietly passing it is how a mismatch
reaches the user as a ninety-second failure.
"""

from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable

import model_families

# Trailing tensor names in a quantised mflux weight index that are NOT module paths:
# a quantised Linear stores the weight plus its scales and biases beside it.
_TENSOR_SUFFIXES = ("weight", "scales", "biases", "bias", "scale")

_BLOCK_FAMILY = re.compile(r"(?:^|\.)([a-z_]+_blocks)(?:\.|$)")

def _load_flux2_mapping():
    from mflux.models.flux2.weights.flux2_lora_mapping import Flux2LoRAMapping
    return Flux2LoRAMapping


def _load_flux_mapping():
    from mflux.models.flux.weights.flux_lora_mapping import FluxLoRAMapping
    return FluxLoRAMapping


def _load_z_image_mapping():
    from mflux.models.z_image.weights.z_image_lora_mapping import ZImageLoRAMapping
    return ZImageLoRAMapping


def _load_ernie_mapping():
    from mflux.models.ernie_image.weights.ernie_lora_mapping import ErnieLoRAMapping
    return ErnieLoRAMapping


def _load_krea2_mapping():
    from mflux.models.krea2.weights.krea2_lora_mapping import Krea2LoRAMapping
    return Krea2LoRAMapping


def _load_anima_mapping():
    from mflux.models.anima.weights.anima_lora_mapping import AnimaLoRAMapping
    return AnimaLoRAMapping


def _load_ideogram_mapping():
    from mflux.models.ideogram4.weights.ideogram4_lora_mapping import Ideogram4LoRAMapping
    return Ideogram4LoRAMapping


def _load_qwen_mapping():
    from mflux.models.common.lora.mapping.lora_mapping import LoRAMapping, LoRATarget

    class Qwen21LoRAMapping(LoRAMapping):
        _UP_SUFFIXES = (
            "lora_B.weight",
            "lora_B.default.weight",
            "lora_up.weight",
            "lora_up.default.weight",
            "lora.up.weight",
            "lora.up.default.weight",
        )
        _DOWN_SUFFIXES = (
            "lora_A.weight",
            "lora_A.default.weight",
            "lora_down.weight",
            "lora_down.default.weight",
            "lora.down.weight",
            "lora.down.default.weight",
        )
        _PREFIXES = ("", "transformer.", "diffusion_model.", "base_model.model.")

        @classmethod
        def _target(cls, model_path: str, aliases: list[str] | None = None) -> LoRATarget:
            paths = [model_path, *(aliases or [])]
            flat_paths = [p.replace(".", "_") for p in paths]
            up_patterns = [
                f"{prefix}{p}.{suf}"
                for p in paths
                for prefix in cls._PREFIXES
                for suf in cls._UP_SUFFIXES
            ] + [
                f"lora_unet_{fp}.{suf}"
                for fp in flat_paths
                for suf in ("lora_up.weight", "lora_up.default.weight")
            ]
            down_patterns = [
                f"{prefix}{p}.{suf}"
                for p in paths
                for prefix in cls._PREFIXES
                for suf in cls._DOWN_SUFFIXES
            ] + [
                f"lora_unet_{fp}.{suf}"
                for fp in flat_paths
                for suf in ("lora_down.weight", "lora_down.default.weight")
            ]
            alpha_patterns = [
                f"{prefix}{p}.alpha"
                for p in paths
                for prefix in cls._PREFIXES
            ] + [f"lora_unet_{fp}.alpha" for fp in flat_paths]
            return LoRATarget(
                model_path=model_path,
                possible_up_patterns=up_patterns,
                possible_down_patterns=down_patterns,
                possible_alpha_patterns=alpha_patterns,
            )

        @classmethod
        def get_mapping(cls) -> list[LoRATarget]:
            b = "transformer_blocks.{block}"
            return [
                cls._target(f"{b}.attn.to_q"),
                cls._target(f"{b}.attn.to_k"),
                cls._target(f"{b}.attn.to_v"),
                cls._target(f"{b}.attn.to_out.0", aliases=[f"{b}.attn.to_out", f"{b}.attn.attn_to_out.0"]),
                cls._target(f"{b}.img_mlp.proj", aliases=[f"{b}.img_ff.mlp_in"]),
                cls._target(f"{b}.img_mlp.out", aliases=[f"{b}.img_ff.mlp_out"]),
                cls._target(f"{b}.img_mlp.gate_layer"),
            ]

    return Qwen21LoRAMapping


# model_id prefix -> a callable that imports and returns mflux's LoRA mapping for it.
#
# Kept explicit rather than derived from the model class, because the mapping is chosen
# inside mflux's initializer, not exposed on the class. Prefix matching is deliberate:
# every FLUX.2 Klein size shares one mapping, which is the point -- a LoRA valid for the
# 9B is valid for the 4B and vice versa, and a difference in coverage is then a real
# finding rather than an artefact of which size was typed.
#
# Each entry is a one-line function with a PLAIN import rather than a string module path
# handed to a dynamic importer. Two reasons, both learned:
#
#   * Eagerly importing all four costs 4.1 s and 2,064 modules and pulls in mlx.core,
#     for a check that runs only when someone picks a LoRA. That is why this is lazy.
#   * The obvious lazy spelling hands a string module path to Python's dynamic import
#     builtin, and test_repo_security fails on that -- correctly. The guard exists to
#     stop code being loaded from a computed string; it cannot tell a hardcoded
#     constant from an injected one, so an allowance for it would have to be taken on
#     trust. Four trivial functions cost nothing and leave the guard strict for
#     everything else. (The guard is a plain regex over file text, so even naming the
#     builtin in a comment trips it -- hence the wording here.)
_MAPPING_CLASSES: dict[str, Callable[[], Any]] = {
    "flux2-klein": _load_flux2_mapping,
    "flux1": _load_flux_mapping,
    "z-image": _load_z_image_mapping,
    "ernie-image": _load_ernie_mapping,
    "krea2": _load_krea2_mapping,
    "qwen-image": _load_qwen_mapping,
    "anima": _load_anima_mapping,
    "ideogram": _load_ideogram_mapping,
}


def _mapping_for_key(key: str | None):
    if key is None or key not in _MAPPING_CLASSES:
        return None
    try:
        return _MAPPING_CLASSES[key]()
    except (ImportError, AttributeError):
        return None


def canonical_model_family(model_id: str) -> str | None:
    """Canonical registry family for a built-in or custom model id."""
    import custom_models

    for entry in custom_models.read_custom_models():
        if entry.get("id") == model_id:
            return model_families.custom_family_to_canonical(entry.get("family"))
    resolved = model_families.resolve_model(model_id)
    if resolved is None or resolved.unsupported:
        return None
    return resolved.family


def mapping_for(model_id: str):
    """mflux's LoRA mapping class for a registry model id, or None if not mflux.

    A custom registry entry is consulted first: its explicit family is translated
    to the canonical family, and the canonical record owns the mapping key. Built-in
    ids go through the same resolver, so FLUX.1 and FLUX.2 can never share a mapping.
    """
    return _mapping_for_key(model_families.lora_mapping_key(canonical_model_family(model_id)))


def lora_keys(path: str | Path) -> tuple[str, ...]:
    """Adapter tensor names, from the safetensors header only.

    Header-only matters: this answers from a few KB what would otherwise open a
    165 MB file just to look at its key list. Cached on the path plus size and
    mtime, so a file replaced in place is re-read instead of answering stale keys.
    Returns a tuple for the same unhashable-mutation reason as `model_module_paths`.
    """
    try:
        stat = Path(path).stat()
        stamp = (stat.st_size, stat.st_mtime_ns)
    except OSError:
        stamp = (None, None)
    return _lora_keys_cached(str(path), *stamp)


@lru_cache(maxsize=64)
def _lora_keys_cached(path: str, size, mtime_ns) -> tuple[str, ...]:
    from safetensors import safe_open

    with safe_open(path, framework="numpy") as f:
        return tuple(f.keys())


lora_keys.cache_clear = _lora_keys_cached.cache_clear


def validate_lora_pairs(path: str | Path) -> None:
    """Reject adapters with a missing up/down tensor before generation/import."""
    groups: dict[str, set[str]] = {}
    for key in lora_keys(path):
        lowered = key.lower()
        kind = _lora_matrix_kind(key)
        if kind is None:
            continue
        prefix = re.sub(
            r"(?:lora_a|lora_down|lora\.down|lora_b|lora_up|lora\.up)(?:\.default)?\.weight$",
            "",
            lowered,
        )
        groups.setdefault(prefix, set()).add(kind)
    invalid = [prefix for prefix, kinds in groups.items() if kinds != {"down", "up"}]
    if not groups or invalid:
        raise ValueError("LoRA file must contain complete up/down adapter tensor pairs")

_TE_KEY_PREFIXES = ("lora_te", "te1", "te2", "te.", "text_encoder", "clip_l", "clip_g", "t5xxl", "conditioner.")
_TE_KEY_MARKERS = (".text_model.", "text_encoder", "lora_te1_", "lora_te2_")


def touches_text_encoder(path: str | Path) -> bool:
    """True unless the adapter provably targets only the denoiser.

    Prompt-embedding caches key on this: a transformer-only LoRA cannot change
    the embeddings, so it must not force a text-encoder reload. Unreadable files
    answer True (keep the conservative cache key).
    """
    try:
        keys = lora_keys(path)
    except Exception:
        return True
    for key in keys:
        lowered = key.lower()
        if lowered.startswith(_TE_KEY_PREFIXES) or any(marker in lowered for marker in _TE_KEY_MARKERS):
            return True
    return False


@lru_cache(maxsize=256)
def model_module_paths(model_id: str) -> frozenset[str]:
    """Every module path the model's transformer actually has.

    Read from the weight index rather than by instantiating the model, which is the
    whole point: no weights, no memory, no minutes.

    Cached because the LoRA picker polls this per selection, and re-reading the index
    every time buys nothing. A model gaining or losing weights mid-session would not be
    seen until restart -- which is the acceptable direction for a mistake to go stale,
    since it is a cache MISS on the new path that is cheap and a cache HIT that is wrong
    only until restart.

    Returns a frozenset so a caller cannot mutate the cached value.
    """
    index = _find_weight_index(model_id)
    if index is None:
        return frozenset()
    try:
        data = json.loads(index.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return frozenset()

    paths: set[str] = set()
    family = canonical_model_family(model_id)
    for name in (data.get("weight_map") or {}):
        parts = name.split(".")
        if parts and parts[-1] in _TENSOR_SUFFIXES:
            parts = parts[:-1]
        if parts:
            module_path = ".".join(parts)
            if family == "flux2" and module_path.endswith(".attn.to_out.0"):
                # Diffusers checkpoints store the double-block output projection as
                # to_out.0, while mflux loads it into its fused to_out module.
                module_path = module_path[:-2]
            paths.add(module_path)
    return frozenset(paths)


def _find_weight_index(model_id: str) -> Path | None:
    import generator

    model = generator.get_model_info(model_id)
    if model is None:
        return None

    # The same runtime resolver generation uses must win over the published repo:
    # a user-linked dense checkpoint can sit in settings rather than in the registry
    # entry itself, and validating against stock weights would inspect the wrong model.
    local_path = generator.resolve_local_model_path(model_id)
    local = local_path if local_path is not None else model.get("local_path")
    subdir = str(model.get("repo_subdir") or "").strip("/")
    candidates: list[Path] = []

    def add_candidates(base: Path):
        candidates.extend([
            base / "transformer" / "model.safetensors.index.json",
            base / "model.safetensors.index.json",
        ])
        if subdir:
            candidates.extend(sorted((base / subdir / "transformer").glob("*.index.json")))

    if local:
        add_candidates(Path(str(local)).expanduser())
    installed = generator.ASSET_DIR / "models" / model_id
    add_candidates(installed)
    candidates += sorted(installed.glob("transformer/*.index.json"))
    repo = model.get("repo")
    if isinstance(repo, str) and not repo.startswith("local:"):
        try:
            from huggingface_hub import snapshot_download

            allow_patterns = ["transformer/*.index.json"]
            if subdir:
                allow_patterns.append(f"{subdir}/transformer/*.index.json")
            snapshot = Path(snapshot_download(
                repo, allow_patterns=allow_patterns, local_files_only=True))
            add_candidates(snapshot)
            candidates += sorted(snapshot.glob("transformer/*.index.json"))
        except Exception:
            pass

    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


@lru_cache(maxsize=None)
def _pattern_mappings_for(mapping_class):
    from mflux.models.common.lora.mapping.lora_loader import LoRALoader

    return tuple(LoRALoader._build_pattern_mappings(mapping_class.get_mapping()))


def _iter_target_matches(mapping_class, keys: tuple[str, ...]):
    """Yield ``(adapter_key, model_target)`` using mflux's own matcher."""
    from mflux.models.common.lora.mapping.lora_loader import LoRALoader

    is_ideogram = mapping_class.__module__ == "mflux.models.ideogram4.weights.ideogram4_lora_mapping"
    if is_ideogram:
        from mflux.models.ideogram4.weights.ideogram4_lora_fusion import normalize_ideogram_lora_keys

        keys = normalize_ideogram_lora_keys(keys)

    pattern_mappings = _pattern_mappings_for(mapping_class)
    for key in keys:
        for mapping in pattern_mappings:
            block = LoRALoader._match_pattern(key, mapping.source_pattern)
            if block is None:
                continue
            target = mapping.target_path
            if block is not None and "{block}" in target:
                target = target.format(block=block)
            yield key, target


def _resolve_with(mapping_class, model_paths: set[str],
                  keys: tuple[str, ...]) -> tuple[set[str], set[str]]:
    """The loader's own matching against an explicit module list.

    Split out so a sibling model's fit can be probed without re-resolving
    which mapping belongs to it: same matcher, different module list, no
    second implementation to drift.
    """
    from mflux.models.common.lora.mapping.lora_loader import LoRALoader

    is_ideogram = mapping_class.__module__ == "mflux.models.ideogram4.weights.ideogram4_lora_mapping"
    if is_ideogram:
        from mflux.models.ideogram4.weights.ideogram4_lora_fusion import normalize_ideogram_lora_keys

        keys = normalize_ideogram_lora_keys(keys)

    pattern_mappings = _pattern_mappings_for(mapping_class)
    slots: dict[str, set[str]] = {}
    for key in keys:
        for mapping in pattern_mappings:
            block = LoRALoader._match_pattern(key, mapping.source_pattern)
            if block is None:
                continue
            target = mapping.target_path
            if block is not None and "{block}" in target:
                target = target.format(block=block)
            slots.setdefault(target, set()).add(mapping.matrix_name)

    if is_ideogram:
        for target, names in slots.items():
            if {"lora_A", "lora_B"} <= names:
                continue
            if all(
                f"lokr_{factor}" in names or {f"lokr_{factor}_a", f"lokr_{factor}_b"} <= names
                for factor in ("w1", "w2")
            ):
                continue
            raise ValueError(f"Incomplete LoRA matrices for {target}.")

    hit = set(slots)
    return hit & model_paths, hit - model_paths


def _resolve_target_pairs(model_id: str, keys: tuple[str, ...]) -> tuple[tuple[str, str], ...]:
    """Adapter-key/target pairs that exist in the model, for dimensional checks."""
    mapping_class = mapping_for(model_id)
    if mapping_class is None:
        return ()
    model_paths = model_module_paths(model_id)
    return tuple(
        (key, target)
        for key, target in _iter_target_matches(mapping_class, keys)
        if target in model_paths
    )


def resolve_targets(model_id: str, keys: tuple[str, ...]) -> tuple[set[str], set[str]]:
    """Split the targets a LoRA resolves to into (found, missing) against the model.

    This is mflux's own matching, run against the model's real module list, so it
    predicts `_apply_single_lora`'s `failed_targets` exactly rather than approximately.
    """
    mapping_class = mapping_for(model_id)
    if mapping_class is None:
        return set(), set()

    return _resolve_with(mapping_class, model_module_paths(model_id), keys)


def _mapping_prefix(model_id: str) -> str | None:
    """The registry family a model id belongs to, without importing anything.

    Deliberately prefix-based rather than class-based: deciding "same family"
    must not import every mapping module (one of those imports costs seconds
    and pulls in MLX), and a prefix that matches nothing simply yields no
    siblings rather than a wrong answer.
    """
    for prefix in _MAPPING_CLASSES:
        if model_id.startswith(prefix):
            return prefix
    return None


def fitting_siblings(model_id: str, keys: tuple[str, ...]) -> list[str]:
    """Registry models this adapter DOES fit, when it does not fit `model_id`.

    Only same-family models that support LoRAs and whose weights are on disk
    are probed; anything unverifiable is skipped, never claimed. An empty
    list means "fits nowhere we can check", not "fits nowhere".
    """
    import generator

    prefix = _mapping_prefix(model_id)
    if prefix is None:
        return []
    mapping_class = mapping_for(model_id)
    if mapping_class is None:
        return []

    fits = []
    for mid, model in generator.MODELS.items():
        if mid == model_id or not mid.startswith(prefix):
            continue
        if not model.get("supports_loras", True):
            continue
        paths = model_module_paths(mid)
        if not paths:
            continue
        found, missing = _resolve_with(mapping_class, paths, keys)
        if found and not missing:
            fits.append(mid)
    return fits


@lru_cache(maxsize=16)
def model_weight_shapes(model_id: str) -> dict[str, tuple[int, ...]]:
    """Header-only tensor shapes for the model's local safetensors shards.

    Quantised MLX shards are included too; callers decide whether a shape is
    interpretable. Missing or unreadable weights simply produce no entries, the
    same conservative direction as `model_module_paths`.
    """
    index = _find_weight_index(model_id)
    if index is None:
        return {}
    try:
        data = json.loads(index.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    weight_map = data.get("weight_map") or {}
    shapes: dict[str, tuple[int, ...]] = {}
    try:
        from safetensors import safe_open
    except Exception:
        return {}
    for shard_name in sorted(set(weight_map.values())):
        relative_shard = Path(str(shard_name))
        if relative_shard.is_absolute() or ".." in relative_shard.parts:
            continue
        shard = index.parent / relative_shard
        if not shard.is_file():
            continue
        try:
            with safe_open(shard, framework="numpy") as f:
                for key in f.keys():
                    if key in weight_map:
                        try:
                            shapes[key] = tuple(int(dim) for dim in f.get_slice(key).get_shape())
                        except Exception:
                            pass
        except Exception:
            continue
    return shapes


def lora_tensor_shapes(path: str | Path) -> dict[str, tuple[int, ...]]:
    """Header-only tensor shapes in a LoRA file."""
    try:
        stat = Path(path).stat()
        stamp = (stat.st_size, stat.st_mtime_ns)
    except OSError:
        stamp = (None, None)
    return _lora_tensor_shapes_cached(str(path), *stamp)


@lru_cache(maxsize=64)
def _lora_tensor_shapes_cached(path: str, size, mtime_ns) -> dict[str, tuple[int, ...]]:
    try:
        from safetensors import safe_open

        with safe_open(path, framework="numpy") as f:
            return {
                key: tuple(int(dim) for dim in f.get_slice(key).get_shape())
                for key in f.keys()
            }
    except Exception:
        return {}


lora_tensor_shapes.cache_clear = _lora_tensor_shapes_cached.cache_clear


def _lora_matrix_kind(key: str) -> str | None:
    lowered = key.lower()
    if re.search(r"(?:lora_a|lora_down|lora\.down)(?:\.default)?\.weight$", lowered):
        return "down"
    if re.search(r"(?:lora_b|lora_up|lora\.up)(?:\.default)?\.weight$", lowered):
        return "up"
    return None


def _base_weight_key_candidates(target: str) -> list[str]:
    candidates = [f"{target}.weight"]
    if target.startswith("transformer_blocks.") and target.endswith(".attn.to_out"):
        candidates.insert(0, f"{target}.0.weight")
    return candidates


def flux2_output_dimension_mismatches(
    model_id: str, lora_path: str | Path, target_pairs: tuple[tuple[str, str], ...]
) -> list[dict[str, Any]]:
    """Concrete output-projection dimension mismatches, when shapes are interpretable.

    FLUX.2 4B and 9B share block names but not hidden widths. A projection-only
    adapter can therefore pass a name-only preflight while being guaranteed to fail
    at application time. Quantised packed weights are skipped rather than guessed.
    """
    if canonical_model_family(model_id) != "flux2":
        return []
    adapter_shapes = lora_tensor_shapes(lora_path)
    model_shapes = model_weight_shapes(model_id)
    if not adapter_shapes or not model_shapes:
        return []

    mismatches: list[dict[str, Any]] = []
    for key, target in target_pairs:
        if not target.endswith(".attn.to_out"):
            continue
        kind = _lora_matrix_kind(key)
        if kind is None:
            continue
        adapter_shape = adapter_shapes.get(key)
        if adapter_shape is None or len(adapter_shape) != 2:
            continue
        base_key = next((candidate for candidate in _base_weight_key_candidates(target) if candidate in model_shapes), None)
        if base_key is None:
            continue
        scales_key = base_key[:-len(".weight")] + ".scales"
        if scales_key in model_shapes:
            continue  # packed quantised shapes are not comparable to LoRA dimensions
        base_shape = model_shapes.get(base_key) or ()
        if len(base_shape) != 2:
            continue
        actual = int(adapter_shape[1] if kind == "down" else adapter_shape[0])
        expected = int(base_shape[1] if kind == "down" else base_shape[0])
        if actual != expected:
            mismatches.append({
                "key": key,
                "target": target,
                "actual": actual,
                "expected": expected,
                "kind": kind,
            })
    return mismatches


def group_by_family(paths: set[str]) -> dict[str, int]:
    """Collapse module paths to {"block_family": count}, for a message a person reads."""
    counts: dict[str, int] = {}
    for path in paths:
        match = _BLOCK_FAMILY.search(path)
        key = match.group(1) if match else "other"
        counts[key] = counts.get(key, 0) + 1
    return dict(sorted(counts.items(), key=lambda kv: -kv[1]))


def check(path: str | Path, model_id: str) -> dict[str, Any]:
    """Decide whether `path` can be applied to `model_id`, and say why not.

    Returns a dict rather than raising: "incompatible" is an answer the UI needs in
    order to explain itself, not an exception to be caught.
    """
    import generator

    model = generator.get_model_info(model_id)
    if model is None:
        return {
            "compatible": None, "unknown": True, "model_id": model_id,
            "reason": "unknown_model",
            "message": f"Unknown model {model_id}.",
        }
    if mapping_for(model_id) is None:
        return {
            "compatible": None, "unknown": True, "model_id": model_id,
            "reason": "unsupported",
            "message": "LoRA compatibility is only checked for mflux models.",
        }
    if not model.get("supports_loras", True):
        return {
            "compatible": None, "unknown": True, "model_id": model_id,
            "reason": "no_lora_support",
            "message": f"{model_id} does not support LoRAs.",
        }

    model_paths = model_module_paths(model_id)
    if not model_paths:
        return {
            "compatible": None, "unknown": True, "model_id": model_id,
            "reason": "weights_missing",
            "message": "This model's weights are not downloaded, so compatibility "
                       "could not be checked.",
        }

    try:
        keys = lora_keys(path)
    except Exception:
        return {
            "compatible": None, "unknown": True, "model_id": model_id,
            "reason": "unreadable",
            "message": "This LoRA file could not be read.",
        }
    if not keys:
        return {
            "compatible": None, "unknown": True, "model_id": model_id,
            "reason": "unreadable",
            "message": "This LoRA file contains no tensors.",
        }

    try:
        found, missing = resolve_targets(model_id, keys)
    except ValueError as exc:
        return {
            "compatible": False, "unknown": False, "model_id": model_id,
            "reason": "unreadable",
            "message": f"This LoRA file has unsupported tensor keys: {exc}",
        }
    dimension_mismatches = flux2_output_dimension_mismatches(
        model_id, path, _resolve_target_pairs(model_id, keys)
    )
    if dimension_mismatches:
        first = dimension_mismatches[0]
        label = model.get("label") or model_id
        total = len(found) + len(missing)
        return {
            "compatible": False, "unknown": False, "model_id": model_id,
            "reason": "dimension_mismatch",
            "message": f"This LoRA's tensor dimensions do not match {label} "
                       f"({first['key']}: {first['actual']} != {first['expected']}). "
                       "It was trained for a different model size.",
            "resolved_layers": len(found), "total_layers": total,
            "missing_families": group_by_family(missing),
            "fits_models": [],
            "dimension_mismatches": dimension_mismatches[:8],
        }
    if not found and not missing:
        return {
            "compatible": False, "unknown": False, "model_id": model_id,
            "reason": "no_recognised_keys",
            "message": f"No layer in this LoRA is recognised by {model_id}'s layout. "
                       "It was saved in a format this model does not read.",
        }

    missing_families = group_by_family(missing)
    if missing:
        total = len(found) + len(missing)
        label = model.get("label") or model_id
        fits = fitting_siblings(model_id, keys)
        if fits:
            fit_labels = [(generator.get_model_info(mid) or {}).get("label") or mid for mid in fits]
            return {
                "compatible": False, "unknown": False, "model_id": model_id,
                "reason": "size_mismatch",
                "message": f"This LoRA fits {', '.join(fit_labels)}, not {label}. "
                           "Switch model or remove the LoRA.",
                "resolved_layers": len(found), "total_layers": total,
                "missing_families": missing_families,
                "fits_models": fits,
            }
        return {
            "compatible": False, "unknown": False, "model_id": model_id,
            "reason": "architecture_mismatch",
            "message": f"This LoRA does not match {label}. "
                       "Remove it or switch models.",
            "resolved_layers": len(found), "total_layers": total,
            "missing_families": missing_families,
            "fits_models": [],
        }

    return {
        "compatible": True, "unknown": False, "model_id": model_id,
        "reason": "ok", "message": "",
        "resolved_layers": len(found), "total_layers": len(found),
        "missing_families": {}, "fits_models": [],
    }