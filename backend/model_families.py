"""Canonical model-family identification.

This module is the single source of truth for what counts as a model family in
DiffusionBear, how every known spelling maps onto it, and which families can load
LoRAs. It imports nothing from the project and performs no I/O, so every backend
module and the frontend can depend on it without cycles.

The vocabulary split it replaces was real: the LoRA registry said ``flux2`` for every
FLUX adapter, the custom-model registry said ``krea`` and ``zit``, and the download
allow-list omitted ``moss``. A FLUX.1 LoRA was refused from Civitai and, had it been
stored, would have borrowed FLUX.2's block names and parameter count. Families are
now distinct and a family never borrows another family's metrics or mapping.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Mapping

CANONICAL_FAMILIES: tuple[str, ...] = (
    "sdxl",
    "flux1",
    "flux2",
    "flux3",
    "krea2",
    "z-image",
    "ernie",
    "qwen",
    "moss",
    "fibo2",
    "dreamlite",
    "anima",
    "jeveration",
    "rdflow",
    "ming",
    "usvg",
    "ideogram",
)

LORA_FAMILIES: frozenset[str] = frozenset(
    {"sdxl", "flux1", "flux2", "krea2", "z-image", "ernie", "qwen", "moss", "anima", "ideogram"}
)


@dataclass(frozen=True)
class Family:
    id: str
    label: str
    aliases: tuple[str, ...]
    lora_supported: bool
    lora_mapping_key: str | None
    metrics: str


@dataclass(frozen=True)
class Resolved:
    family: str
    subtype: str | None = None
    variant: str | None = None
    source: str = ""
    reason: str | None = None
    unsupported: bool = False
    # Strength of the evidence that produced a safetensors verdict. Filename-only
    # and shared-key matches are hints, not proof strong enough to reject a pin.
    evidence: str = ""


class UnsupportedArchitecture(ValueError):
    """A recognised architecture for which this app has no engine or loader."""


class UnknownArchitecture(ValueError):
    """Metadata that names no architecture this app recognises."""


FAMILIES: dict[str, Family] = {
    "sdxl": Family("sdxl", "SDXL", ("sdxl", "stable diffusion xl"), True, None, "3.5B-class"),
    "flux1": Family("flux1", "FLUX.1", ("flux.1", "flux1", "flux dev", "flux-dev", "flux schnell", "flux-schnell", "flux kontext", "flux"), True, "flux1", "12B"),
    "flux2": Family("flux2", "FLUX.2", ("flux.2", "flux2", "klein"), True, "flux2-klein", "4B/9B"),
    "flux3": Family("flux3", "FLUX.3", ("flux.3", "flux3", "flux-3", "flux_3"), False, None, "unknown"),
    "krea2": Family("krea2", "Krea 2", ("krea",), True, "krea2", "unknown"),
    "z-image": Family("z-image", "Z-Image", ("z-image", "zimage", "z_image", "zit"), True, "z-image", "unknown"),
    "ernie": Family("ernie", "ERNIE-Image", ("ernie-image", "ernie image", "ernie_image", "ernie"), True, "ernie-image", "8B single-stream DiT + Mistral-3 3B"),
    "qwen": Family("qwen", "Qwen-Image", ("qwen",), True, "qwen-image", "unknown"),
    "moss": Family("moss", "MOSS", ("moss",), True, "moss", "5B"),
    "fibo2": Family("fibo2", "FIBO 2.0", ("fibo 2", "fibo2", "fibo-2", "fibo"), False, None, "unknown"),
    # DreamLite (carlofkl) is a 0.39B UNet with no LoRA ecosystem yet: txt2img only.
    "dreamlite": Family("dreamlite", "DreamLite", ("dreamlite", "dream lite"), False, None, "0.39B"),
    # Anima (circlestone-labs): ComfyUI single-file checkpoints; mflux's AnimaLoRAMapping
    # resolves kohya flat names and PEFT dotted names onto the transformer's own paths.
    "anima": Family("anima", "Anima", ("anima",), True, "anima", "2B"),
    # Jeveration (Carol-lyh): frozen Qwen3.5-4B + LoRA, one forward pass per 512px image.
    "jeveration": Family("jeveration", "Jeveration", ("jeveration", "jev"), False, None, "Qwen3.5-4B + r256 LoRA, one-pass"),
    # RD Flow 64 (Retro Diffusion): 271M flow-matching pixel-art DiT + Qwen3-VL 27-layer reader, 64x64 native.
    "rdflow": Family("rdflow", "RD Flow 64", ("rd-flow", "rdflow", "rd flow", "retro diffusion"), False, None, "271M DiT + 3.1B text reader, 64x64"),
    "ming": Family("ming", "Ming-Image", ("ming-image", "ming image", "ming"), False, None, "6.15B DiT + 17.8B text-conditioning stack"),
    # Unlimited-SVG (baidu): DeepSeek-OCR encoder + 12-layer MoE decoder, image -> SVG text.
    "usvg": Family("usvg", "Unlimited-SVG", ("unlimited-svg", "unlimited svg", "usvg"), False, None, "0.5B active MoE, vision-to-SVG"),
    # Ideogram 4: fully single-stream flow-matching DiT, Qwen3-VL multi-layer conditioning.
    "ideogram": Family("ideogram", "Ideogram", ("ideogram", "ideogram-4", "ideogram 4"), True, "ideogram", "single-stream DiT + Qwen3-VL-8B"),
}

# Ordered: the first rule whose needle is a substring wins. Specific spellings must
# precede generic ones. `Flux.1 Krea` is FLUX.1, not Krea 2; `Flux.2` must beat `Flux`.
_RULES: tuple[tuple[tuple[str, ...], str, str | None, bool], ...] = (
    (("flux.3", "flux3", "flux-3", "flux_3"), "flux3", None, False),
    (("flux.2", "flux2", "klein"), "flux2", None, False),
    (("flux.1", "flux1", "flux dev", "flux-dev", "flux schnell", "flux-schnell", "flux kontext", "flux"), "flux1", None, False),
    (("illustrious",), "sdxl", "illustrious", False),
    (("sdxl", "stable diffusion xl", "sd xl", "noobai"), "sdxl", None, False),
    (("krea",), "krea2", None, False),
    (("z-image", "zimage", "z_image", "zit"), "z-image", None, False),
    (("ernie-image", "ernie image", "ernie_image", "ernie"), "ernie", None, False),
    (("qwen",), "qwen", None, False),
    (("moss", "kromoss"), "moss", None, False),
    (("fibo 2", "fibo2", "fibo-2", "fibo"), "fibo2", None, False),
    (("dreamlite", "dream lite"), "dreamlite", None, False),
    (("anima",), "anima", None, False),
    (("jeveration", "jev"), "jeveration", None, False),
    (("rd-flow", "rdflow", "rd flow", "retro diffusion"), "rdflow", None, False),
    (("ming-image", "ming image", "ming"), "ming", None, False),
    (("unlimited-svg", "unlimited svg", "usvg"), "usvg", None, False),
    (("ideogram",), "ideogram", None, False),
    (("sd 1.5", "sd1.5", "sd 1.4", "sd14", "sd15", "sd 2.0", "sd 2.1", "sd20", "sd21", "stable diffusion 1.5"), "sd15", None, True),
    (("sd3", "stable diffusion 3"), "sd3", None, True),
    (("hunyuan",), "hunyuan", None, True),
    (("auraflow",), "auraflow", None, True),
    (("pixart",), "pixart", None, True),
    (("cascade",), "cascade", None, True),
    (("wan",), "wan", None, True),
    (("ltx", "ltxv", "ltx-video"), "ltx", None, True),
    (("hidream",), "hidream", None, True),
    (("kolors",), "kolors", None, True),
)

_VARIANT_RE = re.compile(r"(?:^|[^a-z0-9])(4b|9b)(?:[^a-z0-9]|$)")

_CUSTOM_TO_CANONICAL = {
    "sdxl": "sdxl",
    "flux1": "flux1",
    "flux2": "flux2",
    "flux3": "flux3",
    "krea": "krea2",
    "zit": "z-image",
    "ernie": "ernie",
    "qwen": "qwen",
    "moss": "moss",
    "fibo2": "fibo2",
    "dreamlite": "dreamlite",
    "anima": "anima",
    "ideogram": "ideogram",
}
_CANONICAL_TO_CUSTOM = {value: key for key, value in _CUSTOM_TO_CANONICAL.items()}

_KEY_RULES: tuple[tuple[tuple[str, ...], str], ...] = (
    (("to_qkv_mlp_proj", "time_guidance_embed", "double_stream_modulation", "single_stream_modulation", "ff.linear_in", "ff.linear_out"), "flux2"),
    (("proj_mlp", "time_text_embed", "ff.linear1", "ff.linear2"), "flux1"),
    (("txtfusion", "tmlp", "tproj"), "krea2"),
    (("mlp.linear_fc2", "mlp_linear_fc2", "final_norm.linear", "final_norm_linear"), "ernie"),
    (("noise_refiner", "context_refiner", "adaln_modulation", "feed_forward.w1",
      "attention.to_q", "attention.to_k", "attention.to_v"), "z-image"),
    ((
        "img_mlp.proj", "img_mlp.net", "img_mlp.out", "img_mlp.gate_layer", "img_mlp.gate_up",
        "img_mlp_proj", "img_mlp_net", "img_mlp_out", "img_mlp_gate_layer", "img_mlp_gate_up",
        "img_ff.mlp",
    ), "qwen"),
    (("lora_te1_", "lora_te2_", "down_blocks", "up_blocks", "input_blocks", "middle_block", "output_blocks"), "sdxl"),
    # Anima's ComfyUI/PEFT LoRA keys name the transformer's own modules
    # (blocks.N.self_attn.q_proj, llm_adapter...); only llm_adapter is unique to it.
    (("llm_adapter",), "anima"),
    (("llm_cond_proj", "embed_image_indicator", "output_image_indicator"), "ideogram"),
)

# Needles shared by several DiTs: `diffusion_model.layers.` is ComfyUI's prefix
# for Z-Image as well as MOSS, and x_embedder/t_embedder exist in FLUX.1/2,
# Z-Image and Anima. They decide only when no specific needle matched.
_WEAK_KEY_RULES: tuple[tuple[tuple[str, ...], str], ...] = (
    (("diffusion_model.layers.",), "moss"),
    (("x_embedder", "t_embedder"), "anima"),
)

# Needles no other supported family uses. Only these may override trainer
# metadata: adaln_modulation (Anima too), input_blocks (MOSS too) or
# attention.to_q are specific enough to classify, not to contradict a declaration.
_EXCLUSIVE_KEY_NEEDLES: dict[str, tuple[str, ...]] = {
    "flux1": ("proj_mlp", "ff.linear1", "ff.linear2"),
    "flux2": ("to_qkv_mlp_proj", "time_guidance_embed", "double_stream_modulation", "single_stream_modulation"),
    "krea2": ("txtfusion",),
    "ernie": ("mlp.linear_fc2", "mlp_linear_fc2"),
    "z-image": ("noise_refiner", "context_refiner"),
    "qwen": (
        "img_mlp.proj", "img_mlp.net", "img_mlp.out", "img_mlp.gate_layer", "img_mlp.gate_up",
        "img_mlp_proj", "img_mlp_net", "img_mlp_out", "img_mlp_gate_layer", "img_mlp_gate_up",
        "img_ff.mlp",
    ),
    "anima": ("llm_adapter",),
    "sdxl": ("lora_te1_", "lora_te2_"),
    "ideogram": ("llm_cond_proj", "embed_image_indicator"),
}

# Short names that occur inside ordinary words (swan, animation, mossy, fritz):
# they only count as whole tokens. Digits may follow (wan2.1, moss2).
_TOKEN_NEEDLES = frozenset({"wan", "ltx", "moss", "anima", "zit"})


def _lower(value: object) -> str:
    return str(value or "").strip().lower()


def _matches(needle: str, haystack: str) -> bool:
    if needle == "flux":
        # `mflux` is a packaging suffix, not a FLUX model. Bare `flux` must be a token.
        return re.search(r"(?<![a-z])flux(?![a-z])", haystack) is not None
    if needle in _TOKEN_NEEDLES:
        return re.search(rf"(?<![a-z0-9]){re.escape(needle)}(?![a-z])", haystack) is not None
    return needle in haystack


def _variant_for(family: str, haystack: str) -> str | None:
    if family == "flux2":
        match = _VARIANT_RE.search(haystack)
        return match.group(1) if match else None
    if family == "qwen":
        for variant in ("edit", "turbo", "base"):
            if variant in haystack:
                return variant
    return None


def _resolve_text(value: str | None, source: str, extra: str = "") -> Resolved | None:
    haystack = f"{_lower(value)} {_lower(extra)}".strip()
    if not haystack:
        return None
    for needles, family, subtype, unsupported in _RULES:
        if any(_matches(needle, haystack) for needle in needles):
            reason = f"unsupported architecture: {family}" if unsupported else None
            return Resolved(
                family=family,
                subtype=subtype,
                variant=_variant_for(family, haystack),
                source=source,
                reason=reason,
                unsupported=unsupported,
            )
    return None


def resolve_civitai_base(value: str | None) -> Resolved | None:
    return _resolve_text(value, "civitai")


def resolve_hf_repo(repo_id: str, tags: list[str] | None = None) -> Resolved | None:
    # A structured `base_model:` tag is stronger evidence than the repository
    # name: LoRAs are routinely named after their base model, and a stale or
    # mirrored repo name must not override the publisher's declaration.
    for tag in tags or []:
        text = str(tag).strip()
        if not text.lower().startswith("base_model:"):
            continue
        value = text.split(":", 1)[1].strip()
        resolved = _resolve_text(value, "huggingface")
        if resolved is not None:
            return resolved
    return _resolve_text(repo_id, "huggingface", " ".join(str(tag) for tag in (tags or [])))


def canonical(value: str | None) -> str | None:
    resolved = resolve_civitai_base(value)
    if resolved is None or resolved.unsupported:
        return None
    return resolved.family


def custom_family_to_canonical(family: str | None) -> str | None:
    return _CUSTOM_TO_CANONICAL.get(_lower(family)) if family else None


def canonical_to_custom_family(family: str | None) -> str | None:
    return _CANONICAL_TO_CUSTOM.get(_lower(family)) if family else None


def is_lora_supported(family: str | None) -> bool:
    return _lower(family) in LORA_FAMILIES


def lora_mapping_key(family: str | None) -> str | None:
    record = FAMILIES.get(_lower(family))
    return record.lora_mapping_key if record else None


def require_known(value: str | None) -> Resolved:
    resolved = resolve_civitai_base(value)
    if resolved is None:
        raise UnknownArchitecture(
            f"Model architecture '{value}' was not recognised. Pick the base model manually."
        )
    if resolved.unsupported:
        raise UnsupportedArchitecture(
            f"Model architecture '{value}' is not supported by DiffusionBear."
        )
    return resolved


def require_lora_family(value: str | None) -> Resolved:
    resolved = require_known(value)
    if not is_lora_supported(resolved.family):
        raise UnsupportedArchitecture(
            f"No engine in DiffusionBear can load {FAMILIES[resolved.family].label} LoRAs."
        )
    return resolved


def flux2_bfl_structure(keys: list[str]) -> str | None:
    """Full FLUX.2 Klein BFL/ComfyUI block coverage, when it is really all there.

    FLUX.1 and FLUX.2 share most of these module names, so a lone `img_mlp` or
    `double_blocks` needle is not family evidence. Exact full coverage is evidence:
    Klein 4B has 5 double + 20 single blocks; Klein 9B has 8 + 24.
    """
    double: set[int] = set()
    single: set[int] = set()
    for key in keys:
        parts = str(key).split(".")
        offset = 1 if parts[:1] == ["diffusion_model"] else 2 if parts[:2] == ["base_model", "model"] else None
        if offset is None or len(parts) < offset + 3 or not parts[offset + 1].isdigit():
            continue
        if parts[offset] in ("double_blocks", "transformer_blocks"):
            double.add(int(parts[offset + 1]))
        elif parts[offset] in ("single_blocks", "single_transformer_blocks"):
            single.add(int(parts[offset + 1]))
    if double == set(range(5)) and single == set(range(20)):
        return "4b"
    if double == set(range(8)) and single == set(range(24)):
        return "9b"
    return None


def _subtype_from_title(meta: Mapping[str, Any]) -> str | None:
    title = _lower(meta.get("modelspec.title"))
    if "illustrious" in title:
        return "illustrious"
    return None


def _family_from_keys(keys: list[str]) -> str | None:
    return _key_evidence(keys)[0]


def _has_exclusive_needle(keys: list[str], family: str) -> bool:
    haystack = " ".join(str(key).lower() for key in keys)
    return any(needle in haystack for needle in _EXCLUSIVE_KEY_NEEDLES.get(family, ()))


def _key_evidence(keys: list[str]) -> tuple[str | None, bool]:
    """(family, specific): specific is False when only shared needles decided."""
    raw_haystack = " ".join(str(key) for key in keys)
    haystack = raw_haystack.lower()
    if (
        "attention.qkv.v_slice" in haystack
        or (
            "transformer.layers." in haystack
            and "final_layer.adaln_modulation" in haystack
            and "attention.to_out.0." in haystack
        )
        or (
            "diffusion_model.layers." in haystack
            and "attention.qkv." in haystack
            and "feed_forward.w2." in haystack
            and ".adaln_modulation." in raw_haystack
            and "noise_refiner" not in haystack
            and "context_refiner" not in haystack
        )
    ):
        return "ideogram", True
    matches: list[str] = []
    for needles, family in _KEY_RULES:
        if any(needle in haystack for needle in needles):
            matches.append(family)
    if len(matches) == 1:
        return matches[0], True
    # `single_transformer_blocks.*.norm.linear` is FLUX.1-only; FLUX.2 uses
    # `single_stream_modulation` and `to_qkv_mlp_proj`, which are checked above.
    if "flux1" not in matches and "single_transformer_blocks" in haystack and "norm.linear" in haystack:
        return "flux1", True
    if len(matches) > 1:
        exclusive = [
            family
            for family in matches
            if any(needle in haystack for needle in _EXCLUSIVE_KEY_NEEDLES.get(family, ()))
        ]
        if len(exclusive) == 1:
            return exclusive[0], True
    if matches:
        return None, False
    weak: list[str] = []
    for needles, family in _WEAK_KEY_RULES:
        if family == "anima" and "transformer_blocks" in haystack:
            continue  # diffusers FLUX layout, not Anima's `blocks.N`
        if any(needle in haystack for needle in needles):
            weak.append(family)
    if len(weak) == 1:
        return weak[0], False
    return None, False


def _explicit_flux1_declaration(value: Any) -> bool:
    text = _lower(value)
    return bool(re.search(r"flux[._ -]?1|flux-dev|flux dev|schnell|kontext", text))


def resolve_safetensors(
    header: Mapping[str, Any], filename: str = "", *, allow_name_fallback: bool = True
) -> Resolved | None:
    if not isinstance(header, Mapping):
        return None
    meta = header.get("__metadata__")
    meta = meta if isinstance(meta, Mapping) else {}
    keys = [str(key) for key in header.keys() if key != "__metadata__"]
    key_family, key_specific = _key_evidence(keys)
    flux2_variant = flux2_bfl_structure(keys)
    hits = []
    for field in ("modelspec.architecture", "ss_base_model_version"):
        resolved = _resolve_text(meta.get(field), "safetensors")
        if resolved is not None:
            hits.append((field, resolved))

    def key_result() -> Resolved | None:
        if key_family is None:
            return None
        subtype = _subtype_from_title(meta) if key_family == "sdxl" else None
        variant = _variant_for(key_family, _lower(meta.get("modelspec.title")) + " " + _lower(filename))
        return Resolved(family=key_family, subtype=subtype, variant=variant, source="safetensors")

    def generic_flux(field: str, hit: Resolved) -> bool:
        return hit.family == "flux1" and not _explicit_flux1_declaration(meta.get(field))

    def metadata_hit() -> tuple[str, Resolved] | None:
        if not hits:
            return None
        candidates = hits
        if len(candidates) == 1:
            return candidates[0]
        arch = next((item for item in candidates if item[0] == "modelspec.architecture"), None)
        base = next((item for item in candidates if item[0] == "ss_base_model_version"), None)
        if arch is None:
            return base
        if base is None:
            return arch
        if arch[1].unsupported:
            return arch
        if base[1].unsupported:
            return arch
        if arch[1].family == base[1].family:
            if generic_flux(*arch) and not generic_flux(*base):
                return base
            if (base[1].variant or base[1].subtype) and not (arch[1].variant or arch[1].subtype):
                return base
            return arch
        if generic_flux(*arch) and not generic_flux(*base):
            return base
        # modelspec.architecture is the direct architecture declaration;
        # ss_base_model_version is trainer provenance and is often copied.
        return arch

    def with_evidence(resolved: Resolved, evidence: str) -> Resolved:
        return Resolved(
            family=resolved.family,
            subtype=resolved.subtype,
            variant=resolved.variant,
            source=resolved.source,
            reason=resolved.reason,
            unsupported=resolved.unsupported,
            evidence=evidence,
        )

    selected = metadata_hit()
    if selected is not None and selected[1].unsupported:
        return with_evidence(selected[1], "metadata")

    # Exclusive tensor signatures are stronger than trainer metadata, which is
    # frequently copied unchanged between fine-tunes.
    key_hit = key_result()
    if (
        key_hit is not None and key_specific and _has_exclusive_needle(keys, key_family)
        and selected is not None and selected[1].family != key_family
    ):
        print(
            f"[model_families] {filename or 'safetensors'}: metadata disagrees, "
            f"tensor layout says {key_family}; using the layout",
            flush=True,
        )
        return with_evidence(key_hit, "layout")

    if flux2_variant is not None and not (
        key_hit is not None and key_specific and key_family != "flux2"
    ):
        if selected is None:
            return Resolved(family="flux2", variant=flux2_variant, source="safetensors", evidence="layout")
        if selected[1].family == "flux2":
            return with_evidence(selected[1], "metadata")
        if not (selected[1].family == "flux1" and _explicit_flux1_declaration(meta.get(selected[0]))):
            return Resolved(family="flux2", variant=flux2_variant, source="safetensors", evidence="layout")

    if selected is not None:
        hit = selected[1]
        if hit.family == "sdxl" and hit.subtype is None:
            return Resolved(
                family="sdxl", subtype=_subtype_from_title(meta),
                variant=hit.variant, source="safetensors", evidence="metadata",
            )
        return with_evidence(hit, "metadata")
    # MOSS adapters reuse generic `lora_unet_`-style keys, so the filename is the only
    # conclusive signal for that family. This is not a name-over-layout rule: the
    # layout is ambiguous exactly here.
    named = _resolve_text(filename, "safetensors")
    if named is not None and named.family == "moss" and not named.unsupported:
        return with_evidence(named, "filename")
    family = key_family
    if family is not None:
        subtype = _subtype_from_title(meta) if family == "sdxl" else None
        variant = _variant_for(family, _lower(meta.get("modelspec.title")) + " " + _lower(filename))
        evidence = "layout" if key_specific or _has_exclusive_needle(keys, family) else "weak_layout"
        return Resolved(family=family, subtype=subtype, variant=variant, source="safetensors", evidence=evidence)
    if allow_name_fallback:
        resolved = _resolve_text(filename, "safetensors")
        return with_evidence(resolved, "filename") if resolved is not None else None
    return None


def resolve_model(model_id: str, meta: Mapping[str, Any] | None = None) -> Resolved | None:
    meta = meta if isinstance(meta, Mapping) else {}
    custom = custom_family_to_canonical(meta.get("family"))
    if custom:
        return Resolved(family=custom, source="model")
    for field in ("lora_format", "ecosystem"):
        resolved = _resolve_text(meta.get(field), "model")
        if resolved is not None:
            return resolved
    engine = _lower(meta.get("engine"))
    if engine in ("sdxl", "moss", "qwen", "ideogram"):
        return Resolved(family=engine, source="model")
    return _resolve_text(model_id, "model")


if __name__ == "__main__":
    import sys

    print(resolve_model(sys.argv[1] if len(sys.argv) > 1 else ""))
