"""Hugging Face model discovery for the Models tab.

There was no way to search Hugging Face from the app at all: `HfApi` was only ever
imported for `model_info` on a single, already-known repo (hf_service.fetch_hf_metadata,
downloads._run_model_download). Searching therefore needs its own module.

Two things here are load-bearing and easy to get wrong:

* **Quantisation is only ever encoded in the repo id.** There is no `quantization` field
  anywhere in `GET /api/models` -- the registry infers it implicitly (`flux2-klein-4b` ->
  `quantize=4`) and `mlx-community` encodes it as a name suffix (`-4bit`, `-8bit`,
  `-3bit`, `-bf16`). So filtering on quantisation necessarily means parsing names.
* **`mlx-community` ships a text encoder mislabelled as quantised.** Its
  `krea-2-turbo-mflux-q4` index declares `quantization_level: 4` but has 399 keys, zero
  `.scales`, and 7672MB of shards -- it is bf16. Do not infer bit-depth from that metadata
  field; infer it from the repo id.
"""

from __future__ import annotations

import re
from typing import Any

from huggingface_hub import HfApi

import hf_service
import model_families
from security_pro import redact_upstream_error

DEFAULT_AUTHOR = "mlx-community"
MAX_LIMIT = 100

# Orgs worth offering in the picker. mlx-community is where MLX-ready weights actually
# live, but the families Fred cares about are split across orgs -- there is no Illustrious
# repo in mlx-community at all, so an org-locked browser can never show it.
ORG_CHOICES = [
    {"key": "mlx-community", "label": "mlx-community"},
    {"key": "mflux-community", "label": "mflux-community (mflux layout)"},
    {"key": "all", "label": "All of Hugging Face"},
    {"key": "cagliostrolab", "label": "cagliostrolab"},
    {"key": "black-forest-labs", "label": "black-forest-labs"},
    {"key": "krea", "label": "krea"},
    {"key": "Qwen", "label": "Qwen"},
    {"key": "Ouinche", "label": "Ouinche"},
]

# HF pipeline tags that correspond to something this app can actually generate. Anything
# else -- notably text-to-speech like Ming-omni-tts, which shares a name fragment with the
# Ming image models and was being returned as a "generator" -- is excluded by default.
_IMAGE_PIPELINES = {
    "text-to-image",
    "image-to-image",
    "image-to-text",
    "text-to-video",
    "image-to-video",
    "image-inpainting",
    "image-editing",
    "unconditional-image-generation",
    "fill-mask",
    "inpainting",
}

# Ordered longest-first so "flux.2" wins over "flux", and "illustrious" over a bare "ill".
_ARCHITECTURES: list[tuple[str, str]] = [
    ("fibo-2", "FIBO 2.0"),
    ("fibo2", "FIBO 2.0"),
    ("fibo", "FIBO 2.0"),
    ("flux.3", "FLUX.3"),
    ("flux3", "FLUX.3"),
    ("flux.2", "FLUX.2"),
    ("flux2", "FLUX.2"),
    ("flux.1", "FLUX.1"),
    ("flux1", "FLUX.1"),
    ("flux-dev", "FLUX.1"),
    ("flux-schnell", "FLUX.1"),
    ("krea", "Krea"),
    ("z-image", "Z-Image"),
    ("zimage", "Z-Image"),
    ("dreamlite", "DreamLite"),
    ("anima", "Anima"),
    ("qwen-image", "Qwen-Image"),
    ("qwenimage", "Qwen-Image"),
    ("ming-image", "Ming"),
    ("ming", "Ming"),
    ("illustrious", "Illustrious"),
    ("sdxl", "SDXL"),
    ("xl", "SDXL"),
    ("hunyuan", "Hunyuan"),
    ("auraflow", "AuraFlow"),
    ("pixart", "PixArt"),
    ("cascade", "Cascade"),
    ("sd3", "Stable Diffusion 3"),
    ("stable-diffusion-3", "Stable Diffusion 3"),
    ("sd15", "SD 1.5"),
    ("sd-15", "SD 1.5"),
    ("sd-v1-5", "SD 1.5"),
    ("ltx", "LTX"),
    ("wan", "Wan"),
    ("deepseek", "DeepSeek"),
    ("gemma", "Gemma"),
    ("qwen", "Qwen"),
]

# Upscalers and aux models are listed alongside generators but are not engines. Tagging
# them lets the UI show them without pretending they can be picked as a Generate model.
_UPSCALERS: list[tuple[str, str]] = [
    ("restormer", "Restormer"),
    ("realesrgan", "Real-ESRGAN"),
    ("esrgan", "ESRGAN"),
    ("swinir", "SwinIR"),
    ("dedsr", "Real-ESRGAN"),
    ("upscal", "Upscaler"),
    ("spandrel", "Upscaler"),
]

_LORA_HINTS = ("lora", "lycoris", "locon", "dora")

# Some community mirrors carry no usable metadata at all: mlx-community/Ming-omni-tts-
# 16.8B-A3B-4bit has pipeline_tag=None and tags of just ["safetensors","bailingmm",
# "custom_code","4-bit","region:us"] -- the upstream repo says text-to-speech, the mirror
# says nothing. Name fragments are the last discriminator we have. Deliberately narrow:
# only audio/speech terms, so Ming-Image and Ming-omni-tts can be told apart.
_NON_IMAGE_NAME_HINTS = ("tts", "speech", "asr", "audio", "voice", "whisper")

# Ming-Image renders with a native alpha channel, which is worth surfacing: it is the one
# model family here that can emit transparency the others cannot.
_ALPHA_FAMILIES = {"Ming", "Ming-Image"}

# Literal schemes first, then "<n>bit" forms. Two separate lists on purpose: mixing
# literal labels with "<n>bit" captures in one table invites exactly the KeyError an
# earlier draft of this file had, because only the latter produces a usable group.
_QUANT_LITERALS: list[tuple[str, str]] = [
    (r"(?:^|[-_])mxfp4", "MXFP4"),
    (r"(?:^|[-_])mfp4", "MFP4"),
    (r"(?:^|[-_])xfp4", "XFP4"),
    (r"(?:^|[-_])nf4", "NF4"),
    (r"(?:^|[-_])bf16", "BF16"),
    (r"(?:^|[-_])fp16", "FP16"),
    (r"(?:^|[-_])fp32", "FP32"),
    (r"(?:^|[-_])float16", "FP16"),
    (r"(?:^|[-_])float32", "FP32"),
    (r"(?:^|[-_])bnb", "BNB"),
]

_QUANT_BIT_PATTERNS: list[str] = [
    r"(?:^|[-_])([2-8])[-_]?bit",
    r"(?:^|[-_])q([2-8])(?![a-z0-9])",
    r"(?:^|[-_])int([2-8])(?![a-z0-9])",
    r"(?:^|[-_])(1[2-6])[-_]?bit",
]

_SAFE_NAME = re.compile(r"[^A-Za-z0-9._-]+")


_UNSUPPORTED_LABELS = {
    "sd15": "SD 1.5",
    "sd3": "Stable Diffusion 3",
    "hunyuan": "Hunyuan",
    "auraflow": "AuraFlow",
    "pixart": "PixArt",
    "cascade": "Cascade",
    "wan": "Wan",
    "ltx": "LTX",
    "hidream": "HiDream",
    "kolors": "Kolors",
}


def guess_architecture(repo_id: str, tags: list[str] | None = None) -> tuple[str, str]:
    """Return (canonical key, human label) for a repo id.

    The resolver owns every engine family. ``_ARCHITECTURES`` remains only as the
    fallback for non-engine names the UI still lists (Ming, DeepSeek, Gemma).
    """
    resolved = model_families.resolve_hf_repo(repo_id, tags)
    if resolved is not None:
        if resolved.unsupported:
            return resolved.family, _UNSUPPORTED_LABELS.get(resolved.family, resolved.family)
        label = model_families.FAMILIES[resolved.family].label
        if resolved.subtype:
            label = resolved.subtype.capitalize()
        return resolved.family, label
    haystack = f"{repo_id} {' '.join(tags or [])}".lower()
    for needle, label in _ARCHITECTURES:
        if needle in haystack:
            return label.lower().replace(" ", "-").replace(".", ""), label
    return "other", "Other"


def guess_architecture_subtype(repo_id: str, tags: list[str] | None = None) -> str | None:
    resolved = model_families.resolve_hf_repo(repo_id, tags)
    return resolved.subtype if resolved and not resolved.unsupported else None


def guess_quantization(repo_id: str) -> str | None:
    """Return a display label for the quantisation encoded in the repo id, if any."""
    name = repo_id.split("/")[-1].lower()
    for needle, label in _QUANT_LITERALS:
        if re.search(needle, name):
            return label
    for pattern in _QUANT_BIT_PATTERNS:
        match = re.search(pattern, name)
        if match:
            return f"{match.group(1)}bit"
    return None


def guess_kind(repo_id: str, tags: list[str] | None = None, architecture_label: str = "") -> str:
    """diffusion | lora | upscaler. Kept separate from architecture on purpose."""
    haystack = f"{repo_id} {' '.join(tags or [])}".lower()
    for needle, _ in _UPSCALERS:
        if needle in haystack:
            return "upscaler"
    if any(hint in haystack for hint in _LORA_HINTS):
        return "lora"
    return "diffusion"


def supports_alpha(repo_id: str, architecture_label: str = "") -> bool:
    return architecture_label in _ALPHA_FAMILIES


# Which registry engine, if any, can actually RUN a given repo.
#
# This is the honest answer to "I downloaded it, why can I not pick it?". mflux is a
# diffusion toolkit: it constructs a small, fixed set of pipeline classes. Anything outside
# that set -- every upscaler, every vision-language or TTS model -- is downloadable but not
# executable, and saying so is better than letting the row imply otherwise.
#
# Note upscale.py has no neural upscaler at all (PIL Lanczos + UnsharpMask), so there is no
# Restormer slot to bind to. That is why upscalers resolve to None here rather than being
# quietly accepted.
# Each rule is (required_all, any_one_of, model_id, label). The two groups are separate on
# purpose: "FLUX.2-klein-9B" needs BOTH "klein" and "9b", whereas "z-image-turbo" matches
# EITHER "z-image" or "zimage". Collapsing these into one list and requiring all of them
# silently broke z-image entirely.
_EXECUTABLE_RULES: list[tuple[tuple[str, ...], tuple[str, ...], str, str]] = [
    (("flux", "3"), (), "flux3-klein", "FLUX.3-klein 5.6B"),
    (("flux3",), (), "flux3-klein", "FLUX.3-klein 5.6B"),
    (("schnell",), (), "flux1-schnell", "FLUX.1-schnell"),
    (("klein", "9b"), (), "flux2-klein-9b", "FLUX.2-klein 9B"),
    (("klein", "4b"), (), "flux2-klein-4b", "FLUX.2-klein 4B"),
    (("klein",), (), "flux2-klein-4b", "FLUX.2-klein 4B"),
    ((), ("flux.2", "flux2"), "flux2-klein-4b", "FLUX.2-klein 4B"),
    (("ming", "design", "layer"), (), "ming-image-design-layer", "Ming-Image 0.2 Design Layer 24.9B"),
    (("ming", "design"), (), "ming-image-design", "Ming-Image 0.2 Design 24.9B"),
    ((), ("ideogram",), "ideogram-4.6-dev-fp8", "Ideogram 4.6 Dev Q4"),
    ((), ("ernie-image", "ernie_image", "ernieimage"), "ernie-image-turbo", "ERNIE-Image Turbo 8B"),
    ((), ("z-image", "zimage"), "z-image-turbo", "Z-Image Turbo"),
    ((), ("krea",), "krea2-turbo", "Krea 2 Turbo"),
    ((), ("fibo-2", "fibo2", "fibo"), "fibo2-turbo", "FIBO 2.0 Edit Turbo"),
    (("edit",), ("qwen-image", "qwenimage", "qwen"), "qwen-image-edit", "Qwen-Image Edit"),
    (("turbo",), ("qwen-image", "qwenimage"), "qwen-image-2.1-turbo", "Qwen-Image 2.1 Turbo"),
    ((), ("qwen-image", "qwenimage"), "qwen-image-2.1", "Qwen-Image 2.1"),
    (("kromoss",), (), "kromoss", "Kromoss"),
    (("moss", "base"), (), "moss-image-base", "MOSS-Image-Base"),
    (("moss",), (), "moss-image-sft", "MOSS-Image-SFT"),
    (("anima",), (), "anima-turbo", "Anima Turbo"),
    (("dreamlite",), (), "dreamlite-mobile", "DreamLite Mobile"),
    (("jeveration",), (), "jeveration", "Jeveration"),
    ((), ("rd-flow-64", "rdflow-64", "rd-flow"), "rd-flow-64", "RD Flow 64"),
    # SDXL. These were MISSING, so every SDXL repo in the browser read "Not runnable
    # here" -- including RunDiffusion/Juggernaut-XL-Lightning, the registry's own
    # repo, which the app had already downloaded and shown as INSTALLED. Four
    # engines, so a repo has to be told apart from its siblings; the ordering is
    # most-specific first.
    (("realvis", "xl", "v5", "lightning"), (), "realvis-xl-v5-lightning", "Realvis XL v5 Lightning (MLX)"),
    (("realvis", "xl", "v5"), (), "realvis-xl-v5", "Realvis XL v5 (MLX)"),
    (("juggernaut", "xl", "lightning"), (), "juggernaut-xl-lightning", "Juggernaut XL Lightning (MLX)"),
    (("juggernaut", "xi"), (), "juggernaut-xi", "Juggernaut XI v11 (MLX)"),
    # Generic architecture fallbacks for Civitai/unknown checkpoints.
    # Matched only if no specific rule above matched. Uses arch_hint from checkpoint inspection.
    (("sdxl",), (), "juggernaut-xl-lightning", "SDXL (generic)"),
    (("flux",), (), "flux2-klein-4b", "FLUX (generic)"),
    (("krea",), (), "krea2-turbo", "Krea (generic)"),
    (("z-image",), (), "z-image-turbo", "Z-Image (generic)"),
]

# Names that match a rule above but are not a checkpoint. A ControlNet, a LoRA, a
# VAE or a CoreML conversion of one cannot be loaded as a pipeline, and offering them
# is worse than saying no: the owner pays a multi-gigabyte download to find out.
# `digitalbrain79/juggernaut-xl-lightning-4step-controlnet-coreml-6b` matches the
# juggernaut-xl-lightning rule on every required token, which is how this list came
# to exist.
_NAME_TOKEN_RE = re.compile(r"[^a-z0-9]+")
_NON_CHECKPOINT_TOKENS = frozenset(
    (
        "controlnet",
        "controlnets",
        "coreml",
        "coremls",
        "lora",
        "loras",
        "lycoris",
        "vae",
        "vaes",
        "upscale",
        "upscaler",
        "upscalers",
        "upscaling",
        "embedding",
        "embeddings",
        "embed",
        "embeds",
        # VAEs whose names do not contain the word "vae". `taesdxl` tokenises as one
        # word, so the "vae" entry above never matched it -- and then it satisfied the
        # SDXL rule on its "sd" + "xl" tokens and was offered as a runnable diffusion
        # model. It is a VAE approximation: loading it as a model is exactly the
        # "plausible but wrong" outcome the executable rules exist to prevent.
        "taesd",
        "taesdxl",
        "taesdxl2",
        "eepfn",
        # Language models. `qwen2.5-0.5b-instruct-4bit` is this app's prompt enhancer,
        # not an image model, and "instruct" was not on the list.
        "instruct",
        "tokenizer",
        "tokenizers",
        "mllm",
        "mmproj",
        "clip",
        "t5",
        # Upscalers with their own names; the app upscales with Lanczos.
        "realesr",
        "realesrgan",
        "esrgan",
        "swinir",
        "restormer",
        "codeformer",
        "gfpgan",
        "sam2",
    )
)


def _name_tokens(repo_id: str) -> tuple[str, ...]:
    """Split a repository basename into lowercase alphanumeric tokens."""
    return tuple(token for token in _NAME_TOKEN_RE.split(_stem(repo_id)) if token)


def _non_checkpoint_token(repo_id: str) -> str | None:
    """Return the first token identifying a non-checkpoint artifact."""
    for token in _name_tokens(repo_id):
        if token in _NON_CHECKPOINT_TOKENS:
            return token
    return None


def usable_as(repo_id: str, kind: str = "diffusion", arch_hint: str | None = None) -> tuple[str | None, str]:
    """Return (registry model_id or None, human reason).

    Every generator build in this app is a `model_id == ...` dispatch onto a fixed mflux
    class (generator.py:1846 onwards). A downloaded repo becomes runnable by pointing the
    EXISTING settings.model_paths override at its directory, which feeds `local_arg` ->
    `model_path=`; no generation code has to change. That is the whole mechanism.

    If `arch_hint` is provided (e.g., from inspecting the actual checkpoint), it is used
    to match against executable rules instead of relying solely on the repo name.
    """
    if kind == "upscaler":
        return None, "This app upscales with Lanczos, not a neural model, so upscalers cannot be selected."
    if kind == "lora":
        return None, "LoRAs are registered separately, not as models."
    if kind != "diffusion":
        return None, "Not an image model."
    
    # Reject non-checkpoints BEFORE the rules, so a name that happens to contain
    # every required token cannot be offered as runnable.
    blocked = _non_checkpoint_token(repo_id)
    if blocked:
        return None, f"Not a checkpoint: this is a {blocked}, and it cannot be loaded as a model."

    def _match(stem: str):
        for required, alternatives, model_id, label in _EXECUTABLE_RULES:
            if not all(n in stem for n in required):
                continue
            if alternatives and not any(n in stem for n in alternatives):
                continue
            return model_id, label
        return None

    # The NAME first, the hint only as a fallback.
    #
    # This used to be the other way round: if an arch_hint was present it REPLACED the
    # name, so a coarse inspection result could overwrite a name that was already
    # specific. Measured on the detected-models scan:
    #
    #     Qwen-Image-2.1-mflux-q4   name -> qwen-image-2.1     (right)
    #                              hint "FLUX" -> flux2-klein-4b (wrong)
    #
    # The hint exists to help when a folder is named something opaque, not to overrule
    # a folder that names its own architecture. "FLUX" says nothing that "qwen-image"
    # does not say better.
    stem = _stem(repo_id)
    if "ming" in stem and "mflux" in stem:
        return None, "Flattened mflux Ming exports lack the multi-component MLLM/connector layout required by the Ming engine."
    found = _match(stem)
    if found:
        return found
    if arch_hint:
        found = _match(arch_hint.lower().replace(" ", "-").replace(".", ""))
        if found:
            return found
    return None, "No engine in this app can run this architecture."


def safe_install_name(repo_id: str) -> str:
    """Directory name for a downloaded repo, always inside ASSET_DIR."""
    return _SAFE_NAME.sub("-", repo_id.split("/")[-1]).strip("-") or "model"


_QUANT_SUFFIX = re.compile(
    r"(?:[-_.]?(?:m?fp4|nf4|int[2-8]|q[2-8]|[2-8]bit|1[2-6]bit|bf16|fp16|fp32|float16|float32|bnb))+$"
)


def _stem(repo_id: str) -> str:
    """Repo name with any quantisation suffix stripped, for fuzzy installed matching.

    Exact repo-id equality is the only sound test for "this exact artefact is installed",
    and it is what `installed` reports. The stem is used for a weaker, separately-labelled
    signal: `mlx-community/FLUX.2-Klein-4B-4bit` is a *different* artefact from the
    `black-forest-labs/FLUX.2-klein-4B` the registry actually fetches, so calling it
    installed would be a lie -- but "you already have this model, from another repo" is
    genuinely useful, so it gets its own field.
    """
    name = repo_id.split("/")[-1].lower()
    return _QUANT_SUFFIX.sub("", name).strip("-_.")


def _installed_repo_ids() -> tuple[dict[str, str], dict[str, str]]:
    """Return (repo_id -> model_id, stem -> model_id) for what the app already has.

    Deliberately built from the registry rather than the HF cache: the app only treats a
    model as usable when `GET /api/models` reports installed, and that is driven by
    generator.MODELS. A repo merely sitting in the hub cache is not something the app can
    generate with.
    """
    import generator

    by_repo: dict[str, str] = {}
    by_stem: dict[str, str] = {}
    for model_id, minfo in generator.MODELS.items():
        try:
            repo = generator.model_download_repo(model_id, minfo)
        except Exception:
            continue
        if not repo or str(repo).startswith("local:"):
            continue
        repo = str(repo)
        by_repo[repo] = model_id
        by_stem.setdefault(_stem(repo), model_id)
    return by_repo, by_stem


def _matches(item: dict, architecture: str | None, quantization: str | None, kind: str | None) -> bool:
    if architecture and item.get("architecture") != architecture:
        return False
    if quantization and (item.get("quantization") or "").lower() != quantization.lower():
        return False
    if kind and item.get("kind") != kind:
        return False
    return True


_VALID_SORTS = {"downloads", "likes", "lastModified"}


def _list_models(api, *, author, search, limit, sort):
    """Call HfApi.list_models with only the kwargs this hub version actually accepts.

    The keyword set has churned across releases -- huggingface_hub 1.28.0 has no
    `direction` at all, and the repo venv and the packaged runtime venv can be different
    versions. Passing a stale kwarg raises TypeError, which would otherwise surface as a
    blank browser with a 502 and no clue why.
    """
    import inspect

    supported = set(inspect.signature(api.list_models).parameters)
    wanted = {
        "author": author or None,
        "search": search,
        "limit": limit,
        "sort": sort if sort in _VALID_SORTS else "downloads",
        "direction": -1,          # only on hub versions that still have it
        "full": False,
        "cardData": False,
    }
    kwargs = {k: v for k, v in wanted.items() if k in supported and v is not None}
    return api.list_models(**kwargs)


def _looks_like_image_model(entry, tags: list[str], repo_id: str = "") -> bool | None:
    """True/False when we can tell, None when the repo carries no usable signal.

    `pipeline_tag` is often empty on community repos, so tags are the fallback -- a repo
    tagged text-to-speech or automatic-speech-recognition is not a generator no matter what
    its name suggests. Ming-omni-tts is the case that matters: it shares the "Ming"
    fragment with Ming-Image and was being offered as a downloadable image model.
    """
    pipeline = getattr(entry, "pipeline_tag", None)
    if pipeline:
        return pipeline in _IMAGE_PIPELINES
    haystack = {t.lower() for t in tags}
    if haystack & {"text-to-speech", "automatic-speech-recognition", "text-to-audio", "voice-cloning"}:
        return False
    if haystack & _IMAGE_PIPELINES:
        return True
    name = repo_id.split("/")[-1].lower()
    if any(hint in name for hint in _NON_IMAGE_NAME_HINTS):
        return False
    return None


def search_models(
    search: str | None = None,
    author: str | None = None,
    architecture: str | None = None,
    quantization: str | None = None,
    kind: str | None = None,
    limit: int = 40,
    sort: str = "downloads",
    models_only: bool = True,
) -> dict[str, Any]:
    """Search one Hugging Face organisation and normalise the results for the UI.

    Filtering is applied client-visible-side after normalisation rather than pushed into
    the HF query, because "4bit" and "FLUX.2" are only expressible in a repo *name*. That
    means over-fetching a little and returning facets computed from what actually matched,
    so the dropdowns can only ever offer options that exist.
    """
    author = (author or "").strip() or DEFAULT_AUTHOR
    # author="" means "every org", which is how the Illustrious family is reachable
    # at all. DEFAULT_ORGS would just re-hide it.
    author = "" if author in {"*", "all"} else author
    limit = max(1, min(int(limit or 40), MAX_LIMIT))
    query = (search or "").strip() or None

    api = HfApi(token=hf_service.get_hf_token())
    raw: list[Any] = []
    try:
        raw = list(_list_models(api, author=author, search=query, limit=min(limit * 3, 200), sort=sort))
    except Exception as exc:
        raise RuntimeError(f"Hugging Face search failed: {redact_upstream_error(exc)}") from exc

    installed, installed_by_stem = _installed_repo_ids()
    items: list[dict[str, Any]] = []
    # Facets are computed from the full fetched set, not the filtered page, so switching
    # a filter off cannot leave the user with an empty dropdown.
    facet_source: list[dict[str, Any]] = []
    for entry in raw:
        repo_id = str(getattr(entry, "id", "") or "")
        if not repo_id:
            continue
        tags = [str(t) for t in (getattr(entry, "tags", None) or [])]
        arch_key, arch_label = guess_architecture(repo_id, tags)
        subtype = guess_architecture_subtype(repo_id, tags)
        quant = guess_quantization(repo_id)
        # Named `item_kind`, not `kind`: the parameter of that name is the caller's
        # filter and is read at the bottom of this loop. Assigning to it here made every
        # comparison use the PREVIOUS row's classification, so the kind filter matched
        # everything.
        raw_kind = guess_kind(repo_id, tags, arch_label)
        image_like = _looks_like_image_model(entry, tags, repo_id)
        facet_source.append(
            {
                "architecture": arch_key,
                "architecture_label": arch_label,
                "architecture_subtype": subtype,
                "quantization": quant,
                "kind": raw_kind,
                "is_image_model": image_like,
            }
        )
        if len(items) >= limit:
            continue
        item_kind = raw_kind
        _usable_id, _usable_label = usable_as(repo_id, item_kind)
        if item_kind == "diffusion" and image_like is False:
            # e.g. Ming-omni-tts shares the "Ming" name fragment but is a voice model.
            item_kind = "other"
        if item_kind == "other" and models_only:
            continue
        item = {
            "id": repo_id,
            "repo_id": repo_id,
            "label": repo_id.split("/")[-1],
            "architecture": arch_key,
            "architecture_label": arch_label,
            "architecture_subtype": subtype,
            "quantization": quant,
            "kind": item_kind,
            "supports_alpha": supports_alpha(repo_id, arch_label),
            "downloads": int(getattr(entry, "downloads", 0) or 0),
            "likes": int(getattr(entry, "likes", 0) or 0),
            "pipeline_tag": getattr(entry, "pipeline_tag", None),
            "is_image_model": image_like,
            "tags": tags[:12],
            "updated_at": str(getattr(entry, "lastModified", "") or ""),
            "install_name": safe_install_name(repo_id),
            "usable_as": _usable_id,
            "usable_as_label": _usable_label,
            "installed": repo_id in installed,
            "installed_as": installed.get(repo_id),
            # Weaker, distinct signal: same model, different repo/quantisation.
            "related_installed_as": None if repo_id in installed else installed_by_stem.get(_stem(repo_id)),
        }
        # `kind` here is the caller's filter, unchanged by the loop above.
        if _matches(item, architecture, quantization, kind):
            items.append(item)
    if models_only:
        facet_source = [e for e in facet_source if e["is_image_model"] is not False]

    def facet(field: str) -> list[dict[str, Any]]:
        counts: dict[tuple[str, str], int] = {}
        for entry in facet_source:
            value = entry.get(field)
            if not value:
                continue
            label = entry.get(f"{field}_label") if f"{field}_label" in entry else value
            counts[(value, label)] = counts.get((value, label), 0) + 1
        return [
            {"key": key, "label": label, "count": count}
            for (key, label), count in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0][0]))
        ]

    return {
        "query": query or "",
        "author": author,
        "orgs": ORG_CHOICES,
        "fetched": len(raw),
        "items": items,
        "facets": {
            "architecture": facet("architecture"),
            "quantization": facet("quantization"),
            "kind": facet("kind"),
        },
    }