"""Runtime for Ideogram 4.6's official magic-prompt LoRA.

The converted checkpoint is a standalone Qwen3-VL-8B MLX model with the LoRA
already baked in. It is deliberately separate from the diffusion text encoder:
Ideogram documents that generation must always use the un-adapted encoder.
"""

from __future__ import annotations

import gc
import json
import os
import tempfile
from math import gcd
from pathlib import Path
from typing import Any

from ideogram46_caption import (
    ensure_t2i_quoted_texts,
    normalize_i2i_caption,
    normalize_t2i_caption,
)

DEFAULT_MAX_TOKENS = 4096
DEFAULT_VLM_MAX_SIDE = 1024
_DEFAULT_GEN_CONFIG: dict[str, Any] = {
    "temperature": 0.7,
    "top_p": 0.8,
    "top_k": 20,
    "repetition_penalty": 1.0,
}


class MagicPromptError(RuntimeError):
    pass


def _aspect_ratio(width: int, height: int) -> str:
    w = max(1, int(width))
    h = max(1, int(height))
    if w / h > 6.0:
        return "6:1"
    if h / w > 6.0:
        return "1:6"
    divisor = gcd(w, h) or 1
    return f"{w // divisor}:{h // divisor}"


def _load_generation_config(model_path: Path | None) -> dict[str, Any]:
    config = dict(_DEFAULT_GEN_CONFIG)
    if model_path is None:
        return config
    cfg_path = Path(model_path) / "generation_config.json"
    if not cfg_path.is_file():
        return config
    try:
        raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    except Exception:
        return config
    if not isinstance(raw, dict):
        return config
    for key in ("temperature", "top_p", "repetition_penalty"):
        val = raw.get(key)
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            config[key] = float(val)
    top_k = raw.get("top_k")
    if isinstance(top_k, int) and not isinstance(top_k, bool):
        config["top_k"] = top_k
    return config


def _prepare_vlm_references(
    reference_images: list[str],
    *,
    max_side: int = DEFAULT_VLM_MAX_SIDE,
) -> tuple[list[str], list[str | None], list[Path]]:
    """Compute clamped original aspect ratios and downscale oversized images for VLM input."""
    prepared_paths: list[str] = []
    ratios: list[str | None] = []
    temp_files: list[Path] = []
    for image_path in reference_images:
        try:
            from PIL import Image

            with Image.open(image_path) as image:
                orig_w, orig_h = image.width, image.height
                ratios.append(_aspect_ratio(orig_w, orig_h))
                longest = max(orig_w, orig_h)
                if longest > max_side:
                    scale = max_side / float(longest)
                    new_w = max(1, int(round(orig_w * scale)))
                    new_h = max(1, int(round(orig_h * scale)))
                    resized = image.convert("RGB").resize((new_w, new_h), Image.Resampling.LANCZOS)
                    fd, tmp_name = tempfile.mkstemp(prefix="db-mp-ref-", suffix=".jpg")
                    os.close(fd)
                    tmp_path = Path(tmp_name)
                    resized.save(tmp_path, format="JPEG", quality=90)
                    temp_files.append(tmp_path)
                    prepared_paths.append(str(tmp_path))
                else:
                    prepared_paths.append(image_path)
        except Exception:
            ratios.append(None)
            prepared_paths.append(image_path)
    return prepared_paths, ratios, temp_files


_EDIT_IDENTITY_ANCHOR_GUIDANCE = (
    "\n\nIdentity anchoring (for consistent multi-turn edits): when a person or "
    "character appears in Reference 1 and the request does not ask to change their "
    "identity, content_that_stay_the_same MUST include a "
    "\"character_reference:character_same\" entry that explicitly itemizes every "
    "visible unchanged trait — ethnicity, apparent age, facial structure and "
    "features, skin tone, hair color/length/style, eye and gaze direction, "
    "expression, pose, and all unchanged garments or accessories. Never omit or "
    "generalize ethnic or facial traits."
)


def _image_to_image_system_prompt(base_prompt: str) -> str:
    enabled = os.environ.get(
        "DIFFUSIONBEAR_IDEOGRAM46_MAGIC_PROMPT_IDENTITY_ANCHOR", "1"
    ).strip().lower() not in ("0", "false", "no", "off")
    return f"{base_prompt}{_EDIT_IDENTITY_ANCHOR_GUIDANCE}" if enabled else base_prompt


def _load_system_prompts(model_path: Path) -> dict[str, str]:
    path = model_path / "system_prompts.json"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise MagicPromptError(f"magic-prompt system prompts are missing: {path}") from exc
    try:
        return {
            "text_to_image_brief": data["text_to_image_brief"]["text"],
            "text_to_image_caption": data["text_to_image_caption"]["text"],
            "image_to_image": data["image_to_image"]["text"],
        }
    except KeyError as exc:
        raise MagicPromptError(f"magic-prompt system prompt missing key: {exc}") from exc


def _json_only(text: str) -> dict[str, Any]:
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = stripped.strip("`").strip()
        if stripped.lower().startswith("json"):
            stripped = stripped[4:].strip()
    start = stripped.find("{")
    end = stripped.rfind("}")
    if start < 0 or end <= start:
        raise MagicPromptError(f"magic prompt did not return JSON: {stripped[:200]}")
    try:
        value = json.loads(stripped[start:end + 1])
    except Exception as exc:
        raise MagicPromptError(f"magic prompt returned invalid JSON: {exc}") from exc
    if not isinstance(value, dict):
        raise MagicPromptError("magic prompt JSON is not an object")
    return value


def _format(value: dict[str, Any]) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _chat(
    model,
    processor,
    system: str,
    user: str,
    *,
    images=None,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    gen_config: dict[str, Any] | None = None,
    seed: int | None = None,
) -> str:
    from mlx_vlm.generate import generate
    from mlx_vlm.prompt_utils import apply_chat_template

    cfg = _DEFAULT_GEN_CONFIG if gen_config is None else gen_config
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]
    formatted = apply_chat_template(
        processor,
        model.config,
        messages,
        num_images=len(images or []),
    )
    gen_kwargs: dict[str, Any] = {
        "image": images,
        "max_tokens": max_tokens,
        "temperature": cfg.get("temperature", 0.7),
        "top_k": cfg.get("top_k", 20),
        "top_p": cfg.get("top_p", 0.8),
        "verbose": False,
        "skip_special_tokens": True,
    }
    rep_penalty = cfg.get("repetition_penalty", 1.0)
    if rep_penalty is not None and float(rep_penalty) != 1.0:
        gen_kwargs["repetition_penalty"] = float(rep_penalty)
    if seed is not None:
        gen_kwargs["seed"] = int(seed)
    response = generate(
        model,
        processor,
        formatted,
        **gen_kwargs,
    )
    text = response.text.strip()
    gen_tokens = getattr(response, "generation_tokens", 0) or 0
    if gen_tokens >= max_tokens and not text.rstrip().endswith("}"):
        raise MagicPromptError(f"magic prompt output truncated at max_tokens={max_tokens}")
    return text


def _chat_json(
    model,
    processor,
    system: str,
    user: str,
    *,
    images=None,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    gen_config: dict[str, Any] | None = None,
    seed: int | None = None,
) -> tuple[str, dict[str, Any]]:
    last_exc: Exception | None = None
    for attempt in range(2):
        kwargs: dict[str, Any] = {"images": images, "max_tokens": max_tokens}
        if gen_config is not None:
            kwargs["gen_config"] = gen_config
        if attempt == 0 and seed is not None:
            kwargs["seed"] = seed
        elif attempt > 0 and seed is not None:
            kwargs["seed"] = seed + attempt
        try:
            raw = _chat(model, processor, system, user, **kwargs)
            return raw, _json_only(raw)
        except MagicPromptError as exc:
            last_exc = exc
            if attempt == 0 and (
                "invalid JSON" in str(exc)
                or "did not return JSON" in str(exc)
                or "truncated" in str(exc)
            ):
                continue
            raise
    assert last_exc is not None
    raise last_exc


def _expand_loaded(
    model,
    processor,
    prompts: dict[str, str],
    prompt: str,
    *,
    width: int,
    height: int,
    reference_images: list[str] | None,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    gen_config: dict[str, Any] | None = None,
    seed: int | None = None,
) -> dict[str, Any]:
    ar = _aspect_ratio(width, height)
    if not reference_images:
        brief_raw, brief = _chat_json(
            model,
            processor,
            prompts["text_to_image_brief"],
            f"Aspect ratio: {ar}\nPrompt: {prompt}",
            max_tokens=max_tokens,
            gen_config=gen_config,
            seed=seed,
        )
        brief_prompt = str(brief.get("prompt") or "").strip()
        brief_ar = str(brief.get("aspect_ratio") or ar).strip()
        if not brief_prompt:
            raise MagicPromptError("magic-prompt brief does not contain a prompt")
        caption_raw, caption = _chat_json(
            model,
            processor,
            prompts["text_to_image_caption"],
            f"Aspect ratio: {brief_ar}\nPrompt: {brief_prompt}",
            max_tokens=max_tokens,
            gen_config=gen_config,
            seed=seed,
        )
        caption = normalize_t2i_caption(caption, keep_bboxes=False)
        caption = ensure_t2i_quoted_texts(caption, prompt)
        return {
            "caption": _format(caption),
            "caption_json": caption,
            "brief_raw": brief_raw,
            "brief_json": brief,
            "caption_raw": caption_raw,
            "aspect_ratio": brief_ar,
            "mode": "text_to_image",
        }

    vlm_images, raw_ratios, temp_files = _prepare_vlm_references(
        reference_images, max_side=DEFAULT_VLM_MAX_SIDE
    )
    try:
        ratios = [r if r is not None else ar for r in raw_ratios]
        ratio_lines = "\n".join(
            f"  image {index + 1}: {ratio}"
            for index, ratio in enumerate(ratios)
        )
        user = f"REFERENCE IMAGE ASPECT RATIOS:\n{ratio_lines}\n\nUSER PROMPT:\n{prompt}"
        edit_raw, edit = _chat_json(
            model,
            processor,
            _image_to_image_system_prompt(prompts["image_to_image"]),
            user,
            images=vlm_images,
            max_tokens=max_tokens,
            gen_config=gen_config,
            seed=seed,
        )
    finally:
        for tmp_path in temp_files:
            try:
                tmp_path.unlink(missing_ok=True)
            except Exception:
                pass
    edit = normalize_i2i_caption(edit)
    return {
        "caption": _format(edit),
        "caption_json": edit,
        "edit_raw": edit_raw,
        "aspect_ratio": ar,
        "mode": "image_to_image",
    }


class _LoadedMagicPrompt:
    def __init__(self, model_path: Path):
        import mlx.core as mx
        from mlx_vlm.utils import load

        self._mx = mx
        self.model_path = model_path
        self.prompts = _load_system_prompts(model_path)
        self.gen_config = _load_generation_config(model_path)
        self.model, self.processor = load(str(model_path))

    def close(self):
        self.model = None
        self.processor = None
        gc.collect()
        try:
            self._mx.clear_cache()
        except Exception:
            pass

    def expand(
        self,
        prompt,
        *,
        width,
        height,
        reference_images=None,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        seed: int | None = None,
    ):
        return _expand_loaded(
            self.model,
            self.processor,
            self.prompts,
            prompt,
            width=width,
            height=height,
            reference_images=reference_images,
            max_tokens=max_tokens,
            gen_config=self.gen_config,
            seed=seed,
        )


def expand_text_to_image_batch(
    items: list[dict[str, Any]],
    *,
    model_path: str | Path,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    raise_errors: bool = True,
) -> list[dict[str, Any]]:
    """Expand several text-to-image prompts with one model load."""
    model_path = Path(model_path)
    if not model_path.exists():
        raise MagicPromptError(f"magic-prompt model is not installed: {model_path}")
    loaded = _LoadedMagicPrompt(model_path)
    try:
        results = []
        for item in items:
            try:
                results.append(
                    loaded.expand(
                        str(item["prompt"]),
                        width=int(item["width"]),
                        height=int(item["height"]),
                        max_tokens=max_tokens,
                    )
                )
            except Exception as exc:
                if raise_errors:
                    raise
                results.append({"error": f"{type(exc).__name__}: {exc}"})
        return results
    finally:
        loaded.close()


def expand_text_to_image(
    prompt: str,
    *,
    width: int,
    height: int,
    model_path: str | Path,
    max_tokens: int = DEFAULT_MAX_TOKENS,
) -> dict[str, Any]:
    """Run the official two-LLM text-to-image magic-prompt pipeline."""
    return expand_text_to_image_batch(
        [{"prompt": prompt, "width": width, "height": height}],
        model_path=model_path,
        max_tokens=max_tokens,
    )[0]


def expand_edit(
    prompt: str,
    *,
    width: int,
    height: int,
    model_path: str | Path,
    reference_images: list[str | Path],
    max_tokens: int = DEFAULT_MAX_TOKENS,
) -> dict[str, Any]:
    """Run the official one-LLM image-edit magic-prompt pipeline."""
    if not reference_images:
        raise MagicPromptError("image-edit magic prompt requires reference images")
    model_path = Path(model_path)
    if not model_path.exists():
        raise MagicPromptError(f"magic-prompt model is not installed: {model_path}")
    loaded = _LoadedMagicPrompt(model_path)
    try:
        return loaded.expand(
            prompt,
            width=width,
            height=height,
            reference_images=[str(Path(p)) for p in reference_images],
            max_tokens=max_tokens,
        )
    finally:
        loaded.close()


def converted_model_path(base_checkpoint: str | Path) -> Path:
    return Path(base_checkpoint).expanduser().resolve().parent / "ideogram-4.6-magic-prompt-q4"
