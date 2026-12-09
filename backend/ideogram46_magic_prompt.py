"""Runtime for Ideogram 4.6's official magic-prompt LoRA.

The converted checkpoint is a standalone Qwen3-VL-8B MLX model with the LoRA
already baked in. It is deliberately separate from the diffusion text encoder:
Ideogram documents that generation must always use the un-adapted encoder.
"""

from __future__ import annotations

import gc
import json
from math import gcd
from pathlib import Path
from typing import Any


class MagicPromptError(RuntimeError):
    pass


def _aspect_ratio(width: int, height: int) -> str:
    divisor = gcd(int(width), int(height)) or 1
    return f"{int(width) // divisor}:{int(height) // divisor}"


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


def _chat(model, processor, system: str, user: str, *, images=None, max_tokens=2048) -> str:
    from mlx_vlm.generate import generate
    from mlx_vlm.prompt_utils import apply_chat_template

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
    response = generate(
        model,
        processor,
        formatted,
        image=images,
        max_tokens=max_tokens,
        temperature=0.7,
        top_k=20,
        top_p=0.8,
        seed=0,
        verbose=False,
        skip_special_tokens=True,
    )
    return response.text.strip()


def _expand_loaded(
    model,
    processor,
    prompts: dict[str, str],
    prompt: str,
    *,
    width: int,
    height: int,
    reference_images: list[str] | None,
    max_tokens: int,
) -> dict[str, Any]:
    ar = _aspect_ratio(width, height)
    if not reference_images:
        brief_raw = _chat(
            model,
            processor,
            prompts["text_to_image_brief"],
            f"Aspect ratio: {ar}\nPrompt: {prompt}",
            max_tokens=max_tokens,
        )
        brief = _json_only(brief_raw)
        brief_prompt = str(brief.get("prompt") or "").strip()
        brief_ar = str(brief.get("aspect_ratio") or ar).strip()
        if not brief_prompt:
            raise MagicPromptError("magic-prompt brief does not contain a prompt")
        caption_raw = _chat(
            model,
            processor,
            prompts["text_to_image_caption"],
            f"Aspect ratio: {brief_ar}\nPrompt: {brief_prompt}",
            max_tokens=max_tokens,
        )
        caption = _json_only(caption_raw)
        caption.setdefault("aspect_ratio", brief_ar)
        return {
            "caption": _format(caption),
            "caption_json": caption,
            "brief_raw": brief_raw,
            "brief_json": brief,
            "caption_raw": caption_raw,
            "aspect_ratio": brief_ar,
            "mode": "text_to_image",
        }

    ratios = []
    try:
        from PIL import Image
        for image_path in reference_images:
            with Image.open(image_path) as image:
                ratios.append(_aspect_ratio(image.width, image.height))
    except Exception:
        ratios = [ar for _ in reference_images]
    refs = "\n".join(
        f"Reference {index + 1} aspect ratio: {ratio}"
        for index, ratio in enumerate(ratios)
    )
    user = f"{refs}\nTarget aspect ratio: {ar}\nEdit request: {prompt}"
    edit_raw = _chat(
        model,
        processor,
        prompts["image_to_image"],
        user,
        images=reference_images,
        max_tokens=max_tokens,
    )
    edit = _json_only(edit_raw)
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
        self.model, self.processor = load(str(model_path))

    def close(self):
        self.model = None
        self.processor = None
        gc.collect()
        try:
            self._mx.clear_cache()
        except Exception:
            pass

    def expand(self, prompt, *, width, height, reference_images=None, max_tokens=2048):
        return _expand_loaded(
            self.model,
            self.processor,
            self.prompts,
            prompt,
            width=width,
            height=height,
            reference_images=reference_images,
            max_tokens=max_tokens,
        )


def expand_text_to_image_batch(
    items: list[dict[str, Any]],
    *,
    model_path: str | Path,
    max_tokens: int = 2048,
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
    max_tokens: int = 2048,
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
    max_tokens: int = 2048,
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
