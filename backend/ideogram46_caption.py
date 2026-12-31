"""Clean-room JSON caption normalization and validation for Ideogram 4.6.

Enforces the canonical schema expected by Ideogram 4.6's text encoder for both
text-to-image (T2I) captions and image-to-image (I2I) instruction captions.
"""

from __future__ import annotations

import json
import re
from typing import Any

_T2I_ELEMENT_KEYS = ("type", "bbox", "text", "desc", "color_palette")
_I2I_CAPTION_KEYS = (
    "high_level_instruction",
    "content_change_instructions",
    "content_that_stay_the_same",
    "style_change_instructions",
    "style_that_stay_the_same",
)
_I2I_LIST_KEYS = _I2I_CAPTION_KEYS[1:]
_I2I_ENTRY_KEYS = ("type", "desc")
_HEX_COLOR_RE = re.compile(r"^#[0-9a-fA-F]{6}$")
_UNICODE_ESCAPE_RE = re.compile(r"\\u[0-9a-fA-F]{4}")
_QUOTED_TEXT_RE = re.compile(
    r'"([^"\r\n]{1,120})"|\u201c([^\u201d\r\n]{1,120})\u201d|\u00ab([^\u00bb\r\n]{1,120})\u00bb'
)


def extract_quoted_texts(prompt: str) -> list[str]:
    """Extract unique non-empty literal quoted strings (up to 120 chars) in order."""
    if not isinstance(prompt, str) or not prompt:
        return []
    found: list[str] = []
    seen: set[str] = set()
    for match in _QUOTED_TEXT_RE.finditer(prompt):
        raw = next((g for g in match.groups() if g is not None), "")
        cleaned = raw.strip()
        if not cleaned:
            continue
        key = cleaned.casefold()
        if key in seen:
            continue
        seen.add(key)
        found.append(cleaned)
    return found


def ensure_t2i_quoted_texts(caption: dict[str, Any], original_prompt: str) -> dict[str, Any]:
    """Ensure every literal quoted text in ``original_prompt`` exists as a ``type='text'`` element."""
    quoted = extract_quoted_texts(original_prompt)
    if not quoted:
        return caption

    comp = caption.get("compositional_deconstruction")
    if isinstance(comp, dict):
        elements = list(comp.get("elements")) if isinstance(comp.get("elements"), list) else []
        comp_is_list = False
    elif isinstance(comp, list):
        elements = list(comp)
        comp_is_list = True
    else:
        elements = []
        comp_is_list = False

    existing_texts: list[str] = []
    for item in elements:
        if isinstance(item, dict) and str(item.get("type") or "").strip().lower() == "text":
            txt = str(item.get("text") or "").strip()
            if txt:
                existing_texts.append(txt.casefold())

    missing: list[dict[str, str]] = []
    for literal in quoted:
        needle = literal.casefold()
        if any(needle == existing or needle in existing for existing in existing_texts):
            continue
        missing.append(
            {
                "type": "text",
                "text": literal,
                "desc": f'Exact text reading "{literal}" clearly rendered as described in the prompt.',
            }
        )
        existing_texts.append(needle)

    if not missing:
        return caption

    result = dict(caption)
    updated_elements = elements + missing
    if comp_is_list:
        result["compositional_deconstruction"] = updated_elements
    elif isinstance(comp, dict):
        new_comp = dict(comp)
        new_comp["elements"] = updated_elements
        result["compositional_deconstruction"] = new_comp
    else:
        result["compositional_deconstruction"] = {"elements": updated_elements}
    return result


def _reorder_keys(mapping: dict[str, Any], key_order: tuple[str, ...]) -> dict[str, Any]:
    ordered: dict[str, Any] = {}
    for key in key_order:
        if key in mapping:
            ordered[key] = mapping[key]
    for key, value in mapping.items():
        if key not in ordered:
            ordered[key] = value
    return ordered


def normalize_t2i_caption(data: dict[str, Any], *, keep_bboxes: bool = False) -> dict[str, Any]:
    """Return a normalized T2I caption dict suitable for Ideogram 4.6.

    Removes ``aspect_ratio``, drops ``bbox`` entries unless ``keep_bboxes`` is
    True, and reorders keys inside ``compositional_deconstruction`` items to
    the canonical order.
    """
    result: dict[str, Any] = {}
    for key, value in data.items():
        if key == "aspect_ratio":
            continue
        if key == "compositional_deconstruction" and isinstance(value, list):
            result[key] = _normalize_t2i_elements(value, keep_bboxes=keep_bboxes)
        elif key == "compositional_deconstruction" and isinstance(value, dict):
            comp_dict = dict(value)
            if isinstance(comp_dict.get("elements"), list):
                comp_dict["elements"] = _normalize_t2i_elements(
                    comp_dict["elements"], keep_bboxes=keep_bboxes
                )
            result[key] = comp_dict
        else:
            result[key] = value
    return result


def _normalize_t2i_elements(items: list[Any], *, keep_bboxes: bool) -> list[Any]:
    normalized_items: list[Any] = []
    for item in items:
        if isinstance(item, dict):
            cleaned = {k: v for k, v in item.items() if keep_bboxes or k != "bbox"}
            normalized_items.append(_reorder_keys(cleaned, _T2I_ELEMENT_KEYS))
        else:
            normalized_items.append(item)
    return normalized_items


def normalize_i2i_caption(data: dict[str, Any]) -> dict[str, Any]:
    """Return a normalized I2I caption dict strictly shaped as ``{"instruction_caption": ...}``.

    Drops wrapper keys such as ``target_canvas`` and orders both top-level
    ``instruction_caption`` keys and list-entry keys canonically.
    """
    if isinstance(data.get("instruction_caption"), dict):
        raw_inner = data["instruction_caption"]
    elif any(key in data for key in _I2I_CAPTION_KEYS):
        raw_inner = {k: v for k, v in data.items() if k != "target_canvas"}
    else:
        return dict(data)

    inner: dict[str, Any] = {}
    for key, value in raw_inner.items():
        if key in _I2I_LIST_KEYS and isinstance(value, list):
            normalized_entries: list[Any] = []
            for entry in value:
                if isinstance(entry, dict):
                    normalized_entries.append(_reorder_keys(entry, _I2I_ENTRY_KEYS))
                else:
                    normalized_entries.append(entry)
            inner[key] = normalized_entries
        else:
            inner[key] = value
    return {"instruction_caption": _reorder_keys(inner, _I2I_CAPTION_KEYS)}


def _validate_bbox(bbox: Any, prefix: str) -> list[str]:
    if not isinstance(bbox, list) or len(bbox) != 4:
        return [f"{prefix}.bbox must be a list of 4 integers [ymin, xmin, ymax, xmax]"]
    if not all(isinstance(v, int) and not isinstance(v, bool) for v in bbox):
        return [f"{prefix}.bbox values must be integers"]
    ymin, xmin, ymax, xmax = bbox
    errors: list[str] = []
    if not (0 <= ymin < ymax <= 1000):
        errors.append(f"{prefix}.bbox vertical bounds invalid: {bbox} (expected 0 <= ymin < ymax <= 1000)")
    if not (0 <= xmin < xmax <= 1000):
        errors.append(f"{prefix}.bbox horizontal bounds invalid: {bbox} (expected 0 <= xmin < xmax <= 1000)")
    return errors


def _validate_palette(palette: Any, prefix: str) -> list[str]:
    if not isinstance(palette, list):
        return [f"{prefix}.color_palette must be a list of #RRGGBB hex strings"]
    issues: list[str] = []
    for idx, color in enumerate(palette):
        if not isinstance(color, str) or not _HEX_COLOR_RE.match(color):
            issues.append(f"{prefix}.color_palette[{idx}] invalid hex color: {color!r}")
    return issues


def validate_caption(data: dict[str, Any]) -> list[str]:
    """Validate a parsed T2I or I2I caption dict and return issue strings."""
    if not isinstance(data, dict):
        return ["caption must be a JSON object"]

    issues: list[str] = []
    if "instruction_caption" in data:
        if "target_canvas" in data:
            issues.append("unexpected top-level key 'target_canvas' in I2I caption")
        stray = [k for k in data.keys() if k not in ("instruction_caption", "target_canvas")]
        for key in stray:
            issues.append(f"unexpected top-level key {key!r} in I2I caption")
        inner = data["instruction_caption"]
        if not isinstance(inner, dict):
            issues.append("'instruction_caption' must be an object")
            return issues
        high_level = inner.get("high_level_instruction")
        if not isinstance(high_level, str) or not high_level.strip():
            issues.append("instruction_caption.high_level_instruction must be a non-empty string")
        for list_key in _I2I_LIST_KEYS:
            if list_key not in inner:
                continue
            entries = inner[list_key]
            if not isinstance(entries, list):
                issues.append(f"instruction_caption.{list_key} must be a list")
                continue
            for idx, entry in enumerate(entries):
                if not isinstance(entry, dict):
                    issues.append(f"instruction_caption.{list_key}[{idx}] must be an object")
                    continue
                if not isinstance(entry.get("type"), str) or not entry["type"].strip():
                    issues.append(f"instruction_caption.{list_key}[{idx}].type must be a non-empty string")
                if not isinstance(entry.get("desc"), str) or not entry["desc"].strip():
                    issues.append(f"instruction_caption.{list_key}[{idx}].desc must be a non-empty string")
        return issues

    # T2I caption validation
    if "aspect_ratio" in data:
        issues.append("unexpected top-level key 'aspect_ratio' in T2I caption")
    high_level = data.get("high_level_description")
    if not isinstance(high_level, str) or not high_level.strip():
        issues.append("high_level_description must be a non-empty string")
    comp = data.get("compositional_deconstruction")
    if comp is not None:
        if isinstance(comp, dict):
            elements = comp.get("elements")
            if elements is not None and not isinstance(elements, list):
                issues.append("compositional_deconstruction.elements must be a list")
                elements = None
            item_prefix = "compositional_deconstruction.elements"
        elif isinstance(comp, list):
            elements = comp
            item_prefix = "compositional_deconstruction"
        else:
            issues.append("compositional_deconstruction must be a list or an object with 'elements'")
            elements = None
            item_prefix = "compositional_deconstruction"
        if elements is not None:
            for idx, item in enumerate(elements):
                prefix = f"{item_prefix}[{idx}]"
                if not isinstance(item, dict):
                    issues.append(f"{prefix} must be an object")
                    continue
                if "bbox" in item:
                    issues.extend(_validate_bbox(item["bbox"], prefix))
                if "color_palette" in item:
                    issues.extend(_validate_palette(item["color_palette"], prefix))
    return issues


def validate_caption_raw(raw: str) -> list[str]:
    """Validate a raw JSON caption string, including non-ASCII UTF-8 escape checks."""
    issues: list[str] = []
    for match in _UNICODE_ESCAPE_RE.finditer(raw):
        try:
            codepoint = int(match.group(0)[2:], 16)
        except ValueError:
            continue
        if codepoint >= 0x80:
            issues.append(f"found escaped non-ASCII sequence {match.group(0)}; use UTF-8 ensure_ascii=False")
            break
    try:
        parsed = json.loads(raw)
    except Exception as exc:
        issues.append(f"invalid JSON: {exc}")
        return issues
    issues.extend(validate_caption(parsed))
    return issues
