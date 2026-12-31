"""
BFL FLUX.3-klein Spatial Box Composer & Coordinate Engine.
Adheres strictly to Black Forest Labs' official FLUX.3-klein protocol:
- [ymin, xmin, ymax, xmax] on a 0..1000 integer grid (Vertical Y first, Horizontal X second).
- Sorted left-to-right (xmin), then top-to-bottom (ymin).
- Noun IDs: <noun>_<index> (e.g. hat_1, clock_2).
- Verbatim Text IDs: <Lang>_Text_<index> (e.g. En_Text_1, Fr_Text_2).
- T2I and Image Editing (ref_image_0) prompt synthesis and serialization.
"""
from __future__ import annotations

import json
import math
import re
from typing import Any, Dict, List, Optional

_STOP_WORDS = {
    "a", "an", "the", "this", "that", "these", "those",
    "with", "of", "in", "on", "at", "to", "from", "for",
    "and", "or", "but", "is", "are", "was", "were", "be",
    "holding", "wearing", "sitting", "standing", "lying",
    "some", "very", "extremely", "detailed", "clean", "smooth",
    "ultra", "macro", "close", "up", "shot", "render", "photo",
}


def validate_and_clamp_bbox(bbox: Any) -> List[int]:
    """
    Validate, clamp to 0..1000, and ensure ymin <= ymax and xmin <= xmax.
    Input must be a sequence of 4 numbers [ymin, xmin, ymax, xmax].
    """
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        return [0, 0, 1000, 1000]

    try:
        coords = [int(round(float(v))) for v in bbox]
    except (ValueError, TypeError):
        return [0, 0, 1000, 1000]

    # Clamp to 0..1000
    ymin = max(0, min(1000, coords[0]))
    xmin = max(0, min(1000, coords[1]))
    ymax = max(0, min(1000, coords[2]))
    xmax = max(0, min(1000, coords[3]))

    # Ensure min <= max
    if ymin > ymax:
        ymin, ymax = ymax, ymin
    if xmin > xmax:
        xmin, xmax = xmax, xmin

    # A degenerate axis renders an invisible box (and a zero-height MOSS
    # layout item). Widen it by one unit, stepping inward at the canvas edge.
    if ymin == ymax:
        ymin, ymax = (ymin - 1, ymin) if ymin >= 1000 else (ymin, ymin + 1)
    if xmin == xmax:
        xmin, xmax = (xmin - 1, xmin) if xmin >= 1000 else (xmin, xmin + 1)

    return [ymin, xmin, ymax, xmax]


def extract_id_from_desc(
    desc: str,
    kind: str = "object",
    index: int = 1,
    lang: str = "En"
) -> str:
    """
    Generate clean BFL identifier:
    - Text kind: <Lang>_Text_<index> (e.g. En_Text_1)
    - Object kind: Extracts the head noun from description (e.g. "cowboy hat" -> hat_1)
    """
    idx = max(1, int(index))
    if kind == "text":
        lang_code = (lang or "En").capitalize()
        return f"{lang_code}_Text_{idx}"

    if not desc or not isinstance(desc, str):
        return f"object_{idx}"

    # Extract words
    tokens = re.findall(r"[A-Za-z0-9]+", desc.lower())
    meaningful = [t for t in tokens if t not in _STOP_WORDS and not t.isdigit()]

    if not meaningful:
        return f"object_{idx}"

    # In English noun phrases, the head noun is usually the last word
    head_noun = meaningful[-1]
    return f"{head_noun}_{idx}"


def compose_flux3_bbox_prompt(
    global_prompt: str,
    boxes: List[Dict[str, Any]],
    has_reference: bool = False
) -> str:
    """
    Compose final BFL single-line prompt with structured bounding box payload.
    Supports both:
    1. T2I Format (has_reference=False):
       <caption_with_<id>> [{"id": "...", "bbox": [...], "desc": "..."}]
    2. Image Editing Format (has_reference=True):
       <instruction_with_<id>_and_<ref_image_0>> [{"id": "...", "from": "...", "src_bbox": [...], "tgt_bbox": [...], "desc": "..."}]

    Idempotent: any existing trailing JSON array payload is stripped first so
    calling this function multiple times never duplicates payloads.
    """
    if not boxes:
        return (global_prompt or "").strip()

    # Strip any trailing JSON list payload from previous compositions to ensure
    # idempotency. Only a payload that really is a box list is removed, so a
    # prompt that happens to end in some other JSON array keeps its text.
    candidate = (global_prompt or "").rstrip()
    match = re.search(r"\[\s*\{[\s\S]*\}\s*\]\s*$", candidate)
    if match:
        try:
            payload = json.loads(match.group(0))
        except ValueError:
            payload = None
        if isinstance(payload, list) and all(
                isinstance(item, dict) and ("bbox" in item or "tgt_bbox" in item)
                for item in payload):
            candidate = candidate[:match.start()]
    clean_prompt = candidate.strip()

    if not has_reference:
        # T2I Mode
        prepared_boxes = []
        for i, b in enumerate(boxes, start=1):
            box_id = b.get("id") or extract_id_from_desc(
                b.get("desc", ""),
                kind=b.get("kind", "object"),
                index=i,
                lang=b.get("lang", "En")
            )
            raw_bbox = b.get("bbox") or b.get("tgt_bbox") or [0, 0, 1000, 1000]
            bbox = validate_and_clamp_bbox(raw_bbox)
            desc = (b.get("desc") or "").strip()
            prepared_boxes.append({
                "id": box_id,
                "bbox": bbox,
                "desc": desc,
            })

        # Sort left-to-right (xmin), then top-to-bottom (ymin)
        prepared_boxes.sort(key=lambda x: (x["bbox"][1], x["bbox"][0]))

        # Synthesize or augment global prompt
        all_ids = [b["id"] for b in prepared_boxes]
        if not clean_prompt:
            id_list = " and ".join(f"<{b_id}>" for b_id in all_ids)
            clean_prompt = f"A high quality image featuring {id_list}."
        else:
            missing_ids = [b_id for b_id in all_ids if f"<{b_id}>" not in clean_prompt]
            if missing_ids:
                suffix = ", featuring " + ", ".join(f"<{b_id}>" for b_id in missing_ids)
                clean_prompt = clean_prompt.rstrip(". ") + suffix + "."

        payload_json = json.dumps(prepared_boxes, ensure_ascii=False)
        return f"{clean_prompt} {payload_json}"

    else:
        # Image Editing Mode (with ref_image_0, ref_image_1, etc.)
        prepared_boxes = []
        for i, b in enumerate(boxes, start=1):
            action = b.get("action", "add")
            box_id = b.get("id") or extract_id_from_desc(
                b.get("desc", ""),
                kind=b.get("kind", "object"),
                index=i,
                lang=b.get("lang", "En")
            )
            desc = (b.get("desc") or "").strip()

            from_source = b.get("from")
            if not from_source:
                desc_lower = desc.lower()
                ref_match = re.search(r"\bref_image_(\d+)\b", desc_lower)
                if ref_match:
                    from_source = f"ref_image_{ref_match.group(1)}"
                elif action in ("remove", "move"):
                    from_source = "ref_image_0"
                else:
                    from_source = "target"

            # Resolve coordinates defensively regardless of whether caller sent
            # generic `bbox` or explicit `src_bbox` / `tgt_bbox`.
            if action == "remove":
                raw_src = b.get("src_bbox") or b.get("bbox")
                raw_tgt = b.get("tgt_bbox")
            elif action == "move":
                raw_src = b.get("src_bbox") or b.get("bbox")
                raw_tgt = b.get("tgt_bbox") or b.get("bbox")
            else:
                # add / replace / object / text / default
                raw_src = b.get("src_bbox")
                raw_tgt = b.get("tgt_bbox") or b.get("bbox")

            src_bbox = validate_and_clamp_bbox(raw_src) if raw_src else None
            tgt_bbox = validate_and_clamp_bbox(raw_tgt) if raw_tgt else None

            prepared_boxes.append({
                "id": box_id,
                "from": from_source,
                "src_bbox": src_bbox,
                "tgt_bbox": tgt_bbox,
                "desc": desc,
            })

        # Sort by primary active coordinate
        def _sort_key(item):
            coord = item["tgt_bbox"] or item["src_bbox"] or [0, 0, 1000, 1000]
            return (coord[1], coord[0])

        prepared_boxes.sort(key=_sort_key)

        all_ids = [b["id"] for b in prepared_boxes]
        if not clean_prompt:
            actions_summary = ", ".join(f"modify <{b['id']}>" for b in prepared_boxes)
            clean_prompt = f"Modify <ref_image_0>: {actions_summary}."
        else:
            if not any(f"<ref_image_{k}>" in clean_prompt for k in range(10)):
                clean_prompt = f"Modify <ref_image_0>: {clean_prompt}"
            missing_ids = [b_id for b_id in all_ids if f"<{b_id}>" not in clean_prompt]
            if missing_ids:
                clean_prompt = clean_prompt.rstrip(". ") + f" with {', '.join(f'<{b_id}>' for b_id in missing_ids)}."

        payload_json = json.dumps(prepared_boxes, ensure_ascii=False)
        return f"{clean_prompt} {payload_json}"


def serialize_moss_boxes(
    boxes: List[Dict[str, Any]],
    width: int = 1024,
    height: int = 1024,
    summary_caption: str = "",
    meta: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """
    Serialize spatial boxes into official OpenMOSS MOSS-Image structured JSON layout.
    Schema:
    {
      "summary": {
        "meta": meta or ["scene"],
        "canvas": "single",
        "caption": summary_caption
      },
      "items": [
        {
          "label": "text" | "object",
          "caption": "...",
          "text": "...", # optional, only when label is text
          "bbox": [ymin, xmin, ymax, xmax] # abs_centralized: [-H/2..H/2, -W/2..W/2]
        }
      ],
      "bbox_coord_space": "abs_centralized",
      "bbox_format": "yxyx"
    }
    """
    w = float(width or 1024)
    h = float(height or 1024)
    items: List[Dict[str, Any]] = []

    for i, b in enumerate(boxes, start=1):
        raw_bbox = b.get("bbox") or b.get("tgt_bbox") or [0, 0, 1000, 1000]
        y1, x1, y2, x2 = validate_and_clamp_bbox(raw_bbox)

        # Transform 0..1000 normalized grid to abs_centralized coordinates.
        # Canvas center is (0, 0). Expand fractional edges outward so a box
        # never shrinks by a pixel; this matches the official MOSS compiler.
        ymin_c = math.floor(round(y1 * h / 1000.0, 9)) - int(h) // 2
        xmin_c = math.floor(round(x1 * w / 1000.0, 9)) - int(w) // 2
        ymax_c = math.ceil(round(y2 * h / 1000.0, 9)) - int(h) // 2
        xmax_c = math.ceil(round(x2 * w / 1000.0, 9)) - int(w) // 2

        desc = (b.get("desc") or "").strip()
        kind = b.get("kind") or "object"
        is_text = kind == "text" or (desc.startswith('"') and desc.endswith('"'))

        if is_text:
            text_val = desc.strip('"').strip()
            item_entry: Dict[str, Any] = {
                "label": "text",
                "caption": desc or text_val,
                "text": text_val,
                "bbox": [ymin_c, xmin_c, ymax_c, xmax_c],
            }
        else:
            item_entry = {
                "label": "object",
                "caption": desc or f"object_{i}",
                "bbox": [ymin_c, xmin_c, ymax_c, xmax_c],
            }

        items.append(item_entry)

    # Keep the order the user drew the boxes in. MOSS layout JSON treats
    # item order as meaningful; FLUX.3 has its own sorted protocol elsewhere.

    return {
        "summary": {
            "meta": meta or ["scene"],
            "canvas": "single",
            "caption": summary_caption or "",
        },
        "items": items,
        "bbox_coord_space": "abs_centralized",
        "bbox_format": "yxyx",
    }


def compose_moss_bbox_prompt(
    global_prompt: str,
    boxes: List[Dict[str, Any]],
    width: int = 1024,
    height: int = 1024,
) -> str:
    """
    Compose final MOSS-Image layout JSON string from prompt and spatial boxes.
    If no boxes, returns global_prompt unchanged.
    """
    if not boxes:
        return global_prompt or ""

    clean_caption = (global_prompt or "").strip()
    layout = serialize_moss_boxes(
        boxes=boxes,
        width=width,
        height=height,
        summary_caption=clean_caption,
    )
    return json.dumps(layout, ensure_ascii=False, separators=(",", ":"))


def parse_moss_boxes(
    moss_json_or_str: Any,
    width: int = 1024,
    height: int = 1024,
) -> List[Dict[str, Any]]:
    """
    Parse MOSS-Image layout JSON back into DiffusionBear 0..1000 grid boxes.
    """
    if isinstance(moss_json_or_str, str):
        try:
            data = json.loads(moss_json_or_str)
        except Exception:
            return []
    elif isinstance(moss_json_or_str, dict):
        data = moss_json_or_str
    else:
        return []

    items = data.get("items")
    if not isinstance(items, list):
        return []

    w = float(width or 1024)
    h = float(height or 1024)
    coord_space = data.get("bbox_coord_space", "abs_centralized")
    result: List[Dict[str, Any]] = []

    for idx, item in enumerate(items):
        if not isinstance(item, dict):
            continue
        raw_bbox = item.get("bbox") or [0, 0, 0, 0]
        if not isinstance(raw_bbox, (list, tuple)) or len(raw_bbox) != 4:
            continue

        if coord_space == "abs_centralized":
            y1 = int(round(((raw_bbox[0] + h / 2.0) / h) * 1000.0))
            x1 = int(round(((raw_bbox[1] + w / 2.0) / w) * 1000.0))
            y2 = int(round(((raw_bbox[2] + h / 2.0) / h) * 1000.0))
            x2 = int(round(((raw_bbox[3] + w / 2.0) / w) * 1000.0))
        else:
            y1, x1, y2, x2 = raw_bbox

        clamped = validate_and_clamp_bbox([y1, x1, y2, x2])
        label = item.get("label", "object")
        desc = item.get("text") or item.get("caption") or ""
        box_id = f"{label}_{idx + 1}"

        result.append({
            "uid": f"moss_box_{idx}_{box_id}",
            "id": box_id,
            "bbox": clamped,
            "desc": desc,
            "kind": "text" if label == "text" else "object",
            "action": "object",
        })

    return result


def _reduced_aspect_ratio(width: int = 1024, height: int = 1024) -> str:
    w = max(1, int(width or 1024))
    h = max(1, int(height or 1024))
    divisor = math.gcd(w, h) or 1
    return f"{w // divisor}:{h // divisor}"


def _bbox_spatial_phrase(bbox: List[int]) -> str:
    """Turn a 0..1000 [ymin, xmin, ymax, xmax] box into natural placement cues."""
    ymin, xmin, ymax, xmax = bbox
    cy = (ymin + ymax) / 2.0
    cx = (xmin + xmax) / 2.0
    h = max(1, ymax - ymin)
    w = max(1, xmax - xmin)
    area = (w * h) / 1_000_000.0

    full_h = h >= 750
    full_w = w >= 750
    v_zone = "top" if cy < 333 else ("bottom" if cy > 667 else "middle")
    h_zone = "left" if cx < 333 else ("right" if cx > 667 else "center")

    if full_w and full_h:
        region = "filling the frame"
    elif full_w:
        region = f"across the {v_zone} of the frame"
    elif full_h:
        if h_zone == "center":
            region = "down the center of the frame"
        else:
            region = f"along the {h_zone} side of the frame"
    elif v_zone == "middle" and h_zone == "center":
        region = "in the center of the frame"
    elif v_zone == "middle":
        region = f"on the {h_zone} side of the frame"
    else:
        region = f"in the {v_zone} {h_zone} of the frame"

    if area >= 0.30:
        scale = "prominently positioned"
    elif area <= 0.06:
        scale = "compactly placed"
    else:
        scale = "positioned"
    return f"{scale} {region}"


def _has_spatial_cue(text: str) -> bool:
    low = (text or "").lower()
    return any(
        cue in low
        for cue in (
            "of the frame",
            "filling the frame",
            "positioned in the",
            "placed across the",
            "along the left",
            "along the right",
        )
    )


def serialize_ideogram_boxes(
    boxes: List[Dict[str, Any]],
    width: int = 1024,
    height: int = 1024,
    high_level_description: str = "",
    background: str = "",
    existing_json: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Serialize spatial boxes into Ideogram 4.6 structured JSON prompt schema.

    Designed to work cleanly with Ideogram 4.6 even WITHOUT Magic Prompt:
    - Always emits non-empty `high_level_description` and `background`.
    - Enriches short box labels with natural-language placement cues derived
      from `[ymin, xmin, ymax, xmax]` alongside the explicit `bbox` array.
    - Supports both `kind="text"` and quick quoted / `text:` labels.
    """
    elements: List[Dict[str, Any]] = []
    summary_parts: List[str] = []

    for i, b in enumerate(boxes, start=1):
        raw_bbox = b.get("bbox") or b.get("tgt_bbox") or b.get("src_bbox") or [0, 0, 1000, 1000]
        bbox = validate_and_clamp_bbox(raw_bbox)
        desc = (b.get("desc") or "").strip()
        kind = (b.get("kind") or "object").strip().lower()
        spatial_phrase = _bbox_spatial_phrase(bbox)

        text_prefix = re.match(r"^(?:text|texte)\s*:\s*(.+)$", desc, flags=re.IGNORECASE)
        is_quoted = len(desc) >= 2 and (
            (desc.startswith('"') and desc.endswith('"'))
            or (desc.startswith("'") and desc.endswith("'"))
        )
        is_text = kind == "text" or is_quoted or bool(text_prefix)

        if is_text:
            raw_text = text_prefix.group(1).strip() if text_prefix else desc
            text_val = raw_text.strip('"\'').strip()
            if text_val:
                el_desc = (
                    desc
                    if _has_spatial_cue(desc)
                    else f'Clearly legible display text reading "{text_val}", {spatial_phrase}.'
                )
                summary_parts.append(f'text "{text_val}" {spatial_phrase}')
            else:
                el_desc = f"Clearly legible display text, {spatial_phrase}."
                summary_parts.append(f"display text {spatial_phrase}")
            el: Dict[str, Any] = {
                "type": "text",
                "text": text_val,
                "bbox": bbox,
                "desc": el_desc,
            }
        else:
            fallback = (b.get("id") or f"object_{i}").strip()
            base_desc = desc or fallback
            el_desc = (
                base_desc
                if _has_spatial_cue(base_desc)
                else f"{base_desc.rstrip('.')}, {spatial_phrase}."
            )
            summary_parts.append(f"{base_desc.rstrip('.')} {spatial_phrase}")
            el = {
                "type": "obj",
                "bbox": bbox,
                "desc": el_desc,
            }
        elements.append(el)

    existing = existing_json if isinstance(existing_json, dict) else {}
    existing_comp = existing.get("compositional_deconstruction")
    if not isinstance(existing_comp, dict):
        existing_comp = {}

    raw_summary = (
        high_level_description.strip()
        if isinstance(high_level_description, str) and high_level_description.strip()
        else str(existing.get("high_level_description") or "").strip()
    )
    if existing_json is not None and raw_summary:
        # Preserve user-edited JSON high_level_description verbatim (idempotent)
        summary = raw_summary
    elif raw_summary and summary_parts:
        summary = f"{raw_summary.rstrip('. ')}, featuring {', '.join(summary_parts)}."
    elif raw_summary:
        summary = raw_summary
    elif summary_parts:
        summary = f"A detailed composition featuring {', '.join(summary_parts)}."
    else:
        summary = ""

    bg = (
        background.strip()
        if isinstance(background, str) and background.strip()
        else str(existing_comp.get("background") or "").strip()
    )
    if not bg:
        if raw_summary:
            bg = f"Cohesive scene background matching: {raw_summary.rstrip('.')}."
        else:
            bg = "Clean, cohesive studio background."

    payload: Dict[str, Any] = {
        "aspect_ratio": _reduced_aspect_ratio(width, height),
        "high_level_description": summary,
    }
    if isinstance(existing.get("style_description"), dict):
        payload["style_description"] = existing["style_description"]
    payload["compositional_deconstruction"] = {
        "background": bg,
        "elements": elements,
    }
    return payload


def compose_ideogram_bbox_prompt(
    global_prompt: str,
    boxes: List[Dict[str, Any]],
    width: int = 1024,
    height: int = 1024,
) -> str:
    """
    Compose Ideogram 4.6 structured JSON prompt from global prompt + spatial boxes.

    Idempotent: if `global_prompt` is already an Ideogram JSON object, its
    `high_level_description`, `style_description`, and `background` are preserved
    while `aspect_ratio` and `compositional_deconstruction.elements` are updated.
    """
    if not boxes:
        return (global_prompt or "").strip()

    raw = (global_prompt or "").strip()
    existing_json: Optional[Dict[str, Any]] = None
    high_level = raw
    if raw.startswith("{") and raw.endswith("}"):
        try:
            parsed = json.loads(raw)
        except ValueError:
            parsed = None
        if isinstance(parsed, dict) and (
            "compositional_deconstruction" in parsed or "high_level_description" in parsed
        ):
            existing_json = parsed
            high_level = str(parsed.get("high_level_description") or "").strip()

    payload = serialize_ideogram_boxes(
        boxes=boxes,
        width=width,
        height=height,
        high_level_description=high_level,
        existing_json=existing_json,
    )
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


def parse_ideogram_boxes(ideogram_json_or_str: Any) -> List[Dict[str, Any]]:
    """
    Parse Ideogram 4.6 structured JSON (`compositional_deconstruction.elements`)
    back into DiffusionBear 0..1000 spatial boxes.
    """
    if isinstance(ideogram_json_or_str, str):
        try:
            data = json.loads(ideogram_json_or_str)
        except Exception:
            return []
    elif isinstance(ideogram_json_or_str, dict):
        data = ideogram_json_or_str
    else:
        return []

    comp = data.get("compositional_deconstruction")
    if not isinstance(comp, dict):
        return []
    elements = comp.get("elements")
    if not isinstance(elements, list):
        return []

    result: List[Dict[str, Any]] = []
    for idx, el in enumerate(elements):
        if not isinstance(el, dict):
            continue
        raw_bbox = el.get("bbox")
        if not isinstance(raw_bbox, (list, tuple)) or len(raw_bbox) != 4:
            continue
        clamped = validate_and_clamp_bbox(raw_bbox)
        is_text = str(el.get("type") or "").strip().lower() == "text"
        desc = str(el.get("text") or el.get("desc") or "").strip() if is_text else str(el.get("desc") or "").strip()
        box_id = extract_id_from_desc(desc, kind="text" if is_text else "object", index=idx + 1, lang="En")
        result.append({
            "uid": f"ideogram_box_{idx}_{box_id}",
            "id": box_id,
            "bbox": clamped,
            "desc": desc,
            "kind": "text" if is_text else "object",
            "action": "object",
            "lang": "En",
        })
    return result


