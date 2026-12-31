def validate_dimensions(width, height, model_info):
    try:
        width = int(width)
        height = int(height)
    except (TypeError, ValueError) as exc:
        raise ValueError("width and height must be integers") from exc

    if width < 128 or height < 128 or width > 8192 or height > 8192:
        raise ValueError("width and height must be between 128 and 8192")

    alignment = 8 if model_info.get("engine") == "sdxl" else 16
    if width % alignment or height % alignment:
        label = model_info.get("label") or model_info.get("id") or "Model"
        raise ValueError(f"{label} dimensions must be multiples of {alignment}")
    return width, height
