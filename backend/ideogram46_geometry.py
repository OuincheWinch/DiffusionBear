"""Ideogram 4.6 reference and output geometry, matching upstream mflux 0.25."""

REF_PATCH = 4
AE_SCALE = 8
PATCH = 2
SIDE_STEP = AE_SCALE * REF_PATCH
DIMENSION_STEP = PATCH * AE_SCALE
MIN_DIMENSION = 256
MAX_DIMENSION = 8192
MAX_PIXELS = 4096 * 4096
MAX_ASPECT_RATIO = 6
MAX_REFERENCE_PIXELS = 4096 * 4096
MAX_REFERENCE_TOKENS = 20480


def validate_dimensions(*, width: int, height: int) -> None:
    for label, value in (("width", width), ("height", height)):
        if not MIN_DIMENSION <= value <= MAX_DIMENSION:
            raise ValueError(f"{label} must be in [{MIN_DIMENSION}, {MAX_DIMENSION}], got {value}")
        if value % DIMENSION_STEP:
            raise ValueError(f"{label} must be a multiple of {DIMENSION_STEP}, got {value}")
    if width * height > MAX_PIXELS:
        raise ValueError(f"width x height must be at most 4096 x 4096 pixels in total, got {width}x{height}")
    if max(width, height) > MAX_ASPECT_RATIO * min(width, height):
        raise ValueError(f"the aspect ratio must be at most {MAX_ASPECT_RATIO}:1, got {width}x{height}")


def snap_size(size: tuple[int, int]) -> tuple[int, int]:
    width, height = size
    scale = min(1.0, (MAX_REFERENCE_PIXELS / float(width * height)) ** 0.5)
    width, height = (
        max(SIDE_STEP, int(width * scale) // SIDE_STEP * SIDE_STEP),
        max(SIDE_STEP, int(height * scale) // SIDE_STEP * SIDE_STEP),
    )
    if width * height > MAX_REFERENCE_PIXELS:
        if width >= height:
            width = max(SIDE_STEP, MAX_REFERENCE_PIXELS // height // SIDE_STEP * SIDE_STEP)
        else:
            height = max(SIDE_STEP, MAX_REFERENCE_PIXELS // width // SIDE_STEP * SIDE_STEP)
    return width, height


def auto_output_size(size: tuple[int, int]) -> tuple[int, int]:
    snapped = snap_size(size)
    ratio = MAX_ASPECT_RATIO
    scale = min(1.0, (MAX_PIXELS / float(size[0] * size[1])) ** 0.5)
    width, height = (
        int(size[0] * scale) // DIMENSION_STEP * DIMENSION_STEP,
        int(size[1] * scale) // DIMENSION_STEP * DIMENSION_STEP,
    )
    fine = (width, height)
    if max(size) <= ratio * min(size):
        fine = (min(width, ratio * height), min(height, ratio * width))
    for width, height in (snapped, fine):
        try:
            validate_dimensions(width=width, height=height)
        except ValueError:
            continue
        return width, height
    return snapped


def check_token_budget(sizes: list[tuple[int, int]]) -> list[tuple[int, int]]:
    snapped = [snap_size(size) for size in sizes]
    tokens = sum((width // SIDE_STEP) * (height // SIDE_STEP) for width, height in snapped)
    if tokens > MAX_REFERENCE_TOKENS:
        raise ValueError(
            f"The reference images need {tokens} tokens at sizes {snapped}; "
            f"the limit is {MAX_REFERENCE_TOKENS}. Use fewer or smaller images."
        )
    return snapped


def generation_size(reference_sizes: list[tuple[int, int]], width: int | None, height: int | None) -> tuple[int, int]:
    if (width is None) != (height is None):
        raise ValueError("pass both width and height, or neither")
    check_token_budget(reference_sizes)
    if width is None or height is None:
        width, height = auto_output_size(reference_sizes[0])
    validate_dimensions(width=width, height=height)
    return width, height
