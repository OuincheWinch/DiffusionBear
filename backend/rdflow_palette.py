"""Numpy palette helpers for the RD Flow 64 MLX port (adapted from rdflow/palette.py + ramps.py, torch-free)."""
import math

import numpy as np

ACHROMATIC_C = 0.04
HUE_FAMILIES = 12
NEUTRAL_C = 0.035
HUE_GAP = math.radians(28)
HUE_SPAN = math.radians(75)
MAX_RAMPS = 15


def srgb_to_oklab_np(rgb):
    c = rgb.astype(np.float64) / 255.0
    c = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    r, g, b = c[..., 0], c[..., 1], c[..., 2]
    l = np.cbrt(0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b)
    m = np.cbrt(0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b)
    s = np.cbrt(0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b)
    return np.stack([
        0.2104542553 * l + 0.7936177850 * m - 0.0040720468 * s,
        1.9779984951 * l - 2.4285922050 * m + 0.4505937099 * s,
        0.0259040371 * l + 0.7827717662 * m - 0.8086757660 * s,
    ], axis=-1).astype(np.float32)


def oklab_to_srgb_np(lab):
    lab = lab.astype(np.float64)
    L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
    l = (L + 0.3963377774 * a + 0.2158037573 * b) ** 3
    m = (L - 0.1055613458 * a - 0.0638541728 * b) ** 3
    s = (L - 0.0894841775 * a - 1.2914855480 * b) ** 3
    rgb = np.stack([
        4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s,
        -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s,
        -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s,
    ], axis=-1)
    rgb = np.clip(rgb, 0, 1)
    rgb = np.where(rgb <= 0.0031308, rgb * 12.92, 1.055 * rgb ** (1 / 2.4) - 0.055)
    return np.round(rgb * 255).astype(np.uint8)


def ramp_order_np(colours):
    lab = srgb_to_oklab_np(colours)
    chroma = np.hypot(lab[:, 1], lab[:, 2])
    hue = np.degrees(np.arctan2(lab[:, 2], lab[:, 1])) % 360.0
    family = np.where(chroma < ACHROMATIC_C, 0, 1 + np.minimum((hue // (360 / HUE_FAMILIES)).astype(int),
                                                               HUE_FAMILIES - 1))
    return np.lexsort((colours[:, 2], colours[:, 1], colours[:, 0], lab[:, 0], family))


def ramps_np(pal_lab):
    n = len(pal_lab)
    ramp = np.zeros(n, np.int64)
    level = np.full(n, 0.5, np.float32)
    if n == 0:
        return ramp, level
    L, a, b = pal_lab[:, 0], pal_lab[:, 1], pal_lab[:, 2]
    chroma = np.hypot(a, b)
    hue = np.arctan2(b, a) % (2 * math.pi)
    chromatic = np.flatnonzero(chroma >= NEUTRAL_C)
    groups = []
    if len(chromatic):
        order = chromatic[np.argsort(hue[chromatic])]
        h = hue[order]
        gaps = np.diff(np.concatenate([h, h[:1] + 2 * math.pi]))
        start = int(np.argmax(gaps)) + 1
        order = np.roll(order, -start)
        h = np.unwrap(hue[order])
        cur = [order[0]]
        for i in range(1, len(order)):
            if h[i] - h[i - 1] > HUE_GAP:
                groups.append(cur)
                cur = []
            cur.append(order[i])
        groups.append(cur)
        split = []
        for g in groups:
            while len(g) > 2:
                hg = np.unwrap(hue[g])
                if hg[-1] - hg[0] <= HUE_SPAN:
                    break
                k = int(np.argmax(np.diff(hg))) + 1
                split.append(g[:k])
                g = g[k:]
            split.append(g)
        groups = split
    neutral = np.flatnonzero(chroma < NEUTRAL_C)
    for rid, g in [(0, list(neutral))] + [(min(i + 1, MAX_RAMPS), g) for i, g in enumerate(groups)]:
        if not len(g):
            continue
        g = np.asarray(g)
        ramp[g] = rid
        if len(g) > 1:
            rank = np.argsort(np.argsort(L[g]))
            level[g] = rank / (len(g) - 1)
    return ramp, level


def decode_np(pal, tokens):
    """(palette [P, 3] uint8/int, tokens [H, W]) -> RGBA uint8 [H, W, 4]."""
    t = tokens.astype(np.int64)
    out = np.zeros(t.shape + (4,), np.uint8)
    op = t > 0
    out[op, :3] = np.asarray(pal, dtype=np.int64)[t[op] - 1]
    out[op, 3] = 255
    return out
