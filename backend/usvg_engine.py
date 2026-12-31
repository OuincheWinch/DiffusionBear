"""Unlimited-SVG (image -> SVG vectorization) engine subprocess bridge.

Reads one JSON request from stdin, emits JSONL progress on stdout, writes the SVG to
`dest`. Mirrors the jev/rdflow/ming engine protocol so generator.py stays
engine-agnostic.

Request: {"model_path": <dir holding the MLX Unlimited-SVG weights (mlx-vlm layout)>,
          "image_path": str, "dest": str, "max_tokens": int,
          "temperature": float, "resample": "nearest"|"bicubic"}

The model is baidu/Unlimited-SVG converted to MLX 8-bit: a DeepSeek-OCR-style
encoder (SAM-ViT-B + CLIP-L) feeding a 12-layer DeepseekV2 MoE decoder. Inference
follows the upstream recipe: the input is flattened onto white, padded (not tiled)
onto a 2048x2048 gray canvas, and decoded with the prompt "<image> SVG:" -- greedy
for exact line work, low temperature for natural scenes. Output tokens past the
closing </svg> are discarded.
"""
from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path

from engine_metrics import mlx_memory_snapshot

BACKEND_DIR = Path(__file__).resolve().parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

SVG_RE = re.compile(r"<svg\b.*?</svg>", re.DOTALL)


def emit(payload: dict) -> None:
    sys.stdout.write(json.dumps(payload, separators=(",", ":")) + "\n")
    sys.stdout.flush()


def _flatten_alpha(image):
    """Composite transparent pixels onto white so they do not turn black."""
    if image.mode not in ("RGBA", "LA", "PA") and "transparency" not in image.info:
        return image.convert("RGB")
    from PIL import Image

    rgba = image.convert("RGBA")
    white = Image.new("RGB", rgba.size, (255, 255, 255))
    white.paste(rgba, mask=rgba.getchannel("A"))
    return white


def _render_svg_small(svg_text, size=256):
    """Rasterize an SVG via macOS Quick Look for candidate scoring.

    Element-count colour histograms of the SVG source do not reflect painted
    areas (one big path counts like one tiny one), so candidates are compared
    as rasters. Quick Look ships with macOS and needs no extra dependency; a
    render failure degrades scoring to document length instead of failing the
    vectorization.
    """
    import subprocess
    import tempfile
    from PIL import Image

    try:
        with tempfile.TemporaryDirectory(prefix="usvg-score-") as td:
            tmp = Path(td)
            svg_tmp = tmp / "cand.svg"
            svg_tmp.write_text(svg_text, encoding="utf-8")
            subprocess.run(
                ["qlmanage", "-t", "-s", str(size), "-o", str(tmp), str(svg_tmp)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=20,
                check=False,
            )
            png_tmp = tmp / "cand.svg.png"
            if png_tmp.is_file():
                with Image.open(png_tmp) as im:
                    return im.convert("RGB").copy()
    except Exception:
        pass
    return None


def _downscale_pixels(img, size=64):
    small = img.convert("RGB").resize((size, size))
    return list(small.getdata())


def _raster_mse(ref_pixels, cand_img):
    """Mean squared error vs the input at 64px, in per-mille of full scale.

    Sampling noise is the dominant failure mode of temperature decoding (one
    seed loses the mascot ears or decodes its magenta shutter-shades cyan,
    another nails everything). Spatially-aware raster distance captures both
    missing structures and wrong-colour regions, where palette histograms
    could not: the best-of-N candidate with the LOWEST distance wins.
    """
    if cand_img is None:
        return None
    cand_pixels = _downscale_pixels(cand_img)
    n = len(ref_pixels)
    if len(cand_pixels) != n:
        return None
    total = 0.0
    for (r1, g1, b1), (r2, g2, b2) in zip(ref_pixels, cand_pixels):
        total += (r1 - r2) ** 2 + (g1 - g2) ** 2 + (b1 - b2) ** 2
    return total / n / 3.0 / (255.0 * 255.0) * 1000.0


def run_request(req: dict) -> int:
    model_path = req.get("model_path") or ""
    if not model_path or not Path(model_path).is_dir():
        raise ValueError(f"model_path is not a directory: {model_path!r}")
    image_path = req.get("image_path") or ""
    if not Path(image_path).is_file():
        raise ValueError(f"image_path is not a file: {image_path!r}")
    dest = str(req.get("dest") or "")
    if not dest:
        raise ValueError("missing dest")
    max_tokens = int(req.get("max_tokens") or 20000)
    temperature = float(req.get("temperature") or 0.0)
    resample_name = str(req.get("resample") or "bicubic").lower()
    import mlx.core as mx
    from PIL import Image, ImageOps
    from mlx_vlm import load
    from mlx_vlm.models.cache import make_prompt_cache

    resample = Image.NEAREST if resample_name == "nearest" else Image.BICUBIC

    emit({"phase": "loading", "detail": "Loading Unlimited-SVG (DeepSeek-OCR encoder + MoE decoder, q8)…"})
    t0 = time.perf_counter()
    model, processor = load(model_path)
    load_time = time.perf_counter() - t0

    crop = bool(req.get("crop", True))

    emit({"phase": "encoding", "detail": "Encoding image into vision tokens…"})
    with Image.open(image_path) as src:
        img = ImageOps.exif_transpose(src)
        img = _flatten_alpha(img)
        if not crop:
            # Global-only inference: single 2048x2048 gray canvas, no tiling.
            img = ImageOps.pad(img, (2048, 2048), method=resample, color=(127, 127, 127))
        # crop mode tiles the RAW image at native aspect inside the processor
        # (640px tiles + padded global view); pre-padding here would double-pad
        # and produce the visible tile-grid artifact.

    if crop:
        prep = processor.process_one(
            "<image> SVG:", [img], inference_mode=False,
            base_size=2048, image_size=640, cropping=True,
        )
    else:
        prep = processor.process_one(
            "<image> SVG:", [img], inference_mode=False,
            base_size=2048, image_size=2048, cropping=False,
        )
    ref_pixels = _downscale_pixels(img)
    ids = prep["input_ids"]
    px = prep["images"]
    n_image_tokens = int(mx.sum(prep["images_seq_mask"]))

    def sample_step(step_logits, temp):
        row = step_logits.logits[:, -1, :]
        if temp and temp > 1e-5:
            mx.eval(row)
            return mx.random.categorical(row / temp)
        return mx.argmax(row, axis=-1)

    def decode_once(temp):
        cache = make_prompt_cache(model.language_model)
        logits = model(
            ids, pixel_values=px,
            images_spatial_crop=prep["images_spatial_crop"],
            images_seq_mask=prep["images_seq_mask"], cache=cache,
        )
        mx.eval(logits.logits)
        tok = sample_step(logits, temp)
        out: list[int] = []
        t0 = time.perf_counter()
        emit({"phase": "decoding", "detail": "Writing SVG tokens…"})
        last_emit = time.perf_counter()
        while len(out) < max_tokens:
            token = int(tok)
            out.append(token)
            if token == 1:  # eos
                break
            now = time.perf_counter()
            if now - last_emit > 0.5:
                last_emit = now
                emit({"progress": {"step": len(out), "total": max_tokens}})
                tail = processor.decode(out) if hasattr(processor, "decode") else ""
                if "</svg>" in tail:
                    break  # document complete; trailing chatter is irrelevant
                if temp < 1e-5 and len(out) >= 4096:
                    break  # greedy is almost certainly looping; fall back to 0.7
            logits = model(tok[None, :], cache=cache)
            tok = sample_step(logits, temp)
        decode_time = time.perf_counter() - t0
        text = processor.decode(out) if hasattr(processor, "decode") else ""
        return out, text, decode_time

    emit({"phase": "prefill", "detail": "Encoding image tokens…"})
    # Greedy decoding loops forever on complex images (repeats path data until the
    # token cap, never closing the SVG) — even in bf16, so this is upstream model
    # behaviour, not a quantization regression. Try greedy first, then fall back to
    # temperature sampling. Sampling noise is large (one seed loses the mascot's
    # magenta glasses, another nails them), so the sampling path draws `best_of`
    # seeds and keeps the candidate whose palette best matches the input.
    import xml.etree.ElementTree as ET

    best_of = max(1, int(req.get("best_of") or 1))
    seed = int(req.get("seed") if req.get("seed") is not None else 101)

    def extract_svg(text):
        match = SVG_RE.search(text)
        if match is None:
            return None, False
        try:
            ET.fromstring(match.group())
            return match.group(), False
        except ET.ParseError:
            # The model occasionally glitches mid-tag (e.g. `<stoprac"` or a
            # duplicated attribute) while the document is otherwise complete.
            # lxml's recovering parser drops the malformed fragments and emits
            # well-formed XML; only accept it if the result re-parses strictly.
            try:
                from lxml import etree
                parser = etree.XMLParser(
                    recover=True,
                    resolve_entities=False,
                    no_network=True,
                    dtd_validation=False,
                    load_dtd=False,
                )
                root = etree.fromstring(match.group().encode("utf-8"), parser)
                if root is not None and root.tag.endswith("svg"):
                    candidate = etree.tostring(root, encoding="unicode")
                    ET.fromstring(candidate)
                    return candidate, True
            except Exception:
                pass
        return None, False

    out: list[int] = []
    text = ""
    decode_time = 0.0
    svg = ""
    recovered = False
    used_temp = 0.0
    used_seed = -1
    best_score = 0.0

    explicit_temp = bool(temperature and temperature > 1e-5)
    if not explicit_temp:
        out, text, decode_time = decode_once(0.0)
        svg, recovered = extract_svg(text)
        used_temp = 0.0

    if not svg:
        sample_temp = temperature if explicit_temp else 0.7
        candidates = []
        raw_texts = []
        total_decode = 0.0
        for i in range(best_of):
            mx.random.seed(seed + i)
            emit({"phase": "decoding", "detail": f"Writing SVG tokens… (candidate {i + 1}/{best_of}, seed {seed + i})"})
            out, text, dt = decode_once(sample_temp)
            total_decode += dt
            cand_svg, cand_rec = extract_svg(text)
            raw_texts.append(text)
            if cand_svg:
                candidates.append({
                    "svg": cand_svg, "recovered": cand_rec, "seed": seed + i,
                    "tokens": len(out), "decode_time": dt,
                    "mse": _raster_mse(ref_pixels, _render_svg_small(cand_svg)),
                })
        if candidates:
            scored = [c for c in candidates if c["mse"] is not None]
            if scored:
                # Spatial raster distance first, document richness as tiebreak.
                best = min(scored, key=lambda c: (c["mse"], -c["tokens"]))
            else:
                best = max(candidates, key=lambda c: c["tokens"])
            svg = best["svg"]
            recovered = best["recovered"]
            used_temp = sample_temp
            used_seed = best["seed"]
            best_score = best["mse"] if best["mse"] is not None else -1.0
            out = [0] * best["tokens"]
            decode_time = best["decode_time"]
            emit({"phase": "scoring", "detail": "kept seed %d (raster mse %.1f) of %d candidates"
                  % (used_seed, best_score, len(candidates))})
        else:
            text = raw_texts[-1] if raw_texts else text
            decode_time = total_decode
            used_temp = sample_temp
    mx.clear_cache()

    if not svg:
        Path(str(dest) + ".raw.txt").write_text(text, encoding="utf-8")
        raise RuntimeError(
            f"no complete <svg>…</svg> in {len(out)} tokens of output; see {dest}.raw.txt"
        )
    Path(dest).write_text(svg, encoding="utf-8")

    n_out = len(out)
    emit({
        "status": "success",
        "tokens": n_out,
        "image_tokens": n_image_tokens,
        "decode_time": round(decode_time, 3),
        "tokens_per_second": round(n_out / decode_time, 1) if decode_time > 0 else 0.0,
        "load_time": round(load_time, 3),
        "svg_bytes": len(svg.encode("utf-8")),
        "temperature": used_temp,
        "retried": used_temp != temperature,
        "recovered": recovered,
        "seed": used_seed,
        "raster_mse": round(best_score, 3),
        "best_of": best_of,
        "memory_peaks": mlx_memory_snapshot(),
    })
    return 0


def main() -> int:
    try:
        raw = sys.stdin.read()
        req = json.loads(raw) if raw.strip() else {}
        return run_request(req)
    except Exception as exc:
        emit({"status": "error", "error": f"{type(exc).__name__}: {exc}"})
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
