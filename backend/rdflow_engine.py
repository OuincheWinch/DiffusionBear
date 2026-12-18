"""RD Flow 64 (Retro Diffusion) pixel-art engine subprocess bridge.

Reads one JSON request from stdin, emits JSONL progress on stdout, writes the PNG to
`dest`. Mirrors the jev/ming engine protocol so generator.py stays engine-agnostic.

Request: {"model_path": <dir holding rd-flow-64.safetensors + config.json + text_encoder/>,
          "prompt": str, "seed": int, "steps": int, "guidance": float,
          "transparent": bool, "width": int, "height": int, "dest": str,
          "text_q": 8|4|null}

The model renders natively at 64x64 RGBA (every pixel an exact palette colour or
transparent) and is upscaled NEAREST to the requested canvas.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

from engine_metrics import mlx_memory_snapshot

BACKEND_DIR = Path(__file__).resolve().parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))


def emit(payload: dict) -> None:
    sys.stdout.write(json.dumps(payload, separators=(",", ":")) + "\n")
    sys.stdout.flush()


def run_request(req: dict) -> int:
    model_path = req.get("model_path") or ""
    if not model_path or not Path(model_path).is_dir():
        raise ValueError(f"model_path is not a directory: {model_path!r}")
    prompt = str(req.get("prompt") or "")
    if not prompt.strip():
        raise ValueError("empty prompt")
    seed = int(req.get("seed") if req.get("seed") is not None else int(time.time()))
    steps = int(req.get("steps") or 16)
    guidance = float(req.get("guidance") if req.get("guidance") is not None else 4.0)
    transparent = bool(req.get("transparent", True))
    dest = str(req.get("dest") or "")
    if not dest:
        raise ValueError("missing dest")
    width = int(req.get("width") or 512)
    height = int(req.get("height") or 512)
    q_raw = req.get("text_q", os.environ.get("DIFFUSIONBEAR_RDFLOW_TEXT_Q", "8"))
    text_q = int(q_raw) if q_raw not in (None, "", "none", "bf16") else None

    from PIL import Image
    import mlx.core as mx
    import rdflow_mlx

    emit({"phase": "loading", "detail": f"Loading RD Flow 64 (271M DiT + Qwen3-VL 27-layer reader, text q{text_q or 'bf16'})…"})
    t0 = time.perf_counter()
    pipe = rdflow_mlx.RDFlow64(model_path, text_quantize=text_q)
    load_time = time.perf_counter() - t0
    emit({"phase": "reading", "detail": "Reading caption with the Qwen3-VL 27-layer prompt reader…"})

    def progress_cb(done, total):
        emit({"progress": {"step": int(done), "total": int(total)}})

    from contextlib import nullcontext
    import liteca

    liteca_preset = (
        liteca.resolve_preset(
            "rd-flow-64",
            steps,
            speed_tier=req.get("liteca_speed_tier"),
        )
        if req.get("liteca_enabled")
        else None
    )
    liteca_ctx = (
        liteca.patch_rdflow_model(pipe.model, steps, liteca_preset)
        if liteca_preset is not None
        else nullcontext()
    )

    t0 = time.perf_counter()
    with liteca_ctx:
        im, _feats, _mask, _raw = pipe.generate(
            prompt, seed=seed, steps=steps, guidance=guidance,
            transparent=transparent, progress_cb=progress_cb,
        )
    gen_time = time.perf_counter() - t0
    mx.clear_cache()
    if im.size != (width, height):
        im = im.resize((width, height), Image.NEAREST)
    if not transparent and im.mode == "RGBA":
        im = im.convert("RGB")
    im.save(dest, format="PNG")
    emit({
        "status": "success",
        "width": width, "height": height,
        "steps": steps, "guidance": guidance, "seed": seed,
        "native_size": 64,
        "generation_time": round(gen_time, 3), "load_time": round(load_time, 3),
        "text_q": text_q or "bf16",
        "transparent": transparent,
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
