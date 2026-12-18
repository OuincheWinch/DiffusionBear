"""Jeveration one-pass engine subprocess bridge.

Reads one JSON request from stdin, emits JSONL progress on stdout, writes the PNG to
`dest`. Mirrors the ming/fibo2 engine protocol so generator.py stays engine-agnostic.

Request: {"model_path": <dir of the Ouinche/Jeveration-MLX repo>, "prompt": str,
          "seed": int, "dest": str, "width": int, "height": int,
          "quantize": 4|8|null, "backbone": null|<local Qwen3.5-4B dir>}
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
    prompt = str(req.get("prompt") or "")
    if not prompt.strip():
        raise ValueError("empty prompt")
    seed = int(req.get("seed") if req.get("seed") is not None else int(time.time()))
    dest = str(req.get("dest") or "")
    if not dest:
        raise ValueError("missing dest")
    width = int(req.get("width") or 512)
    height = int(req.get("height") or 512)
    quant_raw = req.get("quantize", 4)
    quantize = int(quant_raw) if quant_raw not in (None, "", "none", "bf16") else None
    backbone = req.get("backbone") or None
    allow_downloads = bool(req.get("allow_downloads", True))

    from PIL import Image
    import jev_mlx

    if not model_path:
        model_path = jev_mlx.default_model_dir()

    emit({"phase": "loading", "detail": "Loading Jeveration (Qwen3.5-4B + LoRA + heads + decoder)…"})
    t0 = time.perf_counter()
    j = jev_mlx.JeverationMLX(quantize=quantize, backbone=backbone, model_dir=model_path, allow_downloads=allow_downloads)
    load_time = time.perf_counter() - t0
    emit({"phase": "deciding", "detail": "One forward pass: 128 joint code decisions…"})
    t0 = time.perf_counter()
    img = j.text_to_image(prompt, seed=seed)  # always 512x512
    gen_time = time.perf_counter() - t0
    if img.size != (width, height):
        img = img.resize((width, height), Image.LANCZOS)
    img.save(dest, format="PNG")
    emit({
        "status": "success",
        "width": width, "height": height,
        "steps": 1, "guidance": 1.0, "seed": seed,
        "generation_time": round(gen_time, 3), "load_time": round(load_time, 3),
        "quantize": quantize or "bf16",
        "memory_peaks": mlx_memory_snapshot(),
    })
    return 0


def main() -> int:
    try:
        raw = sys.stdin.read()
        req = json.loads(raw) if raw.strip() else {}
        return run_request(req)
    except Exception as exc:
        payload = {"status": "error", "error": f"{type(exc).__name__}: {exc}"}
        if getattr(exc, "error_code", None):
            payload["error_code"] = exc.error_code
        emit(payload)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
