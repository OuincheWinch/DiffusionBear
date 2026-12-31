"""Ming-Image subprocess bridge.

The Ming runtime is the parity-gated Swift/MLX port in backend/ming_helper.
This Python shim owns helper discovery/building, JSONL progress forwarding and
error normalization; generator.py stays engine-agnostic.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

BACKEND_DIR = Path(__file__).resolve().parent
PACKAGE_DIR = BACKEND_DIR / "ming_helper"


def emit(payload: dict) -> None:
    sys.stdout.write(json.dumps(payload, separators=(",", ":")) + "\n")
    sys.stdout.flush()


def _candidate_paths() -> list[Path]:
    paths = []
    override = os.environ.get("DIFFUSIONBEAR_MING_HELPER")
    if override:
        paths.append(Path(override).expanduser())
    paths.extend([
        BACKEND_DIR / "ming-helper",
        BACKEND_DIR / "MingHelper",
        PACKAGE_DIR / ".build" / "release" / "MingHelper",
        PACKAGE_DIR / ".build" / "arm64-apple-macosx" / "release" / "MingHelper",
    ])
    return paths


def find_helper() -> Path | None:
    for path in _candidate_paths():
        if path.is_file() and os.access(path, os.X_OK) and (path.parent / "mlx.metallib").is_file():
            return path.resolve()
    return None


def build_helper() -> Path:
    existing = find_helper()
    if existing is not None:
        return existing
    if not PACKAGE_DIR.is_dir():
        raise RuntimeError(f"Ming helper source is missing at {PACKAGE_DIR}")
    if subprocess.run(["/usr/bin/env", "swift", "--version"], stdout=subprocess.DEVNULL,
                      stderr=subprocess.DEVNULL).returncode != 0:
        raise RuntimeError(
            "Ming requires a one-time Swift helper build, but no Swift toolchain is installed. "
            "Install Xcode Command Line Tools or use a packaged DiffusionBear build that includes MingHelper."
        )
    emit({"phase": "building_helper", "detail": "Building the Ming Swift/MLX helper (first run only)..."})
    started = time.time()
    proc = subprocess.run(
        ["/usr/bin/env", "swift", "build", "-c", "release", "--product", "MingHelper"],
        cwd=PACKAGE_DIR,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=2400,
    )
    if proc.returncode != 0:
        tail = (proc.stderr or proc.stdout or "")[-2400:]
        raise RuntimeError(f"Ming helper build failed: {tail}")
    metal = subprocess.run(
        ["/bin/bash", str(PACKAGE_DIR / "build_metallib.sh")],
        cwd=PACKAGE_DIR,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=1200,
    )
    if metal.returncode != 0:
        tail = (metal.stderr or metal.stdout or "")[-2400:]
        raise RuntimeError(f"MLX Metal shader build failed: {tail}")
    helper = find_helper()
    if helper is None:
        raise RuntimeError("Ming helper build finished but the executable was not found")
    emit({"phase": "building_helper", "detail": f"Ming helper ready in {time.time() - started:.1f}s."})
    return helper


def _bool(value) -> bool:
    return bool(value) and str(value).lower() not in ("0", "false", "no")


LAYER_TASK = "layer-decompose"
LAYER_RESOLUTIONS = (512, 1024)
MAX_LAYERS = 12


def is_layer_request(req: dict) -> bool:
    task = str(req.get("task") or "").strip().lower()
    return task == LAYER_TASK or bool(str(req.get("input_image") or "").strip())


def _snapshot_root(req: dict) -> str:
    root = str(req.get("model_path") or "").strip()
    if root and not (Path(root) / "mllm" / "config.json").is_file():
        raise ValueError(f"not a Ming snapshot: {root}")
    return root


def _t2i_args(req: dict) -> list[str]:
    root = str(req.get("model_path") or "").strip()
    prompt = str(req.get("prompt") or "").strip()
    dest = str(req.get("dest") or "").strip()
    if not root or not prompt or not dest:
        raise ValueError("model_path, prompt and dest are required")
    _snapshot_root(req)
    args = [
        "--root", root,
        "--prompt", prompt,
        "--output", dest,
        "--width", str(int(req.get("width", 1024))),
        "--height", str(int(req.get("height", 1024))),
        "--steps", str(int(req.get("steps", 12))),
        "--guidance", str(float(req.get("guidance", 1.0))),
        "--seed", str(int(req.get("seed", 42))),
        "--resolution", str(int(req.get("resolution", 1024))),
        "--cache-gb", str(int(1 if req.get("cache_gb") is None else req.get("cache_gb"))),
        "--dtype", str(req.get("dtype") or "bf16"),
    ]
    if _bool(req.get("transparent")):
        args.append("--transparent")
    return args


def _layer_args(req: dict) -> list[str]:
    root = str(req.get("model_path") or "").strip()
    image = str(req.get("input_image") or "").strip()
    dest = str(req.get("dest") or "").strip()
    if not root or not image or not dest:
        raise ValueError("model_path, input_image and dest are required for layer decomposition")
    _snapshot_root(req)
    if not Path(image).is_file():
        raise ValueError(f"input image not found: {image}")
    resolution = int(req.get("resolution") or 1024)
    if resolution not in LAYER_RESOLUTIONS:
        raise ValueError(f"layer decomposition supports resolution 512 or 1024, got {resolution}")
    args = [
        "--layer",
        "--root", root,
        "--input-image", image,
        "--output", dest,
        "--resolution", str(resolution),
        "--steps", str(int(req.get("steps", 12))),
        "--guidance", str(float(req.get("guidance", 2.0))),
        "--seed", str(int(req.get("seed", 42))),
        "--cache-gb", str(int(1 if req.get("cache_gb") is None else req.get("cache_gb"))),
        "--dtype", str(req.get("dtype") or "bf16"),
    ]
    prompt = str(req.get("prompt") or "").strip()
    if prompt:
        args += ["--prompt", prompt]
    layers = req.get("num_layers", req.get("layer_count"))
    if layers not in (None, ""):
        count = int(layers)
        if not 1 <= count <= MAX_LAYERS:
            raise ValueError(f"num_layers must be between 1 and {MAX_LAYERS}, got {count}")
        args += ["--num-layers", str(count)]
    return args


def request_args(req: dict) -> list[str]:
    """Helper CLI arguments (without the executable) for a validated request."""
    return _layer_args(req) if is_layer_request(req) else _t2i_args(req)


def _arm_parent_watchdog(ppid: int | None = None) -> None:
    try:
        import engine_watchdog
    except ImportError:
        return
    engine_watchdog.arm_orphan_exit(os.getppid() if ppid is None else int(ppid))


def run_request(req: dict) -> int:
    helper_args = request_args(req)
    helper = build_helper()
    args = [str(helper), *helper_args]

    stderr_file = tempfile.TemporaryFile(mode="w+")
    proc = None
    final = None
    emitted_error = False
    code = None
    stderr = ""
    try:
        proc = subprocess.Popen(
            args,
            stdout=subprocess.PIPE,
            stderr=stderr_file,
            text=True,
            bufsize=1,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            line = line.strip()
            if not line:
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(payload, dict):
                continue
            emit(payload)
            if payload.get("status") == "success":
                final = payload
            elif payload.get("status") == "error":
                emitted_error = True
        code = proc.wait()
    finally:
        if proc is not None and proc.stdout is not None:
            try:
                proc.stdout.close()
            except Exception:
                pass
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                try:
                    proc.kill()
                    proc.wait(timeout=2.0)
                except Exception:
                    pass
            except Exception:
                pass
        try:
            stderr_file.seek(0)
            stderr = stderr_file.read()[-4000:]
        except Exception:
            stderr = ""
        try:
            stderr_file.close()
        except Exception:
            pass

    if code != 0:
        if not emitted_error:
            lines = [ln.strip() for ln in stderr.splitlines() if ln.strip()]
            detail = lines[-1] if lines else f"exit code {code}"
            emit({"status": "error", "error": f"Ming helper failed: {detail}"})
        return 1
    if final is None:
        if not emitted_error:
            emit({"status": "error", "error": "Ming helper exited without a success payload"})
        return 1
    return 0


def main() -> int:
    _arm_parent_watchdog()
    try:
        raw = sys.stdin.read()
        req = json.loads(raw) if raw.strip() else {}
        return run_request(req)
    except Exception as exc:
        emit({"status": "error", "error": str(exc)})
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
