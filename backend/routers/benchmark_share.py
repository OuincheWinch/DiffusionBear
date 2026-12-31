"""Community benchmark sharing — opt-in, zero outbound traffic from the app.

Collects local generation sidecars into a SHA-256-hashed report and builds a
pre-filled GitHub issue URL. The app itself never sends anything anywhere: the
user reviews the report in the UI and submits the issue on GitHub manually.
That keeps the "100% local, zero telemetry" promise intact — sharing is a
deliberate, visible, per-report action.

Report format: ``diffusionbear-community-benchmark/v1``. The SHA-256 is computed
over the canonical report JSON (keys sorted, compact separators, UTF-8) WITHOUT
the ``sha256`` field itself, so verifiers can recompute it from the submitted
block and check integrity.
"""
from __future__ import annotations

import hashlib
import json
import re
import subprocess
import time
from pathlib import Path
from statistics import median
from urllib.parse import quote

import fastapi

import app_settings
import app_version

router = fastapi.APIRouter(tags=["benchmark"])

BENCH_REPO = "OuincheWinch/DiffusionBear-benchmarks"
REPORT_FORMAT = "diffusionbear-community-benchmark/v1"
MAX_SIDECARS_SCANNED = 2000
MAX_AGGREGATES = 10
MAX_RECENT_RUNS = 3
JSON_START = "<!--BENCH-JSON-START-->"
JSON_END = "<!--BENCH-JSON-END-->"


def _sysctl(name: str) -> str:
    try:
        out = subprocess.run(
            ["sysctl", "-n", name], capture_output=True, text=True, timeout=5, check=False
        )
        return out.stdout.strip()
    except Exception:
        return ""


def _machine() -> dict:
    brand = _sysctl("machdep.cpu.brand_string") or "Apple Silicon"
    mem = _sysctl("hw.memsize")
    memory_gb = round(int(mem) / 1073741824) if mem.isdigit() else None
    macos = ""
    try:
        out = subprocess.run(
            ["sw_vers", "-productVersion"], capture_output=True, text=True, timeout=5, check=False
        )
        macos = out.stdout.strip()
    except Exception:
        pass
    return {"chip": brand, "memory_gb": memory_gb, "macos": macos}


def _norm_chip(text) -> str:
    return " ".join(str(text or "").lower().split())


def _parse_sidecar_hardware(raw):
    """Parse a sidecar ``hardware`` field like ``"Apple M5 Ultra (96 GB)"``.

    Returns ``(normalized_chip, ram_gb_or_None)`` or ``None`` when the field is
    missing/unusable. The data folder is shared across the owner's machines, so
    sidecars from an M1 can sit next to M5 Ultra runs — reports MUST be filtered
    to the machine that submits them, otherwise timings get mislabeled.
    """
    if not isinstance(raw, str) or not raw.strip():
        return None
    chip = raw
    ram = None
    m = re.search(r"\((\d+)\s*GB\)", raw, re.IGNORECASE)
    if m:
        ram = int(m.group(1))
        chip = raw[: m.start()]
    return _norm_chip(chip), ram


def _matches_machine(hw, machine: dict) -> bool:
    """Strict same-machine check: chip AND RAM must both confirm the match."""
    if hw is None:
        return False
    chip, ram = hw
    if chip != _norm_chip(machine.get("chip")):
        return False
    machine_ram = machine.get("memory_gb")
    if machine_ram is not None:
        if ram is None or ram != machine_ram:
            return False
    return True


def _load_runs() -> list[dict]:
    """Newest generation sidecars, oldest fields only — never prompt text."""
    generated = Path(app_settings.DATA_DIR) / "generated"
    if not generated.is_dir():
        return []
    try:
        files = sorted(
            generated.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True
        )
    except OSError:
        return []
    runs: list[dict] = []
    for path in files[:MAX_SIDECARS_SCANNED]:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(data, dict):
            continue  # some JSON files in the folder are lists, not sidecars
        gen_time = data.get("generation_time")
        if not isinstance(gen_time, (int, float)) or isinstance(gen_time, bool) or gen_time <= 0:
            continue
        # Integer milliseconds everywhere: the canonical JSON must hash
        # identically in Python and in the browser (Web Crypto) so the site can
        # re-verify the SHA-256 proof. Python floats (20.0) and JS numbers (20)
        # would serialize differently and break the proof.
        created = data.get("created_at")
        runs.append(
            {
                "model": data.get("model") or "",
                "model_label": data.get("model_label") or data.get("model") or "unknown",
                "engine": data.get("engine") or "",
                "width": data.get("width"),
                "height": data.get("height"),
                "steps": data.get("steps"),
                "quantization": data.get("quantization"),
                "generation_time_ms": int(round(float(gen_time) * 1000)),
                "created_at": int(round(float(created))) if isinstance(created, (int, float)) else None,
                "_hw": _parse_sidecar_hardware(data.get("hardware")),
            }
        )
    # Rank by the generation timestamp INSIDE the sidecar, not the file mtime:
    # on a synced external volume mtimes reflect copy time, not generation time.
    runs.sort(key=lambda r: (r.get("created_at") or 0), reverse=True)
    return runs


def _aggregates(runs: list[dict]) -> list[dict]:
    groups: dict[tuple, list[int]] = {}
    for r in runs:
        key = (
            r["model_label"], r["engine"], r["steps"],
            r["width"], r["height"], r["quantization"],
        )
        groups.setdefault(key, []).append(r["generation_time_ms"])
    aggs = []
    for (label, engine, steps, w, h, quant), times in groups.items():
        aggs.append(
            {
                "model_label": label,
                "engine": engine,
                "steps": steps,
                "size": f"{w}x{h}" if w and h else None,
                "quantization": quant,
                "runs": len(times),
                "median_ms": int(round(median(times))),
                "min_ms": min(times),
                "max_ms": max(times),
            }
        )
    aggs.sort(key=lambda a: (-a["runs"], a["median_ms"]))
    return aggs[:MAX_AGGREGATES]


def canonical_report_bytes(report: dict) -> bytes:
    """Canonical JSON used for the SHA-256 proof (sorted keys, compact, UTF-8)."""
    return json.dumps(
        report, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")


def build_report(runs: list[dict], machine: dict | None = None) -> dict:
    return {
        "format": REPORT_FORMAT,
        "app": "DiffusionBear",
        "app_version": app_version.APP_VERSION,
        "collected_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "machine": machine if machine is not None else _machine(),
        "run_count": len(runs),
        "aggregates": _aggregates(runs),
        "recent_runs": runs[:MAX_RECENT_RUNS],
    }


def build_issue_url(report: dict, digest: str) -> str:
    """Pre-filled GitHub issue URL. The user reviews and submits it manually."""
    payload = dict(report)
    payload["sha256"] = digest
    # Compact JSON keeps the pre-filled issue URL short enough for browsers.
    body_json = json.dumps(payload, separators=(",", ":"), ensure_ascii=False)
    body = (
        "Community benchmark report, submitted voluntarily from DiffusionBear "
        f"v{app_version.APP_VERSION}.\n\n{JSON_START}\n"
        + body_json
        + f"\n{JSON_END}\n\n"
        "`sha256` is the hash of the canonical report JSON (sorted keys, compact "
        "separators, UTF-8) computed WITHOUT the `sha256` field itself. Verifiers "
        "can recompute it to check integrity. No prompt text, no image data, no "
        "paths are included."
    )
    machine = report.get("machine") or {}
    title = (
        f"Benchmark · {machine.get('chip') or 'Apple Silicon'} · "
        f"{machine.get('memory_gb') or '?'} GB · DiffusionBear v{app_version.APP_VERSION}"
    )
    return (
        f"https://github.com/{BENCH_REPO}/issues/new"
        f"?title={quote(title)}&body={quote(body)}"
    )


@router.get("/api/benchmark/share")
def benchmark_share(include_unknown: bool = False):
    """Build the shareable report + pre-filled issue URL. Sends nothing.

    Only runs whose sidecar ``hardware`` field matches THIS machine (chip and
    RAM) are included — the data folder is shared across machines, and mixing
    an M1's timings into an M5 Ultra report would mislabel everything.

    ``include_unknown=true`` additionally includes sidecars with NO hardware
    field: the owner explicitly declares them as this machine's (e.g. old
    sidecars written before the hardware field existed). The report discloses
    it ("scope": "this-machine+unknown", "unknown_hardware_included": N) so
    verifiers and the website can see the declaration. Runs from a KNOWN other
    machine are always excluded, whatever the flag.
    """
    machine = _machine()
    runs = []
    excluded = 0
    unknown_included = 0
    for r in _load_runs():
        hw = r.pop("_hw", None)
        if hw is None and include_unknown:
            runs.append(r)
            unknown_included += 1
        elif _matches_machine(hw, machine):
            runs.append(r)
        else:
            excluded += 1
    report = build_report(runs, machine=machine)
    report["scope"] = "this-machine+unknown" if include_unknown else "this-machine"
    report["unknown_hardware_included"] = unknown_included
    report["excluded_runs"] = excluded
    digest = hashlib.sha256(canonical_report_bytes(report)).hexdigest()
    return {
        "report": report,
        "sha256": digest,
        "issue_url": build_issue_url(report, digest),
        "run_count": len(runs),
        "excluded_count": excluded,
        "unknown_included": unknown_included,
        "machine": machine,
        "repo": BENCH_REPO,
        "json_start": JSON_START,
        "json_end": JSON_END,
    }
