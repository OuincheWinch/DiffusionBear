"""HTTP client for the DiffusionBear REST API (loopback, LAN or Tailscale).

Deliberately free of any `mcp` import so it is unit-testable with httpx's
MockTransport. Spec: docs/agentic-api-reference.md (published at
https://www.diffusionbear.com/agentic-api.html).
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any, Callable

import httpx

DEFAULT_BASE_URL = "http://127.0.0.1:8001"
MAX_SAFE_SEED = 9007199254740991
SEED_BATCH_STRIDE = 1024


class ApiError(RuntimeError):
    def __init__(self, status: int, body: str, route: str):
        self.status = status
        self.body = body
        self.route = route
        super().__init__(f"DiffusionBear API {route} -> HTTP {status}: {body[:500]}")


class DiffusionBearClient:
    """Thin wrapper over the REST API. Auth: Bearer key on every /api/*
    route except the public GET /api/version health check."""

    def __init__(
        self,
        base_url: str | None = None,
        api_key: str | None = None,
        timeout: float = 30.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.base_url = (base_url or os.environ.get("DIFFUSIONBEAR_API_URL") or DEFAULT_BASE_URL).rstrip("/")
        self.api_key = api_key if api_key is not None else os.environ.get("DIFFUSIONBEAR_API_KEY", "")
        self._client = httpx.Client(base_url=self.base_url, timeout=timeout, transport=transport)

    def _headers(self, auth: bool) -> dict[str, str]:
        h = {"Accept": "application/json"}
        if auth:
            if not self.api_key:
                raise ApiError(
                    401,
                    "DIFFUSIONBEAR_API_KEY is not set. Export it (or set it in the app's "
                    "Parameters > API Keys view) — every /api/* route except /api/version "
                    "requires the Bearer key.",
                    "auth",
                )
            h["Authorization"] = f"Bearer {self.api_key}"
        return h

    def _request(self, method: str, route: str, *, auth: bool = True, json_body: Any = None) -> Any:
        resp = self._client.request(method, route, headers=self._headers(auth), json=json_body)
        if resp.status_code >= 400:
            raise ApiError(resp.status_code, resp.text, route)
        if resp.status_code == 204 or not resp.content:
            return None
        return resp.json()

    # ---- public health check -------------------------------------------------
    def version(self) -> Any:
        return self._request("GET", "/api/version", auth=False)

    # ---- catalog -------------------------------------------------------------
    def models(self) -> Any:
        return self._request("GET", "/api/models")

    def loras(self) -> Any:
        return self._request("GET", "/api/loras")

    # ---- generation ----------------------------------------------------------
    def generate(self, payload: dict[str, Any]) -> Any:
        """POST /api/generate. Unknown fields are rejected with 422, so callers
        must only include known fields (see build_generate_payload). Never send
        `base_model` here — it is a LoRA-registry field, not a generation field."""
        return self._request("POST", "/api/generate", json_body=payload)

    def job(self, job_id: str) -> Any:
        return self._request("GET", f"/api/jobs/{job_id}")

    def jobs(self) -> Any:
        return self._request("GET", "/api/jobs")

    def cancel_job(self, job_id: str) -> Any:
        return self._request("POST", f"/api/jobs/{job_id}/cancel")

    # ---- outputs -------------------------------------------------------------
    def image_metadata(self, image_id: str) -> Any:
        return self._request("GET", f"/api/images/{image_id}")

    def image_bytes(self, image_id: str) -> bytes:
        resp = self._client.get(f"/api/images/{image_id}/file", headers=self._headers(auth=True))
        if resp.status_code >= 400:
            raise ApiError(resp.status_code, resp.text, f"/api/images/{image_id}/file")
        return resp.content

    # ---- workflows -----------------------------------------------------------
    def wait_for_job(
        self,
        job_id: str,
        timeout_seconds: float = 900.0,
        poll_seconds: float = 2.0,
        sleep: Callable[[float], None] = time.sleep,
        monotonic: Callable[[], float] = time.monotonic,
    ) -> Any:
        """Poll GET /api/jobs/{id} until done (the API has no SSE/WebSocket).
        Raises ApiError on error/cancelled and TimeoutError past the deadline."""
        if poll_seconds <= 0:
            raise ValueError("poll_seconds must be greater than 0")
        if timeout_seconds < 0:
            raise ValueError("timeout_seconds must not be negative")
        deadline = monotonic() + timeout_seconds
        while True:
            job = self.job(job_id)
            status = job.get("status")
            if status == "done":
                return job
            if status in ("error", "cancelled"):
                raise ApiError(0, f"job {job_id} {status}: {job.get('error')}", f"/api/jobs/{job_id}")
            remaining = deadline - monotonic()
            if remaining <= 0:
                raise TimeoutError(f"job {job_id} still {status} after {timeout_seconds}s")
            sleep(min(poll_seconds, remaining))

    @staticmethod
    def _resolve_save_dest(dest_path: str | Path) -> Path:
        raw = Path(dest_path)
        if ".." in raw.parts:
            raise ValueError("path traversal ('..') is not allowed in destination path")
        dest = raw.expanduser().resolve()
        save_root_env = os.environ.get("DIFFUSIONBEAR_MCP_SAVE_ROOT", "").strip()
        # Default-deny: without an explicit root, confine saves to a dedicated
        # folder in the user's home. MCP tool arguments are model-shaped
        # untrusted input (prompt injection), so an unset root must not mean
        # "write anywhere on the machine".
        allowed_root = (
            Path(save_root_env).expanduser().resolve()
            if save_root_env
            else (Path.home() / "DiffusionBear-MCP").resolve()
        )
        try:
            dest.relative_to(allowed_root)
        except ValueError as exc:
            raise ValueError(
                f"destination path must stay inside {allowed_root} "
                "(set DIFFUSIONBEAR_MCP_SAVE_ROOT to choose another root)"
            ) from exc
        return dest

    def save_image(self, image_id: str, dest_path: str | Path, with_metadata: bool = False) -> dict[str, Any]:
        """Write the original bytes to dest_path; optionally the JSON sidecar
        next to it (same name, .json)."""
        dest = self._resolve_save_dest(dest_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        data = self.image_bytes(image_id)
        dest.write_bytes(data)
        out: dict[str, Any] = {"image_id": image_id, "path": str(dest), "bytes": len(data)}
        if with_metadata:
            meta = self.image_metadata(image_id)
            sidecar = dest.with_suffix(".json")
            sidecar.write_text(json.dumps(meta, indent=2, ensure_ascii=False))
            out["metadata_path"] = str(sidecar)
            out["seed"] = meta.get("seed") if isinstance(meta, dict) else None
        return out

    def generate_and_save(
        self,
        payload: dict[str, Any],
        dest_path: str | Path,
        timeout_seconds: float = 900.0,
        poll_seconds: float = 2.0,
        sleep: Callable[[float], None] = time.sleep,
    ) -> dict[str, Any]:
        """Queue a job, wait for it, then save every image (+ sidecar).
        A batch writes name.png, name-2.png, ..."""
        dest = self._resolve_save_dest(dest_path)
        job_id = self.generate(payload)["job_id"]
        job = self.wait_for_job(job_id, timeout_seconds, poll_seconds, sleep)
        saved = []
        for index, result in enumerate(job.get("results") or [], start=1):
            target = dest if index == 1 else dest.with_name(f"{dest.stem}-{index}{dest.suffix}")
            saved.append(self.save_image(result["id"], target, with_metadata=True))
        return {"job_id": job_id, "images": saved}


# Fields accepted by POST /api/generate (strict schema — unknown fields -> 422).
GENERATE_FIELDS = {
    "model", "prompt", "negative_prompt", "width", "height", "steps", "guidance",
    "seed", "quantization", "loras", "batch", "output_format", "sampler",
    "cache_interval", "reference_images", "reference_strength", "stealth",
    "fast_vae", "max_pixels", "use_teacache", "use_kv_cache", "clip_skip",
}


def build_generate_payload(**fields: Any) -> dict[str, Any]:
    """Keep only known generate fields and drop unset (None) ones so the server
    applies its own defaults. Raises if a caller tries to pass base_model."""
    if "base_model" in fields:
        raise ValueError("`base_model` is not a /api/generate field (422). Use `model`.")
    seed = fields.get("seed")
    batch = fields.get("batch") or 1
    if seed is not None:
        if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed <= MAX_SAFE_SEED:
            raise ValueError(f"seed must be an integer between 0 and {MAX_SAFE_SEED}")
        if seed + SEED_BATCH_STRIDE * (batch - 1) > MAX_SAFE_SEED:
            raise ValueError(
                f"seed + {SEED_BATCH_STRIDE} * (batch - 1) must not exceed {MAX_SAFE_SEED}"
            )
    payload: dict[str, Any] = {}
    for key, value in fields.items():
        if key not in GENERATE_FIELDS:
            raise ValueError(f"unknown /api/generate field: {key!r}")
        if value is not None:
            payload[key] = value
    return payload
