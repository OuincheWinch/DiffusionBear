# DiffusionBear Local API

The backend listens at `http://127.0.0.1:8001` by default. With API mode off (the default), callers on the Mac need no token and LAN callers are rejected. The API exchanges JSON except for media downloads and uploads.

## LAN, iPad, and Tailscale access

Enable API mode on the host before opening the listener:

1. While the backend is still loopback-only, call `POST /api/security/keys` with `{"label":"iPad"}` and save the returned `key` securely. The full managed key is shown only at creation. Alternatively, set `DIFFUSIONBEAR_API_KEY` in the backend process environment and restart on loopback first. Use a random key of at least 16 characters with no whitespace. Setting the environment variable does not enable API mode by itself.
2. Call `PUT /api/security/mode` with `{"enabled":true}` on loopback. It returns HTTP 409 if there is no usable key. Once enabled, send `Authorization: Bearer <key>` to protected routes, **including on localhost**.
3. From the repository root, start the backend with `./venv/bin/python backend/main.py --host 0.0.0.0 --port 8001`. Use this launcher, not bare Uvicorn, so the bind guard runs. If API mode is off or there is no strong key, the launcher falls back to `127.0.0.1`.

On an iPad on the same network, use the Mac's LAN address, such as `http://192.168.1.20:8001`; `0.0.0.0` is a listen address, not a client URL. For Tailscale, use the Mac's tailnet IP, or its HTTPS `.ts.net` URL if you have configured Tailscale Serve. Keep the listener on private networks, restrict reachability with the host firewall or tailnet policy, and prefer HTTPS for browser and API clients where available. Do not expose port 8001 to the public internet.

If using a reverse proxy, preserve Bearer authentication and explicitly block access to host-only routes at the proxy. The backend checks the direct peer address and does not trust forwarded client IP headers; a proxy on the Mac can therefore appear to be a loopback caller.

- **CORS:** Only the loopback development origins on ports 5173 and 5174 get cross-origin headers. Serve the LAN browser UI and API on the same origin; arbitrary external browser origins are not supported.
- **Loopback-only operations:** An authenticated direct LAN client still cannot delete gallery images, change the workspace with `POST /api/system/workspace`, open the host path picker with `POST /api/system/pick-path`, or install samplers with `POST /api/samplers/install` or `POST /api/samplers/install-local`.
- **Health check:** `GET /api/version` does not require a Bearer key, but the host and client restrictions still apply.
- A local API Bearer key is not a Hugging Face or Civitai token. Those credentials are configured separately.

## OpenAPI documentation

Set `DIFFUSIONBEAR_ENABLE_DOCS=1` in the backend process environment before starting it. Open `/docs` for Swagger UI, `/redoc` for ReDoc, or `/openapi.json` for the OpenAPI schema. All three are disabled by default. When enabled, the pages and schema are subject to host/client restrictions but do not themselves require a Bearer key. Calls to protected API routes still do.

## Key endpoints

| Method and path | Purpose |
| --- | --- |
| `GET /api/version` | Check backend readiness, version, and API mode. |
| `GET /api/models` | List models; entries with `installed: true` are installed. |
| `POST /api/generate` | Queue generation and return a `job_id`. |
| `GET /api/jobs/{job_id}` | Read progress, final status, and results. |
| `GET /api/images` | List gallery images, paginated; `/api/gallery` also serves this listing. |
| `GET /api/images/{image_id}` | Read image metadata. |
| `GET /api/images/{image_id}/file` | Download image bytes; use `?thumb=true` for a thumbnail when available. |
| `DELETE /api/images/{image_id}` | Delete a gallery image from the host. Loopback only. |
| `GET /api/loras`, `DELETE /api/loras/{name}` | List or remove registered LoRAs. |
| `GET /api/uploads/{filename}` | Read an uploaded reference image. |
| `GET/POST /api/security/keys`, `PUT /api/security/mode` | List or create managed keys and toggle API mode. |
| `GET/POST /api/hf/token`, `GET/POST /api/civitai/token` | Read masked credential status or update a provider token. |

## Examples

### 1. Check health and list installed models on localhost (curl)

Run with API mode off. The second command uses Python's standard library to print only installed model IDs.

```sh
curl -fsS http://127.0.0.1:8001/api/version
printf '\n'
curl -fsS http://127.0.0.1:8001/api/models |
  python3 -c 'import json, sys; print("\n".join(m["id"] for m in json.load(sys.stdin) if m.get("installed")))'
```

### 2. Generate an image and poll for completion (Python)

Run with API mode off and at least one model installed. The script selects the first installed model and uses its generation defaults.

```sh
python3 - <<'PY'
import json
import time
from urllib.request import Request, urlopen

base = "http://127.0.0.1:8001"

def request(path, payload=None):
    if payload is None:
        req = Request(base + path)
    else:
        req = Request(base + path, data=json.dumps(payload).encode("utf-8"),
                      headers={"Content-Type": "application/json"}, method="POST")
    with urlopen(req, timeout=30) as response:
        return json.load(response)

model = next((m["id"] for m in request("/api/models") if m.get("installed")), None)
if not model:
    raise SystemExit("Install a model in DiffusionBear first.")
job_id = request("/api/generate", {"model": model, "prompt": "A watercolor of a snowy mountain at sunrise"})["job_id"]

deadline = time.monotonic() + 900
while time.monotonic() < deadline:
    job = request(f"/api/jobs/{job_id}")
    status = job["status"]
    if status == "done":
        for image in job["results"]:
            print(f'{base}/api/images/{image["id"]}/file')
        break
    if status in {"error", "cancelled"}:
        raise SystemExit(job.get("error") or status)
    time.sleep(2)
else:
    raise SystemExit(f"Stopped polling job {job_id}; it may still be running.")
PY
```

### 3. List the gallery and download an image over LAN or Tailscale (curl)

Set `DIFFUSIONBEAR_API_KEY` in your client environment to the saved key (not a provider token). Set `BASE` to your Mac's reachable address. The example downloads the first image on the page and uses the filename provided by the server; the gallery must contain at least one image.

```sh
(
  set -e
  BASE="http://192.168.1.20:8001"  # Or your HTTPS Tailscale Serve URL.
  : "${DIFFUSIONBEAR_API_KEY:?Set the DiffusionBear API key in your environment}"
  GALLERY=$(curl -fsS -H "Authorization: Bearer $DIFFUSIONBEAR_API_KEY" "$BASE/api/images?limit=5")
  printf '%s\n' "$GALLERY" | python3 -m json.tool
  IMAGE_ID=$(printf '%s\n' "$GALLERY" |
    python3 -c 'import json, sys; items = json.load(sys.stdin)["items"]; print(items[0]["id"]) if items else sys.exit("The gallery is empty.")')
  curl -fsS -OJ -H "Authorization: Bearer $DIFFUSIONBEAR_API_KEY" "$BASE/api/images/$IMAGE_ID/file"
)
```
