# DiffusionBear — User Guide (v0.5.7 Beta)

Local generative studio for Apple Silicon running on **MLX** and **mflux**.
Supports **SDXL (and its derivatives: Juggernaut XL Lightning, RealVisXL, Illustrious)**, **FLUX.1-schnell**, **FLUX.2-klein 4B/9B**, **FLUX.3-klein 5.6B**, **MOSS-Image SFT 5B**, **Qwen-Image-2.1**, **Qwen-Image-Turbo-2.1**, **Krea 2 Turbo**, and **Z-Image-Turbo**.

---

## 1. Requirements

- **Mac Apple Silicon** (M1, M2, M3, M4 — 16 GB+ Unified Memory recommended)
- **macOS 26.2 or later** with Apple Metal
- Sufficient disk space for model weights (cached in `~/Library/Application Support/DiffusionBear/data/models`)

---

## 2. Standalone App Installation & First Launch (macOS Gatekeeper)

If you downloaded the pre-built `DiffusionBear-0.5.7-arm64.zip` (or `.dmg`), the app is ad-hoc signed without a paid Apple Developer ID notarization certificate. On first launch, macOS Gatekeeper blocks execution with this security dialog:

<p align="center">
  <img src="docs/screenshots/gatekeeper-blocked.png" alt="macOS Gatekeeper Alert — DiffusionBear Not Opened" width="340">
</p>

> **“DiffusionBear” Not Opened**  
> *Apple could not verify “DiffusionBear” is free of malware that may harm your Mac or compromise your privacy.*

### 🛠️ How to Authorize & Launch

#### Option A: Terminal 1-Liner (Fastest & Permanent)
1. Unzip the archive (or open `.dmg`) and drag **`DiffusionBear.app`** into your **/Applications** folder.
2. Open **Terminal.app** and run:
   ```bash
   xattr -cr /Applications/DiffusionBear.app
   ```
   *(Or with sudo: `sudo xattr -rd com.apple.quarantine /Applications/DiffusionBear.app`)*
3. Double-click `DiffusionBear.app` — it opens immediately!

#### Option B: System Settings (GUI — No Terminal)
1. Double-click `DiffusionBear.app` once. When the alert appears, click **Done**.
2. Open **System Settings > Privacy & Security**.
3. Scroll down to the **Security** section where you'll see:  
   *“DiffusionBear” was blocked from use because it is not from an identified developer.*
4. Click **Open Anyway**, authenticate with Touch ID / password, and click **Open**.
5. The warning will never appear again.

---

## 3. Starting the Application (Developer / Source Mode)

### 🚀 Recommended: 1-Command Unified Launch (`run-mlx`)
From any terminal, simply run:
```bash
run-mlx
```
*(Or directly `./run.sh` from the repository root).*

This unified script automatically:
1. Checks and frees ports **8001** and **5174** if previously stuck.
2. Starts the **FastAPI backend** with `caffeinate` (preventing macOS from sleeping during heavy renders).
3. Waits for the backend to initialize, then starts the **Vite frontend**.
4. Opens **http://localhost:5174** in your default browser.
5. Handles `Ctrl + C` gracefully to stop backend, frontend, and SDXL engines at once.

---

### Alternative: Manual 2-Terminal Launch
If you prefer running backend and frontend in separate terminals:

**Terminal 1 — Backend (FastAPI API on Port 8001):**
```bash
cd /path/to/DiffusionBear/backend
../venv/bin/python -m uvicorn main:app --reload --port 8001
```

**Terminal 2 — Frontend (React / Vite on Port 5174):**
```bash
cd /path/to/DiffusionBear/frontend
npm run dev
```

Then navigate to:
> **http://localhost:5174**

⚠️ **Important Port Rules:**
- Frontend runs on port **5174** (configured in `vite.config.js`). Port **5173** is reserved for Align-n-GIF.
- Backend runs on port **8001**. Port **8000** is reserved for Align-n-GIF.
- Never change these ports to avoid conflict with other local services.

---

## 4. Stopping & Killing the App in Shell (Tips & Cheat Sheet)

When shutting down or restarting the application, lingering background processes or stuck ports (`Address already in use`) can occur. Here are the essential shell commands:

### A. Standard Graceful Shutdown
In the active terminal windows running Uvicorn and Vite:
- Press `Ctrl + C`.

---

### B. The "Kill Everything" 1-Liner (Recommended)
If terminal sessions were closed, background tasks are stuck, or the port is busy, run this 1-liner to terminate backend, frontend, SDXL engine, and caffeinate:

```bash
pkill -f "uvicorn main:app" ; pkill -f mlx_sdxl_engine.py ; pkill -f "vite" ; pkill -f "caffeinate.*uvicorn"
```

---

### C. Freeing Ports 8001 and 5174 Directly
If Uvicorn throws `[Errno 48] Address already in use` or Vite switches to port 5175:

```bash
# Kill whatever is listening on backend port 8001
lsof -ti :8001 | xargs kill -9

# Kill whatever is listening on frontend port 5174
lsof -ti :5174 | xargs kill -9
```

---

### D. Finding What is Running (Inspection)
To inspect active processes without killing them immediately:

```bash
# Check processes listening on ports
lsof -i :8001
lsof -i :5174

# Search active MLX and diffusion processes
pgrep -fl uvicorn
pgrep -fl mlx_sdxl_engine
pgrep -fl python
```

---

### E. SDXL Subprocess Daemon Behavior
- The SDXL engine (`mlx_sdxl_engine.py`) runs as an isolated subprocess from the same main venv. Its text encoders stay resident.
- It loads when generating with Juggernaut XL and has an automatic **5-minute idle watchdog**: it terminates itself if no new SDXL generations are queued within 5 minutes.
- If you need to immediately free GPU unified memory (reclaiming ~7–11 GB RAM), kill it explicitly:
  ```bash
  pkill -f mlx_sdxl_engine.py
  ```

---

## 5. Key Features & How to Use

### Agentic API & MCP server (for AI agents)
The backend exposes a local REST API on `http://127.0.0.1:8001` (see
[DiffusionBear.com/agentic-api.html](https://www.diffusionbear.com/agentic-api.html)
and [site/assets/agentic-api-reference.md](site/assets/agentic-api-reference.md)).
The repo also ships a proper **MCP server** in [`mcp-server/`](mcp-server/README.md)
(11 tools: `list_models`, `generate_image`, `wait_for_image`, `save_image`, `create_image`, …) so
Claude Desktop / Cursor / Cline can generate locally:

```bash
pip install ./mcp-server          # or: uvx --from git+https://github.com/OuincheWinch/DiffusionBear.git#subdirectory=mcp-server diffusionbear-mcp
# in the .app bundle: /Applications/DiffusionBear.app/Contents/Resources/mcp-server
diffusionbear-mcp                  # stdio; set DIFFUSIONBEAR_API_URL + DIFFUSIONBEAR_API_KEY
# E2E test against a running app (after your own generations are done):
DIFFUSIONBEAR_API_KEY=dbk_... ./venv/bin/python mcp-server/e2e_mcp_test.py
```

### Multi-Model Engine
Select your model in the **Generate** tab:
1. **SDXL & Derivatives**: `Juggernaut XL Lightning` (~9s 4-step), `RealVisXL V5.0 Lightning`, `RealVisXL V5.0 (Hyper-SD)`, `Juggernaut XI v11`, plus any custom single-file SDXL or Illustrious `.safetensors` checkpoint (auto-converted up to 50 steps, with adjustable **CLIP Skip**).
2. **FLUX.1-schnell**: Fast 4-step flow-matching with FLUX.1 LoRA support and fast-VAE decode.
3. **FLUX.2-klein 4B & 9B**: High visual fidelity 4-step flow-matching models with up to 10 reference images and generative fill.
4. **FLUX.3-klein 5.6B**: 16-step flow-matching distilled model with native multi-reference (up to 10 images) and interactive **Virtual Boxes** on the Studio Canvas.
5. **MOSS-Image SFT 5B (and Base 5B)**: Interactive **Virtual Boxes**, reference image, LoRAs, MLX q8-g64 text encoder, and built-in **4-step (`⚡ DMD 4`) and 8-step (`⚡ DMD 8`) DMD step-distillation** adapters.
6. **Qwen-Image-2.1 & Qwen-Image-Turbo-2.1**: 7B single-stream DiT (25-step standard or 8-step distilled Turbo) with negative prompt support.
7. **Krea 2 Turbo 13B**: 8-step default or 4-step accelerated with Krea 2's 4-step distillation LoRA and persistent Q4 text-encoder cache.
8. **Z-Image-Turbo 6B**: Fast 6–8 step generation with sharp architectural geometry.
9. **Qwen-Image Edit**: instruction-based image editing with one to three references and automatic Lightning 4-step LoRA at four steps or fewer.
10. **Bria FIBO 2.0 Edit Turbo & RMBG-3.0**: structured local edit workflows plus background removal with transparent PNG output.
11. **Anima Turbo 2B & DreamLite Mobile 0.39B**: small fast engines for anime-style renders and quick drafts.
12. **Ming-Image 0.2 Design & Design Layer (experimental)**: local structured design generation and RGBA layer decomposition through the native Swift/MLX helper. The Q4/Q8 weight snapshots are private while validation continues; BF16 is required, and the 512 layer bucket is the practical 16 GB default.
13. **Jeveration 4B & RD Flow 64 (experimental)**: one-pass generation and 64×64 pixel-art workflows.

*Note: Swapping models automatically unloads incompatible LoRAs and frees previous engine weights after 5 idle minutes to protect unified memory.*

---

### 📐 Virtual Boxes (Interactive Studio Canvas Layout) — FLUX.3-klein & MOSS-Image SFT 5B
Position subjects and typography precisely on the Studio Canvas without ControlNet:
- Click **`[+] Box`** or any preset chip (**Center**, **Left**, **Right**, **Top**, **Bottom**) above the prompt box to draw color-coded bounding boxes directly on the Studio Canvas.
- Drag and resize boxes on the canvas, assign labels/text, and click **Compose** to format the spatial layout automatically.
- Format: `[ymin, xmin, ymax, xmax] description` (normalized 0–1000 grid) or structured MOSS JSON layout.
- See the complete bilingual guide in [docs/VirtualBox.md](docs/VirtualBox.md) for full instructions and best practices.

---

### 🎛️ ControlNet (control image) — FLUX.1-schnell, Qwen-Image-2.1-Turbo, Z-Image-Turbo
Steer a generation with a control image (depth map, Canny edges, pose…) instead of free prompting:
- Pick a supporting model, then in **Generate → Advanced / ControlNet** add a control image (drag & drop or upload from the gallery) and set the **strength** (0–1).
- The control image **replaces** the reference image on these models — you cannot combine both in one generation.
- Modes: **FLUX.1-schnell** = Canny (edges are extracted for you); **Qwen-Image-2.1-Turbo** and **Z-Image-Turbo** = ControlNet-Union (pass a depth map / edges / pose hint directly).
- The ControlNet weights (~2 GB) are **optional**: they are downloaded **once**, only the first time you use ControlNet on that model, and only if you tick **“Allow required downloads”** in Advanced Settings. Nothing is downloaded at startup; with `HF_HUB_OFFLINE=1` or without the checkbox, the app tells you exactly what to tick instead of failing silently.

---

### 🧠 Smart 16 GB Unified Memory Management
DiffusionBear manages Metal unified memory automatically so 16 GB Macs run 4B–13B models smoothly:
- **Auto Wired-Memory Budget**: Automatically derives `min(68% of unified memory, Apple's recommended working set)` (~10.9 GB on a 16 GB Mac).
- **Auto-Unloading Prompt Enhancer**: Frees **1.2 GB** of RAM before diffusion begins.
- **512px Cosine-Blended VAE Tiling**: Reduces peak 1024×1024 decode memory by **4.5 GB** with zero visible seams.
- **5-Minute Idle Watchdogs**: Automatically releases resident pipelines after 5 minutes of inactivity.

---

### ✨ Dual Local Prompt Enhancer (Prose & JSON)
Next to the Prompt input, click **✨ Enhance**:
- Switch between embedded local 4-bit LLMs (`Qwen2.5-0.5B` or `Qwen2.5-1.5B`) in **Prose** or **`{ } JSON`** mode.
- Adapts prompt structure to the selected model (FLUX/MOSS natural language or structured JSON vs SDXL tag/token style).
- **Guaranteed LoRA trigger word preservation**: Automatically detects active LoRA trigger words and keeps them intact in the enhanced prompt.

---

### Civitai LoRA Downloader & Installed Hub
Download LoRAs directly from Civitai via URL or Model ID:
1. Expand **Civitai Import** in the LoRAs section.
2. Paste a [Civitai LoRA page URL](https://civitai.com/models/582432/wagyu-beef-style-sdxl?modelVersionId=654467&utm_source=diffusionbear.com&utm_medium=website) or enter its model ID (e.g. `582432`).
3. If the model requires Civitai login, click **Civitai API Key** and paste your Civitai API token (stored in `backend/data/civitai_token.txt`).
4. Click **Import**:
   - Downloads run asynchronously with **live progress bar, speed (Mo/s), and cancel button (✕)**.
   - Non-LoRA files (checkpoints >2GB) and incompatible architectures (SD 1.5, Flux.1) are rejected upfront.
5. **Installed LoRAs Hub Drawer**:
   - Click the **Installed LoRAs Hub** button to view all installed LoRAs across every architecture (`SDXL`, `FLUX.2`, `Krea 2`, `Z-Image`).
   - Includes 1-click **"Switch to {Architecture}"** button to immediately swap your active generator to match the LoRA.
   - Delete unwanted LoRAs anytime using the 🗑️ icon.

---

### SDXL Fast VAE & Acceleration
Under the SDXL model settings:
- **Native VAE (JIT Accelerated ~8s)**: Bit-for-bit full-precision VAE decoder with dynamic latents tiling.
- **⚡ Ultra-Fast TAESD (~0.5s)**: Pure MLX tiny autoencoder decoding in 500ms with corrected dynamic range and zero haze.

---

### Civitai-Compliant Image Metadata
All generated images embed full generation metadata into standard PNG `tEXt` chunks and EXIF:
- Prompt, Negative prompt, Steps, Sampler, Seed, Guidance/CFG scale.
- Checkpoint name and canonical AutoV2 hashes.
- LoRAs list with exact version IDs and hashes.
- Generator / Software: `"DiffusionBear"`, Artist: `"www.ouinche.com"`.
- 100% compatible with Civitai upload drag-and-drop parsing.

---

## 6. Gallery & Result Canvas Actions

- **Full-Text & Tag Search**: Filter previous generations in the **Browser** tab.
- **Reuse Parameters**: Click to reload prompt, model, sampler, and settings back into the form.
- **Copy Seed**: Reproduce exact variations.
- **Upscaling**:
  - **High-Fidelity Lanczos (2x / 4x)**: Instant bicubic/lanczos crisp scaling.
  - **✨ AI Neural 2x**: Neural latent upscaling via SeedVR2.

---

## 7. Troubleshooting

| Symptom | Cause | Solution |
|---|---|---|
| Port 8001 / 5174 already in use | Previous server did not exit cleanly | Run `lsof -ti :8001 \| xargs kill -9` and `lsof -ti :5174 \| xargs kill -9` |
| `MemoryError` or daemon crash on LoRA load | File is HTML or corrupted | Delete via UI 🗑️ or run `DELETE /api/loras/{name}` |
| Civitai download returns 401 Unauthorized | Model requires login | Add Civitai token via the UI API Key field or `backend/data/civitai_token.txt` |
| Civitai says "EXIF not found" | Non-standard characters in old images | Run retroactive patch: `python backend/scripts/retroactive_civitai_metadata.py --all` |
| System feels sluggish / high swap | Both SDXL and FLUX resident | Run `pkill -f mlx_sdxl_engine.py` to reclaim memory |
| Generation fails at Step 0 | Metal FE compiler permissions | Ensure backend is launched outside restrictive sandboxes with access to Darwin cache |

---

## 8. Useful Shell Aliases (Optional, for `~/.zshrc`)

To manage DiffusionBear effortlessly from any terminal:

```bash
# 🚀 1-command launch: frees ports, starts backend & frontend, opens browser, traps Ctrl+C
alias run-db='/YOUR/PATH/TO/DiffusionBear/run.sh'

# 🛑 Kill all DiffusionBear processes (backend, SDXL engine, Vite, caffeinate)
alias kill-mlx='pkill -f "uvicorn main:app" ; pkill -f mlx_sdxl_engine.py ; pkill -f "vite" ; pkill -f "caffeinate.*uvicorn"'

# 🧹 Force-free MLX ports (8001 & 5174)
alias free-mlx='lsof -ti :8001,5174 | xargs kill -9 2>/dev/null'

# 🔍 Check MLX status
alias status-mlx='lsof -i :8001 -i :5174 ; pgrep -fl "mlx_sdxl_engine|uvicorn"'
```
