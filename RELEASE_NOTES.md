# DiffusionBear Release Notes

This document contains release notes for each published version of **DiffusionBear**, as well as the standard first-launch guide required for macOS Gatekeeper.

---

## 🍎 Important Note for macOS Users (Gatekeeper / First Launch)

Because DiffusionBear is an independent open-source project built with local ad-hoc code signing (without an expensive paid Apple Developer ID notarization certificate), macOS Gatekeeper protects your Mac by halting the initial double-click with this security alert:

<p align="center">
  <img src="docs/screenshots/gatekeeper-blocked.png" alt="macOS Gatekeeper Alert — DiffusionBear Not Opened" width="340">
</p>

> **“DiffusionBear” Not Opened**
> *Apple could not verify “DiffusionBear” is free of malware that may harm your Mac or compromise your privacy.*

This is standard macOS security behavior for free open-source software. To authorize DiffusionBear:

1. **Move to Applications:** Drag `DiffusionBear.app` into your **/Applications** folder (do not launch it directly from inside the mounted DMG or `~/Downloads`).
2. **Authorize it (choose one of the two methods):**
   * **Method A (Terminal 1-Liner — Fastest):**
     Open **Terminal.app** and run:
     ```bash
     xattr -cr /Applications/DiffusionBear.app
     ```
     *(Or: `sudo xattr -rd com.apple.quarantine /Applications/DiffusionBear.app`)*
     Then simply double-click `DiffusionBear.app` — it opens immediately!
   * **Method B (System Settings — GUI):**
     1. Click **Done** on the alert dialog.
     2. Open **System Settings > Privacy & Security**.
     3. Scroll down to the **Security** section: you will see *“DiffusionBear” was blocked from use because it is not from an identified developer.*
     4. Click **Open Anyway**, enter your Mac password / Touch ID, and confirm **Open**.

Once authorized, the warning will **never return**, and DiffusionBear will launch normally on every future click.

---

## [0.5.7] — 2026-12-27

> **Pure MLX · Apple Silicon Only · 100% Local · Zero Telemetry**
> Requires **macOS 26.2 or newer** (Apple Silicon M1–M6, 16 GB unified memory recommended).

### Highlights
- **ERNIE-Image Turbo 8B:** Baidu's Apache-2.0 single-stream model, distilled to 8 fast steps with img2img and LoRA support. DiffusionBear now exposes **28 built-in models & utilities across 15 families**.
- **Ming Design & Design Layer graduated:** configurable layer count, cleaner transparency, and lower memory usage on 16 GB Macs. The standard app icon and non-seasonal UI are restored.
- **Faster on Apple Silicon, bit-exact quality:** warm caching speeds up MOSS (**1.42× faster**), FIBO (**+6.6%** on 32 GB+ Macs), Qwen-Image 2.1 (**+6.5%**), and Qwen-Image Edit (**+4.6%**) without changing image quality. Strict 16 GB memory limits stay intact.
- **Community Benchmark (opt-in, zero telemetry):** generate a local report from your own sidecars inside the **Community** tab, verify its SHA-256 right in your browser, and submit manually to [OuincheWinch/DiffusionBear-benchmarks](https://github.com/OuincheWinch/DiffusionBear-benchmarks).
- **Hardened security & reliability:** fixed Moebius Erase VAE downloads, strengthened local file/app security, and tightened overall stability across macOS Apple Silicon.

*Asset checksums for v0.5.7 are recorded in [packaging/ALL_SHA256SUMS](packaging/ALL_SHA256SUMS) once the release artifacts are built.*

---

## [0.5.6] — 2026-12-24

> **Pure MLX · Apple Silicon Only · 100% Local · Zero Telemetry**
> Requires **macOS 26.2 or newer** (Apple Silicon M1–M6, 16 GB unified memory recommended).

[Open the DiffusionBear v0.5.6 release on GitHub](https://github.com/OuincheWinch/DiffusionBear/releases/tag/v0.5.6)

### Highlights
- **Ideogram 4.6 full upstream parity (`Ideogram-4.6-dev-code`) & clean direct BF16→Q4 checkpoint (`image-model-mixed/`):** 100% unquantized BF16 VAE (`skip_quantization=True`), 12-step default (`V4_6_TURBO_12`), pure-noise upstream edit default (`DIFFUSIONBEAR_IDEOGRAM46_ALLOW_LATENT_INIT=1` opt-in), untiled reference encode up to `1536×1536` on `>= 16 GB`, terminal Euler target `t_max ≈ 0.9994472`, `float32` `rotary_emb.inv_freq`, and 43 sensitive DiT layers + `embed_tokens`/`norm` kept in native BF16 (`image-model/` left intact for v0.5.4/v0.5.5). Measured on 16 GB M1 (`576×768`, 12 steps): outfit edit skin `c_hf` −9.9%, skin `3×3` grain −18.8%, bg `c_hf` −6.8%, bg `3×3` grain −13.8%.
- **Ideogram 4.6 chained-edit fixes:** MOSSFET v2 auto-bypassed on edits, never silently drop references, precision pixel composite default on painted-mask edits, snapback off by default on global/multi-ref edits, Magic Prompt preserves literal quoted text, and `fp8 → Q4` display sanitizer.
- **Bit-exact lossless performance wins:** SDXL CFG `−29.7%` (`27.71 s → 19.48 s`, identical SHA-256), FIBO 2.0 Edit Turbo `−14.9%` (`207.80 s → 176.93 s`, `mean_abs = 0.0`), GPU latent normalization & VAE encode dedup in `staged_mflux`, and Z-Image `~6%` faster (selective mflux 0.25 port).
- **Moebius Erase tab & Fill model picker:** prompt-free object removal in FP16 MLX (**20% mask limit**) + model selector for generative Fill.
- **Resilient downloads & UX:** byte-level resume & parallel HTTP Range downloads ([DiffusionBear#16](https://github.com/OuincheWinch/DiffusionBear/issues/16)), visible failure reasons, Unlimited-SVG live progress bar, cleaned-up Local API docs (`/docs` + `docs/LOCAL_API.md`), optional LAN Bearer auth, HEX-preserving Prompt Enhancer, and **36 QA-tracked bug fixes**.

### Assets & Checksums

| Asset | Size | SHA-256 |
| --- | ---: | --- |
| `DiffusionBear-0.5.6-arm64.dmg` | `311.4 MiB` (`326,566,888 B`) | `61fb298f06679e9630cef2df65c80602f9b372770729d116333155bd06ddefde` |
| `DiffusionBear-0.5.6-arm64.zip` | `285.8 MiB` (`299,662,106 B`) | `7788d6c29637dbd22a0612696a1034b0652bb8af7a89707485f6b502fc33499c` |

---

## [0.5.4] — 2026-12-09

**Release Date:** 2026-12-09
**Target OS:** macOS 26.2+ (Apple Silicon)
**Package:** `DiffusionBear-0.5.4-arm64.zip` (**285.8 MB**) / `DiffusionBear-0.5.4-arm64.dmg` (**311.5 MB**)
**SHA-256 (ZIP):** `3544fa55d8bac92ba63b9171146721f04cf7f7bbf891f647a67a62bc0ef9d3af`
**SHA-256 (DMG):** `3e2187ee92b8db31373ad7559bb6cb23e67e51f4896d6e3f204729b8095d6788`

### Highlights
- **Ideogram 4.6 Q4 MLX (`Ouinche/Ideogram-4.6-dev-MLX-4bit`):** local Apple Silicon MLX Q4 port with staged memory lifecycle (fits 16 GB unified memory), native Magic Prompt Q4 expansion, and reference-image editing (`official46-logit` scheduler, Qwen-style MRoPE, and chained multi-turn edits).
- **Reference-edit pipeline fixes:** schedule-space `rescaled` init, canonical `x0`-space outside anchoring, `BOX` 16× mask downsampling, and antialiased tint compositing + outer-ring decontamination.
- **Refreshed v0.5.4 benchmark matrix:** 27 configurations / 297 runs measured on Apple M4 Pro (16 GB).
- **License & UI updates:** aligned Ideogram 4.6 non-commercial attribution (`NOTICE`, `sales@ideogram.ai` commercial contact) across the app and docs, updated 9-language v0.5.4 screenshots, and fixed in-app SVG preview/download handling.

---

## [0.5.3] — 2026-12-04

**Release Date:** 2026-12-04
**Target OS:** macOS 26.2+ (Apple Silicon)
**Final source commit:** `6cd3adadfecf2c983fc531def2ee2225ef8b2ad6` (`main`, merge of PR #63)
**Package:** `DiffusionBear-0.5.3-arm64.zip` (**290.5 MB**) / `DiffusionBear-0.5.3-arm64.dmg` (**323.6 MB**)
**SHA-256 (ZIP):** `644d78102b6810727de05940874c42309235626b7b1b5b59fa8511f9137f4cf1`
**SHA-256 (DMG):** `d0b486d8e02986e296554f23064fdd070e04f9bdda2362fc4e88a9890a0684ee`

### ✨ Highlights

- **One consolidated tree:** v0.5.3 merges the public v0.5.2 performance line, the post-release engine/fill work, the experimental Ming branch, and the Unlimited-SVG branch into a single validated release.
- **Ming Layer asset viewer:** generated composite and independent RGBA layers are displayed directly in the result canvas and Gallery, with privacy-aware thumbnails and in-app full-size previews rather than blank native blob-preview windows.
- **Flux2 Klein LoRA detection fixed:** BFL/Comfy and PEFT spellings recognize exact Klein block coverage (5 double + 20 single blocks for 4B, 8 + 24 for 9B). Flux2 adapters are no longer mislabeled as Qwen merely because both vocabularies contain `img_mlp`; incompatible LoRAs fail before generation with a clear compatibility error.
- **Unlimited-SVG (experimental):** local one-shot image-to-SVG vectorization from Gallery or the result canvas, with a q8 MLX snapshot, cancellation/status endpoints, SVG download/open actions, and raster preview generation. It is an image utility, not a Generate text-to-image model. The weight snapshot is private while validation continues.
- **Ming-Image 0.2 Design + Design Layer (experimental):** local MLX Q4/Q8 port, BF16-only compute, staged memory loading, structured design prompting, and MVP RGBA layer decomposition. On a 16 GB Apple M4 Pro macOS VM, the official 6-layer sample completed at the 512 bucket in **651 s** with an **11.66 GB** peak footprint; the app keeps 16 GB runs on the validated 512 bucket unless 1024 is explicitly enabled for experiments.
- **Jeveration 4B one-pass and RD Flow 64 pixel-art engines:** two additional local MLX engines with pinned derivative model cards.
- **Expanded generative fill:** FLUX.2-klein, FLUX.3-klein and Qwen-Image Edit use full-frame textual edits while the painted mask is reserved for compositing; Qwen-Image Edit can automatically use the Lightning 4-step LoRA.
- **Ming packaging fixed at the source:** the Swift helper ships with its required SwiftPM resource bundles, a pinned SwiftPM dependency graph, and the exact mlx-swift Metal shader library validated against the helper.

### ✅ Release validation

- Final local backend integration/non-regression suite on the exact packaged tree: **2,586 tests passed** (100 environment-dependent skips).
- Post-merge GitHub CI on `main` commit `6cd3ada`: Backend, Frontend and Licence data checks passed.
- Frontend: lint exit 0, unit tests passed, production build passed.
- Production-like browser regression for Ming Layer assets passed: exactly one layer panel before/after reveal, in-app checkerboard preview, no blank popup window, correct focus/Escape/backdrop behavior, and no stale sharp preview over blurred Gallery results.
- macOS package validation on an Apple M4 Pro 16 GB VM, exact commit `6cd3ada`: clean checkout, final shell Swift compile, signed app build/install, relocation gates, `/api/version` = 0.5.3, `/` HTTP 200, zero backend traceback, zip extraction identical to the validated app, strict signatures valid, quarantine clearing repeatable, DMG mount valid, and `hdiutil verify` VALID.
- Final Unlimited-SVG smoke test on macOS: valid SVG in **282 s**, **11.4 GB** peak footprint.
- Public-source export audit: **2,990 files**, no local paths, credential signatures, weights, private test harnesses, or `backend/data` store.

### ⚠️ Experimental model limits

Unlimited-SVG remains experimental: output quality depends strongly on scene complexity, decode can take minutes, and the q8 weight snapshot is private while validation continues.

### ⚠️ Experimental Ming limits

Ming remains experimental. BF16 is mandatory on Apple Silicon (FP16 produced non-finite latents in validation). The quantized snapshots are private while validation continues. Layer output follows upstream working-bucket dimensions rather than exact source pixels; at the 1024 bucket one holly garland merged into the tree layer in the validation sample. The app uses the validated 512 bucket by default; 1024 is gated behind an explicit experimental opt-in.

---

## [0.5.2] — 2026-11-27

**Release Date:** 2026-11-27
**Target OS:** macOS 26.2+ (Apple Silicon)
**Package:** `DiffusionBear-0.5.2-arm64.zip` (**229.1 MB**) / `DiffusionBear-0.5.2-arm64.dmg` (**302.1 MB**)
**SHA-256 (ZIP):** `d58f3cd26a614447d66b6572e894b9ec729edcbd83f4b3ebfe9ca814b04da065`
**SHA-256 (DMG):** `b4a2e61983e19e8b4a31e7bee8a542e29d5ed616b36b469e5648e441abb57dc3`

### ✨ Highlights

- **FP16 Compute Precision toggle (`BF16` / `FP16`) + per-request API override** across supported MLX engines, cutting measured M1 latency by approximately 10–68% depending on model.
- **Seamless row-strip VAE decode** on FLUX.2, FLUX.3, Z-Image, MOSS/Kromoss, FIBO 2.0/RMBG-3.0 and Qwen-Image 2.1, reducing 1024×1024 VAE peak MLX memory by about 79–82% in controlled measurements.
- **Qwen-Image 2.1 StepCache** for long non-turbo runs (steps ≥ 16), saving about 31.6–34.4% wall time in controlled measurements.
- **SSD Stream mode** for 8 GB Macs on supported Qwen-Image 2.1/Z-Image paths, reducing the measured Qwen peak footprint from 11.64 GB to 4.18 GB in the validation run.
- **Opt-in FLUX.2-klein 9B pruned 5.1B Q4-G64 text encoder** with isolated prompt-cache keys.
- **Ming-Image 0.2 Design experimental T2I integration** through the native Swift/MLX helper.

> Note: the initial v0.5.2 package omitted the SwiftPM resource bundle required by Ming and required a small hotfix. v0.5.3 fixes this permanently in `build_app.sh`.

---

## [0.5.1] — 2026-11-22

**Release Date:** 2026-11-22
**Target OS:** macOS 26.2+ (Apple Silicon)
**Package:** `DiffusionBear-0.5.1-arm64.zip` (**217.7 MB**) / `DiffusionBear-0.5.1-arm64.dmg` (**285.1 MB**)
**SHA-256 (ZIP):** `fda8b2e03f28a6c641e36173efd78c1486d211d06cfce979a79a44aad4a2747c`
**SHA-256 (DMG):** `20d431809970b22afc12964cb994c74821bb4e5519261f7c95d3d22a52f48f1f`

### ✨ Highlights

- **New built-in models and background removal:** Anima Turbo 2B, DreamLite Mobile 0.39B, and Bria RMBG-3.0 background removal.
- **Built-in MCP server and expanded ControlNet:** local DiffusionBear MCP server plus ControlNet support across compatible MLX pipelines.
- **Consent-gated downloads:** accelerators, adapters, tokenizer repairs and mini-VAEs are not downloaded without consent.
- **Flexible model storage and safer conversion:** local models can live in any absolute folder, including external disks; failed SDXL conversion only removes files it created.
- **Engine speedups and stability:** faster Qwen-Image 2.1 VAE decode, Krea 2 denoising in BF16, FLUX.3 Klein VAE decoder recompilation fix, and Fast VAE support for Anima Turbo.

---

## [0.5.0] — 2026-11-15

**Release Date:** 2026-11-15
**Target OS:** macOS 26.2+ (Apple Silicon M1 / M2 / M3 / M4 / Ultra)
**Package:** `DiffusionBear-0.5.0-arm64.zip` (**217.1 MB** zip → **615 MB** `.app`) / `DiffusionBear-0.5.0-arm64.dmg` (**291.0 MB**)
**SHA-256 (ZIP):** `f2d3bf2865fb53ef215cefcaefb331793ef76119a88cb79dabb7ec38c27a94fa`
**SHA-256 (DMG):** `4a2ed3eba57378c47a80c4a3b4d15bfa50bc461c8986126c1324d4fd7725ec9b`

### ✨ Highlights

<p align="center">
  <img src="docs/screenshots/0.5.0/050_annonce.webp" alt="DiffusionBear v0.5.0 — Pure MLX & Agentic REST API" width="100%">
</p>

Because of the scale of this architectural overhaul — **100% PyTorch removal**, a **rebuilt 3- and 4-stage pure-MLX generation pipeline**, **embedded SHA-256 model integrity verification**, **Kromoss 5B support**, and an **open Agentic REST API** with no cloud tokens or subscriptions — **DiffusionBear jumps directly from v0.4.5 to v0.5.0**.

### 🔥 Pure-MLX Runtime & Trimmed Binary Packaging (`-52%` `.app`, `-45%` `.zip`)

- **Complete PyTorch eradication:** `torch`, `torchvision`, `torchaudio`, `diffusers`, and `accelerate` are 100% removed from the packaged `.app` and default runtime. Every built-in engine (FLUX.1, FLUX.2, FLUX.3, SDXL, MOSS-Image, Kromoss, Qwen-Image, Krea 2, Z-Image, and FIBO 2.0) executes natively on Apple MLX, `safetensors`, NumPy, `transformers`, and `tokenizers`.
- **Leaner binary packaging:** Only the exact runtime modules required are bundled (e.g., `mlx-vlm` installed with `--no-deps`, unused training/eval dependencies pruned), shrinking the standalone `.app` from **1.3 GB → 615 MB** (**-52%**) and the release arm64 `.zip` from **396.7 MB → 217.1 MB** (**-45%**), compiled with `0` build warnings.

### ⚡ Rebuilt 3-Stage / 4-Stage MLX Generation Architecture & Benchmarks

Instead of keeping the Text Encoder, DiT Transformer, and VAE resident in memory for the entire call (which caused swap thrashing on 16 GB Macs), the generation engine now runs a strict sequential component lifecycle where **only one heavy model tree is resident in Unified Memory at a time**:

- **3-Stage Lifecycle (Text-to-Image):**
  1. **Encode:** Load Text Encoder → encode prompt into embeddings → evict Text Encoder (`del`, `gc.collect()`, `mx.clear_cache()`).
  2. **Generate:** Load DiT Transformer (or UNet) → denoise latents → evict DiT.
  3. **Decode:** Load VAE (or fast TAEF/TAESD mini-VAE) → decode latents to pixels → evict VAE.
- **4-Stage Lifecycle (Reference / Image-to-Image / Edit):**
  1. **Reference Encode (Stage 1/4):** Load VAE (or Vision-Language encoder) → encode reference image(s) into latent space (`image_latents` + `image_latent_ids`) → evict Reference VAE.
  2. **Prompt Encode (Stage 2/4):** Load Text Encoder → encode prompt → evict Text Encoder.
  3. **Generate (Stage 3/4):** Load DiT Transformer → denoise with injected reference latents → evict DiT.
  4. **Decode (Stage 4/4):** Load VAE → decode final latents to pixels → evict VAE.

**Benchmark Gains (Apple M1 16 GB, `512×768` medians across 19 matched configs / 209 runs):**
Total suite wall time dropped from **13h 01m 38s** to **5h 24m 26s** (**-58.5%** total, **-4.7%** step-matched):

- **MOSS-Image SFT 5B (4s DMD):** **83.57 s** (**-96.7%** vs 25-step stock)
- **Qwen-Image 2.1 (2s + DMD2):** **46.77 s** (**-32.0%**) · **Qwen-Image 2.1 Turbo (8s):** **158.64 s** (**-19.4%**)
- **FLUX.1-schnell (4s):** **74.22 s** (**-16.5%**) · **RealVisXL V5.0 (8s):** **38.78 s** (**-16.0%**)
- **Juggernaut XL Lightning (4s):** **8.80 s** (**-9.9%**) · **Bria FIBO 2.0 Edit Turbo (4s):** **93.68 s** (**-8.3%**)
- **FLUX.2-klein 9B (4s):** **96.54 s** (**-8.0%**) · **FLUX.2-klein 4B (4s):** **44.09 s** (**-7.2%**)
- **SDXL persistent q4 cache:** warm SDXL + LoRA reloads dropped from ~34 s to ~3.45 s via staged TE/UNet eviction and persistent prequantized artifacts.

### 🧩 Model Families, Qwen 2.5 Prompt Enhancers & New Features

- **Canonical model families & Qwen 2.5 prompt enhancers:** Models are now organized into distinct families (`sdxl`, `flux1`, `flux2`, `flux3`, `krea2`, `z-image`, `qwen`, `moss`, `fibo2`) that never borrow another family's LoRA mappings or metrics, and each family has its own dedicated local **Qwen 2.5** (0.5B / 1.5B MLX) prompt enhancer profile.
- **Kromoss 5B (4-bit MLX) + 8-step Accelerator LoRA:** Added full support for **Kromoss 5B** (`Ouinche/kromoss-mlx-q4`, a 4-bit MLX-quantized distillation of MOSS / `lodestones/Kromoss` under Apache 2.0) paired with its automatic **8-step DMD2 Accelerator LoRA** (`8-steps-dmd2-lora.safetensors`), measuring **129.43 s median** (`512×768`, 8 steps) on a 16 GB M1.
- **Alpha Channel (RGBA Transparency) for Qwen-Image 2.1 & Turbo:** Added an option in **Advanced Settings** on **Qwen-Image 2.1** and **Qwen-Image 2.1 Turbo** to force 4th-channel alpha transparency directly at generation time, with checkerboard transparency preview across the Studio Canvas, Browser, and Image Cards.
- **First-Run Model SHA-256 Verification & Partial Repair:** Embedded model manifests (`model_manifests.json`) inside the app binary. On first launch of v0.5.0, DiffusionBear hashes installed built-in models (leaving custom user models untouched), flags any mismatches from older-version upgrades or incomplete downloads, and offers shard-level partial repair or full re-download (also accessible anytime on the **Models** tab).

### 🤖 Open Agentic REST API & Remote Browser Access (No Cloud Tokens, No Subscriptions)

- **Open backend for local & remote agents:** DiffusionBear's backend (`http://127.0.0.1:8001`) is now open and documented ([diffusionbear.com/agentic-api.html](https://www.diffusionbear.com/agentic-api.html), `docs/parameters-api-guide.md`, `docs/agentic-api-reference.md`) so local or remote AI agents (Claude Code, Cursor, Antigravity, scripts) and remote web browsers (`Chrome`, `Firefox`, `Opera`, `Safari` on Mac/iPhone/iPad) can generate images directly via API — **with zero cloud tokens, zero subscriptions, and zero per-image billing**.
- **API security gateway:** Bearer token or `X-API-Key` (`dbk_...`, SHA-256 hashed) authentication on `/api/*` routes (with `/api/version` public), wildcard bind fail-safe (`127.0.0.1` fallback if no 16+ char key is configured), `429` queue/rate limiting, and `?token=` media URL support for browser `<img>` tags.

### 🛡️ Hardware-Aware Memory, Validation & Fixes

- Krea, Qwen, and FIBO models declare resident-memory estimates; pixel ceilings deduct them before a request is accepted.
- Per-model prompt budgets (8 KiB SDXL, 16 KiB others) prevent silent tokenizer truncation.
- Strictly typed spatial boxes, canonical prompt-enhancer LoRA validation, atomic `loras.json` writes, and SHA-256 prompt-cache manifests.
- All audit findings closed; full backend suite and frontend build pass.

### 📦 Checksums

- `DiffusionBear-0.5.0-arm64.zip` SHA-256: `f2d3bf2865fb53ef215cefcaefb331793ef76119a88cb79dabb7ec38c27a94fa`
- `DiffusionBear-0.5.0-arm64.dmg` SHA-256: `4a2ed3eba57378c47a80c4a3b4d15bfa50bc461c8986126c1324d4fd7725ec9b` (all checksums recorded in `packaging/ALL_SHA256SUMS`).

---

## Release Notes Template (For Future Releases)

```markdown
# DiffusionBear vX.Y.Z

**Release Date:** YYYY-MM-DD
**Target OS:** macOS 26.2+ (Apple Silicon M1 / M2 / M3 / M4 / Ultra)
**Package:** `DiffusionBear-X.Y.Z-arm64.zip` / `DiffusionBear-X.Y.Z.dmg`

### 🍎 First Launch on macOS (Gatekeeper)
Before opening the app for the first time, move `DiffusionBear.app` to `/Applications` and run:
`xattr -cr /Applications/DiffusionBear.app`
*(See the top of RELEASE_NOTES.md for full GUI and terminal instructions.)*

### ✨ Highlights
- Key feature 1
- Key feature 2

### 🚀 What's New
- Feature details

### 🛠️ Fixes & Improvements
- Fix 1
- Fix 2

### 📦 Checksums
- `shasum -a 256 DiffusionBear-X.Y.Z-arm64.zip`: `<sha256>`
```

---

## [0.4.5] — beta — 2026-11-08

**Package:** `DiffusionBear-0.4.5-arm64.zip` — **384 MB**
**SHA-256:** `196afeb2c43c8622ca13b9779e4c76ee619a333f475c1f3a678d863b041cb330`

<p align="center">
  <img src="docs/screenshots/0.4.5/annonce_045.webp" alt="DiffusionBear v0.4.5" width="100%">
</p>

### 🎥 Video Tutorial
Watch the walkthrough: [DiffusionBear video tutorial](https://www.youtube.com/watch?v=D6Nq4XPxHf8&t=1s)

### ✨ What's New
- **Native MLX SDXL engine — rewritten from scratch:** removed the second `venv-sdxl` runtime and `mlx_diffuser`; we now own the MLX UNet, dual CLIP encoders, VAE decoder, schedulers, LoRA stack, 4/8-bit quantization, resident text encoders and TAESD. The second runtime removal cut the app bundle from **1.7 GB to 1.3 GB** and the release zip from **510 MB to 385 MB**. 44-image benchmark: Juggernaut XL Lightning 9.4s, Juggernaut XI 40.8s, RealVisXL V5 40.7s; 0 errors.
- **Long prompts and mandatory adapters:** SDXL prompts are split across 77-token CLIP windows instead of silently truncated; Qwen DMD2 and MOSS DMD adapters auto-restore when missing; Qwen 2.1 reference images now warn to use Qwen-Image Edit for instruction edits.
- **Qwen base self-healing:** the base pack now supplies its own tokenizer/scheduler/model_index instead of borrowing another Qwen install; a bad processor/tokenizer symlink (for example the MOSS `qwen3_5-te-q8g64` text encoder) is detected and replaced with Qwen-Image's own processor. Warm Qwen pipelines are invalidated when model files change and sanitized after every request; incomplete component weights fail with a clear re-download error instead of rendering a texture.
- **Licence display and validation reviewed.**
- **LoRA management polished, including the Krea 2 Turbo LoRA recipe.**
- **MOSS-Image batching fixed:** the second image in a cached batch no longer fails during VAE decode.
- **MOSS LoRAs fixed:** detected/registered as MOSS, selectable in the architecture dropdown, and the real tensor layout now overrides Civitai metadata.
- **Z-Image / FLUX samplers:** Euler now maps to the flow-match scheduler instead of the Krea 2 scheduler.
- **French model sizes:** shown as `GB` instead of `Go`.
- **Qwen-Image integration refined.**
- **Minor bug fixes.**

### 🍎 First Launch on macOS (Gatekeeper)
Before opening the app for the first time, move `DiffusionBear.app` to `/Applications` and run:
`xattr -cr /Applications/DiffusionBear.app`

---

## [0.4.3] — beta — 2026-10-29

### ✨ What's New
- **Browser page revamp:** navigate pages with `←` / `→` and jump directly to a page number.
- **Memory management tweaks:** large generations are checked against the machine's safe megapixel ceiling before the engine starts, preventing Metal out-of-memory crashes.
- **Minor bug fixes.**

### 📦 Package
- `DiffusionBear-0.4.3-arm64.zip`
- SHA-256: `d456806513034b6d7fdfe9301f84ac9b8e21c9a0594421ee1161bf124ac4f88c`

### 📦 Checksums
- `shasum -a 256 DiffusionBear-0.4.3-arm64.zip`: `d456806513034b6d7fdfe9301f84ac9b8e21c9a0594421ee1161bf124ac4f88c`

---

## [0.4.2] — beta — 2026-10-27

### ⚠️ Post-Mortem & Incident Report: v0.4.2 Packaging & Dependency Optimization (Full Transparency)

We believe in complete engineering transparency with our users. Here is what happened with the v0.4.2 release packaging iterations:

#### 1. What Happened (The Initial FIBO Bug)
- The initial v0.4.2 build published on 2026-10-26 (465.6 MB, SHA-256 `cde8d5...`, ~20 early downloads) worked for FLUX.2, SDXL, Krea 2, and Z-Image Turbo.
- However, when attempting to generate with the newly introduced **FIBO 2.0 Edit Turbo**, the app immediately failed with `Generation failed: ModuleNotFoundError: No module named 'mlx_vlm'`.
- **Root Cause**: During local development, FIBO was tested against a local `./venv-fibo/` virtualenv. To keep the app bundle lean, this folder was not copied into the `.app`. Instead, FIBO runs on the main bundled runtime `Resources/venv`. However, `mlx-vlm` was omitted from `packaging/build_runtime_venv.sh`, so users on a clean install lacked the module.

#### 2. The Second Mistake: The 139 MB Dependency Bloat
- When adding `mlx-vlm>=0.7.10` to the build script, running a standard `pip install` pulled the package's default `setup.py` dependencies.
- `mlx-vlm` declared heavy external training dependencies: `pyarrow` (122 MB), `scipy` (80 MB), `pandas` (41 MB), and `matplotlib` (20 MB) — totaling **263 MB of unused code**.
- This produced an inflated temporary package of **604.6 MB** (SHA-256 `9a22c6...`).

#### 3. The Third Mistake: Stripping cv2 (`ModuleNotFoundError: No module named 'cv2'`)
- In an urgent attempt to purge the bloat, `mlx-vlm` was installed with `--no-deps` and all dependencies were stripped, assuming Pillow and MLX handled all image operations.
- **The fatal flaw**: While `pyarrow`, `scipy`, `pandas`, and `matplotlib` were indeed dead weight, `cv2` is a **critical runtime dependency**:
  1. `mflux.models.z_image` imports `controlnet_util.py`, which eagerly executes `import cv2`. Consequently, any generation with **Z-Image Turbo** failed instantly with `ModuleNotFoundError: No module named 'cv2'`.
  2. `backend/fill.py:744` uses `cv2.seamlessClone` for Poisson blending during Studio inpainting fill compositing.
- Standard `opencv-python` is 119 MB uncompressed because it bundles GUI Qt frameworks and FFmpeg codecs.

#### 4. The Final Engineering Solution: `opencv-python-headless` (502 MB)
- `packaging/build_runtime_venv.sh` was updated to explicitly bundle `opencv-python-headless>=4.9.0` alongside `mlx-vlm --no-deps`.
- `opencv-python-headless` is only 48 MB uncompressed, contains zero GUI or video decoder bloat, and restores 100% full runtime support for OpenCV operations (`seamlessClone`, controlnet filters, Z-Image Turbo).
- Added automated guards in `backend/test_fibo_integration.py` (`test_cv2_available_in_runtime` and `test_z_image_turbo_importable_without_cv2_error`) and verified all 113 unit and integration tests pass.
- Added `cv2` and `mflux` to the build script relocation rehearsal gate to ensure no un-relocatable dynamic library ever slips through.
- The clean, fully operational package is **502.0 MB** (103 MB lighter than the bloated 605 MB build):
  - **SHA-256**: `e30878491df578486c5c5594d965b8a535e88561fcaa66cedf9c593eaa77fb80`

#### 5. Audit Table of Build Iterations
| Build Iteration | Size | SHA-256 Checksum | Status |
| :--- | :--- | :--- | :--- |
| **v0.4.2 Verified Release (Current)** | **502.0 MB** | `e30878491df578486c5c5594d965b8a535e88561fcaa66cedf9c593eaa77fb80` | ✅ **Fully operational across all models** |
| *v0.4.2 Missing cv2 Build* | *456.0 MB* | *`62794333b85a164112d065f8cdf24a6310964a22953acb47aa1e46a29440220e`* | ❌ *Missing `cv2` (Z-Image Turbo & fill fail)* |
| *v0.4.2 Bloated Build (Temporary)* | *604.6 MB* | *`9a22c6bd35b1d49fd858830dfdd4ffaf096f83f977e9d52c856358fcffc7ccc4`* | ⚠️ *Functional but carries 263 MB pyarrow/scipy bloat* |
| *v0.4.2 Initial Release (~20 downloads)* | *465.6 MB* | *`cde8d562fbbfaafa91de1acf8e80e36de2d8330b2824498569ec1c09b2a73308`* | ❌ *Missing `mlx_vlm` (FIBO generation fails)* |

---

### 🍎 First Launch on macOS (Gatekeeper)
Before opening the app for the first time, move `DiffusionBear.app` to `/Applications` and run:
`xattr -cr /Applications/DiffusionBear.app`
*(See the top of RELEASE_NOTES.md for full GUI and terminal instructions.)*

### ✨ Highlights
- **Full Support for FIBO 2.0 Edit Turbo (MLX 4-bit):** First-ever 4-bit affine quantized port of Bria AI's state-of-the-art instruction editing model running natively on Apple Silicon via MLX ([`Ouinche/FIBO2-Edit-Turbo-MLX-4bit`](https://huggingface.co/Ouinche/FIBO2-Edit-Turbo-MLX-4bit)).
- **Text-Guided Single Reference Edit:** High-fidelity single reference editing with natural language prompts in only 4 denoising steps (~85s on baseline M1).
- **Studio Masked Edit (Precision Inpainting):** Interactive brush painting directly on reference image backdrop in DiffusionBear Studio. Zero variance outside masked area with automated 1.5px Gaussian edge blending and unmasked composite retention.
- **Multiple References (Multimodal In-Context Editing):** Combine up to 4 reference images (e.g., character portrait + specific dress or object) grounded through the integrated 4-bit Qwen3-VL vision-language encoder.
- **3-Stage Sequential Memory Management:** Lazy component lifecycle (Qwen3-VL → DiT Transformer → FLUX.2 VAE) keeping resident VRAM strictly below 6.8 GB on 16 GB Apple Silicon.
- **Visual Announcement & Benchmark Page:** Interactive showcase, side-by-side comparisons, and telemetry report at [diffusionbear.com/fibo.html](https://www.diffusionbear.com/fibo.html).

### 📦 Checksums
- `shasum -a 256 DiffusionBear-0.4.2-arm64.zip`: `e30878491df578486c5c5594d965b8a535e88561fcaa66cedf9c593eaa77fb80`

---

## [0.4.1] — beta — 2026-10-24

### 🍎 First Launch on macOS (Gatekeeper)

DiffusionBear is ad-hoc signed, so Gatekeeper blocks the first double-click of a downloaded copy — one-time, expected. Move `DiffusionBear.app` to `/Applications`, then either run `xattr -cr /Applications/DiffusionBear.app` in Terminal, or use System Settings → Privacy & Security → **Open Anyway**. *(Full guide at the top of this file.)*

### 🌟 Release Highlights: SDXL Performance Recovery & Unified Memory Optimization

![DiffusionBear v0.4.1 beta](docs/screenshots/0.4.1/041_announce.png)

DiffusionBear v0.4.1 resolves SDXL memory thrashing on Apple Silicon Macs, elevates generation throughput, and introduces our complete empirical 187-generation multi-model benchmark suite.

- **SDXL Memory Thrashing Root-Cause Resolution (+51.9% Suite Acceleration):**
  - **The Issue:** Persistent daemon caching left up to 7.8 GB of stale Metal allocations resident between runs. When clamped against an artificial 6.5 GB limit, subsequent runs suffered from severe Metal buffer evictions and paging stalls (ballooning latencies up to 237s/image).
  - **The Fix:** Systematic cache purging (`gc.collect()` and `mx.clear_cache()`) inside execution `finally:` blocks and daemon loops, combined with removing artificial clamps in favour of dynamic system working-set allocation.
  - **Results:** Global SDXL suite generation time plunged from **4,569.5s (1h 16m 09s)** down to **2,195.9s (36m 35s)**: **+51.9% faster across the board, saving over 39 minutes of compute**.
  - `Juggernaut XL Lightning`: **4.25x faster (+76.5%)**, down from 423.2s to **99.6s** (strictly 9.15s–9.30s per image).
  - `RealVisXL V5.0`: **3.63x faster (+72.5%)**, down from 1,709.9s to **470.8s**.
  - `Juggernaut XI`: **2.15x faster (+53.4%)**, down from 988.3s to **460.8s**.

- **Bit-Identical Visual Fidelity Recovery (&infin; dB PSNR):**
  - Distilled SDXL models (4-step Lightning, 8-step Hyper-SD) require trailing timesteps down to $t=0$. DiffusionBear now automatically promotes them to `euler_trailing` sampling.
  - Verification: `Juggernaut XL Lightning` achieved **&infin; dB PSNR (0.00 / 255 mean pixel difference)** against our September golden baseline — restoring 100% bit-for-bit mathematical visual parity.

- **High-Performance TAESD VAE Decoding:**
  - Integrated standalone `taesdxl` autoencoder for ultra-lightweight, sub-second latent decode (~0.45s), removing VAE decoding bottlenecks.

- **Complete 187-Run Empirical Benchmark Arena:**
  - Dual-benchmark architecture preserving legacy data while introducing all 17 modern configurations across 4 engine families (FLUX, Krea, DiT, SDXL) with an interactive side-by-side comparison slider on both `site/` and `docs/`.

- **Hardened Daemon Lifecycle & Broken Pipe Resilience:**
  - Robust IPC handling protecting against dead socket handles, broken pipes, and ensuring zero orphaned processes on exit.

- **Custom Model Dimensions & Reactive Dimension Tags:**
  - The Parameters tab now exposes and displays exact default dimensions (width and height) for each model. Users can customize and persist model-specific defaults.
  - Active custom dimensions dynamically reflect in the Generate tab with a clear `"Custom"` tag indicator in the model picker and size selector.

- **High-Contrast Dark Mode Form Affordance:**
  - Explicit `color-scheme: dark;` configuration and high-contrast WebKit stepper filters restore crisp visibility to up/down spinners (`input[type="number"]`), select arrows, and navigation chevrons.

### 📦 Checksums

- `shasum -a 256 DiffusionBear-0.4.1-arm64.zip`: `097ccacd46cd3b7707389dadcbd865ea5c4a7b3c5b71f58d5c409d60880ae08c`

---

## [0.4.0] — beta — 2026-10-20

### 🍎 First Launch on macOS (Gatekeeper)

DiffusionBear is ad-hoc signed, so Gatekeeper blocks the first double-click of a downloaded copy — one-time, expected. Move `DiffusionBear.app` to `/Applications`, then either run `xattr -cr /Applications/DiffusionBear.app` in Terminal, or use System Settings → Privacy & Security → **Open Anyway**. *(Full guide at the top of this file.)*

### 🌟 Release Highlights

- **Expanded 12+ Model Lineup Across 8 Families:**
  - **SDXL (and its derivatives):** `Juggernaut XL Lightning`, `RealVisXL V5.0 Lightning`, `RealVisXL V5.0 (Hyper-SD)`, `Juggernaut XI v11`, plus custom single-file SDXL and Illustrious `.safetensors` checkpoints (auto-converted up to 50 steps) with adjustable **CLIP Skip**.
  - **FLUX.1:** `FLUX.1-schnell` (4-step flow-matching with full FLUX.1 LoRA support and fast-VAE decode).
  - **FLUX.2:** `FLUX.2-klein 4B` and `FLUX.2-klein 9B` (up to 10 reference images, LoRAs, and generative fill).
  - **FLUX.3:** `FLUX.3-klein 5.6B` (16-step flow-matching distilled engine, up to 10 reference images, and interactive **Virtual Boxes** spatial layout).
  - **MOSS-Image:** `MOSS-Image SFT 5B` (and `Base 5B`) with interactive **Virtual Boxes**, reference image, LoRAs, MLX q8-g64 text encoder, and automatic **4-step (`⚡ DMD 4` darask0) and 8-step (`⚡ DMD 8` lodestones) DMD step-distillation** adapters (~1–3 min vs. 30 min stock), downloaded on first use with silent fallback to the stock trajectory when offline.
  - **Qwen-Image:** `Qwen-Image-2.1` and `Qwen-Image-Turbo-2.1` (8-step distilled variant).
  - **Krea 2:** `Krea 2 Turbo 13B` (with persistent Q4 text-encoder disk cache eliminating the 7.5 GB bf16 spike).
  - **Z-Image:** `Z-Image-Turbo 6B` (fast 6–8 step generation with sharp geometry).
- **Interactive Virtual Boxes (Studio Canvas HUD):** Draw, drag, resize, and label color-coded spatial boxes (`[ymin, xmin, ymax, xmax]`) directly on the Studio Canvas for **FLUX.3-klein 5.6B** and **MOSS-Image SFT 5B** to place subjects and poster typography without ControlNet.
- **Smart 16 GB Unified Memory Management:**
  - **Auto Wired-Memory Budget & 5-Minute Idle Watchdogs:** Every engine releases its pipeline after 5 idle minutes (tunable, `0` = never release), and the GPU wired limit auto-tunes to your Mac (`min(68% of unified memory, Apple's recommended working set)`, ≈ 10.9 GB on a 16 GB machine). Parameters → Engine & GPU shows live Metal usage, resident pipelines and idle countdowns.
  - **Auto-Unloading Prompt Enhancer:** Reclaims **1.2 GB** of RAM immediately before image generation begins.
  - **512px Cosine-Blended VAE Tiling:** Reduces peak 1024×1024 decode memory by **4.5 GB** with zero visible tile seams.
  - **MLX q8-g64 MOSS Text Encoder & Krea 2 Q4 Text-Encoder Cache:** The app quantises the MOSS encoder once and persists its own ~2.2 GB copy instead of loading 7.5 GB of bf16; Krea 2's encoder is quantised once and reused on later sessions.
- **Gallery Favorites & Privacy Card Blur:** Filter your best images with one-click **☆ Favorites**, and toggle **Blurred** privacy overlays on individual gallery cards (click to reveal).
- **User-Declared Custom Samplers:** Declare your own sampler from a local Python file (`.py`) or a URL — the UI stores it, it appears with a ★ in the sampler menu, and the built-in default sampler stays protected and re-extracts itself if missing or broken.
- **DiffusionBee & Draw Things Local Library Import:** Browse and import models and LoRAs already downloaded by **DiffusionBee** (`.tdict`) and **Draw Things** with a strict read-only guarantee.

### 🛠️ Fixes & Reliability

- **Cached-LoRA crash fixed:** re-running a generation with the same LoRA set hit `RuntimeError: LoRA target layers.… is unavailable` on the cached pipeline; LoRA wrappers are now unwrapped before re-apply.

### 💻 System Requirements

- **Mac:** Apple Silicon only. Intel Macs are not supported.
- **macOS:** 26.2 or later — derived from the minimum-OS load commands of the shipped binaries (MLX, libJACCL); the older 15.0 floor was stale and understated it eleven majors.
- **Memory:** 16 GB unified memory recommended; model weights are not bundled and download on first use into `~/Library/Application Support/DiffusionBear`.

### 📦 Checksums

- `shasum -a 256 DiffusionBear-0.4.0-arm64.zip`: `1e7446aa4848d66055640fcc655c40f434f8a1a9c501902fd70de9bed546407c`

---

## [0.3.9] — beta — 2026-10-18

### 🌟 Release Highlights

- **FLUX.3-klein 5.6B Engine & Flow-Matching Sampler:** Integrated Black Forest Labs' next-gen 16-step flow-matching distillation pipeline (`mlx-community/flux3-image-klein-4bit`) with spatial bounding box prompt conditioning (`[ymin, xmin, ymax, xmax]`), multi-reference image composition (up to 10 images), and strict step bounding (4–24 steps).
- **Studio Canvas & VirtualBox HUD:** Interactive bounding box overlay on the canvas with draggable crosshair positioning, normalized 0–1000 coordinate alignment, real-time prompt sync, and intuitive Clear/Reset actions.
- **Custom SDXL Checkpoint Conversion:** Automatic out-of-process conversion of Civitai single-file SDXL checkpoints into native diffusers layout, custom models family dispatch (Illustrious non-distilled SDXL support with up to 50 steps), and 1-click registration of unrecognised models on disk.
- **External Local Library Discovery:** Native binary `.tdict` parser and SQLite reader to browse and convert external LoRAs and models from **DiffusionBee** and **Draw Things** with a strict read-only guarantee.
- **Persistent Multi-Engine Download Telemetry:** Download progress bars remain active across model tab switches and background operations, backed by real-time speed, ETA, and cancellation controls.
- **Active Generation Header Lock & Color-Coded Indicators:** Header bar permanently displays the running model during active generations even when browsing other engines; model lists feature high-contrast color coding (vibrant green for runnable local models, red for missing/unrunnable checkpoints).
- **Dual Prompt Enhancer:** Direct 2-position toggle (0.5B / 1.5B) with live status indicator and system prompt leakage filtering.
- **Studio Canvas Action Toolbar:** Consolidated 2-row action toolbar with 1-click parameter reuse (`Reuse params`), instant variation, super-resolution upscale (2x / 4x), native file drag/export, and metadata inspector.
- **Nine-Language Localization:** 100% complete catalogue across French (reference), English, German, Italian, Spanish, Chinese, Japanese, Portuguese, and Korean.

### 🛠️ Bug Fixes & Reliability

- **LoRA Dimension & Architecture Guard:** LoRA adapters are validated against model architecture before generation, preventing crashes 90 seconds into inference with mismatched layer errors.
- **Atomic Downloads & Stale Temp Cleanup:** Downloads stream into temp files with SHA-256 validation before replacing target files, preventing corrupted partial models from breaking the registry.
- **SDXL Persistent Engine Subprocess:** SDXL generation persists loaded UNet/VAE weights across generations via a background daemon rather than reloading ~6.5 GB on every run.
- **Metal Memory Stability on 16 GB Macs:** Auto-derived wired memory budget (`min(68% unified memory, Apple recommended working set)` = 10.88 GB limit) preventing SIGABRT buffer overflow.

### 💻 System Requirements

- **Mac:** Apple Silicon only (M1, M2, M3, M4, Pro, Max, Ultra). Intel Macs are not supported.
- **macOS:** macOS 26.2 or later (derived from Mach-O load command minimum OS floor).
- **Memory:** 16 GB unified memory recommended for optimal multi-model performance.
