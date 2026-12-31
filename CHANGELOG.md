# Changelog

All notable changes to **DiffusionBear** are documented here. Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/); versions follow [SemVer](https://semver.org/).

## [0.5.7] — 2026-12-29

### Added
- **ERNIE-Image Turbo 8B:** Baidu's Apache-2.0 single-stream DiT with an 8-step guidance-free schedule, one-image img2img, and ERNIE LoRA support. Following the intentional public de-indexing of Pony, the registry now exposes **28 built-in models & utilities across 15 families**.
- **Community Benchmark (opt-in, zero telemetry):** new **Community** tab in the app to build a machine-scoped benchmark report locally from your own generation sidecars (chip + RAM matched; explicit `include_unknown` opt-in for pre-hardware sidecars), with canonical SHA-256 proof and manual submission to [OuincheWinch/DiffusionBear-benchmarks](https://github.com/OuincheWinch/DiffusionBear-benchmarks). The app never sends anything automatically.
- **Public leaderboard (`site/leaderboard.html`) & GitHub stars cache:** oxil-style rank cards, model-family tabs, hardware/memory facets, URL-synced filters, row inspector, in-browser Web Crypto SHA-256 verification, and local-only submission box, backed by an hourly server-side PHP GitHub cache (`site/api/refresh.php`) shared with the navbar stars badge.
- **Hardware stamping in every engine's sidecar** (`atomic_write_json`) so all engines record chip and unified memory going forward.

### Fixed
- **Moebius Erase downloads:** the generic resumable prefetch no longer requests the VAE from the UNet repository; the VAE is fetched directly from its pinned repo/revision, and the regression test covers the source split.
- **LoRA import & cache integrity (2026-12-29 review):** `_import_lora_from_path` now matches `upload_lora` (409 `lora_replace_required` without explicit replace, active-job guard before copy and re-checked under `_JOBS_LOCK`, safetensors/pair validation, tuned scale preserved on replace, confirmation retry in `GenerateForm`). Cached LoRAs without a source SHA-256 fall back to a local `.sha256` sidecar written at download time (`hash_verified: "source" | "local"`, shown as a "local hash" tag in the drawer across all 9 languages) instead of accepting size/header alone.
- **Security hardening (Sunfire night scan, 2026-12-25):** HIGH/MEDIUM findings fixed — path traversal, JS injection, out-of-bounds read, DoS, and arbitrary file write; LOW findings fixed — export glob leak, symlink evasion, audit gaps, and containment. Follow-up verify-run findings: `local_path` containment, `.bin` memory caps, atomic writes, WKWebView scheme allowlist, shard-existence probe containment, and `weight_map` shard containment in `moss_mlx/vae.py` and `staged_mflux.py`.
- **Secrets hygiene (2026-12-26):** `push.sh` passes the Hugging Face token via environment only, never as argv (CWE-214); `export_public.sh` local-path audit re-enabled (was silently disabled by `grep -rlAa`).
- **Site, SEO & packaging (2026-12-27/28):** `VideoObject` `embedUrl` fix on `tutorial.html` (ep04/ep05/ep10), leaderboard title/description/inbound link, exclude `*.test.js` from site deploys, and hardened standalone bundle packaging (mcp-server rsync excludes tests; relocatability gate).

### Changed
- **Ming Design & Design Layer graduated:** configurable `num_layers`, Stage-2 DiT eviction before VAE decode, and a layer-alpha haze floor; the standard app icon and non-seasonal UI are restored.
- **Measured, bit-exact engine performance:** MOSS defaults to FP16 with high-RAM TE/VAE residency (1.42× faster warm); FIBO serve mode keeps DiT/VAE resident on ≥32 GB Macs (6.59% aggregate wall-time win); Qwen-Image 2.1 keeps its TE resident on eligible high-RAM tiers (6.52%); Qwen-Image Edit caches reference prompt embeddings on disk (4.61%, bit-exact). Strict 16 GB eviction policies remain intact.
- **CI (2026-12-26):** GitHub Actions minutes cut (concurrency `cancel-in-progress`, Playwright e2e manual-only); local suite green via `local_ci.sh` mirror (conftest native tests, test fixes).
- **Dev tooling (2026-12-29):** added `scripts/fix_venv_mflux_from_bundle.sh` to restore the venv's patched `mflux` 0.24.0 as a directory install, and updated tests to stay green on 96 GB M5 Ultra while explicitly guarding the 16 GB M1 wired budget.

### Known Limitations & v0.5.8 Follow-ups
- **Pony public de-indexing (intentional):** Pony is removed from the public registry (28 built-in models), while local custom-model lookup preserves case-insensitive resolution (`pony` / `Pony` / `PONY`). Custom `owner/repo` lookup remains a `v0.5.8` follow-up.
- **Qwen-Image 2.1 reference contract:** `base` supports 1 `img2img` reference (`supports_multi_reference=False`, `max_reference_images=1`); `Turbo` keeps 3 native references. The Turbo phase message (`backend/generator.py:10894-10903`) remains misleading and is deferred to `v0.5.8`.
- **MOSS/Kromoss:** use `50 steps / CFG 3` for the *macro bee* haze recipe; periodic artifacts remain a known issue. The `conv_in` `(128,3,3,3)` encoder fix is required before enabling reference images in `v0.5.8`.
- **v0.5.8 follow-ups:** `img2img` 1-ref support on `ming-image-design` (routing `is_layer_request()`, alpha/4-channel handling, `--strength`, VAE round-trip test); Qwen-Edit pack decision (`~4.56 GB` local vs `~15.49 GB` manifest vs `Ouinche/qwen-image-edit-mflux-q4-full` `~4.25 GB`) and preflight diagnostics (`backend/qwen_engine.py:518-519`); `backend/model_manifests.json` freshness (`app_version: "0.5.3"`, 27/28 missing `ideogram-4.6-dev-fp8`) and fail-open `load_manifests()`.

## [0.5.6] — 2026-12-24

### Added
- **Moebius Erase tab:** prompt-free object removal on the Gallery Fill brush, powered by Moebius (HUSTVL, ECCV 2026) as a dedicated FP16 MLX pipeline (226M-parameter UNet, 20 DDIM steps). Paint a mask, the object is erased, the result lands in the Gallery with source reference and mask. Text-guided Fill still uses FLUX.2-klein. Masks covering more than **20%** of the image trigger a warning and are rejected — Moebius is designed for small to medium objects.
- **Fill model picker:** generative Fill model selection sorted by installed state, with shared size/not-installed presentation and memory of the last choice.
- **Byte-level download resume and visible failure reasons** (DiffusionBear#16): interrupted large LFS downloads resume where they stopped across parallel HTTP Range connections with atomic `.chunks` state; Settings → Models and the first-run installer show why a download failed and surface automatic retries.
- **Unlimited-SVG live progress & header status:** clicking **Vectorize** switches the top status capsule to `Unlimited-SVG` with token count, progress bar, elapsed time, and Cancel button.
- **Local API documentation:** cleaned-up OpenAPI specification at `/docs` plus `docs/LOCAL_API.md` with ready-to-use examples; optional LAN Bearer auth (`DIFFUSIONBEAR_API_KEY`) when exposing the backend on `0.0.0.0`, disabled by default.

### Changed
- **Ideogram 4.6 full upstream parity (`Ideogram-4.6-dev-code`) & clean direct BF16→Q4 checkpoint (`image-model-mixed/`):** 100% unquantized BF16 VAE (`skip_quantization=True`), 12-step default (`V4_6_TURBO_12`), pure-noise upstream edit default (latent-init opt-in via `DIFFUSIONBEAR_IDEOGRAM46_ALLOW_LATENT_INIT=1`), untiled reference encode up to `1536×1536` on `>= 16 GB`, terminal Euler target `t_max ≈ 0.9994472`, `float32` `rotary_emb.inv_freq`, and clean direct BF16→Q4 weights (43 sensitive DiT layers + `embed_tokens`/`norm` in native BF16; `image-model/` intact for v0.5.4/v0.5.5). Measured on 16 GB M1: outfit edit skin `c_hf` −9.9%, skin `3×3` grain −18.8%, bg `c_hf` −6.8%, bg `3×3` grain −13.8%.
- **Bit-exact lossless performance optimizations:** SDXL CFG `−29.7%` (`27.71s → 19.48s`, identical SHA-256), FIBO 2.0 Edit Turbo `−14.9%` (`207.80s → 176.93s`, `mean_abs = 0.0`), GPU latent normalization & VAE encode dedup in `staged_mflux`, and Z-Image `~6%` faster (selective mflux 0.25 port).
- **HEX-preserving Prompt Enhancer, LAN hardening, and dependency refresh:** huggingface-hub 2.8.0, transformers 5.27.1, mlx-vlm 0.8.5, fastapi 0.168.3, uvicorn 0.58.0, httpx 0.29.0, React 19.3.1, Vite 8.4.4.

### Fixed
- **Ideogram 4.6 chained edits:** MOSSFET v2 auto-bypassed on edits, never silently drop references, precision pixel composite default on painted-mask edits, snapback off by default on global/multi-ref edits, Magic Prompt preserves literal quoted text, and `fp8 → Q4` display sanitizer.
- **36 QA-tracked bugs**, including: duplicate Generate guard, Fill/Inpainting modal polling, quarantine xattr stripping on exports, cancelled jobs with saved images, Studio spatial backdrop toggle, readable seed/validation errors, Ideogram download size breakdown, gallery privacy blur, delete confirmation, RMBG/vectorize error rendering, LiteCa label consistency, and model-removal guards.

## [0.5.5] — 2026-12-15

### Added
- **LiteCa DiT acceleration (opt-in toggle in Parameters → Engine):** order-1 residual feature caching across 7 MLX DiT families (MOSS, Qwen-Image 2.1, Qwen-Image Edit, Ideogram 4.6, FLUX.3-klein, Anima, RD Flow 64), with automatic bypass on ≤ 6-step distilled runs, DMD2, stochastic samplers and layer decomposition. Measured on M1 16 GB: FLUX.3-klein 16 steps −54.1% (139.29 s → 63.91 s), Ideogram 4.6 10 steps −46.6% (235.35 s → 125.61 s).
- **Ideogram 4.6 LoRA support:** conversion/fusion of diffusers-style LoRAs, registry integration, and a picker with compatibility checks and trigger metadata in Generate → LoRA.
- **QwenImage21Edit native wiring:** static KV cache and RGBA (alpha) edit/matting; up to 3 reference images.
- **Extended steps up to 50** on distilled and Qwen models behind an explicit "Allow extended steps" acknowledgement (safe ceilings unchanged: 24 for FLUX.3-klein, 25 for Qwen).
- **PWA app icons + web manifest**, styled release DMG window, global gallery privacy blur toggle.

### Changed
- **FP16 ComputePrecision** on the Ideogram 4.6 engine and compiled RMS-norm on RD Flow 64; gallery index scan, directory-size cache and settings reads optimized.
- **Metal wired limit** added to the FIBO engine; LiteCa bypass rules tightened.

### Fixed
- Ming quantized scales/biases preserved in weight_mapper and stack_experts; family-aware Qwen/FLUX.2/FLUX.3 tokenizer contracts; LoRA family and FLUX.2 output-dimension validation; prompt-enhancer hex-color and attribute-binding preservation; fill progress polling through registration races; quarantine xattr stripped at generated-file write and export boundaries.

## [0.5.4] — 2026-12-09

### Added
- **Ideogram 4.6 Q4 MLX (`Ouinche/Ideogram-4.6-dev-MLX-4bit`):** local Apple Silicon MLX Q4 port with staged memory lifecycle (fits 16 GB unified memory), native Magic Prompt Q4 expansion, and reference-image editing (`official46-logit` scheduler, Qwen-style MRoPE, and chained multi-turn edits).
- **Refreshed v0.5.4 benchmark matrix:** 27 configurations / 297 runs measured on Apple M4 Pro (16 GB).
- **9-language v0.5.4 screenshots and Ideogram 4.6 license sync:** aligned non-commercial attribution (`NOTICE`, `sales@ideogram.ai` commercial contact) across the app, `README.md`, and docs.

### Fixed
- **Ideogram 4.6 reference-image editing:** fixed schedule-space `rescaled` init (`u_start = schedule_init_strength`), canonical `x0`-space outside anchoring with terminal `next_t = 1.0`, `BOX` 16× mask downsampling with `MASK_CEIL=1`, and smooth antialiased unpremultiplied tint compositing + outer-ring decontamination.
- **In-app SVG preview & download:** fixed SVG blob viewer and download handling so vectorized outputs open and save cleanly without requiring an external `blob:` URL handler.

## [0.5.3] — 2026-12-04

### Added
- **Unlimited-SVG (experimental):** image-to-SVG vectorization from Gallery/result-canvas image actions through a one-shot q8 MLX subprocess, with progress/cancel endpoints, SVG download/open actions, raster previews, and private experimental weights.
- **Ming-Image 0.2 Design and Design Layer (experimental):** private q4/q8 MLX snapshots, BF16-only compute, staged memory loading, structured text-to-design prompt rewriting, and MVP RGBA layer decomposition. On a 16 GB Apple M4 Pro macOS VM, the official 6-layer sample completed at the 512 bucket in 651 s with an 11.66 GB peak footprint; the 1024 bucket completed in 73 minutes but the app keeps 16 GB runs on the validated 512 bucket unless 1024 is explicitly enabled for experiments. Layer output follows upstream working-bucket dimensions rather than exact source pixels.
- **Jeveration 4B one-pass** and **RD Flow 64 pixel-art** MLX engines, with pinned derivative model cards and host repos.
- **Expanded generative fill:** FLUX.2-klein, FLUX.3-klein and Qwen-Image Edit can perform full-frame textual edits while painted masks are used only for the final composite; Qwen-Image Edit automatically uses the Lightning 4-step LoRA at four steps or fewer.
- **Ming native packaging:** the Swift MingHelper, MLX Metal shader library and the required SwiftPM resource bundles (`swift-transformers_Hub.bundle`, `swift-crypto_Crypto.bundle`) are packaged and verified in the app bundle, closing the v0.5.2 first-run Ming resource-bundle failure without a user-installed hotfix.
- **Ming Layer asset viewer:** composite and independent RGBA layer PNGs are served safely by the backend and rendered in the result canvas/Gallery through privacy-aware thumbnails and in-app full-size previews.
- **Flux2 Klein LoRA family detection:** BFL/Comfy and PEFT spellings recognize exact Klein block coverage (5 double + 20 single blocks for 4B, 8 + 24 for 9B), preventing false Qwen labels caused by shared `img_mlp` module names.

### Fixed
- Registry architecture validation now recognises the executable `rdflow` and `jev` engines.
- Layer decomposition archives are exported through the native shell without deleting a self-overwritten ZIP, reference EXIF orientation is applied before decomposition, layer metadata is not copied into upscaled derivatives, and generated layer bundles are removed with their parent image.
- Prompt-enhancer JSON mode no longer wraps Ming Layer decomposition instructions in the generic scene-generation schema.
- Packaging/test hardening for the SSD-stream memory-peaks path and the isolated prompt-enhancer model cache path.
- Wholly unrecognised or incompatible LoRAs are refused before generation with the compatibility explanation instead of the loader's late "no layers applied" error; stale trainer metadata no longer hides direct architecture declarations.

### Integration note
- v0.5.3 consolidates three previously divergent lines: public v0.5.2 performance work, the post-v0.5.2 `main` engine/fill work, and the experimental Ming/Layer and Unlimited-SVG branches. It is the first single tree containing all three.

## [0.5.2] — 2026-11-27

### Added
- **Compute Precision toggle (`BF16` / `FP16`)** plus per-request API override across supported MLX engines, cutting measured M1 latency by 10–67.9% depending on model.
- **Seamless row-strip VAE decode** on FLUX.2, FLUX.3, Z-Image, MOSS/Kromoss, FIBO 2.0/RMBG-3.0 and Qwen-Image 2.1, reducing 1024×1024 VAE peak MLX memory by about 79–82% with SSIM ≥ 0.9978 in the controlled measurements.
- **Qwen-Image 2.1 StepCache** for long non-turbo runs (steps ≥ 16), saving about 31.6–34.4% wall time in the controlled measurements.
- **SSD Stream mode** for 8 GB Macs on supported Qwen-Image 2.1/Z-Image paths, reducing the measured Qwen peak footprint from 11.64 GB to 4.18 GB in the validation run.
- **Opt-in FLUX.2-klein 9B pruned 5.1B Q4-G64 text encoder** with isolated prompt-cache keys.
- Unified `memory_peaks`, `compute_precision` and `vae_mode` generation telemetry.

## [0.5.1] — 2026-11-19

### Added
- **MCP server (`mcp-server/`):** official Model Context Protocol wrapper around the loopback REST API — FastMCP stdio with 11 tools (`server_info`, `list_models`, `list_loras`, `generate_image`, `job_status`, `wait_for_image`, `list_jobs`, `cancel_job`, `image_metadata`, `save_image`, `create_image`). Bundled in the `.app` at `Contents/Resources/mcp-server`, with `mcp>=1.8,<2` + `httpx` preinstalled in the runtime venv, so agents (Claude Desktop, Cursor, Cline) run it offline with zero cloud cost: `Resources/venv/bin/python -m diffusionbear_mcp.server`. Installable standalone via `pip install ./mcp-server` or `uvx --from git+https://github.com/OuincheWinch/DiffusionBear.git#subdirectory=mcp-server diffusionbear-mcp`. See [mcp-server/README.md](mcp-server/README.md).
- **ControlNet on MLX, download-on-first-use only:** FLUX.1-schnell Canny (Apache-2.0 `mflux-community/flux-1-schnell-controlnet-canny-mflux-q4`, pinned revision), Qwen-Image-2.1-Turbo ControlNet-Union and Z-Image-Turbo ControlNet-Union-2.1 (q4 branch beside the base checkpoint). The NC-licensed InstantX dev pack is deliberately not used. Weights are fetched once, only when a control image is attached on a supporting model and "Allow required downloads" is ticked — never at startup — with `HF_HUB_OFFLINE` respected. Per-stage eviction keeps FLUX.1 ControlNet inside the 16 GB wired budget.
- **DreamLite-mobile (0.39B distilled q4)** and **Anima Turbo 2B q4** models, with prompt-enhancer profiles wired for the full family set.
- **mflux 0.24.0** vendored rebase (carrying the 0.23.0 fork's patches) with Qwen-Image-2.1 prompt-embedding cache pinning; `mlx-teacache` 0.14.1.
- Staged mflux pipeline now reports per-step progress, UI phases and cancellation mid-generation.

### Benchmarks
- M1 16 GB, fresh 0.5.1 pass (2026-11-20): 23 model configurations × 11 prompts = 253 timed studio generations, full-suite wall time **5h 42m 06s**; across the 19 matched configs / 209 runs: **5h 04m 35s** vs **13h 01m 38s** in the reference (**-61.0%** total / **-10.5%** step-matched over 187 runs). DreamLite Mobile 4.62 s median (4 steps), Anima Turbo 24.34 s (4 steps) / 52.75 s (10 steps), FLUX.3-klein 47.70 s (4 steps), Qwen-Image 2.1 (2s + DMD2) 53.31 s, Kromoss 126.96 s (8s DMD2) at 512×768.

## [0.5.0] — 2026-11-14

### Added
- **Pure-MLX MOSS-Image engine:** removed torch/diffusers/MPS from the MOSS runtime. Native MLX transformer, VAE, scheduler and latent creator; Q4 DiT loading; three-stage TE → DiT → VAE eviction. Cuts the `.app` bundle from **1.3 GB to 621 MB** (**-51%**) and the release arm64 `.zip` from **396.7 MB to 217.7 MB** (**-45%**), built with `0` compiler warnings.
- **MOSS DMD acceleration:** native MLX LoRA and DMD time-module loading. 4-step DMD (`darask0`) measures **83.57 s median** at 512×768 (**-96.7%** vs 25-step stock).
- **First-run model SHA-256 verification & partial repair:** hashes installed legacy built-in models once on first launch after an upgrade (custom user models untouched), flags manifest mismatches, and offers shard-level partial or full redownload — also available anytime on the **Models** tab.
- **Universal staged memory:** three-stage txt2img for FLUX.1/2/3, Krea, Qwen and Z-Image; four-stage reference/edit lifecycle for FLUX.2 edit, FLUX.3 edit, FLUX.1/Z-Image img2img, Krea img2img, and Qwen-Image-Edit.
- **SDXL prequantization:** persistent q4 artifact cache with automatic startup warm-up. Warm SDXL+LoRA load dropped from ~34 s to ~3.45 s.
- **SDXL LoRA staging:** TE adapters are applied and evicted before the UNet stage; UNet adapters are applied only after the UNet loads.
- **Release bootstrap:** checks/downloads the MOSS Q4 pack and prequantizes installed SDXL models at startup.
- **Compliance:** root third-party notices plus vendored MOSS MIT/NOTICE and checkpoint attribution files.

### Changed
- **M1 16 GB full-suite benchmark (19 configs × 11 prompts = 209 runs):** **5h 24m 26s** total (**-58.5%** vs prior reference suite, **-4.7%** step-matched): Juggernaut XL Lightning **8.80 s** (`-9.9%`), RealVisXL V5.0 **38.78 s** (`-16.0%`), FLUX.2-klein 4B **44.09 s** (`-7.2%`), Qwen-Image 2.1 (2s+DMD2) **46.77 s** (`-32.0%`), FLUX.1-schnell **74.22 s** (`-16.5%`), MOSS-Image SFT (4s DMD) **83.57 s** (`-96.7%` vs 25s stock), Qwen-Image 2.1 Turbo **158.64 s** (`-19.4%`).
- SDXL idle daemon lifetime raised from 300 s to 1800 s, and subprocess latency regression fixed.
- SDXL artifact cache limit raised from 12 GB to 25 GB.
- Legacy torch-MOSS tests are explicitly skipped; the pure-MLX lifecycle suite covers the replacement path.
- **API security gateway:** Bearer token or `X-API-Key` authentication on every `/api/*` route except the public `/api/version` health check. Keys come from `DIFFUSIONBEAR_API_KEY` or `security.json`; all comparisons are constant-time.
- **Bind fail-safe:** `0.0.0.0`, `::`, `*` and wildcard variants fall back to `127.0.0.1` with a critical log when no strong key (16+ characters) is configured.
- **Generation flood guard:** per-identity sliding window (30 requests/minute, burst 4) and a 64-job queue ceiling return `429` with `Retry-After` before the request body reaches the worker.
- **Media query-token exception:** `?token=` / `?api_key=` accepted only on `GET /api/images/{id}/file` and `GET /api/uploads/{filename}`, so browser `<img>` tags work without a reverse proxy.
- **Runtime frontend key:** `api.js` reads `localStorage["DIFFUSIONBEAR_API_KEY"]` and appends the token to image URLs automatically.
- **Hardware-aware memory reservations:** built-in Krea, Qwen and FIBO models declare resident weight estimates; pixel ceilings now deduct them before accepting a request.
- Free-choice steps and preflight acknowledgement remain enforced across Generate and Fill.
- Prompt budgets are now per model (8 KiB for SDXL, 16 KiB for the others), preventing tokenizer truncation.
- Per-step cost estimates make the 24-hour batch budget active for extended runs.
- Spatial boxes are strictly typed: unknown keys, non-integer coordinates, out-of-range values and inverted ranges are rejected.

### Fixed
- Prompt-enhancer LoRA paths use the canonical validator and reject duplicates.
- Fill requests accept the same extended-step policy and hardware ceilings as Generate.
- Legacy LoRA family pins consult the safetensors header before pinning suspect `sdxl`/`flux2` labels.
- Invalid LoRA `base_model` is reported before a malformed path.
- Prompt-cache manifests, atomic writes and migration retries remain pinned by tests.

### Security / release note
- All audit findings are closed. Remaining architectural constraints are documented: TLS is provided by a reverse proxy, the rate limiter is per process/single worker, and query tokens must be protected by TLS to prevent log leakage.

## [0.4.5] — beta — 2026-11-08

### Changed
- **Native MLX SDXL engine — rewritten from scratch:** removed the second `venv-sdxl` runtime and `mlx_diffuser`; we now own the MLX UNet, dual CLIP encoders, VAE decoder, schedulers, LoRA stack, 4/8-bit quantization, resident text encoders and TAESD. The second runtime removal cut the app bundle from **1.7 GB to 1.3 GB** and the release zip from **510 MB to 385 MB**. 44-image benchmark: Juggernaut XL Lightning 9.4s, Juggernaut XI 40.8s, RealVisXL V5 40.7s; 0 errors.
- **Long prompts and mandatory adapters:** SDXL prompts are split across 77-token CLIP windows instead of silently truncated; Qwen DMD2 and MOSS DMD adapters auto-restore when missing; Qwen 2.1 reference images now warn to use Qwen-Image Edit for instruction edits.
- **Qwen base self-healing:** the base pack now supplies its own tokenizer/scheduler/model_index instead of borrowing another Qwen install; a bad processor/tokenizer symlink (for example the MOSS `qwen3_5-te-q8g64` text encoder) is detected and replaced with Qwen-Image's own processor. Warm Qwen pipelines are invalidated when model files change and sanitized after every request; incomplete component weights fail with a clear re-download error instead of rendering a texture.
- **Licence display and validation reviewed.**
- **LoRA management polished, including the Krea 2 Turbo LoRA recipe.**
- **Qwen-Image integration refined.**
- **Minor bug fixes.**

### Fixed
- **MOSS-Image batching:** cached-prompt second images no longer fail during VAE decode.
- **MOSS LoRAs:** detected and registered as MOSS, selectable in the architecture dropdown, and actual tensor layout overrides Civitai metadata.
- **Z-Image / FLUX Euler sampler:** maps to `flow_match_euler_discrete`, not the Krea 2 scheduler.
- **French model sizes:** use `GB` instead of `Go`.

## [0.4.4] — beta — 2026-10-31

> **🍎 Note for macOS Users (Gatekeeper First Launch):**  
> On first launch, Gatekeeper halts the double-click with *“DiffusionBear” Not Opened*. Drag `DiffusionBear.app` to `/Applications` and run `xattr -cr /Applications/DiffusionBear.app` (or click **Open Anyway** in **System Settings > Privacy & Security**). See [RELEASE_NOTES.md](RELEASE_NOTES.md) for the illustrated guide.

### Added & Optimized
- **Linoy Tsaban 2-Step DMD2 Distillation for Qwen-Image 2.1**:
  - Full native integration of `linoyts/Qwen-Image-2.1-DMD2-2steps` (`pytorch_lora_weights_v1_5.safetensors`).
  - Automated format conversion and key resolution via `lora_compat.py`.
  - Generation speedup: 2-step fast denoise running in ~33s–50s per image after initial graph compilation.
  - UI auto-tuning: step slider clamping to 2 steps, guidance locked to 1.0, and linear scheduler selection when the adapter is active.
- **Gallery Reference Image Filtering**:
  - Dedicated reference image filter button in the Gallery toolbar (`gallery-ref-filter-btn`) to isolate images created with visual reference conditioning.
  - Full reactive support: dynamic prepend of new incoming reference generations and full pagination sync.
  - Multi-language catalog coverage: translation keys added in all 9 supported languages (French, English, German, Spanish, Italian, Portuguese, Japanese, Korean, Chinese).
- **Engine Memory Isolation & Metal OOM Protection**:
  - Pre-emptive synchronous daemon eviction (`_evict_other_engines("mflux")`) enforced before mflux pipeline allocations, guaranteeing that resident background daemons (e.g. Qwen ~10.5 GB) release Metal command buffers and unified memory.
  - Metal OOM exception handler (`try ... except`) added to `variant == "edit"` in `generator.py`, immediately dropping mflux pipelines and flushing the Metal cache upon memory pressure to prevent GPU heap fragmentation.
  - Fixed `is_pipeline_loaded` in `generator.py` so healthy daemons report ready status without triggering false "Loading model weights into Apple Silicon unified memory..." banners.
- **Website & Documentation Unification**:
  - Unified typography, navigation headers, and footers across `site/`.
  - Added historical documentation concerning DiffusionBee 2.5.3 (last official version introducing FLUX.1 without an official deprecation announcement) across all languages.
  - Fixed Google Search Console dataset structured data schema issues (`license` field, valid `creator` schema).

## [0.4.3] — beta — 2026-10-29

> **🍎 Note for macOS Users (Gatekeeper First Launch):**  
> On first launch, Gatekeeper halts the double-click with *“DiffusionBear” Not Opened*. Drag `DiffusionBear.app` to `/Applications` and run `xattr -cr /Applications/DiffusionBear.app` (or click **Open Anyway** in **System Settings > Privacy & Security**). See [RELEASE_NOTES.md](RELEASE_NOTES.md) for the illustrated guide.

### Changed & Fixed
- **Browser page revamp:** page navigation with `←` / `→` and a direct page-number jump field.
- **Memory management tweaks:** generation size is checked against a safe megapixel ceiling before the engine starts, preventing Metal out-of-memory crashes on large generations.
- **Minor bug fixes.**

## [0.4.2] — beta — 2026-10-25

> **🍎 Note for macOS Users (Gatekeeper First Launch):**  
> On first launch, Gatekeeper halts the double-click with *“DiffusionBear” Not Opened*. Drag `DiffusionBear.app` to `/Applications` and run `xattr -cr /Applications/DiffusionBear.app` (or click **Open Anyway** in **System Settings > Privacy & Security**). See [RELEASE_NOTES.md](RELEASE_NOTES.md) for the illustrated guide.

### Added & Optimized
- **Bria FIBO 2.0 Edit Turbo (MLX 4-bit)**:
  - Added native support for **Bria FIBO 2.0 Edit Turbo** (`briaai/Fibo-2.0-edit-turbo`), running as quantized Q4 on MLX (`Ouinche/FIBO2-Edit-Turbo-MLX-4bit`).
  - Powered by a 4.2B parameter Diffusion Transformer (DiT), a Qwen3-VL-4B-Instruct multimodal text/vision encoder, and FLUX.2 VAE.
  - Multi-reference visual conditioning: support for 1 to 4 reference images with automated DeepStack visual feature projection into the DiT conditioning streams.
  - Ultra-fast 4-step FlowMatch Euler generation (~89s @ 512×768, ~65s @ 512×512 on Apple Silicon M1 16 GB).
- **18-Model Benchmark Arena Expansion**:
  - Expanded benchmark suite to 18 SOTA architectures and 198 verified generation runs across Apple Silicon Metal.
  - Full interactive visual comparison slider and matrix published at [diffusionbear.com/benchmark.html](https://www.diffusionbear.com/benchmark.html).

## [0.4.1] — beta — 2026-10-24

> **🍎 Note for macOS Users (Gatekeeper First Launch):**  
> On first launch, Gatekeeper halts the double-click with *“DiffusionBear” Not Opened*. Drag `DiffusionBear.app` to `/Applications` and run `xattr -cr /Applications/DiffusionBear.app` (or click **Open Anyway** in **System Settings > Privacy & Security**). See [RELEASE_NOTES.md](RELEASE_NOTES.md) for the illustrated guide.

### Added & Optimized
- **SDXL Metal Memory Stabilization & 51.9% Suite Acceleration**:
  - Systematic memory clearing (`gc.collect()` + `mx.clear_cache()`) inside execution `finally:` blocks and IPC daemon loops, preventing 7.8 GB Metal cache leaks.
  - Removed artificial 6.5 GB clamp in favour of auto-derived host working set budget, completely eliminating catastrophic Metal buffer paging and eviction stalls.
  - Overall SDXL benchmark compute dropped from **1h 16m 09s** down to **36m 35s** (**+51.9% speedup, 39m 33s saved**).
  - `Juggernaut XL Lightning`: **4.25x faster (+76.5%)** dropping from 423.2s to **99.6s** (strictly 9.15s–9.30s per image).
  - `RealVisXL V5.0`: **3.63x faster (+72.5%)** dropping from 1,709.9s to **470.8s**.
  - `Juggernaut XI`: **2.15x faster (+53.4%)** dropping from 988.3s to **460.8s**.
- **Bit-Identical Visual Fidelity Recovery**:
  - Enforced `euler_trailing` sampler auto-promotion for all distilled SDXL models (`steps <= 8`), eliminating the ~25% residual noise bug.
  - Restored **100% bit-for-bit mathematical parity ($\infty$ dB PSNR, 0.00 pixel diff)** on `Juggernaut XL Lightning` vs September baselines.
- **Fast TAESD VAE Decoding Integration**:
  - Embedded native `taesdxl` tiny autoencoder weights for sub-second latent decode (~0.45s).
- **Comprehensive 187-Run Benchmark Arena**:
  - Full empirical multi-model benchmark across 17 configurations and 4 model families (SDXL, FLUX, Krea, DiT) with interactive dual-benchmark slider dashboard in `site/` and `docs/`.
- **IPC & Daemon Hardening**:
  - Graceful broken-pipe and unhandled exception recovery in `sdxl_engine.py` and `generator.py`, guaranteeing zero zombie processes or stale Metal buffers on exit.

## [0.4.0] — beta — 2026-10-20

> **🍎 Note for macOS Users (Gatekeeper First Launch):**  
> On first launch, Gatekeeper halts the double-click with *“DiffusionBear” Not Opened*. Drag `DiffusionBear.app` to `/Applications` and run `xattr -cr /Applications/DiffusionBear.app` (or click **Open Anyway** in **System Settings > Privacy & Security**). See [RELEASE_NOTES.md](RELEASE_NOTES.md) for the illustrated guide.

### Added
- **Expanded 12+ Model Lineup Across 8 Families**:
  - **SDXL & Derivatives**: `Juggernaut XL Lightning`, `RealVisXL V5.0 Lightning`, `RealVisXL V5.0 (Hyper-SD)`, `Juggernaut XI v11`, plus custom single-file SDXL and Illustrious `.safetensors` checkpoints (auto-converted up to 50 steps) with adjustable **CLIP Skip**.
  - **FLUX.1**: `FLUX.1-schnell` (4-step flow-matching with full FLUX.1 LoRA support and fast-VAE decode).
  - **FLUX.2**: `FLUX.2-klein 4B` and `FLUX.2-klein 9B` (up to 10 reference images, LoRAs, and generative fill).
  - **FLUX.3**: `FLUX.3-klein 5.6B` (16-step flow-matching distilled engine, up to 10 reference images, and interactive **Virtual Boxes** spatial layout).
  - **MOSS-Image**: `MOSS-Image SFT 5B` and `MOSS-Image Base 5B` with interactive **Virtual Boxes**, reference image, LoRAs, MLX q8-g64 text encoder (~2.2 GB), and automatic **4-step (`⚡ DMD 4` darask0) and 8-step (`⚡ DMD 8` lodestones) DMD step-distillation** adapters.
  - **Qwen-Image**: `Qwen-Image-2.1` and `Qwen-Image-Turbo-2.1` (8-step distilled variant).
  - **Krea 2**: `Krea 2 Turbo 13B` with persistent Q4 text-encoder disk cache.
  - **Z-Image**: `Z-Image-Turbo 6B`.
- **Interactive Virtual Boxes (Studio Canvas HUD)**: Draw, drag, resize, and label color-coded spatial boxes directly on the Studio Canvas with bidirectional prompt sync, reference image backdrop toggle, and 1-click JSON composition for FLUX.3-klein and MOSS-Image.
- **Smart 16 GB Unified Memory Management**: Automatic Prompt Enhancer unloading before generation (`-1.2 GB`), 512px cosine-blended VAE tiling (`-4.5 GB` peak RAM at 1024×1024), zero-duplication shared Qwen tokenizer, MLX q8-g64 MOSS text encoder, auto-derived GPU wired limit, and 5-minute idle engine auto-release watchdogs.
- **Gallery Favorites & Privacy Blur**: New `☆ Favorites` filter in the Browser tab and per-card `Blurred` privacy overlay toggle.
- **Custom Python Samplers**: Declare custom `.py` samplers from a local file or URL in Parameters, with automatic fallback protection for the built-in default sampler.

## [0.3.9] — beta — 2026-10-18

> **🍎 Note for macOS Users (Gatekeeper First Launch):**  
> On first launch, Gatekeeper halts the double-click with *“DiffusionBear” Not Opened*. Drag `DiffusionBear.app` to `/Applications` and run `xattr -cr /Applications/DiffusionBear.app` (or click **Open Anyway** in **System Settings > Privacy & Security**). See [RELEASE_NOTES.md](RELEASE_NOTES.md) for details.

### Added
- **Complete Studio UI/UX Overhaul**: Unified macOS desktop aesthetic with native tokenized surfaces, refined segmented sub-tabs, professional vector SVGs across all toolbars and settings, and pixel-perfect header alignment (matching 32px squircle app logo and theme toggle).
- **Studio Canvas Action Toolbar**: Consolidated 2-row action toolbar with 1-click generation parameter reuse (`Reuse params`), instant variation, super-resolution upscale (2x / 4x), native file drag/export, and metadata inspector.
- **Custom Model Onboarding & In-Place Conversion**: Automatic out-of-process conversion of Civitai single-file SDXL checkpoints into diffusers layout, custom models family dispatch (Illustrious non-distilled SDXL support with up to 50 steps), and 1-click "sitting duck" registration of unrecognised models on disk.
- **DiffusionBee & Draw Things Source Support**: Native binary `.tdict` parser and SQLite reader to browse and convert external LoRAs and models with a strict read-only guarantee.
- **Prompt Enhancer Model Selector**: Direct 2-position toggle (0.5B / 1.5B) with live status indicator.
- **Licence Center & Attribution**: Redesigned 2-tab licence center with large squircle application logo, official website (`www.DiffusionBear.com`), and verified open-source model licences.
- **Cross-Page Gallery Navigation**: Seamless multi-page keyboard (<kbd>←</kbd> / <kbd>→</kbd>) and modal arrow navigation in the gallery.
- **Resolution & Aspect Ratio Preservation**: Switching models preserves the user's chosen dimensions and aspect ratio instead of resetting to defaults.

### Fixed
- **A LoRA that does not fit the model is refused before generating.** A FLUX.2
  Klein 9B adapter loaded into the 4B model used to fail ninety seconds into the
  run with "44 of the 144 layers could not be applied". Compatibility is now
  checked against the model's real weights when the LoRA is picked, and
  generation is refused with the mismatched block types named.
- **The prompt enhancer no longer returns its own instructions.** The 0.5B model
  intermittently echoed the system prompt, shipped unparseable JSON as prose, or
  stopped mid-word. Leaked instructions and broken JSON are now refused instead
  of handed over, truncation is trimmed to the last finished sentence, and the
  original prompt can be restored with one click.
- **Imported LoRAs appear immediately** instead of only after a restart. The
  import wrote both the file and the registry entry correctly all along; no
  client ever re-requested the registry afterwards.
- **SDXL generations reuse the loaded model** instead of reloading ~6.5 GB on
  every run. The `--serve` daemon both sides were built for is finally allowed
  to persist across same-model generations.
- **Model installs stay inside the models directory.** A crafted install name
  (`..`) passed containment because it was checked against the asset root
  rather than `models/`. Installs now resolve through the same guard as
  delete and register.
- **Interrupted Civitai downloads are atomic.** The loop wrote in append mode,
  so a retry produced partial+full, and cancel/error left the partial behind.
  Downloads now stream once into a same-directory temp file, validate, and
  replace atomically, with nothing left behind on failure.
- **The Qwen engine uses the generic wired memory budget**, as its own
  comments always said, instead of Krea's.
- **The packaged build verifies the interpreter archive** (SHA-256, pinned per
  release) before extracting it into the app bundle.

## [0.3.8] — beta — 2026-10-11

### Fixed
- **`shapeless=True` compilation removed from every engine we ship** (FLUX.2 txt2img and
  edit, Krea 2, Z-Image). Shapeless compilation cannot infer output shapes for a `Split`
  whose axis length is only known at runtime; Krea 2 died at denoise step 3/8 with
  `[Primitive::output_shapes] Split cannot infer output shapes.` Now shape-specialised,
  which keeps the fusion and drops the crash. Costs ~6 s on a 512×768 FLUX.2 4-step run.
- **FLUX.2 reference-image editing crashed at denoise step 3/4** with
  `[eval] Attempting to eval an array during function transformations like compile or
  vmap is not allowed.` The cause was our own rope memo cache: it keys on
  `ids.reshape(-1).tolist()`, which forces an evaluation, and the reference-image graph
  reaches the rope while `mx.compile` is tracing. The cache now detects the tracing case
  and falls through to the uncached call, so the edit path compiles again.
- **Qwen-Image 2.1 single-file text-encoder layouts no longer crash.** The weight
  definition's selector returned `None` for a `model.safetensors` present without an
  index, producing `AttributeError: 'NoneType' object has no attribute 'download_url'`.
  Both the no-index and single-file-with-index layouts are handled, and the selector now
  always returns the base component. Regression-tested across all three layouts.
- **Installed models are no longer re-downloaded.** `resolve_local_model_path` now falls
  back to the Hugging Face cache and rejects incomplete downloads (`.incomplete` /
  `.part`), so a model already on disk reports `already_installed` instead of fetching
  again. `_newest_complete_hf_snapshot` replaces the old "any weight file" probe.
- **FLUX.2-klein 4B image-to-image used the wrong repository.** The edit branch fell back
  to the unquantised upstream `black-forest-labs/FLUX.2-klein-4B`, pulling ~22 GB. It now
  resolves the installed `mlx-community/flux2-klein-4b-4bit` weights first.
- **`_generate_sdxl` never re-armed the Qwen watchdog** it cancelled on the way in.

### Changed
- **The vendored mflux is now the code that is tested.** The dev venv was synced to
  `packaging/vendor/mflux-src`, so a green test run describes the tree that actually
  ships. FLUX.2 4-step 512×768 measured 42.9 s → 49.2 s after the shapeless change.
- **`LSMinimumSystemVersion` is derived from the payload** instead of hardcoded at 15.0.
  The shipped binaries require **macOS 26.2**, which the old value understated by 11
  releases — Gatekeeper would have refused to launch the app.

### Removed
- **Dead diffusers engine** (`qwen_diffusers_engine.py` and its dispatcher) — unreachable
  since both Qwen models moved to the mflux subprocess.
- **Duplicate Qwen selector monkey-patch** in `generator.py`, and unconditional debug
  prints on the engine hot paths.
- **Temporary `/halloween-report` and `/halloween` routes** — they served files from
  `/tmp` to any unauthenticated caller.

### Added
- **Detected-models panel** — checkpoints downloaded through the browser that are not in
  the registry are listed with their on-disk size, and offered as a runnable alias.
- Regression tests: `test_qwen_text_encoder_layout.py` (9 cases),
  `test_rope_memo_cache.py` (4 cases, reproduces the trace-time `ValueError`).

### Known
- `reference_strength` is accepted and recorded but has **no effect on FLUX**. The edit
  variant starts from pure noise and consumes the reference as conditioning tokens, so
  the value would only skip denoise steps, not increase fidelity.
- Three pre-existing wired-budget assertions in `test_latency_cache` still fail; they
  assert a hardcoded budget that the auto-derived budget replaced in 0.3.6.

### Security
- **Temporary `/halloween-report` and `/halloween` routes removed.** They served a generated
  HTML report from `/tmp` to any unauthenticated caller.
- **`backend/data/` is gitignored in full.** `data/lora_files` is 425 MB and
  `data/hf_token.txt` is a real credential; the previous partial exclusion covered
  only `data/models`.

## [0.3.7] — beta — 2026-10-08

### Added
- **TeaCache step-skipping** (mlx-teacache) for FLUX.2, Krea2, Z-Image — 4-21% speedup on typical runs. Auto-disabled for FLUX.2 img2img where KV cache applies.
- **Disk-backed prompt embedding cache** (SQLite + .npy serialization) — survives restarts, ~9% cold-start improvement.
- **Krea2 Turbo text-encoder quantized at load** (q4, group_size=32) — eliminates 7.5 GB bf16 spike, saves ~52 s cold start. Removed 150+ lines of disk-cache/WeightApplier patch logic.
- **mx.compile with 2-step warmup + shapeless=True** for FLUX.2, Krea2, Z-Image — 11-20% speedup after 2 warmup steps.
- **q2/q3 quantization support** (Phase 5 sweep) — confirms q4 optimal; q3/q2 catastrophic quality loss on FLUX.2/Krea2.

### Changed
- **Krea2 Turbo default to 8 steps** — 4-step + distillation LoRA is computationally identical but lower quality. 8-step is now default for quality.
- **TeaCache auto-disabled for FLUX.2 img2img** — KV cache handles caching instead.
- **4-step + distillation LoRA = 8 steps equivalent** — documented; 4-step only for speed when quality tradeoff acceptable.
- **Disk prompt cache** — SQLite + .npy serialization, 30-day TTL, 1000-entry LRU, survives restarts.

### Fixed
- **Krea2 TE bf16 spike** — was loading 7.5 GB bf16 then quantizing; now loads q4 directly.
- **TeaCache + KV cache conflict** — TeaCache now auto-disabled when KV cache active (FLUX2 img2img).

## [0.3.6] — beta — 2026-10-07

### Fixed
- **Half-downloaded models were reported as INSTALLED.** The installed-status
  probe ignored `.incomplete`/`.part` files under `.cache/` — the exact directory
  `huggingface_hub` stages `local_dir` downloads in — so an unfinished transfer
  read as installed: no Download button, `already_installed` from the API, and
  generation then correctly refusing it. Both probes now count every partial, and
  a killed run's orphaned partial is dropped instead of failing the installer's
  layout check forever (an 18-day-old 13 MB orphan beat every later verification).
- **A failed generation pasted the engine's traceback into the UI.** SDXL daemon
  stderr stays in the diagnostics log; the job error keeps the first actionable
  line and the generation reference. Hugging Face non-checkpoint names are matched
  on token boundaries now, so `exploration`, `floral` and `brave` no longer read
  as `lora`/`vae`.
- **The steps slider promised steps the engine would never run.** A guidance-
  distilled model clamps in the engine (Juggernaut XL Lightning to 12), so a
  20-step request ran 12 while reporting "step 12/20". `/api/models` now exposes
  `max_steps`, the slider tops out there under a "Distilled — max N steps" tag,
  and the progress readout, the ETA and the run agree.

### Changed
- **The one-click preset chips are gone.** They duplicated the size picker and the
  now-capped steps slider, their labels came from the registry untranslated, and
  the row sat between the model picker and Generate.
- SDXL's auto-injected 4-step Lightning LoRA now refuses to stack on top of a
  second distillation adapter (Hyper-SD, LCM) instead of recognising Lightning by
  filename alone.

## [0.3.5] — beta — 2026-10-05

### Fixed
- **Every SDXL model was reported as "Not runnable here".** The table that decides
  which architectures the app can execute covered FLUX.2, Z-Image, Krea and Qwen and
  had no SDXL entry at all — including the registry's own repository, which showed an
  INSTALLED badge beside the claim that it could not run. Four SDXL engines are now
  recognised, and ControlNets, LoRAs, VAEs and upscalers are rejected up front:
  `juggernaut-xl-lightning-4step-controlnet-coreml-6b` matches every required token
  and is not a checkpoint.
- **A failed SDXL load now says what to do** instead of ending in a forty-line
  traceback with `No .safetensors files in .../unet`. Interrupted download,
  single-file checkpoint, empty `unet/` and never-installed each have their own
  message, because they need different fixes.
- **A download was marked installed without being checked.** The task was declared
  successful when the transfer loop finished, without looking at what had been
  written, so an interrupted 9.5 GB shard left an empty `unet/` behind an
  INSTALLED badge.
- **The fast TAESD decode was dead in every shipped build.** It resolved its
  weights from `__file__/data`, which inside the signed bundle is inside the
  signature, so every SDXL render with fast VAE silently fell back to the full VAE.
- **The bundle named the build machine in 88 files** — 82 console-script shebangs,
  both `pyvenv.cfg` homes, six `activate` scripts, a `direct_url.json` and three
  docstrings. Fixed by construction: relative `pyvenv.cfg` homes and `/bin/sh`
  trampolines, so there is no absolute path left to get wrong.
- **23 translations were never actually checked.** The catalogue parser demanded
  exactly two leading spaces while two files indent some entries four and one zero.
  The bound is now exact zero.
- **`Consolas`, a Microsoft font**, was named in two stylesheets and could only ever
  resolve on a Mac with Office installed. Removed.

### Added
- **The app moves port instead of refusing to start.** If something else owns
  8001, it tries 9025, 10049, 11073 … 17217 (ten rungs of +1024). A rung already
  serving a DiffusionBear backend is reused rather than stepped over. Telling our
  backend from someone else's needs the JSON to name DiffusionBear — a 404 from an
  unrelated server looks identical to a healthy answer otherwise.
- **A native-resolution size picker**, replacing a base × ratio control that
  produced sizes no model was trained on.
- `backend/sdxl_layout.py`, `backend/test_font_licensing.py`,
  `backend/test_sdxl_discovery.py`, and a relocation rehearsal that copies the built
  bundle elsewhere and runs it.

### Changed
- The production bundle contains **zero web fonts**, and font licensing is now
  enforced by a default-deny test rather than by inspection.

## [0.3.4] — beta — 2026-10-04

### Fixed
- **The Hugging Face token was saved to one path and read from another.**
  `POST /api/tokens` writes `DATA_DIR/hf_token.txt`; `hf_service.get_hf_token`
  resolved `Path(__file__).parent / "data"`, which inside the app is the signed
  bundle. The token was stored correctly and never read back, so the UI reported
  it unset after every relaunch and gated downloads had nothing to authenticate
  with. Now resolved through `app_settings.DATA_DIR`, matching Civitai.

- **An interrupted download could not be restarted.** The installer rendered its
  actions only when no task had ever existed, so a cancelled or failed download
  left the row with a status and no button. The download button now returns
  whenever nothing is in flight, labelled **Retry**, and `hf_hub_download`
  resumes from the bytes that arrived. Fixed on both the Generate page and the
  Models page, which share the component.

### Added
- **Unrecognised model directories can be adopted.** The storage panel already
  flagged directories nothing referenced; it now proposes which registry model each
  one resembles and can point that model at it, using the same `model_paths`
  override the downloader writes. The directory becomes selectable, stops being
  reported, and nothing is copied — adoption is a pointer, costs no disk, and
  unregistering undoes it.

### Changed
- **The model list is ordered installed-first, then alphabetically** by label, with
  adopted local models sorting by name among the others instead of at the end.
  Sorted in `/api/models` so the Generate dropdown, Models tab and defaults section
  cannot drift apart.

## [0.3.3] — beta — 2026-10-04

### Fixed
- **A fresh install could not finish downloading a model.** Two independent faults,
  both reproduced on a clean machine with an empty store and no Hugging Face cache:

  - `flux2-klein-4b` downloaded `black-forest-labs/FLUX.2-klein-4B` — 22.1 GB of
    upstream weights the app never loads, including a duplicate 7.4 GB checkpoint and
    demo JPEGs — while the pipeline reads `mlx-community/flux2-klein-4b-4bit` at
    4.3 GB. The special case was justified by a comment claiming mflux falls back to
    its own default repo when `model_path` is absent; the code passes `model_path`,
    so the comment was wrong. **17.8 GB saved per install.**
  - The transfer then **stalled rather than failed**. Hugging Face's Xet storage
    backend stopped writing part-way through a 2 GB shard — 575 MB, zero bytes of
    progress, blob lock still held — and raised nothing, so the task sat at 99% for
    ever. Xet is now disabled, which restores the resumable HTTP path, and a stall
    watchdog fails the task after 180s of silence with a message that says what
    happened and that a retry resumes.

  After both: 4.3 GB, 14 files, `installed successfully!` in about 14 minutes,
  detected as installed, no incomplete blobs.

### Note
- The progress bar saturates at 99% by design while files are still moving, because
  the byte counter is clamped to the total and tqdm can over-report across files. The
  file counter in the status line is the honest one.

## [0.3.2] — beta — 2026-10-04

### Fixed
- **Model downloads failed for every mflux model.** The download worker called
  `_hf_repo_cache_dir(repo)`, which lives in `generator.py`, without qualifying it
  or importing it, so the task failed immediately with `name
  '_hf_repo_cache_dir' is not defined`. A fresh install could not obtain any
  model. SDXL downloads were unaffected, which made the failure look
  model-specific rather than total.

  Four tests now cover the download path — including a static check that every
  bare name `routers/downloads.py` calls is defined or imported in that module —
  so the next unqualified cross-module call fails in CI rather than on a click.

## [0.3.1] — beta — 2026-10-03

### Added
- **Civitai as a model source**: browse/search Civitai alongside Hugging Face and download
  checkpoints directly, with token auth and structured `baseModel` classification into the
  SDXL/Flux/Krea buckets.
- **Single-file → diffusers conversion** for Civitai SDXL checkpoints, run out of process so a
  slow conversion cannot stall the API. Normalises CLIP `text_model.*` keys and restores the
  slow tokenizer's `vocab.json`/`merges.txt`, which diffusers loaders otherwise choke on.
- **Register a model from a local folder**, so a converted or hand-assembled diffusers
  directory can be run without touching the model store.
- **Models tab**: detected downloads, runnable-model registration, and honest states for
  models that are present but not runnable.

### Changed
- **New icon and official artwork** — the neon bear/goggles badge is now the app icon, the
  header logo and the favicon, regenerated into `AppIcon.icns` at all required sizes.
- Version is defined once in `backend/app_version.py`; `frontend/src/version.js` and
  `package.json` are generated from it, and a test fails if they drift.
- EXIF `Software`/`Generator` now read `DiffusionBear`. Images written by earlier versions
  keep their original value.

### Fixed
- **Krea 2 text encoder cache**: the community q4 release ships Krea's encoder as bf16 while
  labelling it `quantization_level: 4` (399 keys, zero `.scales`, 7.5 GB). The first build now
  quantises once and persists a ~2.1 GB q4 copy, cutting later loads to 2.26 GB.
- **Wired-memory budget** is auto-derived from unified memory and Apple's recommended working
  set instead of a hardcoded pin, removing a stale 9 GB setting that starved the encoder pass.
- **SDXL conversion failures** now surface the subprocess traceback instead of a bare timeout.
- **Civitai downloads** follow redirects securely and resolve the API token from the settings
  file.

### Known limitations
- Qwen-Image 2.1 needs roughly 5 GB of free memory before it starts. Below that the bf16 VAE
  decode exhausts Metal and the engine dies after writing the image but before reporting
  success, so the job shows as failed while a valid PNG is on disk.

## [0.1.2] — beta — 2026-09-26

### Added
- **Shared model store** via `MLX_DIFFUSION_ASSET_DIR`: several working copies (e.g. a private dev tree beside a public one) can share one set of model weights, SDXL assets and LoRAs instead of re-downloading tens of GB. Generated images, uploads and the LoRA registry stay local to each instance, and deletion is refused for shared SDXL/Krea assets.
- **`./run.sh -s|--silent`**: keeps the launch header and Uvicorn startup output, drops HTTP access logs, and prints one structured line per generation.
- **Generation event log**: each run logs a timestamp, model, prompt, size, steps, seed, batch, guidance, sampler, LoRAs, elapsed time, status and a clickable `file://` link to the output image.
- **128×128 and 256×256** accepted for every model, for quick iteration and pipeline checks. Alignment (16 for mflux engines, 8 for SDXL) and the 2048 maximum are unchanged.
- **Backend test suite** (26 tests) covering dimension rules across every model, image metadata redaction, upscale limits and queue recovery, plus a **supply-chain guard** that fails the build on dangerous code patterns, un-allowlisted outbound hosts, committed credentials, npm lifecycle hooks, unpinned remote dependencies, active git hooks and untrusted workflow triggers.
- `civitai.green` accepted alongside `civitai.com` and `civitai.red`.

### Fixed
- **Civitai downloads could not complete.** The client passed `trust_env` to `requests.get()` (it is a `Session` keyword), called the removed `Response.read()`, rejected valid redirects that carry no peer metadata, and aborted on normal short socket reads. Downloads are now SHA-256 verified and survive redirects and partial reads.
- **Model list reported incomplete installs as ready.** A missing `model_index` component, a stale `.cache` `*.incomplete` file, or an orphaned Hugging Face partial could each mark a model installed. All three are now reported honestly.
- **Generation rejected its own LoRA payload.** The form sent full registry entries while the API validates a strict `{path, scale}` shape; generations failed with `extra_forbidden`. Only the two accepted fields are sent now.
- Local paths are redacted from embedded image metadata.

### Changed
- Version is read from `backend/app_version.py` at launch, so the header and `/api/version` cannot drift.
- CI installs the dependencies the tests actually import, runs on `ubuntu-24.04`, uses node24 actions pinned to commit SHAs, and keeps them current through Dependabot. The repository previously shipped no backend tests, so the CI test step had been passing without running anything.

## [0.1.1] — beta — 2026-09-22
First public beta.

### Added
- **⚖ Licences tab** in the app: per-package + per-model licence tables with repo links, our MIT © Ouinche reminder, and a link to the GitHub repository.
- **Version stamping**: `v0.1.1 (beta)` in the page title and app header; new `/api/version` endpoint; `frontend/src/version.js` and `backend/app_version.py` as the single version sources.
- **Public beta docs**: `CHANGELOG.md`, `CONTRIBUTING.md`, `SECURITY.md`, and a GitHub Actions CI workflow (backend `py_compile`, frontend lint + build).
- README: author credit (Ouinche — www.ouinche.com), AI-assist credit (Gemini, 0xAlpha, Big Pickle), beta disclaimer, refreshed License section.

### Changed
- Prompt Enhancer tightened to a strict output contract (prompt only, hard word cap per engine, no commentary) and tagged *experimental* in the UI.
- Qwen-Image 2.1: demoted to *experimental* — now uses the validated `flow_match_euler_discrete` recipe (quality/portrait presets at 40 steps), refuses >768×768 with a clean error instead of OOMing, and shows a confirmation warning before launch.
- Size caps (`max_pixels`/`max_side`) removed for Krea 2 Turbo and Qwen-Image 2.1 (16 GB caveats documented).
- Header brand moved to consistent `MLX-Diffusion` casing.