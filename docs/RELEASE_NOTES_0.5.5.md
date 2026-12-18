# DiffusionBear v0.5.5 — Release Notes

**Pure MLX · Apple Silicon Only · 100% Local · Zero Telemetry**

DiffusionBear v0.5.5 delivers major FP16 speedups via **LiteCa DiT Residual Caching**, introduces the shared **MOSSFET v2 Enhanced VAE** across 7 models, aligns **Ideogram 4.6** with upstream chained multi-edit quality, and ships a full wave of reliability, privacy, and packaging fixes.

---

## Highlights

### 1. LiteCa DiT Residual Caching (`Normal` / `Medium` / `Fast`)
Opt-in order-1 residual feature caching in **Parameters → Engine** for deterministic Diffusion Transformers (DiT). Automatically bypasses unsafe cases (`≤ 6` steps, DMD2 adapters, stochastic samplers like `er_sde`, Ideogram reference edits, and Ming RGBA layer decomposition).

Measured **FP16 Normal** speedups on an **Apple M1 (16 GB)** at `512×768`:

| Model | Steps | LiteCa OFF | LiteCa Normal | Speedup | Parity (PSNR / SSIM) |
|---|---:|---:|---:|---:|---|
| **Qwen-Image 2.1** | 25 | 291.28 s | **95.60 s** | **×3.05 (-67.2%)** | 17.86 dB / 0.8943 |
| **Ideogram 4.6 Dev Q4** | 20 | 551.83 s | **183.55 s** | **×3.01 (-66.7%)** | 20.07 dB / 0.9072 |
| **FLUX.3-klein 5.6B** | 16 | 176.74 s | **75.42 s** | **×2.34 (-57.3%)** | 22.60 dB / 0.9422 |
| **MOSS-Image SFT 5B** | 25 (CFG 3) | 500.93 s | **229.70 s** | **×2.18 (-54.1%)** | 18.48 dB / 0.8988 |
| **FLUX.2-klein 9B** | 12 | 241.93 s | **137.36 s** | **×1.76 (-43.2%)** | 17.64 dB / 0.8998 |

Interactive 3-mode comparisons and Medium-vs-Fast collapse analysis: **[diffusionbear.com/liteca-acceleration.html](https://www.diffusionbear.com/liteca-acceleration.html)**

---

### 2. Shared MOSSFET v2 Enhanced VAE (`wertz6969/MOSSFET`, Apache-2.0)
Opt-in deeper decoder (**+38 extra ResNet blocks** `[20, 10, 6, 2]`) available in **Advanced Options**:
- **One shared ~890 MB download** in `ASSET_DIR/models/mossfet-v2-vae` is automatically reused across all 7 compatible 32-channel models: **MOSS-Image SFT**, **MOSS-Image Base**, **Kromoss**, **FLUX.2-klein 4B**, **FLUX.2-klein 9B**, **FLUX.3-klein**, and **Ideogram 4.6 Dev Q4**.
- Measured FP16 parity on Apple M1 (16 GB, `512×768`): `31.51 dB` PSNR on `FLUX.2-klein 9B` (`76.18 s → 76.25 s`), `29.17 dB` on `FLUX.3-klein` (`68.60 s → 74.15 s`), `28.78 dB` on `Ideogram 4.6` (`180.56 s → 178.36 s`).

Full guide & A/B visuals: **[diffusionbear.com/mossfet-vae.html](https://www.diffusionbear.com/mossfet-vae.html)**

---

### 3. Ideogram 4.6 Upstream Alignment & Chained Multi-Edit
- Qwen-VL spatial reference positions, `official46-logit` schedule, LAB shade-matched `diff_snapback` enabled by default, and diffusers QKV LoRA fusion.
- Multi-turn chained object edits keep earlier unmasked edits bit-exact while feathering boundaries cleanly.

---

### 4. UI, Privacy & Reliability Fixes
- **Active Engine Mode Badges & Sticky Header:** header pill displays active engine flags (`MLX · FP16 · SSD · LiteCa · Small TE`) with improved contrast; `Allow extended steps` unlocked up to 50 steps.
- **Qwen-Image 2.1 Edit:** native multi-reference conditioning (up to 3 references) and RGBA matting support.
- **P0 Quarantine Strip (`#78`):** strips macOS `com.apple.quarantine` xattrs at all write/export boundaries.
- **Gallery & Studio Polish:** global Gallery Privacy Blur toggle (`#83`), fill modal portal & polling race fixes (`#77`, `#80`), exact hex-color preservation in Qwen2.5 Prompt Enhancer (`#81`), symlinked disk sizing & retained MLX memory peaks (`#82`).
- **Validation & Packaging:** strict tokenizer/LoRA family checks (`#74`, `#76`), Ming Q4/Q8 quantized weight loading fixes, PWA icons (`#73`), styled DMG installer (`#75`), and real-DiT functional contract tests.

---

## Install & Checksums

| Asset | Size | SHA-256 |
|---|---:|---|
| `DiffusionBear-0.5.5-arm64.dmg` | 305.9 MB | `a9214216fd27854c72988c5ab028327e0e1e1af82c960e7191ecf28c459844c1` |
| `DiffusionBear-0.5.5-arm64.zip` | 286.3 MB | `6d21ce82c22cfaeb0d32bc4961008bade67ca54bd2eef6349c6ac0f9a38b29a6` |

### 🍎 How to Open on First Launch (macOS Gatekeeper Bypass)

Because DiffusionBear is a free, open-source project signed ad-hoc (without a paid Apple Developer ID notarization certificate), macOS Gatekeeper pauses the very first double-click of a downloaded copy with this dialog:

<p align="center">
  <img src="https://raw.githubusercontent.com/OuincheWinch/DiffusionBear/main/docs/screenshots/gatekeeper-blocked.png" alt="macOS Gatekeeper alert — DiffusionBear Not Opened" width="340">
</p>

> **"DiffusionBear" Not Opened** — *Apple could not verify "DiffusionBear" is free of malware that may harm your Mac or compromise your privacy.*

**Follow this one-time 60-second procedure:**

1. **Unzip / mount and move to `/Applications`:** Drag **`DiffusionBear.app`** into your **/Applications** folder *(do not launch it from `~/Downloads` or inside the `.dmg`/`.zip`)*.
2. **Bypass Gatekeeper (choose Option A or Option B):**
   * **Option A — Fastest (Terminal 1-Liner):** Open **Terminal.app**, paste this command, and press Return:
     ```bash
     xattr -cr /Applications/DiffusionBear.app
     ```
     Then double-click **`DiffusionBear.app`** in `/Applications` — it opens right away!
   * **Option B — No Terminal (System Settings GUI):**
     1. Click **Done** on the Gatekeeper dialog.
     2. Open **System Settings → Privacy & Security**.
     3. Scroll down to the **Security** section (*"DiffusionBear was blocked to protect your Mac"*).
     4. Click **Open Anyway**, authenticate with Touch ID or your password, and click **Open**.

Once authorized, macOS remembers your choice and **never shows the alert again**.

## Documentation & Benchmarks
- **Full v0.5.5 Benchmarks:** [diffusionbear.com/benchmark.html](https://www.diffusionbear.com/benchmark.html)
- **LiteCa Residual Caching:** [diffusionbear.com/liteca-acceleration.html](https://www.diffusionbear.com/liteca-acceleration.html)
- **MOSSFET v2 Enhanced VAE:** [diffusionbear.com/mossfet-vae.html](https://www.diffusionbear.com/mossfet-vae.html)
- **FP16 M1 Acceleration:** [diffusionbear.com/fp16-acceleration.html](https://www.diffusionbear.com/fp16-acceleration.html)
