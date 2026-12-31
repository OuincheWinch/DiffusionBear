import { memo, useRef } from "react";
import { API_BASE, imageUrl, withMediaToken } from "../api";
import { useI18n } from "../i18n/I18nContext";
import { incrementSeedValue, MAX_SAFE_SEED } from "../utils/seedUtils";

function clampRefStrength(v) {
  const n = Math.round((Number(v) + Number.EPSILON) * 100) / 100;
  return Math.min(1, Math.max(0.01, n));
}

function GenerationParams({
  modelInfo,
  width,
  setWidth,
  height,
  setHeight,
  steps,
  setSteps,
  allowExtendedSteps = false,
  setAllowExtendedSteps = null,
  guidance,
  setGuidance,
  seed,
  setSeed,
  seedError = null,
  batch,
  setBatch,
  negativePrompt,
  setNegativePrompt,
  sampler,
  setSampler,
  mossDistill,
  setMossDistill,
  cacheInterval,
  setCacheInterval,
  clipSkip,
  setClipSkip,
  supportsRef,
  supportsMultiRef,
  maxReferenceImages = 1,
  refImages,
  refStrength,
  setRefStrength,
  pickRefImages,
  removeRefImage,
  insertIntoPrompt,
  supportsControlnet = false,
  controlImage = null,
  setControlImage = null,
  pickControlImage = null,
  controlnetStrength = 1.0,
  setControlnetStrength = null,
  maxPixels,
  setMaxPixels,
  isPaintingMask = false,
  onTogglePaintMask = null,
  hasMask = false,
  onClearMask = null,
  transparentPng = false,
  setTransparentPng = null,
  numLayers = "",
  setNumLayers = null,
  mossfetVae = false,
  setMossfetVae = null,
  unlockReferenceCap = false,
  setUnlockReferenceCap = null,
  canUnlockRefCap = false,
  rawMaxRefImages = 1,
  cappedMaxRefImages = 1,
  allowDownloads = false,
  setAllowDownloads = null,
  magicPrompt = false,
  setMagicPrompt = null,
  litecaEnabled = false,
  ramGb = null,
}) {
  const { t } = useI18n();

  async function handlePaste() {
    if (!supportsRef) return;
    if (refImages.length >= maxRefImages) return;
    try {
      const items = await navigator.clipboard.read();
      for (const item of items) {
        if (item.types.includes("image/png") || item.types.includes("image/jpeg") || item.types.includes("image/webp")) {
          const blob = await item.getType("image/png") || await item.getType("image/jpeg") || await item.getType("image/webp");
          const file = new File([blob], `pasted-${Date.now()}.png`, { type: blob.type });
          const dt = new DataTransfer();
          dt.items.add(file);
          pickRefImages({ target: { files: dt.files } });
          break;
        }
      }
    } catch (err) {
      console.warn("[GenerationParams] Paste failed:", err);
    }
  }
   // De-duplicated and sorted so the dropdown order is stable regardless of how the
   // registry listed them, and so a registry repeating a name cannot fake a choice.
   const samplerChoices = [...new Set(modelInfo.samplers || [])].sort();

   // The policy comes from /api/models and is derived from this machine. The
   // slider stops at the no-warning ceiling; the number input reaches the hard
   // ceiling, which requires the explicit acknowledgement below.
   const policy = modelInfo?.steps_policy || {};
   const stepsCap = Number(policy.safe_max_steps) > 0
     ? Number(policy.safe_max_steps)
     : (Number(modelInfo?.max_steps) > 0 ? Number(modelInfo.max_steps) : 50);
   const hardStepsCap = Number(policy.hard_max_steps) > 0
     ? Number(policy.hard_max_steps)
     : stepsCap;
   const extendedAvailable = Boolean(modelInfo?.extended_steps_allowed)
     && hardStepsCap > stepsCap && typeof setAllowExtendedSteps === "function";
   const sliderMax = allowExtendedSteps && extendedAvailable ? hardStepsCap : stepsCap;
   const isExtended = Number(steps) > stepsCap;
   const distillCapped = Boolean(modelInfo?.is_distilled);
   const minSteps = modelInfo?.id === "flux3-klein" ? 4 : 1;

  const maxRefImages = Math.max(1, Number(maxReferenceImages) || 1);

  // Only the FLUX.2/FLUX.3 mflux models do true in-context conditioning
  // (image tokens injected into cross-attention). Other multi-ref models
  // (FIBO 2.0, Qwen-Edit, ...) use semantic conditioning, so the badge and
  // hint must follow the selected model, not just the multi-ref capability.
  const modelId = String(modelInfo?.id || "");
  const isFluxInContext = /^flux[23]/.test(modelId);
  // On machines with enough memory LiteCa x Ideogram 4.6 measures clean even at
  // 10-12 steps (M4 Pro 16 GB, exp D 2026-12-20: sharp faces at 512x768 and
  // 768x1024, 10 steps). The face corruption observed on an M1 is suspected to
  // come from memory pressure (silent tiled VAE decode fallback), not from
  // LiteCa itself. Warn only on machines where pressure is plausible; with
  // unknown memory, stay conservative and show the warning.
  const LITECA_IDEOGRAM_MAX_STEPS = 12;
  const LITECA_IDEOGRAM_SAFE_RAM_GB = 16;
  const isIdeogramFamily = modelId.startsWith("ideogram") || modelInfo?.family === "ideogram";
  const lowMemoryHost = ramGb == null || Number(ramGb) <= LITECA_IDEOGRAM_SAFE_RAM_GB;
  const litecaIdeogramRisk = Boolean(litecaEnabled) && isIdeogramFamily && lowMemoryHost
    && Number(steps) <= LITECA_IDEOGRAM_MAX_STEPS;
  const hasReferences = Array.isArray(refImages) && refImages.length > 0;
  // WKWebView (packaged .app) never opens the picker for a display:none file
  // input, so the add-card drives this input programmatically via ref.
  const fileInputRef = useRef(null);


  function randomizeSeed() {
    setSeed("");
  }

  function incrementSeed(delta) {
    setSeed((prev) => incrementSeedValue(prev, delta));
  }

  const handleThumbError = (e, img) => {
    const el = e.currentTarget;
    const currentSrc = el.getAttribute("src") || "";
    if (currentSrc.includes("thumb=true")) {
      // 1. Try full resolution image if thumbnail wasn't generated
      el.src = currentSrc
        .replace("?thumb=true&", "?")
        .replace("&thumb=true", "")
        .replace("?thumb=true", "");
      return;
    }
    const filename = (img?.path || "").split(/[\\/]/).pop() || "";
    if (filename) {
      if (currentSrc.includes("/api/images/")) {
        // 2. Try uploads endpoint if gallery image route failed
        el.src = withMediaToken(`${API_BASE}/api/uploads/${encodeURIComponent(filename)}`);
        return;
      }
      if (currentSrc.includes("/api/uploads/")) {
        // 3. Try images endpoint if uploads route failed
        const cleanId = filename.replace(/\.(png|jpe?g|webp|heic|heif)$/i, "");
        el.src = imageUrl(cleanId, false);
        return;
      }
    }
    // 4. Fallback placeholder
    el.style.display = "none";
    const placeholder = el.parentElement?.querySelector(".ref-preview-missing");
    if (placeholder) placeholder.style.display = "flex";
  };

  return (
    <div className="generation-params-container">
      {/* Steps, seed and batch sit outside the disclosure on purpose.

          These are not "advanced". A generation is tuned by changing the step count, and
          a seed is how you get a different image or come back to one you liked; hiding
          either behind a collapsed panel made the primary path feel lighter only by
          making the primary path worse. They are the three controls people actually
          reach for, so they are visible without a click.

          What stays behind the disclosure is advanced BY NATURE: the negative prompt
          (unsupported on FLUX.2), the sampler (only where there is a real choice), the
          pixel cap and DeepCache. */}
      <div className="param-grid param-grid-primary">

        <label>
          <span className="step-label-header">
            {t("params.steps.label", { steps })}
            {modelInfo?.id === "krea2-turbo" && steps <= 4 && (
              <span className="distill-subtle-tag" title={t("params.steps.distillTitle")}>
                {t("params.steps.distillTag")}
              </span>
            )}
            {modelInfo?.id === "flux3-klein" && (
              <span className="distill-subtle-tag" title={t("params.steps.flux3Title") || "FLUX.3 16-step flow-matching distillation"}>
                {t("params.steps.flux3Tag") || "FLUX.3 Distilled"}
              </span>
            )}
            {distillCapped && !(modelInfo?.id === "krea2-turbo" && steps <= 4) && modelInfo?.id !== "flux3-klein" && (
              <span className="distill-subtle-tag" title={t("params.steps.distillCapTitle", { max: stepsCap })}>
                {t("params.steps.distillCapTag", { max: stepsCap })}
              </span>
            )}
          </span>
          <div className="steps-control">
          <input
            type="range"
            min={minSteps}
            max={sliderMax}
            value={Math.max(minSteps, Math.min(Number(steps) || minSteps, sliderMax))}
            onChange={(e) => setSteps(Number(e.target.value))}
          />
          <input
            type="number"
            className="steps-number"
            aria-label={t("params.steps.numberLabel")}
            min={minSteps}
            max={hardStepsCap}
            value={steps}
            onChange={(e) => {
              const next = Math.max(
                minSteps,
                Math.min(hardStepsCap, Number(e.target.value) || minSteps),
              );
              setSteps(next);
            }}
          />
          </div>
          {extendedAvailable && (
            <div className="steps-extended-toggle">
              <input
                type="checkbox"
                checked={allowExtendedSteps}
                onChange={(e) => setAllowExtendedSteps(e.target.checked)}
              />
              <span>{t("params.steps.extendedLabel")}</span>
            </div>
          )}
          {isExtended && !allowExtendedSteps && (
            <p className="steps-extended-warning">
              {t("params.steps.ackRequired", { safe: stepsCap })}
            </p>
          )}
          {litecaIdeogramRisk && (
            <p className="steps-extended-warning" role="alert">
              {t("params.steps.litecaIdeogramWarning", { max: LITECA_IDEOGRAM_MAX_STEPS })}
            </p>
          )}
        </label>

        <label>
          <div className="seed-label-row">
            <span>{t("params.seed.label")}</span>
            <div className="seed-quick-actions">
              <button
                type="button"
                className="btn-tiny"
                onClick={randomizeSeed}
                title={t("params.seed.randomTitle")}
                aria-label={t("params.seed.randomTitle")}
              >
                <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
                  <rect width="18" height="18" x="3" y="3" rx="3" />
                  <circle cx="8" cy="8" r="1.5" fill="currentColor" />
                  <circle cx="16" cy="8" r="1.5" fill="currentColor" />
                  <circle cx="12" cy="12" r="1.5" fill="currentColor" />
                  <circle cx="8" cy="16" r="1.5" fill="currentColor" />
                  <circle cx="16" cy="16" r="1.5" fill="currentColor" />
                </svg>
              </button>
              <button
                type="button"
                className="btn-tiny"
                onClick={() => incrementSeed(1)}
                title={t("params.seed.nextTitle")}
              >
                +1
              </button>
              <button
                type="button"
                className="btn-tiny"
                onClick={() => incrementSeed(1024)}
                title={t("params.seed.nextBatchTitle")}
              >
                +1024
              </button>
            </div>
          </div>
          <input
            id="generation-seed"
            type="number"
            min="0"
            max={MAX_SAFE_SEED}
            step="1"
            placeholder={t("params.seed.placeholder")}
            value={seed}
            aria-invalid={Boolean(seedError)}
            aria-describedby={seedError ? "generation-seed-error" : undefined}
            onChange={(e) => setSeed(e.target.value)}
          />
          {seedError && (
            <p id="generation-seed-error" className="error" role="alert">
              {seedError}
            </p>
          )}
        </label>
        <label>
          {t("params.batch.label")}
          <select
            value={batch}
            onChange={(e) => setBatch(Number(e.target.value))}
          >
            {Array.from({ length: 16 }, (_, i) => i + 1).map((n) => (
              <option key={n} value={n}>
                {t(n > 1 ? "params.batch.optionMany" : "params.batch.optionOne", { n })}
                {n > 1 ? t("params.batch.optionSeedSuffix") : null}
              </option>
            ))}
          </select>
        </label>
        {modelInfo?.task === "layer-decompose" && typeof setNumLayers === "function" && (
          <label>
            {t("params.numLayers.label")}
            <select
              value={numLayers}
              onChange={(e) => setNumLayers(e.target.value)}
            >
              <option value="">{t("params.numLayers.auto")}</option>
              {Array.from({ length: 12 }, (_, i) => i + 1).map((n) => (
                <option key={n} value={String(n)}>
                  {n === 1 ? t("params.numLayers.optionOne") : t("params.numLayers.option", { n })}
                </option>
              ))}
            </select>
          </label>
        )}
      </div>

      <details className="advanced-settings">
        <summary className="advanced-settings-summary">
          <span className="advanced-settings-chevron" aria-hidden="true" />
          {t("params.advanced.label")}
        </summary>
      <div className="advanced-settings-body">
        {setAllowDownloads && (
          <div className="generate-download-consent">
            <label className="settings-check">
              <input
                type="checkbox"
                className="settings-checkbox"
                checked={allowDownloads}
                onChange={(event) => setAllowDownloads(event.target.checked)}
              />
              <span>{t("generate.allowDownloads.label")}</span>
            </label>
            <span className="settings-hint">{t("generate.allowDownloads.hint")}</span>
          </div>
        )}
        <div className="param-grid">
          {modelInfo.max_pixels ? (
          <label>
            <span className="step-label-header">
              {t("params.maxPixels.label")}
              <span
                className="distill-subtle-tag"
                 title={t("params.maxPixels.oomGuardTitle")}

              >
                {t("params.maxPixels.oomGuardTag")}
              </span>
            </span>
            <input
              type="number"
              min="65536"
              max={modelInfo.max_pixels}
              step="16384"
              value={Number(maxPixels) || modelInfo.max_pixels}
              onChange={(e) => {
                const v = Number(e.target.value);
                if (!e.target.value) return;
                const clamped = Math.max(65536, Math.min(Number(modelInfo.max_pixels), Math.round(v)));
                setMaxPixels(clamped);
                const ratio = Math.sqrt(clamped / (Number(width) * Number(height)));
                if (Number(width) * Number(height) > clamped) {
                  setWidth(Math.max(256, Math.round(Number(width) * ratio / 16) * 16));
                  setHeight(Math.max(256, Math.round(Number(height) * ratio / 16) * 16));
                }
              }}
            />
          </label>
          ) : null}

        {modelInfo.supports_guidance && (
          <label>
            {t("params.guidance.label")}
            <input
              type="number"
              min="0"
              max="10"
              step="0.1"
              value={guidance}
              onChange={(e) => setGuidance(e.target.value)}
            />
          </label>
        )}

        {modelInfo.engine === "sdxl" && (
          <label>
            {t("params.clipSkip.label")}
            <input
              type="number"
              min="1"
              max="12"
              step="1"
              value={clipSkip}
              onChange={(e) => {
                const val = parseInt(e.target.value, 10);
                setClipSkip(Number.isNaN(val) ? "" : Math.max(1, Math.min(12, val)));
              }}
              onBlur={() => {
                if (!clipSkip || Number(clipSkip) < 1) setClipSkip(2);
              }}
            />
          </label>
        )}
        </div>

      {modelInfo.supports_negative && (
        <label>
          {t("params.negative.label")}
          <textarea
            value={negativePrompt}
            onChange={(e) => setNegativePrompt(e.target.value)}
            placeholder={t("params.negative.placeholder")}
            rows={2}
          />
        </label>
      )}

      {/* Only shown when there is a real choice. */}
      {/* MOSS step-distillation: visible as soon as the SFT checkpoint is
          selected. "Auto" follows the step slider, 4/8 force the DMD
          adapter (their CFG-free schedule), Stock keeps the long trajectory.
          Mirrors generator._auto_dmd_adapter's modes. */}
      {(modelInfo.id === "moss-image-sft" || modelInfo.id === "kromoss") && setMossDistill && (
        <div className="moss-distill-control">
          <label className="moss-distill-label">
            {t("params.moss.label")}
            <div className="moss-distill-seg" role="group" aria-label={t("params.moss.label")}>
              {[
                ["auto", "params.moss.auto"],
                ...(modelInfo.id === "moss-image-sft" ? [["dmd4", "params.moss.dmd4"]] : []),
                ["dmd8", "params.moss.dmd8"],
                ["stock", "params.moss.stock"],
              ].map(([mode, key]) => (
                <button
                  key={mode}
                  type="button"
                  className={`moss-distill-seg-btn${mossDistill === mode ? " is-active" : ""}`}
                  aria-pressed={mossDistill === mode}
                  onClick={() => setMossDistill(mode)}
                >
                  {t(key)}
                </button>
              ))}
            </div>
          </label>
          <p className="moss-distill-hint">{t("params.moss.hint")}</p>
        </div>
      )}

      {modelInfo.supports_magic_prompt && setMagicPrompt && (
        <div className="moss-distill-control">
          <label className="settings-check">
            <input
              type="checkbox"
              className="settings-checkbox"
              checked={Boolean(magicPrompt)}
              onChange={(e) => setMagicPrompt(e.target.checked)}
            />
            <span>{t("params.magicPrompt.label")}</span>
            {hasReferences && (
              <span className="distill-subtle-tag">
                {t("params.magicPrompt.recommendedBadge")}
              </span>
            )}
          </label>
          <p className="moss-distill-hint">{t("params.magicPrompt.hint")}</p>
          {hasReferences && (
            <p className="moss-distill-hint">{t("params.magicPrompt.editTip")}</p>
          )}
        </div>
      )}

      {modelInfo.supports_transparent && setTransparentPng && (
        <div className="moss-distill-control">
          <label className="settings-check">
            <input
              type="checkbox"
              className="settings-checkbox"
              checked={Boolean(transparentPng)}
              onChange={(e) => setTransparentPng(e.target.checked)}
            />
            <span>{t("params.transparent.label")}</span>
          </label>
          <p className="moss-distill-hint">{t("params.transparent.hint")}</p>
        </div>
      )}

      {modelInfo.supports_mossfet_vae && setMossfetVae && (
        <div className="moss-distill-control">
          <label className="settings-check">
            <input
              type="checkbox"
              className="settings-checkbox"
              checked={Boolean(mossfetVae)}
              onChange={(e) => setMossfetVae(e.target.checked)}
            />
            <span>{t("params.mossfetVae.label")}</span>
          </label>
          <p className="moss-distill-hint">{t("params.mossfetVae.hint")}</p>
        </div>
      )}

      {canUnlockRefCap && setUnlockReferenceCap && (
        <div className="moss-distill-control">
          <label className="settings-check">
            <input
              type="checkbox"
              className="settings-checkbox"
              checked={Boolean(unlockReferenceCap)}
              onChange={(e) => setUnlockReferenceCap(e.target.checked)}
            />
            <span>{t("params.unlockRefCap.label", { max: rawMaxRefImages })}</span>
          </label>
          <p className="moss-distill-hint">{t("params.unlockRefCap.hint", { cap: cappedMaxRefImages })}</p>
        </div>
      )}

      {/* Only shown when there is a real choice.

          A select with one option is not a control, it is a readout -- and it invites the
          question "what should I pick here?" for a question the engine has already
          answered. Most models expose no sampler list at all (FLUX.2, Krea 2, Z-Image are
          guidance-distilled and always use their native schedule), so the old truthy check
          hid those correctly. A single-sampler model would have slipped through and shown
          a one-item dropdown, which is why the test is a count and not a presence. */}
      {samplerChoices.length > 1 && (
        <label>
          {t("params.sampler.label")}
          <select value={sampler} onChange={(e) => setSampler(e.target.value)}>
            {samplerChoices.map((sm) => (
              <option key={sm} value={sm}>
                {sm.startsWith("custom:") ? `${sm.slice(7)} (custom)` : sm}
              </option>
            ))}
          </select>
        </label>
      )}

      {modelInfo.engine === "sdxl" && (
        <label>
          {t("params.deepCache.label")}
          <select value={cacheInterval} onChange={(e) => setCacheInterval(Number(e.target.value))}>
            <option value={1}>{t("params.deepCache.off")}</option>
            <option value={2}>{t("params.deepCache.level2")}</option>
            <option value={3}>{t("params.deepCache.level3")}</option>
          </select>
        </label>
      )}
      </div>
      </details>

      {supportsRef && (
        <fieldset className={`ref-section${refImages.length ? "" : " is-empty"}`}>
          {refImages.length > 0 && (
            <legend>
              {t("params.ref.legend", { count: refImages.length, max: maxRefImages })}
              {supportsMultiRef && (
                <span className="ref-badge-pill">
                  {t(isFluxInContext ? "params.ref.inContextBadge" : "params.ref.multiRefBadge")}
                </span>
              )}
            </legend>
          )}

          <div className={`ref-gallery-row${refImages.length ? "" : " is-empty"}`}>
            {refImages.map((img, idx) => (
              <div className="ref-card" key={img.id || img.path}>
                <div className="ref-thumb-wrapper">
                   {img.preview ? (
                     <>
                       <img
                         src={img.preview}
                         alt={t("params.ref.thumbAlt", { n: idx + 1 })}
                         onError={(e) => handleThumbError(e, img)}
                       />
                       <span className="ref-preview-missing" style={{ display: "none" }} aria-label={t("params.ref.previewUnavailable", { n: idx + 1 })}>
                         <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5" aria-hidden="true">
                           <rect x="3" y="3" width="18" height="18" rx="2" ry="2" />
                           <circle cx="8.5" cy="8.5" r="1.5" />
                           <polyline points="21 15 16 10 5 21" />
                         </svg>
                         <span className="ref-preview-missing-idx">{idx + 1}</span>
                       </span>
                     </>
                   ) : (
                     <span className="ref-preview-missing" aria-label={t("params.ref.previewUnavailable", { n: idx + 1 })}>
                       <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5" aria-hidden="true">
                         <rect x="3" y="3" width="18" height="18" rx="2" ry="2" />
                         <circle cx="8.5" cy="8.5" r="1.5" />
                         <polyline points="21 15 16 10 5 21" />
                       </svg>
                       <span className="ref-preview-missing-idx">{idx + 1}</span>
                     </span>
                   )}

                  <span className="ref-index-badge">{t("params.ref.indexBadge", { n: idx + 1 })}</span>
                  <button
                    type="button"
                    className="ref-remove-btn"
                    onClick={() => removeRefImage(idx)}
                    title={t("params.ref.removeTitle")}
                    aria-label={t("params.ref.removeTitle")}
                  >
                    <svg width="10" height="10" viewBox="0 0 14 14" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
                      <path d="M2 2l10 10M12 2L2 12" />
                    </svg>
                  </button>
                </div>
                <button
                  type="button"
                  className="ref-insert-chip"
                  onClick={() => insertIntoPrompt(`Image ${idx + 1}`)}
                  title={t("params.ref.insertTitle", { n: idx + 1 })}
                >
                  {t("params.ref.promptTagBtn")}
                </button>
              </div>
            ))}

            {refImages.length < maxRefImages && (
              <label
                className={`ref-add-card${refImages.length ? "" : " is-slim"}`}
                title={t("params.ref.addCardTitle")}
                onPaste={handlePaste}
                onClick={(e) => {
                  // The input's own click bubbles here: cancelling it would
                  // cancel the file picker it is opening.
                  if (e.target === fileInputRef.current) return;
                  // Do not rely on the label's default activation of a hidden
                  // input: drive the picker explicitly so it also works in
                  // WKWebView, where display:none inputs are inert.
                  e.preventDefault();
                  fileInputRef.current?.click();
                }}
              >
                <input
                  ref={fileInputRef}
                  type="file"
                  accept="image/png,image/jpeg,image/webp,.heic,.HEIC,image/heic,image/heif"
                  multiple={supportsMultiRef}
                  onChange={pickRefImages}
                  style={{ position: "absolute", width: 1, height: 1, opacity: 0, overflow: "hidden" }}
                />
                <span className="ref-add-plus">＋</span>
                <span className="ref-add-text">
                  {refImages.length === 0
                    ? t("params.ref.addTextFirst")
                    : t("params.ref.addTextNext", { n: refImages.length + 1 })}
                </span>
              </label>
            )}
          </div>

          {refImages.length > 0 && modelInfo?.supports_painted_mask && (
            <div className="ref-mask-toolbar">
              <button
                type="button"
                className={`ref-mask-toggle-btn ${isPaintingMask ? "active" : ""} ${hasMask ? "has-mask" : ""}`}
                onClick={onTogglePaintMask}
                title={isPaintingMask ? t("params.ref.stopPainting") : t("params.ref.paintOnReference")}
              >
                <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true" style={{ verticalAlign: "-2px", marginRight: "6px" }}>
                  <path d="M18.375 2.625a2.121 2.121 0 1 1 3 3L12 15l-4 1 1-4Z"/>
                </svg>
                <span>
                  {isPaintingMask
                    ? t("params.ref.stopPainting")
                    : hasMask
                      ? t("params.ref.editMask")
                      : t("params.ref.paintOnReference")}
                </span>
                {hasMask && !isPaintingMask && (
                  <span className="ref-mask-armed-badge" title="Mask armed for inpainting">
                    Armed
                  </span>
                )}
              </button>
              {hasMask && (
                <button
                  type="button"
                  className="ref-mask-clear-btn"
                  onClick={onClearMask}
                  title={t("fill.clear")}
                >
                  <svg width="11" height="11" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
                    <polyline points="3 6 5 6 21 6"/><path d="M19 6v14a2 2 0 0 1-2 2H7a2 2 0 0 1-2-2V6m3 0V4a2 2 0 0 1 2-2h4a2 2 0 0 1 2 2v2"/>
                  </svg>
                  <span>{t("fill.clear")}</span>
                </button>
              )}
            </div>
          )}

          {refImages.length > 0 && !supportsMultiRef && (
            <div className="ref-strength">
              <div className="ref-strength-head">
                <span className="ref-strength-label">{t("params.ref.strengthLabel")}</span>
                <input
                  className="ref-strength-input"
                  type="number"
                  min="0.01"
                  max="1"
                  step="0.01"
                  value={Number(refStrength).toFixed(2)}
                  onChange={(e) => {
                    const v = Number(e.target.value);
                    if (Number.isFinite(v)) setRefStrength(clampRefStrength(v));
                  }}
                />
              </div>
              <input
                type="range"
                min="0.01"
                max="1"
                step="0.01"
                value={Number(refStrength)}
                onChange={(e) => setRefStrength(Number(e.target.value))}
              />
              <div className="ref-strength-steps">
                <button
                  type="button"
                  className="btn-mini"
                  title={t("params.ref.decrease01Title")}
                  onClick={() => setRefStrength((v) => clampRefStrength(Number(v) - 0.1))}
                >
                  −0.1
                </button>
                <button
                  type="button"
                  className="btn-mini"
                  title={t("params.ref.decrease001Title")}
                  onClick={() => setRefStrength((v) => clampRefStrength(Number(v) - 0.01))}
                >
                  −0.01
                </button>
                <span className="ref-strength-value">{Number(refStrength).toFixed(2)}</span>
                <button
                  type="button"
                  className="btn-mini"
                  title={t("params.ref.increase001Title")}
                  onClick={() => setRefStrength((v) => clampRefStrength(Number(v) + 0.01))}
                >
                  +0.01
                </button>
                <button
                  type="button"
                  className="btn-mini"
                  title={t("params.ref.increase01Title")}
                  onClick={() => setRefStrength((v) => clampRefStrength(Number(v) + 0.1))}
                >
                  +0.1
                </button>
              </div>
            </div>
          )}
          {supportsMultiRef && refImages.length > 0 && (
            <p className="hint">
              <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true" style={{ verticalAlign: "-1px", marginRight: "4px" }}>
                <path d="M15 14c.2-1 .7-1.7 1.5-2.5 1-.9 1.5-2.2 1.5-3.5A6 6 0 0 0 6 8c0 1.3.5 2.6 1.5 3.5.8.8 1.3 1.5 1.5 2.5" />
                <path d="M9 18h6" />
                <path d="M10 22h4" />
              </svg>
              <strong>{t(isFluxInContext ? "params.ref.multiRefHintLead" : "params.ref.semanticHintLead")}</strong>{" "}
              {t(isFluxInContext ? "params.ref.multiRefHintBody" : "params.ref.semanticHintBody", { max: maxRefImages })}
            </p>
          )}
        </fieldset>
      )}

      {supportsControlnet && (
        <fieldset className={`ref-section controlnet-section${controlImage ? "" : " is-empty"}`}>
          <legend>{t("params.controlnet.legend")}</legend>
          <div className={`ref-gallery-row${controlImage ? "" : " is-empty"}`}>
            {controlImage ? (
              <div className="ref-card">
                <div className="ref-thumb-wrapper">
                  {controlImage.preview ? (
                    <img src={controlImage.preview} alt={t("params.controlnet.thumbAlt")} />
                  ) : (
                    <span className="ref-preview-missing" aria-label={t("params.controlnet.thumbAlt")}>
                      <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5" aria-hidden="true">
                        <rect x="3" y="3" width="18" height="18" rx="2" />
                        <circle cx="8.5" cy="8.5" r="1.5" />
                        <polyline points="21 15 16 10 5 21" />
                      </svg>
                    </span>
                  )}
                  <button
                    type="button"
                    className="ref-remove-btn"
                    onClick={() => setControlImage?.(null)}
                    title={t("params.controlnet.removeTitle")}
                    aria-label={t("params.controlnet.removeTitle")}
                  >
                    <svg width="10" height="10" viewBox="0 0 14 14" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
                      <path d="M2 2l10 10M12 2L2 12" />
                    </svg>
                  </button>
                </div>
              </div>
            ) : (
              <label className="ref-add-card is-slim" title={t("params.controlnet.addText")}>
                <input
                  type="file"
                  accept="image/png,image/jpeg,image/webp,.heic,.HEIC,image/heic,image/heif"
                  onChange={pickControlImage}
                  style={{ display: "none" }}
                />
                <span className="ref-add-plus">＋</span>
                <span className="ref-add-text">{t("params.controlnet.addText")}</span>
              </label>
            )}
          </div>

          {controlImage && (
            <div className="ref-strength">
              <div className="ref-strength-head">
                <span className="ref-strength-label">{t("params.controlnet.strengthLabel")}</span>
                <input
                  className="ref-strength-input"
                  type="number"
                  min="0.01"
                  max="1"
                  step="0.01"
                  value={Number(controlnetStrength).toFixed(2)}
                  onChange={(e) => {
                    const v = Number(e.target.value);
                    if (Number.isFinite(v)) setControlnetStrength?.(clampRefStrength(v));
                  }}
                />
              </div>
              <input
                type="range"
                min="0.01"
                max="1"
                step="0.01"
                value={Number(controlnetStrength)}
                onChange={(e) => setControlnetStrength?.(Number(e.target.value))}
              />
              <div className="ref-strength-steps">
                <button
                  type="button"
                  className="btn-mini"
                  title={t("params.ref.decrease01Title")}
                  onClick={() => setControlnetStrength?.((v) => clampRefStrength(Number(v) - 0.1))}
                >
                  −0.1
                </button>
                <button
                  type="button"
                  className="btn-mini"
                  title={t("params.ref.decrease001Title")}
                  onClick={() => setControlnetStrength?.((v) => clampRefStrength(Number(v) - 0.01))}
                >
                  −0.01
                </button>
                <span className="ref-strength-value">{Number(controlnetStrength).toFixed(2)}</span>
                <button
                  type="button"
                  className="btn-mini"
                  title={t("params.ref.increase001Title")}
                  onClick={() => setControlnetStrength?.((v) => clampRefStrength(Number(v) + 0.01))}
                >
                  +0.01
                </button>
                <button
                  type="button"
                  className="btn-mini"
                  title={t("params.ref.increase01Title")}
                  onClick={() => setControlnetStrength?.((v) => clampRefStrength(Number(v) + 0.1))}
                >
                  +0.1
                </button>
              </div>
            </div>
          )}
          <p className="hint">{t("params.controlnet.hint")}</p>
        </fieldset>
      )}
    </div>
  );
}

export default memo(GenerationParams);
