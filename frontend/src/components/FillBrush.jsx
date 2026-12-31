import { useEffect, useRef, useState } from "react";
import { api } from "../api";
import { useI18n } from "../i18n/I18nContext";
import { useModelsList } from "../hooks/useModelsList";
import { defaultFillModel, getFillModels, readFillModel, rememberFillModel } from "../utils/fillModels";
import { modelSourceLink } from "../utils/modelLinks";
import { submitGalleryFill } from "../utils/submitGalleryFill";
import { shouldShowLargeEraseMaskHint } from "../utils/maskCoverage";
import ModelInstaller from "./ModelInstaller";
import ModelSelect from "./ModelSelect";
import StudioMaskOverlay from "./StudioMaskOverlay";

/**
 * Generative fill: paint a region, describe what should be there.
 *
 * The mask stage IS StudioMaskOverlay -- the same painter used for "paint on
 * reference" with FIBO in the studio canvas: red dabs, cursor ring, wheel-to-resize
 * brush, 5/10/20% presets, B/E/[/] shortcuts. It exports a binary mask at the
 * source image's native pixel size via onChangeMask; this dialog only owns the
 * prompt, the engine choice and the submit.
 *
 * The backend decodes the mask at the source's exact dimensions and rejects a
 * mismatch rather than rescaling, so the displayed image must be the full-res
 * file (imageUrl(id) without thumb) -- the overlay sizes its canvas from the
 * image's naturalWidth/Height, which then equals the source size.
 */
export default function FillBrush({
  image,          // { id, width, height, ... } from the gallery index
  imageUrl,       // full-res URL of the image to edit (NOT the thumbnail)
  onClose,
  onOpenModels,
  onComplete,     // (newMetadata) => void
}) {
  const { t } = useI18n();
  // The token the running fill was started with, so Cancel targets that exact fill
  // and not whatever happens to be in flight later. Cleared when the fill ends.
  const tokenRef = useRef(null);
  const pollRef = useRef(null);
  const cancelRequestedRef = useRef(false);
  const maskExportRef = useRef(null);
  const promptRef = useRef(null);
  const submitRef = useRef(null);

  const srcW = image?.width || 512;
  const srcH = image?.height || 512;

  const [prompt, setPrompt] = useState("");
  const [maskDataUrl, setMaskDataUrl] = useState(null); // binary PNG data URL at source size
  const [engineConfig, setEngineConfig] = useState(null);
  const [lastEngine] = useState(readFillModel);
  const [pickedEngine, setPickedEngine] = useState(null);
  const [maskPercent, setMaskPercent] = useState(0);
  const [erase, setErase] = useState(false);
  const [eraseModel, setEraseModel] = useState(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState(null);
  const [progress, setProgress] = useState(null);

  const { models, loading: modelsLoading, refresh: refreshModels } = useModelsList();
  const fillModels = getFillModels(models, engineConfig?.engines || []);
  const selectedModel = fillModels.find((model) => model.id === pickedEngine)
    || defaultFillModel(fillModels, lastEngine, engineConfig?.default);
  const canFill = selectedModel?.installed === true;
  const loading = modelsLoading || engineConfig === null;
  const hasPaint = Boolean(maskDataUrl);
  const displayedError = error || (!loading && !fillModels.length ? "enginesFailed" : null);

  useEffect(() => {
    let cancelled = false;
    api("/api/fill/engines")
      .then((data) => {
        if (cancelled) return;
        setEngineConfig(data || {});
        setEraseModel(data?.erase || null);
      })
      .catch((err) => {
        if (!cancelled) {
          setEngineConfig({});
          setError("enginesFailed");
        }
        console.error("[DiffusionBear] fill engines failed:", err);
      });
    return () => { cancelled = true; };
  }, []);

  // 500ms matches the text-to-image poll. A fill's useful granularity is a denoising
  // step, ~12s apart on this hardware, so a faster poll would only add load.
  const POLL_MS = 500;

  function stopPolling() {
    if (pollRef.current != null) {
      window.clearTimeout(pollRef.current);
      pollRef.current = null;
    }
  }

  // The POST owns completion; the poll only renders progress.
  useEffect(() => {
    if (!busy || !tokenRef.current) return undefined;
    let stopped = false;

    async function poll() {
      const token = tokenRef.current;
      if (stopped || !token) return;
      try {
        const data = await api(`/api/fill/${token}/progress`);
        if (stopped || tokenRef.current !== token) return;
        setProgress(data);
        // A progress record means the server has registered the token, even
        // when Cancel was clicked before the fill POST reached the handler.
        if (cancelRequestedRef.current) {
          cancelRequestedRef.current = false;
          try {
            await api(`/api/fill/${token}/cancel`, { method: "POST" });
          } catch (err) {
            console.warn("[DiffusionBear] fill cancel failed:", err);
          }
        }
      } catch (err) {
        // A 404 is not proof that the fill is over. The first poll can win the race
        // against the POST thread that creates the progress record; treating that as
        // completion stopped polling forever and left the dialog stuck on the generic
        // preparing state for the whole render. The POST still owns the final outcome,
        // so keep polling until busy clears.
        if (err?.status !== 404) console.warn("[DiffusionBear] fill progress poll failed:", err);
      }
      if (!stopped && tokenRef.current === token) {
        pollRef.current = window.setTimeout(poll, POLL_MS);
      }
    }

    pollRef.current = window.setTimeout(poll, 0);
    return () => {
      stopped = true;
      stopPolling();
    };
  }, [busy]);

  function cancel() {
    if (tokenRef.current) cancelRequestedRef.current = true;
  }

  async function submit() {
    if (busy || (erase ? !eraseModel?.installed : !canFill || !prompt.trim())) return;
    // The canvas is authoritative, not the React state mirror. Flush at submit time:
    // a click can reach this handler in the same commit window as the painter's
    // onChangeMask, and the user is not required to press Done first.
    const exporter = maskExportRef.current;
    const submittedMaskDataUrl = exporter ? exporter() : maskDataUrl;
    if (!submittedMaskDataUrl) return;
    // crypto.randomUUID needs a secure context; the loopback backend is http, so
    // fall back rather than leaving the fill uncancellable.
    const token =
      globalThis.crypto?.randomUUID?.().replace(/-/g, "") ||
      `fill${Date.now().toString(36)}${Math.random().toString(36).slice(2, 10)}`;
    tokenRef.current = token;
    setBusy(true);
    setError(null);
    setProgress(null);
    let result;
    try {
      result = await submitGalleryFill(api, image.id, {
        mask: submittedMaskDataUrl,
        prompt: prompt.trim(),
        engine: selectedModel?.id,
        steps: selectedModel?.fillSteps,
        eraseModel: erase ? eraseModel.id : null,
        token,
      });
    } catch (err) {
      if (err?.status !== 409) {
        // A 400 carries the backend's actionable validation message (mask empty,
        // erase mask too large, engine misuse): show it verbatim rather than the
        // generic key, which would send the user checking the wrong thing.
        const serverMessage = err?.status === 400 && typeof err?.detail === "string" ? err.detail : null;
        setError(err?.status === 400 ? serverMessage || "invalid" : "failed");
        console.error("[DiffusionBear] fill failed:", err);
        return;
      }
    } finally {
      tokenRef.current = null;
      cancelRequestedRef.current = false;
      stopPolling();
      setProgress(null);
      setBusy(false);
    }
    onClose?.();
    if (result) onComplete?.(result);
  }

  return (
    <div className="fill-brush" role="dialog" aria-modal="true" aria-label={t("fill.title")}>
      <div className="fill-brush-header">
        <h3>{t("fill.title")}</h3>
        <button
          type="button"
          className="btn-close"
          onClick={onClose}
          title={t("app.close")}
          disabled={busy}
        >
          <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true"><line x1="18" y1="6" x2="6" y2="18"/><line x1="6" y1="6" x2="18" y2="18"/></svg>
        </button>
      </div>

      {eraseModel && (
        <div className="fill-brush-buttons" role="group" aria-label={t("fill.title")}>
          <button type="button" className={erase ? "btn-secondary" : "btn-primary"}
            aria-pressed={!erase} disabled={busy} onClick={() => setErase(false)}>
            {t("fill.title")}
          </button>
          <button type="button" className={erase ? "btn-primary" : "btn-secondary"}
            aria-pressed={erase} disabled={busy} onClick={() => setErase(true)}>
            {t("fill.eraseMode")}
          </button>
        </div>
      )}

      <div className="fill-brush-stage">
        <StudioMaskOverlay
          referenceImageUrl={imageUrl}
          aspectRatioWidth={srcW}
          aspectRatioHeight={srcH}
          maskData={maskDataUrl}
          onChangeMask={setMaskDataUrl}
          onMaskCoverageChange={setMaskPercent}
          maskExportRef={maskExportRef}
          // Done cannot close this dialog (the prompt is part of it), so it commits
          // the mask and moves focus to the next required input instead of looking inert.
          onClose={() => (erase ? submitRef : promptRef).current?.focus()}
          busy={busy}
          progress={progress}
          phase={progress?.phase}
          phaseDetail={progress?.phase_detail}
          generatingPrompt={erase ? "" : prompt}
          t={t}
        />
      </div>

      <div className="fill-brush-controls">
        {!erase && <label className="fill-brush-prompt">
          <span className="settings-label">{t("fill.prompt")}</span>
          <textarea
            ref={promptRef}
            value={prompt}
            onChange={(e) => setPrompt(e.target.value)}
            placeholder={t("fill.promptPlaceholder")}
            rows={2}
            disabled={busy}
          />
        </label>}

        {!erase && (
          <>
            <div className="fill-brush-row">
              <label className="fill-brush-engine">
                <span className="settings-label">{t("fill.engine")}</span>
                <ModelSelect
                  models={fillModels}
                  value={selectedModel?.id}
                  onChange={(id) => {
                    setPickedEngine(id);
                    rememberFillModel(id);
                  }}
                  loading={loading}
                  disabled={busy || !fillModels.length}
                />
              </label>
            </div>
            {!busy && selectedModel && !canFill && (
              <ModelInstaller key={selectedModel.id} modelInfo={selectedModel} onInstalled={refreshModels} />
            )}
          </>
        )}
        {erase && (
          <div className="fill-brush-row">
            <a className="licence-source-link" href={modelSourceLink(eraseModel)?.url}
              target="_blank" rel="noopener noreferrer">Moebius</a>
            {!eraseModel.installed && onOpenModels && (
              <button type="button" className="btn-secondary" onClick={onOpenModels}>
                {t("fill.eraseInstall")}
              </button>
            )}
          </div>
        )}

        {busy && progress && (
          <div className="fill-brush-progress" role="status" aria-live="polite">
            <div className="fill-brush-progress-bar" aria-hidden="true">
              <div
                className="fill-brush-progress-fill"
                style={{
                  // Determinate animates scaleX; indeterminate must NOT, because its
                  // keyframes animate transform: translateX() and one element cannot
                  // carry both -- a scaleX here would be replaced by the translate and
                  // the bar would sit at full width. So the indeterminate state keeps width.
                  ...(progress.steps
                    ? {
                        transform: `scaleX(${Math.min(
                          100,
                          Math.round((progress.step / progress.steps) * 100),
                        ) / 100})`,
                      }
                    : { width: "100%" }),
                  // Indeterminate while the phase is unknown (model load, VAE decode):
                  // a bar stuck at 0% for 30s reads as broken, a moving one reads as
                  // working. Both use the same element so the layout does not jump.
                  animation: progress.steps ? "none" : "fill-indeterminate 1.4s ease-in-out infinite",
                }}
              />
            </div>
            <span className="fill-brush-progress-text">
              {progress.phase_detail || t("fill.working")}
              {progress.eta_seconds != null && progress.eta_seconds > 0 && (
                <> · {t("fill.progressEta", { seconds: Math.round(progress.eta_seconds) })}</>
              )}
            </span>
          </div>
        )}

        {displayedError && (
          <p className="fill-brush-error" role="alert">
            {displayedError === "invalid"
              ? t("fill.errorInvalid")
              : displayedError === "enginesFailed"
                ? t("fill.errorEngines")
                : displayedError === "failed"
                  ? t("fill.errorFailed")
                  : displayedError}
          </p>
        )}

        <div className="fill-brush-actions">
          <p className="fill-brush-hint">
            {t(erase ? "fill.eraseHint" : "fill.hint")}
            {shouldShowLargeEraseMaskHint(erase, maskPercent) && (
              <> {t("fill.eraseLargeMaskHint", { model: "Moebius" })}</>
            )}
          </p>
          <div className="fill-brush-buttons">
            {busy ? (
              <button type="button" className="btn-secondary" onClick={cancel}>
                {t("fill.cancel")}
              </button>
            ) : (
              <button
                type="button"
                className="btn-primary"
                ref={submitRef}
                onClick={submit}
                disabled={!hasPaint || (erase ? !eraseModel?.installed : !canFill || !prompt.trim())}
              >
                {t(erase ? "fill.eraseMode" : "fill.submit")}
              </button>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
