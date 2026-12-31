import { useCallback, useEffect, useRef, useState, memo } from "react";
import { api } from "../api";
import QueueRecoveryDrawer from "./QueueRecoveryDrawer";
import { useI18n } from "../i18n/I18nContext";
import { nextStackOpen } from "../utils/generationUi";
import { formatModelDisplayName } from "../utils/modelLinks";

// Maps the backend's status codes to i18n keys rather than to literal text: this
// table lives at module level, outside the component, so it cannot call useI18n().
const STATUS_KEYS = {
  queued: "stack.status.queued",
  generating: "stack.status.generating",
  done: "stack.status.done",
  error: "stack.status.error",
  cancelled: "stack.status.cancelled",
};

function GenerationStack() {
  const { t } = useI18n();
  const [jobs, setJobs] = useState([]);
  const [queueTotals, setQueueTotals] = useState({ total_active: 0, remaining_images: 0 });
  const [showAllJobs, setShowAllJobs] = useState(false);
  const [recoverableItems, setRecoverableItems] = useState([]);
  const [showRecovery, setShowRecovery] = useState(false);
  // A failed cancel is not cosmetic: the job keeps running and the GPU stays busy.
  // Without somewhere to say so, the only signal was a console line.
  const [actionError, setActionError] = useState("");
  const [stackOpen, setStackOpen] = useState(false);
  const wasActiveRef = useRef(false);

  const fetchRecovery = useCallback(async () => {
    try {
      const res = await api("/api/queue/recovery");
      setRecoverableItems(res.items || []);
    } catch (err) {
      // Keep the previous list rather than blanking it: a transient failure used to
      // make a non-empty recovery drawer look empty.
      console.warn("[DiffusionBear] could not refresh recoverable jobs:", err);
    }
  }, []);

  useEffect(() => {
    let alive = true;
    let timerId = null;

    async function poll() {
      if (timerId) clearTimeout(timerId);
      try {
        const response = await api(`/api/jobs?limit=${showAllJobs ? 500 : 25}&include_summary=true`);
        if (!alive) return;
        const list = Array.isArray(response) ? response : (response?.jobs || []);
        setQueueTotals({
          total_active: Number(response?.total_active ?? list.filter((j) => ["queued", "generating"].includes(j.status)).length),
          remaining_images: Number(response?.remaining_images ?? 0),
        });
        const cutoff = Date.now() / 1000 - 120;
        const relevant = list.filter(
          (j) =>
            ["queued", "generating"].includes(j.status) ||
            (j.finished_at ?? 0) > cutoff
        );
        setJobs(relevant);
        fetchRecovery();
        const hasActive = Number(response?.total_active ?? 0) > 0 || relevant.some((j) =>
          ["queued", "generating"].includes(j.status)
        );
        const isHidden = typeof document !== "undefined" && document.hidden;
        const delay = hasActive ? (isHidden ? 8000 : 4000) : (isHidden ? 30000 : 10000);
        timerId = setTimeout(poll, delay);
      } catch {
        if (alive) {
          const isHidden = typeof document !== "undefined" && document.hidden;
          timerId = setTimeout(poll, isHidden ? 30000 : 10000);
        }
      }
    }

    function handleVisibilityChange() {
      if (typeof document !== "undefined" && !document.hidden && alive) {
        poll();
      }
    }

    if (typeof document !== "undefined") {
      document.addEventListener("visibilitychange", handleVisibilityChange);
    }
    poll();

    return () => {
      alive = false;
      if (typeof document !== "undefined") {
        document.removeEventListener("visibilitychange", handleVisibilityChange);
      }
      if (timerId) clearTimeout(timerId);
    };
  }, [fetchRecovery, showAllJobs]);

  const active = jobs.filter((j) => ["queued", "generating"].includes(j.status));

  const activeImageCount = queueTotals.remaining_images;

  const isActive = active.length > 0;
  const recoveryLabel = recoverableItems.length > 1
    ? t("stack.recoveryTriggerMany", { count: recoverableItems.length })
    : t("stack.recoveryTriggerOne", { count: recoverableItems.length });

  useEffect(() => {
    setStackOpen((currentOpen) => nextStackOpen({
      isActive,
      wasActive: wasActiveRef.current,
      currentOpen,
    }));
    wasActiveRef.current = isActive;
  }, [isActive]);

  async function cancelJob(id) {
    const previousStatus = jobs.find((j) => j.id === id)?.status || "generating";
    window.dispatchEvent(new CustomEvent("mlx:cancel-job", { detail: { id } }));
    try {
      await api(`/api/jobs/${id}/cancel`, { method: "POST" });
      setJobs((prev) =>
        prev.map((j) => (j.id === id ? { ...j, status: "cancelled" } : j))
      );
      fetchRecovery();
    } catch (err) {
      // The optimistic "cancelled" above is a claim about the backend. If the request
      // failed the job is STILL RUNNING, and leaving it marked cancelled told the user
      // the opposite of the truth -- and let them start a second one.
      console.error("[DiffusionBear] cancel failed:", err);
      setJobs((prev) => prev.map((j) => (j.id === id ? { ...j, status: previousStatus } : j)));
      setActionError(err?.message || String(err));
    }
  }

  async function emptyQueue() {
    window.dispatchEvent(new CustomEvent("mlx:cancel-all"));
    try {
      await api("/api/jobs/cancel-all", { method: "POST" });
      setJobs((prev) =>
        prev.map((j) =>
          ["queued", "generating"].includes(j.status)
            ? { ...j, status: "cancelled" }
            : j
        )
      );
      fetchRecovery();
    } catch (err) {
      console.error("[DiffusionBear] cancel-all failed:", err);
      setActionError(err?.message || String(err));
    }
  }

  const interruptedCount = recoverableItems.filter((x) => x.reason === "interrupted").length;
  const hasGenerating = active.some((j) => j.status === "generating");
  const hasStackActions = hasGenerating || active.length > 1 || recoverableItems.length > 0;

  if (jobs.length === 0 && recoverableItems.length === 0 && queueTotals.total_active === 0) return null;

  return (
    <>
      {actionError && (
        <p className="error" role="alert" style={{ display: "inline-flex", alignItems: "center", gap: "0.4rem" }}>
          <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true"><circle cx="12" cy="12" r="10"/><line x1="12" y1="8" x2="12" y2="12"/><line x1="12" y1="16" x2="12.01" y2="16"/></svg>
          {actionError}
        </p>
      )}
      <div className={`gen-stack${stackOpen ? " is-open" : ""}`}>
        <h3 className="gen-stack-heading">
          <button
            type="button"
            className="gen-stack-summary"
            aria-expanded={stackOpen}
            onClick={() => setStackOpen((previous) => !previous)}
            title={stackOpen ? t("stack.collapse") : t("stack.expand")}
          >
          <span className="gen-stack-summary-title">
            {t("stack.heading", { count: activeImageCount })}
          </span>
          {!stackOpen && (active.length > 0 || recoverableItems.length > 0) && (
            <span className="gen-stack-summary-meta">
              {active.length > 0
                ? active.some((j) => j.status === "generating")
                  ? t("stack.status.generating")
                  : t("stack.status.queued")
                : recoveryLabel}
            </span>
          )}
            <svg
              className="gen-stack-chevron"
              width="12"
              height="12"
              viewBox="0 0 24 24"
              fill="none"
              stroke="currentColor"
              strokeWidth="2"
              aria-hidden="true"
            >
              <polyline points="6 9 12 15 18 9" />
            </svg>
          </button>
        </h3>

        {stackOpen && (
          <div className="gen-stack-body">
            {queueTotals.total_active > 0 && (
              <p className="hint">
                {t("stack.activeSummary", {
                  jobs: queueTotals.total_active,
                  images: queueTotals.remaining_images,
                })}
              </p>
            )}
            {queueTotals.total_active > active.length && (
              <div className="gen-stack-body-head">
                <span className="hint">
                  {showAllJobs
                    ? t("stack.showingLimit", { max: 500 })
                    : t("stack.moreJobs", { count: queueTotals.total_active - active.length })}
                </span>
                {!showAllJobs && (
                  <button type="button" className="btn-mini" onClick={() => setShowAllJobs(true)}>
                    {t("stack.showAll")}
                  </button>
                )}
              </div>
            )}
            {hasStackActions && (
              <div className="gen-stack-body-head">
                <span className="gen-stack-actions">
                  {hasGenerating && (
                    <button
                      type="button"
                      className="btn-mini"
                      onClick={() => {
                        const run = active.find((j) => j.status === "generating");
                        if (run) cancelJob(run.id);
                      }}
                    >
                      {t("stack.killCurrentBtn")}
                    </button>
                  )}
                  {active.length > 1 && (
                    <button type="button" className="btn-mini" onClick={emptyQueue}>
                      {t("stack.emptyQueueBtn")}
                    </button>
                  )}
                  {recoverableItems.length > 0 && (
                    <button
                      type="button"
                      className="btn-mini btn-recovery-trigger"
                      onClick={() => setShowRecovery(true)}
                      title={t("stack.recoveryTriggerTitle")}
                    >
                      {t(
                        recoverableItems.length > 1 ? "stack.recoveryTriggerMany" : "stack.recoveryTriggerOne",
                        { count: recoverableItems.length }
                      )}
                    </button>
                  )}
                </span>
              </div>
            )}

        {interruptedCount > 0 && (
          <div className="queue-crash-alert">
            <span>
              {t(
                interruptedCount > 1 ? "stack.crashAlertMany" : "stack.crashAlertOne",
                { count: interruptedCount }
              )}
            </span>
            <button
              type="button"
              className="btn-mini btn-crash-restore"
              onClick={() => setShowRecovery(true)}
            >
              {t("stack.crashAlertBtn")}
            </button>
          </div>
        )}

        {jobs.map((j) => {
          const p = j.progress;
          const isJobActive = ["queued", "generating"].includes(j.status);
          const pct =
            j.status === "done"
              ? 100
              : isJobActive && p && p.steps > 0
                ? Math.min(100, (p.step / p.steps) * 100)
                : null;
          return (
            <div key={j.id} className={`gen-stack-item ${j.status}`}>
              <div className="gen-stack-head">
                <span className={`gen-stack-status ${j.phase ? `phase-${j.phase}` : ""}`}>
                  {j.status === "generating" && j.phase === "downloading"
                    ? t("stack.phase.downloading")
                    : j.status === "generating" && j.phase === "loading_model"
                      ? t("stack.phase.loadingMemory")
                      : j.status === "generating" && j.phase === "compiling"
                        ? t("stack.phase.compiling")
                        : j.status === "generating" && j.phase === "saving"
                          ? t("stack.phase.finalizing")
                          : STATUS_KEYS[j.status] ? t(STATUS_KEYS[j.status]) : j.status}
                </span>
                <span className="gen-stack-model">{formatModelDisplayName(j.model)}</span>
                {isJobActive && (
                  <button
                    type="button"
                    className="btn-mini gen-stack-kill"
                    title={t("stack.job.cancelTitle")}
                    aria-label={t("stack.job.cancelTitle")}
                    onClick={() => cancelJob(j.id)}
                  >
                    <svg width="11" height="11" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true"><line x1="18" y1="6" x2="6" y2="18"/><line x1="6" y1="6" x2="18" y2="18"/></svg>
                  </button>
                )}
              </div>
              <div className="gen-stack-prompt" title={j.prompt}>
                {j.prompt}
              </div>
              {/* The reason, when there is one.

                  This row used to say only "X Error" with no explanation, while the banner
                  at the top of the form carried the real Metal message. Two surfaces
                  describing the same failure differently read as two separate errors -- and
                  the stack is what you look at after dismissing the banner, so it was the
                  worse of the two: no reason at all. */}
              {j.status === "error" && j.error && (
                <div className="gen-stack-error" title={j.error}>
                  {j.error}
                </div>
              )}
              {pct != null && (
                <div className="progress-bar-hairline">
                  <div
                    className="progress-fill"
                    // scaleX rather than width: animating width re-runs layout every tick.
                    style={{ transform: `scaleX(${pct / 100})` }}
                  />
                </div>
              )}
              {p && j.status === "done" ? (
                <div className="hint">
                  {t("stack.job.completedIn", {
                    time: j.result?.generation_time ?? Math.round(p.elapsed),
                    steps: p.steps,
                  })}
                  {(p.batch > 1 || j.batch > 1)
                    ? t("stack.job.completedBatch", { batch: p.batch || j.batch })
                    : null}
                </div>
              ) : p && isJobActive ? (
                <div className="hint">
                  {p.step >= p.steps ? (
                    t("stack.job.decoding", { elapsed: Math.round(p.elapsed) })
                  ) : (
                    t("stack.job.stepElapsed", {
                      step: p.step,
                      steps: p.steps,
                      elapsed: Math.round(p.elapsed),
                    })
                  )}
                  {p.eta_seconds != null && p.eta_seconds >= 0 && (
                    t("stack.job.eta", { eta: Math.round(p.eta_seconds) })
                  )}
                  {(p.batch > 1 || j.batch > 1) && (
                    <>
                      {t("stack.job.savedProgress", {
                        saved: p.saved_index ?? 0,
                        batch: p.batch || j.batch,
                      })}
                      {t("stack.job.imageProgress", {
                        index: p.image_index ?? 1,
                        batch: p.batch || j.batch,
                      })}
                    </>
                  )}
                </div>
              ) : j.status === "queued" ? (
                <div className="hint">
                  {t("stack.job.waitingInQueue")}
                  {(j.batch > 1) ? t("stack.job.waitingBatch", { batch: j.batch }) : null}
                </div>
              ) : j.status === "generating" && !p ? (
                <div className="hint">
                  {j.phase_detail || (j.phase === "downloading"
                    ? t("stack.job.phaseDownloading")
                    : t("stack.job.phaseLoadingWeights"))}
                </div>
              ) : null}
            </div>
          );
        })}
          </div>
        )}
      </div>

      <QueueRecoveryDrawer
        isOpen={showRecovery}
        onClose={() => setShowRecovery(false)}
        items={recoverableItems}
        onRefresh={fetchRecovery}
      />
    </>
  );
}

export default memo(GenerationStack);
