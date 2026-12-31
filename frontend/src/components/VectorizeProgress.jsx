import { stopVectorize, useVectorizeStatus } from "../hooks/useVectorizeStatus";
import { useI18n } from "../i18n/I18nContext";

export function getVectorizeProgressRatio(status) {
  const step = Number(status?.step || 0);
  const steps = Number(status?.steps || 0);
  if (step > 0 && steps > 0) {
    return Math.min(0.98, Math.max(0.22, 0.22 + 0.76 * (step / steps)));
  }
  const phase = status?.phase;
  if (phase === "encoding" || phase === "prefill") return 0.20;
  if (phase === "loading") return 0.12;
  return 0.06;
}

export default function VectorizeProgress({ active }) {
  const { t } = useI18n();
  const status = useVectorizeStatus();

  if (!active && !status?.running) return null;

  const step = Number(status?.step || 0);
  const steps = Number(status?.steps || 0);
  const elapsed = status?.elapsed ? `${Math.round(status.elapsed)}s` : "";
  const detail = status?.detail || t("fill.vectorizeButtonTitle");
  const ratio = getVectorizeProgressRatio(status);

  return (
    <div
      className="vectorize-progress"
      role="status"
      aria-live="polite"
      style={{
        marginBottom: "10px",
        padding: "10px 12px",
        borderRadius: "10px",
        border: "1px solid rgba(56, 189, 248, 0.45)",
        background: "rgba(14, 165, 233, 0.10)",
      }}
    >
      <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: "8px", marginBottom: "6px" }}>
        <div style={{ display: "flex", alignItems: "center", gap: "8px", fontSize: "0.86rem", fontWeight: 600 }}>
          <span
            aria-hidden="true"
            className="status-dot generating pulsing"
            style={{
              width: "8px",
              height: "8px",
              borderRadius: "50%",
              background: "#38bdf8",
              boxShadow: "0 0 8px #38bdf8",
              display: "inline-block",
            }}
          />
          <span>{t("fill.vectorizeRunning")}</span>
          {step > 0 && (
            <span style={{ opacity: 0.9, fontFamily: "ui-monospace, monospace", fontSize: "0.8rem" }}>
              {steps > 0 ? `${step}/${steps} tok` : `${step} tok`}
            </span>
          )}
        </div>
        <div style={{ display: "flex", alignItems: "center", gap: "8px" }}>
          {elapsed && (
            <span style={{ fontSize: "0.78rem", opacity: 0.75, fontFamily: "ui-monospace, monospace" }}>
              {elapsed}
            </span>
          )}
          <button
            type="button"
            onClick={stopVectorize}
            title={t("generate.btn.cancelTitle")}
            style={{
              background: "rgba(239, 68, 68, 0.16)",
              border: "1px solid rgba(239, 68, 68, 0.4)",
              color: "var(--danger)",
              borderRadius: "6px",
              padding: "2px 8px",
              fontSize: "0.75rem",
              fontWeight: 600,
              cursor: "pointer",
            }}
          >
            {t("generate.btn.cancel")}
          </button>
        </div>
      </div>
      <div style={{ fontSize: "0.78rem", opacity: 0.85, marginBottom: "8px" }}>
        {detail}
      </div>
      <div
        style={{
          height: "4px",
          borderRadius: "999px",
          background: "var(--overlay-4)",
          overflow: "hidden",
        }}
      >
        <div
          style={{
            height: "100%",
            width: "100%",
            background: "linear-gradient(90deg, #0a84ff, #38bdf8)",
            transformOrigin: "left center",
            transform: `scaleX(${ratio})`,
            transition: "transform 0.4s ease",
          }}
        />
      </div>
    </div>
  );
}
