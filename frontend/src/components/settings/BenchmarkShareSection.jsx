import { useState } from "react";
import { api } from "../../api";
import { useI18n } from "../../i18n/I18nContext";

// Opt-in community benchmark sharing. The backend only BUILDS the report and a
// pre-filled GitHub issue URL — it never sends anything. The user reviews the
// preview here, then submits the issue on GitHub manually. No prompt text, no
// image data, no paths ever leave the machine inside the report.
export default function BenchmarkShareSection({ onFeedback }) {
  const { t } = useI18n();
  const [data, setData] = useState(null);
  const [loading, setLoading] = useState(false);
  const [err, setErr] = useState(null);
  const [includeUnknown, setIncludeUnknown] = useState(false);

  async function prepare() {
    setLoading(true);
    setErr(null);
    try {
      const res = await api(`/api/benchmark/share${includeUnknown ? "?include_unknown=true" : ""}`);
      setData(res);
    } catch (e) {
      const msg = e.message || String(e);
      setErr(msg);
      onFeedback?.({ type: "error", text: msg });
    } finally {
      setLoading(false);
    }
  }

  const aggregates = data?.report?.aggregates || [];

  return (
    <div className="settings-row">
      <div className="settings-inline">
        <button type="button" className="btn-mini" onClick={prepare} disabled={loading}>
          {t("settings.benchShare.button")}
        </button>
        {data && (
          <span className="settings-badge">
            {t("settings.benchShare.runsBadge", { count: data.run_count })}
          </span>
        )}
      </div>
      {err && <p className="params-hint error">{err}</p>}
      <label className="settings-inline" style={{ marginTop: 8 }}>
        <input
          type="checkbox"
          checked={includeUnknown}
          onChange={(e) => setIncludeUnknown(e.target.checked)}
        />
        <span className="params-hint">{t("settings.benchShare.includeUnknown")}</span>
      </label>
      {data && data.unknown_included > 0 && (
        <p className="params-hint">
          {t("settings.benchShare.unknownIncluded", { count: data.unknown_included })}
        </p>
      )}
      {data && data.excluded_count > 0 && (
        <p className="params-hint">
          {t("settings.benchShare.filtered", { count: data.excluded_count })}
        </p>
      )}
      {data && data.run_count === 0 && (
        <p className="params-hint">{t("settings.benchShare.noRuns")}</p>
      )}
      {data && data.run_count > 0 && (
        <div>
          <div className="models-table">
            {aggregates.slice(0, 3).map((a, i) => (
              <div className="models-table-row" key={`${a.model_label}-${i}`}>
                <span>{a.model_label}</span>
                <span>
                  {a.size || "?"} · {a.steps ?? "?"} steps
                </span>
                <span>
                  {(a.median_ms / 1000).toFixed(1)}s median · {a.runs} runs
                </span>
              </div>
            ))}
          </div>
          <p className="params-hint">
            SHA-256 · {data.sha256.slice(0, 16)}… · {data.report.machine?.chip} ·{" "}
            {data.report.machine?.memory_gb} GB
          </p>
          <button
            type="button"
            className="btn-mini"
            onClick={() => window.open(data.issue_url, "_blank", "noopener,noreferrer")}
          >
            {t("settings.benchShare.openIssue")}
          </button>
        </div>
      )}
    </div>
  );
}
