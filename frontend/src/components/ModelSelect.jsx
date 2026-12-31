import { useI18n } from "../i18n/I18nContext";

export default function ModelSelect({
  models, value, onChange, ariaLabel, loading = false, disabled = false,
  isReady = (model) => model.installed === true,
}) {
  const { t } = useI18n();
  return (
    <select
      className="model-select"
      aria-label={ariaLabel}
      value={value || ""}
      onChange={(event) => onChange(event.target.value)}
      disabled={disabled}
    >
      {loading && <option value="">{t("generate.model.loading")}</option>}
      {models.map((model) => {
        const ready = isReady(model);
        const size = !ready && model.size_gb != null
          ? `${t("models.detected.sizeGb", { size: model.size_gb })}${model.download_size_breakdown
            ? ` (${t("models.ideogramSizeBreakdown", model.download_size_breakdown)})`
            : ""}`
          : null;
        const status = ready ? t("app.ready") : t("models.detected.notInstalled");
        return (
          <option key={model.id} value={model.id} className={ready ? "model-option-ready" : "model-option-offline"}>
            {model.label} ({size ? `${status} · ${size}` : status})
          </option>
        );
      })}
    </select>
  );
}
