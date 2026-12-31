import { useState } from "react";
import { api } from "../api";
import { civitaiModelUrl } from "../civitai";
import { filterLoras, findLoraEntry, isKreaDistillLora, isQwenDistillLora, loraCompatibilityStatus } from "../utils/loraUtils";
import { useI18n } from "../i18n/I18nContext";

function CompatibilityBadge({ verdict }) {
  const { t } = useI18n();
  const status = loraCompatibilityStatus(verdict);
  return (
    <span className={`lora-status lora-status--${status}`} title={verdict?.message}>
      {t(`lora.compatibility.${status}`)}
    </span>
  );
}

export default function LoraManagerDrawer({
  loras,
  setLoras,
  loraRegistry,
  setLoraRegistry,
  modelInfo,
  engineBase,
  compatibleLoras,
  showCompatibility,
  verdicts,
  onSwitchToLoraModel,
  onFeedback,
  children,
}) {
  const { t } = useI18n();
  const [showAllLoras, setShowAllLoras] = useState(false);
  const [syncingCivitai, setSyncingCivitai] = useState(false);
  const [detectingFamilies, setDetectingFamilies] = useState(false);
  const [loraQuery, setLoraQuery] = useState("");

  async function handleDetectFamilies() {
    setDetectingFamilies(true);
    onFeedback?.({ type: "info", text: t("lora.detectFamiliesTitle") });
    try {
      const res = await api("/api/loras/detect-families", { method: "POST" });
      onFeedback?.({
        type: "success",
        text: t("lora.detectFamiliesDone", { updated: res.updated || 0, total: res.total || 0 }),
      });
      const updated = await api("/api/loras");
      setLoraRegistry(updated);
    } catch (e) {
      onFeedback?.({ type: "error", text: t("lora.syncFailed", { message: e.message }) });
    } finally {
      setDetectingFamilies(false);
    }
  }

  async function handleSyncCivitai() {
    setSyncingCivitai(true);
    onFeedback?.({ type: "info", text: t("lora.syncingInfo") });
    try {
      const res = await api("/api/loras/sync-civitai", { method: "POST" });
      onFeedback?.({
        type: "success",
        text: t("lora.syncComplete", { updated: res.updated || 0, total: res.total || 0 }),
      });
      const updated = await api("/api/loras");
      setLoraRegistry(updated);
    } catch (e) {
      onFeedback?.({ type: "error", text: t("lora.syncFailed", { message: e.message }) });
    } finally {
      setSyncingCivitai(false);
    }
  }

  function addLoraFromRegistry(name) {
    if (loras.length >= 16) {
      onFeedback?.({ type: "error", text: t("lora.maxActive") });
      return;
    }
    const reg = loraRegistry.find((r) => r.name === name);
    if (!reg || loras.some((l) => l.path === reg.path) || verdicts?.get(name)?.compatible === false) return;
    setLoras([
      ...loras,
      {
        path: reg.path,
        scale: reg.scale ?? 1.0,
        name: reg.name,
        base_model: reg.base_model,
        civitai_version_id: reg.civitai_version_id,
        civitai_model_id: reg.civitai_model_id,
        civitai_model_name: reg.civitai_model_name,
      },
    ]);
  }

  function handleRemoveLora(index) {
    setLoras(loras.filter((_, i) => i !== index));
  }

  async function handleDeleteRegisteredLora(name) {
    const reg = loraRegistry.find((r) => r.name === name);
    if (!reg) return;
    if (!window.confirm(t("lora.deleteConfirm", { name }))) {
      return;
    }
    try {
      await api(`/api/loras/${encodeURIComponent(name)}`, { method: "DELETE" });
      setLoraRegistry((prev) => prev.filter((r) => r.name !== name));
      setLoras((prev) => prev.filter((l) => l.path !== reg.path && l.name !== name));
      onFeedback?.({ type: "info", text: t("lora.deleteSuccess", { name }) });
    } catch (e) {
      onFeedback?.({ type: "error", text: t("lora.deleteFailed", { message: e.message }) });
    }
  }

  if (!modelInfo.lora_format && !modelInfo.supports_loras) {
    return null;
  }

  const hasLoraQuery = Boolean(loraQuery.trim());
  const visibleCompatibleLoras = filterLoras(compatibleLoras, loraQuery);
  const visibleRegistry = filterLoras(loraRegistry, loraQuery);
  const noMatches = hasLoraQuery && visibleCompatibleLoras.length === 0 && visibleRegistry.length === 0;

  return (
    <fieldset className={`lora-section${loras.length ? "" : " is-empty"}`}>
      {loras.length > 0 && (
      <legend className="lora-legend">
        <span>{t("lora.activeLegend", { count: loras.length })}</span>
        <button
          type="button"
          className="btn-sync-civitai"
          onClick={handleSyncCivitai}
          disabled={syncingCivitai}
          title={t("lora.syncTitle")}
        >
          {syncingCivitai ? t("lora.syncing") : t("lora.syncBtn")}
        </button>
        <button
          type="button"
          className="btn-sync-civitai"
          onClick={handleDetectFamilies}
          disabled={detectingFamilies}
          title={t("lora.detectFamiliesTitle")}
        >
          {detectingFamilies ? t("lora.syncing") : t("lora.detectFamiliesBtn")}
        </button>
      </legend>
      )}

      {loras.map((l, i) => {
        const regEntry = findLoraEntry(l, loraRegistry);
        const civitaiId = regEntry?.civitai_version_id || l.civitai_version_id;
        const civitaiModelId = regEntry?.civitai_model_id || l.civitai_model_id;
        const displayName =
          regEntry?.civitai_model_name || regEntry?.name || l.name || l.path.split("/").pop();
        const triggers = regEntry?.triggers;
        const isDistill =
          isKreaDistillLora(l) ||
          isKreaDistillLora(regEntry) ||
          isQwenDistillLora(l) ||
          isQwenDistillLora(regEntry);

        return (
          <div className={`lora-chip${showCompatibility ? " lora-chip-with-status" : ""}`} key={l.path || i}>
            <div className="lora-chip-info">
              <span className="lora-chip-name" title={l.path}>
                {displayName}
              </span>
              {showCompatibility && <CompatibilityBadge verdict={verdicts?.get(regEntry?.name || l.name)} />}
              {isDistill && (
                <span className="distill-tag" title={t("lora.distillTitle")}>
                  {t("lora.distillTag")}
                </span>
              )}
              {civitaiId && (
                <a
                  href={civitaiModelUrl(civitaiModelId, civitaiId)}
                  target="_blank"
                  rel="noreferrer"
                  className="civitai-badge"
                  title={t("lora.civitaiIdTitle", { id: civitaiId, version: regEntry?.civitai_version_name || "" })}
                >
                  #{civitaiId} ↗
                </a>
              )}
              {regEntry?.hash_verified === "local" && (
                <span className="hash-local-tag" title={t("lora.hashLocalTitle")}>
                  {t("lora.hashLocalTag")}
                </span>
              )}
            </div>
            <input
              type="range"
              min="0"
              max="10"
              step="0.05"
              aria-label={t("lora.scaleFor", { name: displayName })}
              value={l.scale ?? 1}
              onChange={(e) => {
                const next = [...loras];
                next[i] = { ...l, scale: Number(e.target.value) };
                setLoras(next);
              }}
            />
            <span className="lora-scale">
              <button
                type="button"
                className="btn-mini"
                title={t("lora.scaleDecreaseTitle")}
                onClick={() => {
                  const next = [...loras];
                  const cur = Number(l.scale ?? 1.0);
                  next[i] = { ...l, scale: Math.max(0, Number((cur - 0.05).toFixed(2))) };
                  setLoras(next);
                }}
              >
                −
              </button>
              {Number(l.scale ?? 1).toFixed(2)}
              <button
                type="button"
                className="btn-mini"
                title={t("lora.scaleIncreaseTitle")}
                onClick={() => {
                  const next = [...loras];
                  const cur = Number(l.scale ?? 1.0);
                  next[i] = { ...l, scale: Math.min(10, Number((cur + 0.05).toFixed(2))) };
                  setLoras(next);
                }}
              >
                +
              </button>
            </span>
            <button
              type="button"
              className="lora-remove-btn"
              onClick={() => handleRemoveLora(i)}
              aria-label={t("app.delete")}
            >
              <svg width="10" height="10" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true"><line x1="18" y1="6" x2="6" y2="18"/><line x1="6" y1="6" x2="18" y2="18"/></svg>
            </button>
            {showCompatibility && Array.isArray(triggers) && triggers.length > 0 && (
              <small className="lora-trigger-hint">{t("lora.triggerHint", { words: triggers.join(", ") })}</small>
            )}
          </div>
        );
      })}

      <div className="lora-search-row">
        <input
          type="search"
          className="lora-search-input"
          value={loraQuery}
          onChange={(e) => setLoraQuery(e.target.value)}
          placeholder={t("lora.searchPlaceholder")}
          aria-label={t("lora.searchPlaceholder")}
        />
        {hasLoraQuery && (
          <button
            type="button"
            className="lora-search-clear"
            onClick={() => setLoraQuery("")}
            title={t("lora.searchClear")}
            aria-label={t("lora.searchClear")}
          >
            ×
          </button>
        )}
      </div>
      {noMatches && <p className="hint lora-search-empty">{t("lora.noMatches")}</p>}

      <select
        className={`lora-add-select${loras.length ? "" : " is-slim"}`}
        value=""
        onChange={(e) => e.target.value && addLoraFromRegistry(e.target.value)}
        disabled={visibleCompatibleLoras.length === 0}
      >
        <option value="">
          {visibleCompatibleLoras.length === 0
            ? hasLoraQuery
              ? t("lora.noMatches")
              : t("lora.registryEmpty", { format: modelInfo.lora_format })
            : t("lora.addOption")}
        </option>
        {visibleCompatibleLoras.map((r) => (
          <option key={r.name} value={r.name} disabled={loras.some((l) => l.path === r.path) || verdicts?.get(r.name)?.compatible === false}>
            {r.name} {r.civitai_version_id ? t("lora.civitaiTagSuffix", { id: r.civitai_version_id }) : ""}
          </option>
        ))}
      </select>

      {visibleCompatibleLoras.length > 0 && (
        <div className="lora-registry-chips">
          <span className="lora-registry-title">{t("lora.installedPrefix")}</span>
          {visibleCompatibleLoras.map((r) => (
            <span key={r.name} className="lora-chip">
              <button
                type="button"
                className="lora-chip-name lora-chip-name-btn"
                title={t("lora.addActiveTitle")}
                onClick={() => addLoraFromRegistry(r.name)}
                disabled={loras.some((l) => l.path === r.path) || verdicts?.get(r.name)?.compatible === false}
              >
                {r.name}
              </button>
              {showCompatibility && <CompatibilityBadge verdict={verdicts?.get(r.name)} />}
              <button
                type="button"
                className="lora-delete-chip-btn"
                title={t("lora.deleteChipTitle", { name: r.name })}
                aria-label={t("lora.deleteChipTitle", { name: r.name })}
                onClick={(e) => {
                  e.stopPropagation();
                  handleDeleteRegisteredLora(r.name);
                }}
              >
                <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
                  <polyline points="3 6 5 6 21 6" />
                  <path d="M19 6v14a2 2 0 0 1-2 2H7a2 2 0 0 1-2-2V6m3 0V4a2 2 0 0 1 2-2h4a2 2 0 0 1 2 2v2" />
                </svg>
              </button>
            </span>
          ))}
        </div>
      )}

      <div className="lora-hub-container">
        <button
          type="button"
          className="btn-toggle-hub"
          onClick={() => setShowAllLoras((v) => !v)}
        >
          {showAllLoras
            ? t("lora.hideHub")
            : t("lora.showHub", { count: loraRegistry.length })}
        </button>
        {showAllLoras && (
          <div className="lora-hub-drawer">
            {loraRegistry.length === 0 ? (
              <p className="hint">{t("lora.hubEmpty")}</p>
            ) : visibleRegistry.length === 0 ? (
              <p className="hint">{hasLoraQuery ? t("lora.noMatches") : t("lora.hubEmpty")}</p>
            ) : (
              <div className="lora-hub-list">
                {visibleRegistry.map((r) => {
                  const isCompatible = r.base_model === engineBase;
                  const isActive = loras.some((l) => l.name === r.name || l.path === r.path);
                  const badge = r.family_subtype === "illustrious" ? r.family_subtype : (r.base_model || "sdxl");
                  return (
                    <div
                      key={r.name}
                      className={`lora-hub-card ${isCompatible ? "compatible" : "incompatible"}`}
                    >
                      <div className="lora-hub-card-left">
                        <span className={`lora-badge lora-badge-${badge}`}>
                          {badge.toUpperCase()}
                        </span>
                        <span className="lora-hub-name" title={r.path}>
                          {r.name}
                        </span>
                        {r.civitai_version_id && (
                          <span className="lora-hub-civitai-tag">#{r.civitai_version_id}</span>
                        )}
                      </div>
                      <div className="lora-hub-card-actions">
                        {isCompatible ? (
                          <button
                            type="button"
                            className={`btn-hub-add ${isActive ? "active" : ""}`}
                            onClick={() => {
                              if (!isActive) addLoraFromRegistry(r.name);
                            }}
                            disabled={isActive || verdicts?.get(r.name)?.compatible === false}
                          >
                            {isActive ? t("lora.hubActive") : t("lora.hubAdd")}
                          </button>
                        ) : (
                          <button
                            type="button"
                            className="btn-hub-switch"
                            onClick={() => onSwitchToLoraModel?.(r.base_model, r)}
                            title={t("lora.switchTitle", { model: r.base_model?.toUpperCase() })}
                          >
                            {t("lora.switchBtn", { model: r.base_model?.toUpperCase() })}
                          </button>
                        )}
                        <button
                          type="button"
                          className="lora-delete-chip-btn"
                          title={t("lora.deleteChipTitle", { name: r.name })}
                          aria-label={t("lora.deleteChipTitle", { name: r.name })}
                          onClick={(e) => {
                            e.stopPropagation();
                            handleDeleteRegisteredLora(r.name);
                          }}
                        >
                          <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
                            <polyline points="3 6 5 6 21 6" />
                            <path d="M19 6v14a2 2 0 0 1-2 2H7a2 2 0 0 1-2-2V6m3 0V4a2 2 0 0 1 2-2h4a2 2 0 0 1 2 2v2" />
                          </svg>
                        </button>
                      </div>
                    </div>
                  );
                })}
              </div>
            )}
          </div>
        )}
      </div>
      {children}
    </fieldset>
  );
}
