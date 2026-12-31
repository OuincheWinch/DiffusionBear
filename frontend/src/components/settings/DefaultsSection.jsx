import { useEffect, useMemo, useState } from "react";
import { useI18n } from "../../i18n/I18nContext";

const SAMPLER_NAMES = [
  "euler_trailing",
  "dpmpp_2m_karras",
  "euler_a_substep",
  "euler_a",
  "euler",
  "ddim",
];

export default function DefaultsSection({ settings, models, update, onFeedback }) {
  const { t } = useI18n();
  const [artistName, setArtistName] = useState("");
  const [outputFormat, setOutputFormat] = useState("png");
  const [stealth, setStealth] = useState(false);
  const [sampler, setSampler] = useState("");
  const [cacheInterval, setCacheInterval] = useState(1);
  const [fastVae, setFastVae] = useState(true);
  const [saving, setSaving] = useState(false);
  const [autosaved, setAutosaved] = useState(false);

  const [selModel, setSelModel] = useState("");
  const [draft, setDraft] = useState({});

  useEffect(() => {
    if (!settings) return;
    setArtistName(settings.artist_name || "");
    setOutputFormat(settings.default_output_format || "png");
    setStealth(!!settings.default_stealth);
    setSampler(settings.default_sampler || "");
    setCacheInterval(settings.default_cache_interval ?? 1);
    setFastVae(settings.default_fast_vae == null ? true : !!settings.default_fast_vae);
  }, [settings]);

  const availableModels = useMemo(
    () => (models.length ? models : []),
    [models]
  );

  useEffect(() => {
    if (!selModel && availableModels.length) setSelModel(availableModels[0].id);
  }, [availableModels, selModel]);

  const currentDefaults = useMemo(() => {
    if (!settings?.model_defaults) return {};
    return settings.model_defaults[selModel] || {};
  }, [settings, selModel]);

  useEffect(() => {
    if (!currentDefaults) return;
    const m = availableModels.find((x) => x.id === selModel);
    setDraft({
      steps: currentDefaults.steps ?? m?.default_steps ?? 4,
      guidance: currentDefaults.guidance ?? m?.default_guidance ?? 1.0,
      sampler: currentDefaults.sampler ?? m?.default_sampler ?? "",
      cache_interval: currentDefaults.cache_interval ?? m?.default_cache_interval ?? 1,
      fast_vae: m?.supports_fast_vae === false
        ? false
        : (currentDefaults.fast_vae ?? (m?.default_fast_vae ?? true)),
      width: currentDefaults.width ?? m?.default_width ?? 1024,
      height: currentDefaults.height ?? m?.default_height ?? 1024,
    });
  }, [currentDefaults, selModel, availableModels]);

  async function autosave(updates) {
    setAutosaved(false);
    try {
      await update(updates);
      window.dispatchEvent(new CustomEvent("mlx:models-changed"));
      setAutosaved(true);
    } catch (e) {
      onFeedback?.({ type: "error", text: e.message || String(e) });
    }
  }

  useEffect(() => {
    if (!autosaved) return undefined;
    const timer = setTimeout(() => setAutosaved(false), 2000);
    return () => clearTimeout(timer);
  }, [autosaved]);

  function saveArtistName() {
    const next = artistName.trim();
    if (next !== (settings?.artist_name || "")) autosave({ artist_name: next });
  }

  function saveCacheInterval() {
    const next = Math.min(10, Math.max(1, Math.round(Number(cacheInterval)) || 1));
    setCacheInterval(next);
    if (next !== (settings?.default_cache_interval ?? 1)) autosave({ default_cache_interval: next });
  }

  async function save(updates) {
    setSaving(true);
    try {
      await update(updates);
      // useModelConfig caches /api/models and only refreshes on this event, so
      // without it the Generate page keeps the pre-save defaults for the whole
      // session and a saved width/height never reaches the form.
      window.dispatchEvent(new CustomEvent("mlx:models-changed"));
      window.dispatchEvent(new CustomEvent("mlx:settings-changed", { detail: updates }));
      onFeedback?.({ type: "success", text: t("settings.defaults.savedFeedback") });
    } catch (e) {
      onFeedback?.({ type: "error", text: e.message || String(e) });
    } finally {
      setSaving(false);
    }
  }

  const selModelMeta = useMemo(
    () => availableModels.find((m) => m.id === selModel),
    [availableModels, selModel]
  );
  const fastVaeSupported = selModelMeta?.supports_fast_vae !== false;

  return (
    <>
      <p className="settings-autosave" role="status">
        {autosaved ? t("settings.autosave.saved") : t("settings.autosave.hint")}
      </p>
      <div className="settings-row">
        <div className="settings-field">
          <span className="settings-field-title">{t("settings.defaults.artistCredit")}</span>
          <span className="settings-hint">{t("settings.defaults.artistHint")}</span>
          <div className="settings-inline" style={{ marginTop: "0.25rem" }}>
            <input
              type="text"
              className="settings-field-input--artist"
              aria-label={t("settings.defaults.artistCredit")}
              value={artistName}
              onChange={(e) => setArtistName(e.target.value)}
              onBlur={saveArtistName}
              onKeyDown={(e) => {
                if (e.key === "Enter") e.currentTarget.blur();
              }}
              placeholder="DiffusionBear"
              maxLength={200}
            />
          </div>
        </div>
      </div>

      <div className="settings-row">
        <span className="settings-field-title">{t("settings.defaults.outputFormat")}</span>
        <div className="settings-inline settings-inline--split">
          <label className="settings-field" style={{ maxWidth: "260px" }}>
            <span className="settings-label">{t("settings.defaults.outputFormat")}</span>
            <select
              value={outputFormat}
              onChange={(e) => {
                setOutputFormat(e.target.value);
                autosave({ default_output_format: e.target.value });
              }}
            >
              <option value="png">{t("settings.defaults.formatPng")}</option>
              <option value="jpeg">{t("settings.defaults.formatJpeg")}</option>
            </select>
          </label>
          <label className="settings-check">
            <input
              type="checkbox"
              className="settings-checkbox"
              role="switch"
              checked={stealth}
              onChange={(e) => {
                setStealth(e.target.checked);
                autosave({ default_stealth: e.target.checked });
              }}
            />
            <span>{t("settings.defaults.stealth")}</span>
          </label>
        </div>
      </div>

      <div className="settings-row">
        <span className="settings-field-title">{t("settings.defaults.globalFallbacks")}</span>
        <span className="settings-hint">{t("settings.defaults.globalHint")}</span>
        <div className="settings-grid">
          <label className="settings-field">
            <span>{t("settings.defaults.defaultSampler")}</span>
            <select
              value={sampler}
              onChange={(e) => {
                setSampler(e.target.value);
                autosave({ default_sampler: e.target.value });
              }}
            >
              <option value="">{t("settings.defaults.modelDefaultOption")}</option>
              {SAMPLER_NAMES.map((s) => (
                <option key={s} value={s}>
                  {s}
                </option>
              ))}
            </select>
          </label>
          <label className="settings-field">
            <span>{t("settings.defaults.deepCacheInterval")}</span>
            <input
              type="number"
              min={1}
              max={10}
              value={cacheInterval}
              onChange={(e) => setCacheInterval(e.target.value)}
              onBlur={saveCacheInterval}
            />
          </label>
          <label className="settings-check">
            <input
              type="checkbox"
              className="settings-checkbox"
              checked={fastVae}
              onChange={(e) => {
                setFastVae(e.target.checked);
                autosave({ default_fast_vae: e.target.checked });
              }}
            />
            <span>{t("settings.defaults.fastVae")}</span>
          </label>
        </div>
      </div>

      <div className="settings-row">
        <span className="settings-field-title">{t("settings.defaults.perModelTitle")}</span>
        <span className="settings-hint">{t("settings.defaults.perModelHint")}</span>
        <div className="settings-inline">
          <select
            value={selModel}
            onChange={(e) => setSelModel(e.target.value)}
            aria-label={t("settings.defaults.perModelTitle")}
          >
            {availableModels.map((m) => (
              <option key={m.id} value={m.id}>
                {m.label}
              </option>
            ))}
          </select>
          {currentDefaults && Object.keys(currentDefaults).length > 0 && (
            <span className="settings-badge">{t("settings.defaults.customBadge")}</span>
          )}
        </div>
        {selModelMeta && (
          <>
            <div className="settings-grid settings-grid-3">
              <label className="settings-field">
                <span>{t("settings.defaults.steps")}</span>
                <input
                  type="number"
                  min={1}
                  max={selModelMeta?.steps_policy?.hard_max_steps ?? 4000}
                  value={draft.steps ?? ""}
                  placeholder={String(selModelMeta.default_steps ?? 4)}
                  onChange={(e) => setDraft({ ...draft, steps: Number(e.target.value) })}
                />
              </label>
              <label className="settings-field">
                <span>{t("settings.defaults.guidance")}</span>
                <input
                  type="number"
                  step={0.5}
                  min={0}
                  max={30}
                  value={draft.guidance ?? ""}
                  placeholder={String(selModelMeta.default_guidance ?? 1.0)}
                  onChange={(e) => setDraft({
                    ...draft,
                    guidance: e.target.value === "" ? "" : Number(e.target.value),
                  })}
                />
              </label>
              <label className="settings-field">
                <span>{t("settings.defaults.sampler")}</span>
                <select
                  value={draft.sampler || ""}
                  onChange={(e) => setDraft({ ...draft, sampler: e.target.value })}
                >
                  <option value="">{t("settings.defaults.defaultOption")}</option>
                  {(selModelMeta.samplers || SAMPLER_NAMES).map((s) => (
                    <option key={s} value={s}>
                      {s}
                    </option>
                  ))}
                </select>
              </label>
              <label className="settings-field">
                <span>{t("settings.defaults.deepCacheSdxl")}</span>
                <input
                  type="number"
                  min={1}
                  max={10}
                  value={draft.cache_interval ?? ""}
                  placeholder="1"
                  onChange={(e) =>
                    setDraft({ ...draft, cache_interval: Number(e.target.value) })
                  }
                />
              </label>
              <label className="settings-field settings-field--check">
                {/* An empty label slot. The other cells in this row carry a label
                    above their control; without one this checkbox sat a full line
                    higher than its neighbours and read as a stray box. The slot is
                    aria-hidden because the real label is the text beside the box. */}
                <span className="settings-label" aria-hidden="true" />
                <span className="settings-check">
                  <input
                    type="checkbox"
                    className="settings-checkbox"
                    disabled={!fastVaeSupported}
                    checked={fastVaeSupported && !!draft.fast_vae}
                    onChange={(e) => setDraft({ ...draft, fast_vae: e.target.checked })}
                  />
                  <span>{t("settings.defaults.fastVaeShort")}</span>
                </span>
              </label>
              <label className="settings-field">
                <span>{t("settings.defaults.width")}</span>
                <input
                  type="number"
                  min={128}
                  max={8192}
                  step={64}
                  value={draft.width ?? ""}
                  placeholder={String(selModelMeta?.default_width ?? 1024)}
                  onChange={(e) => {
                    const val = e.target.value === "" ? "" : Number(e.target.value);
                    setDraft({ ...draft, width: val });
                  }}
                />
              </label>
              <label className="settings-field">
                <span>{t("settings.defaults.height")}</span>
                <input
                  type="number"
                  min={128}
                  max={8192}
                  step={64}
                  value={draft.height ?? ""}
                  placeholder={String(selModelMeta?.default_height ?? 1024)}
                  onChange={(e) => {
                    const val = e.target.value === "" ? "" : Number(e.target.value);
                    setDraft({ ...draft, height: val });
                  }}
                />
              </label>
            </div>
            <div className="settings-actions">
              <button
                type="button"
                className="btn-mini"
                disabled={saving}
                onClick={() => {
                  const overrides = {};
                  if (draft.steps) overrides.steps = Number(draft.steps);
                  if (draft.guidance !== "" && draft.guidance != null) {
                    overrides.guidance = Number(draft.guidance);
                  }
                  if (draft.sampler) overrides.sampler = draft.sampler;
                  if (draft.cache_interval) overrides.cache_interval = Number(draft.cache_interval);
                  overrides.fast_vae = fastVaeSupported ? !!draft.fast_vae : false;
                  if (draft.width) overrides.width = Number(draft.width);
                  if (draft.height) overrides.height = Number(draft.height);
                  save({ model_defaults: { [selModel]: overrides } });
                }}
              >
                {t("settings.defaults.saveForModel")}
              </button>
              {currentDefaults && Object.keys(currentDefaults).length > 0 && (
                <button
                  type="button"
                  className="btn-mini"
                  disabled={saving}
                  onClick={async () => {
                    try {
                      await update({ model_defaults: { [selModel]: {} } });
                      window.dispatchEvent(new CustomEvent("mlx:models-changed"));
                      window.dispatchEvent(new CustomEvent("mlx:settings-changed", { detail: { model_defaults: { [selModel]: {} } } }));
                      onFeedback?.({ type: "success", text: t("settings.defaults.resetFeedback") });
                    } catch (e) {
                      onFeedback?.({ type: "error", text: e.message || String(e) });
                    }
                  }}
                >
                  {t("settings.defaults.resetBuiltin")}
                </button>
              )}
            </div>
          </>
        )}
      </div>
    </>
  );
}