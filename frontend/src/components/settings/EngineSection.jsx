import { useEffect, useState } from "react";
import { api } from "../../api";
import { formatBytes } from "../../utils/formatBytes";
import { useI18n } from "../../i18n/I18nContext";

// `t` is passed in rather than looked up here: this is a module-level helper,
// outside any component, so it has no access to useI18n(). The duration
// formats are the ones params.js already defines for the rest of the UI.
function fmtSeconds(s, t) {
  if (s == null || isNaN(s)) return "—";
  if (s <= 0) return t("settings.engine.now");
  const m = Math.floor(s / 60);
  const sec = Math.floor(s % 60);
  return m > 0
    ? t("params.duration.minutesSeconds", { m, s: sec })
    : t("params.duration.secondsOnly", { s: sec });
}

function gauge(label, value, title) {
  return (
    <span className="engine-chip" title={title}>
      <em>{label}</em> {value}
    </span>
  );
}

function normalizeNum(v) {
  if (String(v ?? "").trim() === "") return null;
  const n = Number(v);
  return Number.isFinite(n) ? n : null;
}

function TuneInput({ label, unit, value, onChange, step, max = 128, title, placeholder }) {
  return (
    <label className="engine-tune" title={title}>
      <span>{label}</span>
      <div className="engine-tune-input">
        <input
          type="number"
          min="0"
          max={max}
          step={step ?? "any"}
          value={value}
          placeholder={placeholder}
          onChange={(e) => onChange(e.target.value)}
        />
        <small>{unit}</small>
      </div>
    </label>
  );
}

export default function EngineSection() {
  const { t } = useI18n();
  const [status, setStatus] = useState(null);
  const [err, setErr] = useState(null);
  const [showStderr, setShowStderr] = useState(false);
  const [draft, setDraft] = useState(() => ({
    wiredGb: "",
    kreaGb: "",
    mfluxIdle: "",
    sdxlIdle: "",
    qwenIdle: "",
    fiboIdle: "",
    mossIdle: "",
    cacheMode: "balanced",
    computePrecision: "auto",
    ssdStream: false,
    litecaEnabled: false,
    litecaTier: "normal",
  }));
  const [dirty, setDirty] = useState(false);
  const [saving, setSaving] = useState(false);
  const [savedAt, setSavedAt] = useState(null);
  const [precisionSaving, setPrecisionSaving] = useState(false);
  const [precisionSavedAt, setPrecisionSavedAt] = useState(null);
  const [ssdSaving, setSsdSaving] = useState(false);
  const [ssdSavedAt, setSsdSavedAt] = useState(null);
  const [litecaSaving, setLitecaSaving] = useState(false);
  const [litecaSavedAt, setLitecaSavedAt] = useState(null);
  const [litecaTierSaving, setLitecaTierSaving] = useState(false);
  const [smallTeSaving, setSmallTeSaving] = useState(false);
  const [smallTeSavedAt, setSmallTeSavedAt] = useState(null);

  const syncDraftFromStatus = (s) => {
    setDraft({
      // Empty when auto. Showing the derived figure here would make it look typed,
      // and saving would then persist a machine-specific constant -- the bug this
      // whole change exists to remove.
      wiredGb: s.wired?.generic_auto ? "" : String(s.wired?.generic_limit_gb ?? ""),
      kreaGb: s.wired?.krea_auto ? "" : String(s.wired?.krea_limit_gb ?? ""),
      mfluxIdle: String(s.mflux?.idle_kill_s ?? ""),
      sdxlIdle: String(s.sdxl?.idle_kill_s ?? ""),
      qwenIdle: String(s.qwen?.idle_kill_s ?? ""),
      fiboIdle: String(s.fibo2?.idle_kill_s ?? ""),
      mossIdle: String(s.moss?.idle_kill_s ?? ""),
      cacheMode: s.metal?.cache_mode === "fast" ? "fast" : "balanced",
      computePrecision: s.metal?.compute_precision === "float16" ? "float16" : "auto",
      ssdStream: Boolean(s.metal?.ssd_stream),
      litecaEnabled: Boolean(s.metal?.liteca_enabled),
      litecaTier: s.metal?.liteca_speed_tier === "moyen" || s.metal?.liteca_speed_tier === "fort"
        ? s.metal.liteca_speed_tier
        : "normal",
    });
  };

  useEffect(() => {
    let alive = true;
    let refreshTimer = null;
    async function poll() {
      try {
        const s = await api("/api/engine/status");
        if (alive) {
          setStatus(s);
          setErr(null);
          if (!dirty) syncDraftFromStatus(s);
        }
      } catch (e) {
        if (alive) setErr(e.message || String(e));
      }
      if (!alive) return;
      // The storage counters are TTL-cached server-side; polling this panel
      // every 5s is only worth it while the window is actually being watched.
      const hidden = typeof document !== "undefined" && document.hidden;
      refreshTimer = setTimeout(poll, hidden ? 30000 : 5000);
    }
    function handleVisibility() {
      if (alive && typeof document !== "undefined" && !document.hidden) {
        clearTimeout(refreshTimer);
        refreshTimer = setTimeout(poll, 0);
      }
    }
    refreshTimer = setTimeout(poll, 0);
    document.addEventListener("visibilitychange", handleVisibility);
    return () => {
      alive = false;
      document.removeEventListener("visibilitychange", handleVisibility);
      clearTimeout(refreshTimer);
    };
  }, [dirty]);

  async function saveConfig(e) {
    e.preventDefault();
    const payload = {};
    const wiredGb = normalizeNum(draft.wiredGb);
    const kreaGb = normalizeNum(draft.kreaGb);
    const mfluxIdle = normalizeNum(draft.mfluxIdle);
    const sdxlIdle = normalizeNum(draft.sdxlIdle);
    const qwenIdle = normalizeNum(draft.qwenIdle);
    const fiboIdle = normalizeNum(draft.fiboIdle);
    const mossIdle = normalizeNum(draft.mossIdle);
    // The idle timers have no derived default, so they must be numbers. The two wired
    // budgets do: an empty field means "auto", i.e. derive from this Mac, and null is the
    // settings schema's existing sentinel for that. Requiring a number here is what
    // stopped a machine-derived budget from ever being saved.
    if (mfluxIdle == null || sdxlIdle == null || qwenIdle == null || fiboIdle == null || mossIdle == null) {
      setErr(t("settings.engine.tuningNumbersError"));
      return;
    }
    if ((wiredGb != null && wiredGb < 0) || (kreaGb != null && kreaGb < 0)
        || mfluxIdle < 0 || sdxlIdle < 0 || qwenIdle < 0 || fiboIdle < 0 || mossIdle < 0) {
      setErr(t("settings.engine.tuningRangeError"));
      return;
    }
    payload.memory_wired_limit_gb = wiredGb;
    payload.memory_krea_wired_limit_gb = kreaGb;
    payload.idle_kill_s_mflux = Math.round(mfluxIdle);
    payload.idle_kill_s_sdxl = Math.round(sdxlIdle);
    payload.idle_kill_s_qwen = Math.round(qwenIdle);
    payload.idle_kill_s_fibo = Math.round(fiboIdle);
    payload.idle_kill_s_moss = Math.round(mossIdle);
    payload.metal_cache_mode = draft.cacheMode === "fast" ? "fast" : "balanced";
    setSaving(true);
    setErr(null);
    try {
      const s = await api("/api/engine/config", {
        method: "POST",
        body: JSON.stringify(payload),
      });
      setStatus(s);
      setDirty(false);
      setSavedAt(Date.now());
      setTimeout(() => setSavedAt(null), 2600);
    } catch (errMsg) {
      setErr(errMsg.message || String(errMsg));
    } finally {
      setSaving(false);
    }
  }

  async function saveComputePrecision(nextMode) {
    const normalized = nextMode === "float16" ? "float16" : "auto";
    if (precisionSaving || draft.computePrecision === normalized) return;
    setDraft((d) => ({ ...d, computePrecision: normalized }));
    setPrecisionSaving(true);
    setErr(null);
    try {
      const s = await api("/api/engine/config", {
        method: "POST",
        body: JSON.stringify({ compute_precision: normalized }),
      });
      setStatus(s);
      window.dispatchEvent(new CustomEvent("diffusionbear:engine-tuning-changed", { detail: s }));
      setPrecisionSavedAt(Date.now());
      setTimeout(() => setPrecisionSavedAt(null), 2200);
    } catch (errMsg) {
      setErr(errMsg.message || String(errMsg));
    } finally {
      setPrecisionSaving(false);
    }
  }

  async function saveSsdStream(nextBool) {
    const normalized = Boolean(nextBool);
    if (ssdSaving || draft.ssdStream === normalized) return;
    setDraft((d) => ({ ...d, ssdStream: normalized }));
    setSsdSaving(true);
    setErr(null);
    try {
      const s = await api("/api/engine/config", {
        method: "POST",
        body: JSON.stringify({ ssd_stream: normalized }),
      });
      setStatus(s);
      window.dispatchEvent(new CustomEvent("diffusionbear:engine-tuning-changed", { detail: s }));
      setSsdSavedAt(Date.now());
      setTimeout(() => setSsdSavedAt(null), 2200);
    } catch (errMsg) {
      setErr(errMsg.message || String(errMsg));
    } finally {
      setSsdSaving(false);
    }
  }

  async function saveLitecaEnabled(nextBool) {
    const normalized = Boolean(nextBool);
    if (litecaSaving || draft.litecaEnabled === normalized) return;
    setDraft((d) => ({ ...d, litecaEnabled: normalized }));
    setLitecaSaving(true);
    setErr(null);
    try {
      const s = await api("/api/engine/config", {
        method: "POST",
        body: JSON.stringify({ liteca_enabled: normalized }),
      });
      setStatus(s);
      window.dispatchEvent(new CustomEvent("diffusionbear:engine-tuning-changed", { detail: s }));
      setLitecaSavedAt(Date.now());
      setTimeout(() => setLitecaSavedAt(null), 2200);
    } catch (errMsg) {
      setErr(errMsg.message || String(errMsg));
    } finally {
      setLitecaSaving(false);
    }
  }

  async function saveLitecaTier(nextTier) {
    if (litecaTierSaving || draft.litecaTier === nextTier) return;
    setDraft((d) => ({ ...d, litecaTier: nextTier }));
    setLitecaTierSaving(true);
    setErr(null);
    try {
      const s = await api("/api/engine/config", {
        method: "POST",
        body: JSON.stringify({ liteca_speed_tier: nextTier }),
      });
      setStatus(s);
      window.dispatchEvent(new CustomEvent("diffusionbear:engine-tuning-changed", { detail: s }));
      setLitecaSavedAt(Date.now());
      setTimeout(() => setLitecaSavedAt(null), 2200);
    } catch (errMsg) {
      setErr(errMsg.message || String(errMsg));
    } finally {
      setLitecaTierSaving(false);
    }
  }

  async function saveSmallTe(nextBool) {
    if (smallTeSaving) return;
    setSmallTeSaving(true);
    setErr(null);
    try {
      const s = await api("/api/engine/config", {
        method: "POST",
        body: JSON.stringify({ flux2_9b_small_te: Boolean(nextBool) }),
      });
      setStatus(s);
      window.dispatchEvent(new CustomEvent("diffusionbear:engine-tuning-changed", { detail: s }));
      setSmallTeSavedAt(Date.now());
      setTimeout(() => setSmallTeSavedAt(null), 2200);
    } catch (errMsg) {
      setErr(errMsg.message || String(errMsg));
    } finally {
      setSmallTeSaving(false);
    }
  }

  async function triggerSmallTeDownload() {
    if (smallTeSaving) return;
    setSmallTeSaving(true);
    setErr(null);
    try {
      await api("/api/engine/flux2-9b-small-te/download", { method: "POST" });
      const s = await api("/api/engine/status");
      setStatus(s);
    } catch (errMsg) {
      setErr(errMsg.message || String(errMsg));
    } finally {
      setSmallTeSaving(false);
    }
  }

  if (err) {
    return (
      <div className="settings-row">
        <span className="error">{err}</span>
      </div>
    );
  }
  if (!status) {
    return <div className="settings-row"><span className="hint">{t("settings.engine.loading")}</span></div>;
  }

  const metal = status.metal || {};
  const wired = status.wired || {};
  const mflux = status.mflux || {};
  const sdxl = status.sdxl || {};
  const qwen = status.qwen || {};
  const fibo2 = status.fibo2 || {};
  const moss = status.moss || {};
  const subprocesses = status.subprocesses || [];
  const storage = status.storage || {};

  const daemonCards = [
    { key: "qwen", title: t("settings.engine.qwenCard"), data: qwen, fallback: "Qwen" },
    { key: "fibo2", title: t("settings.engine.fiboCard"), data: fibo2, fallback: "FIBO 2.0" },
    { key: "moss", title: t("settings.engine.mossCard"), data: moss, fallback: "MOSS" },
  ];

  return (
    <div className="settings-row">
      <div className="engine-precision-banner">
        <div className="engine-precision-copy">
          <strong>{t("settings.engine.tuneComputePrecision")}</strong>
          <p className="hint">{t("settings.engine.tuneComputePrecisionTitle")}</p>
        </div>
        <div className="engine-precision-actions">
          <label
            className="precision-switch"
            title={t("settings.engine.tuneComputePrecisionTitle")}
          >
            <input
              type="checkbox"
              checked={draft.computePrecision === "float16"}
              disabled={precisionSaving}
              onChange={(e) => saveComputePrecision(e.target.checked ? "float16" : "auto")}
              aria-label={t("settings.engine.tuneComputePrecision")}
            />
            <span className={`precision-switch__opt${draft.computePrecision !== "float16" ? " is-active" : ""}`}>
              {t("settings.engine.computePrecisionAuto")}
            </span>
            <span className="precision-switch__track" aria-hidden="true">
              <span className="precision-switch__knob" />
            </span>
            <span className={`precision-switch__opt${draft.computePrecision === "float16" ? " is-active" : ""}`}>
              {t("settings.engine.computePrecisionFloat16")}
            </span>
          </label>
          {precisionSavedAt && <span className="engine-saved">{t("settings.engine.saved")}</span>}
        </div>
        <div
          style={{
            display: "flex",
            flexWrap: "wrap",
            alignItems: "center",
            justifyContent: "space-between",
            gap: "0.75rem 1.25rem",
            width: "100%",
            borderTop: "1px solid var(--border)",
            paddingTop: "0.75rem",
          }}
        >
          <div className="engine-precision-copy">
            <strong>{t("settings.engine.tuneSsdStream")}</strong>
            <p className="hint">{t("settings.engine.tuneSsdStreamTitle")}</p>
          </div>
          <div className="engine-precision-actions">
            <label
              className="precision-switch"
              title={t("settings.engine.tuneSsdStreamTitle")}
            >
              <input
                type="checkbox"
                checked={Boolean(draft.ssdStream)}
                disabled={ssdSaving}
                onChange={(e) => saveSsdStream(e.target.checked)}
                aria-label={t("settings.engine.tuneSsdStream")}
              />
              <span className={`precision-switch__opt${!draft.ssdStream ? " is-active" : ""}`}>
                {t("settings.engine.ssdStreamOff")}
              </span>
              <span className="precision-switch__track" aria-hidden="true">
                <span className="precision-switch__knob" />
              </span>
              <span className={`precision-switch__opt${draft.ssdStream ? " is-active" : ""}`}>
                {t("settings.engine.ssdStreamOn")}
              </span>
            </label>
            {ssdSavedAt && <span className="engine-saved">{t("settings.engine.saved")}</span>}
          </div>
        </div>
        <div
          style={{
            display: "flex",
            flexWrap: "wrap",
            alignItems: "center",
            justifyContent: "space-between",
            gap: "0.75rem 1.25rem",
            width: "100%",
            borderTop: "1px solid var(--border)",
            paddingTop: "0.75rem",
          }}
        >
          <div className="engine-precision-copy">
            <strong>{t("settings.engine.tuneLiteca")}</strong>
            <p className="hint">{t("settings.engine.tuneLitecaTitle")}</p>
          </div>
          <div className="engine-precision-actions">
            <label
              className="precision-switch"
              title={t("settings.engine.tuneLitecaTitle")}
            >
              <input
                type="checkbox"
                checked={Boolean(draft.litecaEnabled)}
                disabled={litecaSaving}
                onChange={(e) => saveLitecaEnabled(e.target.checked)}
                aria-label={t("settings.engine.tuneLiteca")}
              />
              <span className={`precision-switch__opt${!draft.litecaEnabled ? " is-active" : ""}`}>
                {t("settings.engine.litecaOff")}
              </span>
              <span className="precision-switch__track" aria-hidden="true">
                <span className="precision-switch__knob" />
              </span>
              <span className={`precision-switch__opt${draft.litecaEnabled ? " is-active" : ""}`}>
                {t("settings.engine.litecaOn")}
              </span>
            </label>
            {litecaSavedAt && <span className="engine-saved">{t("settings.engine.saved")}</span>}
          </div>
        </div>
        {draft.litecaEnabled && (
        <div
          style={{
            display: "flex",
            flexWrap: "wrap",
            alignItems: "center",
            justifyContent: "space-between",
            gap: "0.75rem 1.25rem",
            width: "100%",
            paddingTop: "0.75rem",
          }}
        >
          <div className="engine-precision-copy">
            <strong>{t("settings.engine.litecaTier")}</strong>
            <p className="hint">{t("settings.engine.litecaTierHint")}</p>
          </div>
          <div
            className="liteca-tier-segmented"
            role="radiogroup"
            aria-label={t("settings.engine.litecaTier")}
          >
            {[
              ["normal", t("settings.engine.litecaTierNormal")],
              ["moyen", t("settings.engine.litecaTierMoyen")],
              ["fort", t("settings.engine.litecaTierFort")],
            ].map(([value, label]) => (
              <button
                key={value}
                type="button"
                role="radio"
                aria-checked={draft.litecaTier === value}
                className={`liteca-tier-btn${draft.litecaTier === value ? " active" : ""}`}
                disabled={litecaTierSaving}
                onClick={() => saveLitecaTier(value)}
              >
                {label}
              </button>
            ))}
          </div>
        </div>
        )}
        <div
          style={{
            display: "flex",
            flexWrap: "wrap",
            alignItems: "center",
            justifyContent: "space-between",
            gap: "0.75rem 1.25rem",
            width: "100%",
            borderTop: "1px solid var(--border)",
            paddingTop: "0.75rem",
          }}
        >
          <div className="engine-precision-copy">
            <strong>{t("settings.engine.tuneFlux2SmallTe")}</strong>
            <p className="hint">{t("settings.engine.tuneFlux2SmallTeTitle")}</p>
            {metal.flux2_9b_small_te?.error && (
              <p className="error" style={{ marginTop: "0.25rem", fontSize: "0.78rem" }}>
                {metal.flux2_9b_small_te.error}
              </p>
            )}
          </div>
          <div className="engine-precision-actions">
            {metal.flux2_9b_small_te?.installed ? (
              <label
                className="precision-switch"
                title={t("settings.engine.tuneFlux2SmallTeTitle")}
              >
                <input
                  type="checkbox"
                  checked={Boolean(metal.flux2_9b_small_te?.enabled)}
                  disabled={smallTeSaving}
                  onChange={(e) => saveSmallTe(e.target.checked)}
                  aria-label={t("settings.engine.tuneFlux2SmallTe")}
                />
                <span className={`precision-switch__opt${!metal.flux2_9b_small_te?.enabled ? " is-active" : ""}`}>
                  {t("settings.engine.flux2SmallTeOff")}
                </span>
                <span className="precision-switch__track" aria-hidden="true">
                  <span className="precision-switch__knob" />
                </span>
                <span className={`precision-switch__opt${metal.flux2_9b_small_te?.enabled ? " is-active" : ""}`}>
                  {t("settings.engine.flux2SmallTeOn")}
                </span>
              </label>
            ) : (
              <button
                type="button"
                className="btn-mini"
                disabled={smallTeSaving || Boolean(metal.flux2_9b_small_te?.downloading)}
                onClick={triggerSmallTeDownload}
              >
                {metal.flux2_9b_small_te?.downloading
                  ? t("settings.engine.flux2SmallTeDownloading")
                  : t("settings.engine.flux2SmallTeDownload")}
              </button>
            )}
            {smallTeSavedAt && <span className="engine-saved">{t("settings.engine.saved")}</span>}
          </div>
        </div>
      </div>
      <div className="engine-grid">
        <div className="engine-card">
          <header>
            <strong>{t("settings.engine.metalCard")}</strong>
          </header>
          <div className="engine-chips">
            {metal.name && gauge(t("settings.engine.gaugeGpu"), metal.name)}
            {gauge(t("settings.engine.gaugeMemory"), metal.memory_size ? formatBytes(metal.memory_size) : "—")}
            {metal.recommended_max_working_set_size
              ? gauge(t("settings.engine.gaugeMaxWorkingSet"), formatBytes(metal.recommended_max_working_set_size))
              : null}
          </div>
          <div className="engine-chips">
            {gauge(t("settings.engine.gaugePeakMemory"), metal.last_run_peak_memory != null ? formatBytes(metal.last_run_peak_memory) : "—", t("settings.engine.peakMemoryTitle"))}
            {gauge(t("settings.engine.gaugeCache"), metal.cache_memory != null ? formatBytes(metal.cache_memory) : "—", t("settings.engine.cacheTitle"))}
          </div>
          <div className="engine-chips">
            {gauge(t("settings.engine.gaugeWiredLimit"), wired.generic_budget_bytes ? formatBytes(wired.generic_budget_bytes) : t("settings.engine.unbounded"), `MLX_WIRED_LIMIT_GB=${wired.generic_limit_gb || 0}`)}
            {gauge(t("settings.engine.gaugeKreaWired"), wired.krea_budget_bytes ? formatBytes(wired.krea_budget_bytes) : t("settings.engine.unbounded"), `MLX_KREA_WIRED_LIMIT_GB=${wired.krea_limit_gb || 0}`)}
          </div>
        </div>

        <div className="engine-card">
          <header>
            <strong>{t("settings.engine.mfluxCard")}</strong>
            <span className={`engine-dot ${mflux.resident ? "on" : "off"}`} />
          </header>
          <p className="engine-resident">
            {mflux.resident
              ? <>
                  <strong>{mflux.model || t("settings.engine.modelFallback")}</strong>{" "}
                  {t("settings.engine.residentInMemory")}
                  {mflux.watchdog_armed && mflux.seconds_until_release != null && (
                    <span className="engine-watchdog">
                      {t("settings.engine.autoReleaseIn", { time: fmtSeconds(mflux.seconds_until_release, t) })}
                    </span>
                  )}
                </>
              : t("settings.engine.noPipelineResident")}
          </p>
          <div className="engine-chips">
            {gauge(t("settings.engine.gaugeIdlePolicy"), `${mflux.idle_kill_s ?? 300}s`)}
            {gauge(t("settings.engine.gaugePromptCache"), String(mflux.prompt_cache_size ?? 0))}
            {gauge(t("settings.engine.gaugeWatchdog"), mflux.watchdog_armed ? t("settings.engine.armed") : t("settings.engine.cold"))}
          </div>
        </div>

        <div className="engine-card">
          <header>
            <strong>{t("settings.engine.sdxlCard")}</strong>
            <span className={`engine-dot ${sdxl.resident ? "on" : "off"}`} />
          </header>
          <p className="engine-resident">
            {sdxl.resident
              ? <>
                  <strong>{sdxl.model || t("settings.engine.engineFallback")}</strong>{" "}
                  {t("settings.engine.alive")}
                  {sdxl.watchdog_armed && sdxl.seconds_until_release != null && (
                    <span className="engine-watchdog">
                      {t("settings.engine.autoReleaseIn", { time: fmtSeconds(sdxl.seconds_until_release, t) })}
                    </span>
                  )}
                </>
              : t("settings.engine.daemonNotRunning")}
          </p>
          <div className="engine-chips">
            {gauge(t("settings.engine.gaugeIdlePolicy"), `${sdxl.idle_kill_s ?? 300}s`)}
            {gauge(t("settings.engine.gaugeWatchdog"), sdxl.watchdog_armed ? t("settings.engine.armed") : t("settings.engine.cold"))}
          </div>
          {sdxl.stderr_tail && (
            <>
              <button
                type="button"
                className="btn-mini"
                onClick={() => setShowStderr((v) => !v)}
              >
                {showStderr ? t("settings.engine.hideDaemonLog") : t("settings.engine.showDaemonLog")}
              </button>
              {showStderr && <pre className="engine-stderr">{sdxl.stderr_tail}</pre>}
            </>
          )}
        </div>

        {daemonCards.map(({ key, title, data, fallback }) => (
          <div className="engine-card" key={key}>
            <header>
              <strong>{title}</strong>
              <span className={`engine-dot ${data.resident ? "on" : "off"}`} />
            </header>
            <p className="engine-resident">
              {data.resident
                ? <>
                    <strong>{data.model || fallback}</strong>{" "}
                    {t("settings.engine.alive")}
                    {data.watchdog_armed && data.seconds_until_release != null && (
                      <span className="engine-watchdog">
                        {t("settings.engine.autoReleaseIn", { time: fmtSeconds(data.seconds_until_release, t) })}
                      </span>
                    )}
                  </>
                : t("settings.engine.daemonNotRunning")}
            </p>
            <div className="engine-chips">
              {gauge(t("settings.engine.gaugeIdlePolicy"), `${data.idle_kill_s ?? 300}s`)}
              {gauge(t("settings.engine.gaugeWatchdog"), data.watchdog_armed ? t("settings.engine.armed") : t("settings.engine.cold"))}
              {data.resident && data.pid ? gauge("PID", String(data.pid)) : null}
            </div>
          </div>
        ))}

        {subprocesses.length > 0 && (
          <div className="engine-card">
            <header>
              <strong>{t("settings.engine.subprocessesCard")}</strong>
              <span className={`engine-dot ${subprocesses.some((sp) => sp.running) ? "on" : "off"}`} />
            </header>
            <p className="engine-resident">{t("settings.engine.subprocessesNote")}</p>
            <div className="engine-chips">
              {subprocesses.map((sp) => (
                <span className="engine-chip" key={sp.id}>
                  <em>{sp.label}</em>{" "}
                  {sp.running ? t("settings.engine.alive") : t("settings.engine.perJobPolicy")}
                </span>
              ))}
            </div>
          </div>
        )}

        <div className="engine-card">
          <header>
            <strong>{t("settings.engine.tuningCard")}</strong>
          </header>
          <p className="engine-tune-note">{t("settings.engine.tuningNote")}</p>
          <form className="engine-tune-grid" onSubmit={saveConfig}>
            <div className="engine-tune-cell">
              <TuneInput
                label={t("settings.engine.tuneWired")}
                unit="GB"
                value={draft.wiredGb}
                onChange={(v) => { setDraft((d) => ({ ...d, wiredGb: v })); setDirty(true); }}
                step="0.5"
                placeholder={String(wired.generic_derived_gb ?? "")}
                title={t("settings.engine.tuneWiredTitle")}
              />
              {draft.wiredGb === "" && (
                <span className="engine-tune-auto">
                  {t("settings.engine.autoDerived", { gb: wired.generic_derived_gb ?? 0 })}
                </span>
              )}
            </div>
            <div className="engine-tune-cell">
              <TuneInput
                label={t("settings.engine.tuneKrea")}
                unit="GB"
                value={draft.kreaGb}
                onChange={(v) => { setDraft((d) => ({ ...d, kreaGb: v })); setDirty(true); }}
                step="0.5"
                placeholder={String(wired.krea_derived_gb ?? "")}
                title={t("settings.engine.tuneKreaTitle")}
              />
              {draft.kreaGb === "" && (
                <span className="engine-tune-auto">
                  {t("settings.engine.autoDerived", { gb: wired.krea_derived_gb ?? 0 })}
                </span>
              )}
            </div>
            <TuneInput
              label={t("settings.engine.tuneMfluxIdle")}
              unit="s"
              value={draft.mfluxIdle}
              onChange={(v) => { setDraft((d) => ({ ...d, mfluxIdle: v })); setDirty(true); }}
              step="5"
              max={86400}
              title={t("settings.engine.tuneMfluxIdleTitle")}
            />
            <TuneInput
              label={t("settings.engine.tuneSdxlIdle")}
              unit="s"
              value={draft.sdxlIdle}
              onChange={(v) => { setDraft((d) => ({ ...d, sdxlIdle: v })); setDirty(true); }}
              step="5"
              max={86400}
              title={t("settings.engine.tuneSdxlIdleTitle")}
            />
            <TuneInput
              label={t("settings.engine.tuneQwenIdle")}
              unit="s"
              value={draft.qwenIdle}
              onChange={(v) => { setDraft((d) => ({ ...d, qwenIdle: v })); setDirty(true); }}
              step="5"
              max={86400}
              title={t("settings.engine.tuneQwenIdleTitle")}
            />
            <TuneInput
              label={t("settings.engine.tuneFiboIdle")}
              unit="s"
              value={draft.fiboIdle}
              onChange={(v) => { setDraft((d) => ({ ...d, fiboIdle: v })); setDirty(true); }}
              step="5"
              max={86400}
              title={t("settings.engine.tuneFiboIdleTitle")}
            />
            <TuneInput
              label={t("settings.engine.tuneMossIdle")}
              unit="s"
              value={draft.mossIdle}
              onChange={(v) => { setDraft((d) => ({ ...d, mossIdle: v })); setDirty(true); }}
              step="5"
              max={86400}
              title={t("settings.engine.tuneMossIdleTitle")}
            />
            <label className="engine-tune" title={t("settings.engine.tuneCacheModeTitle")}>
              <span>{t("settings.engine.tuneCacheMode")}</span>
              <div className="engine-tune-input">
                <select
                  value={draft.cacheMode}
                  onChange={(e) => { setDraft((d) => ({ ...d, cacheMode: e.target.value })); setDirty(true); }}
                >
                  <option value="balanced">{t("settings.engine.cacheModeBalanced")}</option>
                  <option value="fast">{t("settings.engine.cacheModeFast")}</option>
                </select>
              </div>
            </label>
            <div className="engine-tune-actions">
              <button type="submit" className="btn-mini" disabled={saving || !dirty}>
                {saving ? t("settings.engine.saving") : t("settings.engine.save")}
              </button>
              {savedAt && <span className="engine-saved">{t("settings.engine.saved")}</span>}
              <span className="hint">{t("settings.engine.zeroHint")}</span>
            </div>
          </form>
        </div>

        <div className="engine-card">
          <header>
            <strong>{t("settings.engine.storageCard")}</strong>
          </header>
          <div className="engine-chips">
            {gauge(t("settings.engine.gaugeGenerated"), t("settings.engine.imagesCount", { count: storage.image_count ?? 0 }))}
            {gauge(t("settings.engine.gaugeSize"), storage.image_bytes != null ? formatBytes(storage.image_bytes) : "—")}
            {gauge(t("settings.engine.gaugeTaef"), (status.taef || []).length ? status.taef.join(", ") : t("settings.engine.noneLoaded"))}
          </div>
          <div className="engine-chips">
            {gauge(t("settings.engine.gaugeSettingsFile"), storage.settings_exists ? t("settings.engine.present") : t("settings.engine.absent"), storage.settings_file)}
          </div>
        </div>
      </div>
    </div>
  );
}