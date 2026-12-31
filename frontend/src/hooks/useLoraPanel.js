import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { api } from "../api";
import { findLoraEntry } from "../utils/loraUtils";
import { useI18n } from "../i18n/I18nContext";

export function useLoraPanel({ onError, onRecovered }) {
  // A hook is used inside a hook, so the translator comes from the provider rather
  // than the module-level fallback, which would ignore a live language change.
  const { t } = useI18n();
  const [loras, setLoras] = useState([]);
  const [loraRegistry, setLoraRegistry] = useState([]);
  const [newLora, setNewLora] = useState({ name: "", path: "" });
  const [savingLora, setSavingLora] = useState(false);
  const [uploadProgress, setUploadProgress] = useState(null);
  const registryRequestRef = useRef(0);
  const onErrorRef = useRef(onError);
  const onRecoveredRef = useRef(onRecovered);
  const lastErrorRef = useRef(null);

  useEffect(() => {
    onErrorRef.current = onError;
  }, [onError]);

  useEffect(() => {
    onRecoveredRef.current = onRecovered;
  }, [onRecovered]);

  const refreshLoraRegistry = useCallback(async () => {
    const requestId = ++registryRequestRef.current;
    try {
      const list = await api("/api/loras");
      if (requestId !== registryRequestRef.current) return null;
      const normalized = Array.isArray(list) ? list : [];
      setLoraRegistry(normalized);
      if (lastErrorRef.current) {
        const recovered = lastErrorRef.current;
        lastErrorRef.current = null;
        onRecoveredRef.current?.(recovered);
      }
      return normalized;
    } catch (err) {
      if (requestId === registryRequestRef.current && err?.status !== 401) {
        const message = err.message || String(err);
        lastErrorRef.current = message;
        onErrorRef.current?.(message);
      }
      return null;
    }
  }, []);

  useEffect(() => {
    let cancelled = false;
    let timer = null;
    let retries = 0;
    const load = async () => {
      const list = await refreshLoraRegistry();
      if (cancelled || list !== null || retries >= 2) return;
      retries += 1;
      timer = setTimeout(load, 1000);
    };
    load();
    return () => {
      cancelled = true;
      if (timer) clearTimeout(timer);
      registryRequestRef.current += 1;
    };
  }, [refreshLoraRegistry]);

  // Someone else registered a LoRA -- the Models > Import flow does. Every tab in this
  // app stays mounted, so this hook mounted once and would otherwise never look again:
  // the import lands in loras.json, the Generate tab's list stays stale, and the only
  // thing that fixes it is a restart. The listener is removed on unmount, or the closure
  // and its state setters outlive the component.
  useEffect(() => {
    const onLorasChanged = () => { refreshLoraRegistry(); };
    window.addEventListener("mlx:loras-changed", onLorasChanged);
    return () => window.removeEventListener("mlx:loras-changed", onLorasChanged);
  }, [refreshLoraRegistry]);

  const activeTriggerWords = useMemo(() => {
    const words = new Set();
    for (const lora of loras) {
      const entry = findLoraEntry(lora, loraRegistry);
      if (entry?.triggers) {
        for (const trigger of entry.triggers) {
          if (typeof trigger === "string" && trigger.trim()) words.add(trigger.trim());
        }
      }
    }
    return Array.from(words);
  }, [loras, loraRegistry]);

  async function uploadLoraFile(file) {
    if (!file) return;
    setSavingLora(true);
    setUploadProgress(t("generate.lora.uploading"));
    try {
      const form = new FormData();
      form.append("file", file);
      const name = newLora.name.trim() || file.name.replace(/\.safetensors$/, "");
      const upload = (replace = false) => api(
        `/api/loras/upload?name=${encodeURIComponent(name)}&replace=${replace}`,
        { method: "POST", body: form },
      );
      let entry;
      try {
        entry = await upload();
      } catch (err) {
        if (
          err?.detail?.code !== "lora_replace_required"
          || !window.confirm(t("generate.lora.replaceConfirm", { name }))
        ) throw err;
        entry = await upload(true);
      }
      setLoraRegistry((previous) => [
        ...previous.filter((item) => item.name !== entry.name && item.path !== entry.path),
        entry,
      ]);
      await refreshLoraRegistry();
      setNewLora({ name: "", path: "" });
      setUploadProgress(t("generate.lora.registered", { name: entry.name }));
    } catch (err) {
      onErrorRef.current?.(`LoRA upload failed: ${err.message || err}`);
      setUploadProgress(null);
    } finally {
      setSavingLora(false);
    }
  }

  async function saveNewLora() {
    if (!newLora.name.trim() || !newLora.path.trim()) return;
    setSavingLora(true);
    try {
      const entry = await api("/api/loras", {
        method: "POST",
        body: JSON.stringify({
          name: newLora.name.trim(),
          path: newLora.path.trim(),
        }),
      });
      setLoraRegistry((previous) => [
        ...previous.filter((item) => item.name !== entry.name && item.path !== entry.path),
        entry,
      ]);
      await refreshLoraRegistry();
      setNewLora({ name: "", path: "" });
    } catch (err) {
      onErrorRef.current?.(err.message || String(err));
    } finally {
      setSavingLora(false);
    }
  }

  return {
    loras,
    setLoras,
    loraRegistry,
    setLoraRegistry,
    refreshLoraRegistry,
    newLora,
    setNewLora,
    savingLora,
    uploadProgress,
    activeTriggerWords,
    uploadLoraFile,
    saveNewLora,
  };
}
