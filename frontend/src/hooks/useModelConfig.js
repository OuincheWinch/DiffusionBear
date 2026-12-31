import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { api } from "../api";
import { syncInstalledModelDownloads } from "./useModelDownloads";

const EMPTY_MODEL_INFO = {
  id: "",
  label: "Loading models…",
  default_steps: 4,
  default_guidance: 1,
  supports_guidance: false,
  supports_negative: false,
  supports_loras: false,
  supports_ref: false,
  supports_multi_reference: false,
  max_reference_images: 1,
  raw_max_reference_images: 1,
  supports_fast_vae: false,
  supports_transparent: false,
  lora_format: "",
  samplers: [],
  presets: [],
};

function firstDefined(...values) {
  return values.find((value) => value !== undefined && value !== null);
}

function normalizeModel(raw) {
  const capabilities = {
    ...(raw.capabilities || {}),
    ...(raw.effective_capabilities || {}),
  };
  const supportsLoras = Boolean(firstDefined(
    capabilities.supports_loras,
    raw.supports_loras,
    Boolean(raw.lora_format),
  ));
  const supportsMultiReference = Boolean(firstDefined(
    capabilities.supports_multi_reference,
    raw.supports_multi_reference,
    false,
  ));
  const supportsReference = Boolean(firstDefined(
    capabilities.supports_ref,
    raw.supports_ref,
    supportsMultiReference,
  ));
  const maxReferenceImages = Math.max(
    1,
    Number(firstDefined(
      capabilities.max_reference_images,
      raw.max_reference_images,
      1,
    )) || 1,
  );
  const rawMaxReferenceImages = Math.max(
    maxReferenceImages,
    Number(firstDefined(
      capabilities.raw_max_reference_images,
      raw.raw_max_reference_images,
      maxReferenceImages,
    )) || maxReferenceImages,
  );
  const supportsTransparent = Boolean(firstDefined(
    capabilities.supports_transparent,
    raw.supports_transparent,
    false,
  ));
  const presets = Array.isArray(firstDefined(capabilities.presets, raw.presets)) ? firstDefined(capabilities.presets, raw.presets) : [];

  return {
    ...raw,
    ...capabilities,
    supports_loras: supportsLoras,
    supports_multi_reference: supportsMultiReference,
    supports_ref: supportsReference,
    max_reference_images: maxReferenceImages,
    raw_max_reference_images: rawMaxReferenceImages,
    supports_transparent: supportsTransparent,
    presets,
    samplers: Array.isArray(firstDefined(capabilities.samplers, raw.samplers)) ? firstDefined(capabilities.samplers, raw.samplers) : [],
  };
}

export function useModelConfig({ onModelChange }) {
  const [models, setModels] = useState([]);
  const [model, setModel] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);
  const modelRef = useRef(null);
  const onModelChangeRef = useRef(onModelChange);

  useEffect(() => {
    modelRef.current = model;
  }, [model]);

  useEffect(() => {
    onModelChangeRef.current = onModelChange;
  }, [onModelChange]);

  const loadModels = useCallback(async () => {
    setLoading(true);
    try {
      const response = await api("/api/models");
      const list = Array.isArray(response) ? response : response?.models || response?.items || [];
      const normalized = list.filter(Boolean).map(normalizeModel);
      syncInstalledModelDownloads(normalized);
      const responseDefault = Array.isArray(response) ? null : response?.default_model || response?.default_model_id;
      setModels(normalized);
      setError(null);

      let selected = null;
      setModel((previous) => {
        if (previous && normalized.some((item) => item.id === previous && !item.is_utility)) {
          selected = normalized.find((item) => item.id === previous);
          return previous;
        }
        selected = normalized.find((item) => item.id === responseDefault && !item.is_utility)
          || normalized.find((item) => !item.is_utility)
          || normalized.find((item) => item.default || item.is_default)
          || normalized.find((item) => item.installed !== false)
          || normalized[0]
          || null;
        return selected?.id || null;
      });
      modelRef.current = selected?.id || null;
      if (selected?.label) onModelChangeRef.current?.(selected.label, selected.installed !== false);
      return normalized;
    } catch (err) {
      setError(err);
      return [];
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    loadModels();
  }, [loadModels]);

  // Someone else registered a custom model -- the Models > Onboard flow does.
  // Every tab in this app stays mounted, so this hook mounted once and would
  // otherwise never look again: the entry lands in the registry, the Generate
  // picker's list stays stale, and only a restart fixes it. The listener is
  // removed on unmount, or the closure and its state setters outlive the
  // component. Mirrors the mlx:loras-changed subscription in useLoraPanel.
  useEffect(() => {
    const onModelsChanged = () => { loadModels(); };
    window.addEventListener("mlx:models-changed", onModelsChanged);
    return () => window.removeEventListener("mlx:models-changed", onModelsChanged);
  }, [loadModels]);

  const modelInfo = useMemo(
    () => models.find((item) => item.id === model) || EMPTY_MODEL_INFO,
    [model, models],
  );

  return {
    models,
    model,
    setModel,
    modelInfo,
    loading,
    error,
    refreshModels: loadModels,
  };
}
