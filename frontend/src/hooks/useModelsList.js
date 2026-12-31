import { useCallback, useEffect, useRef, useState } from "react";
import { api } from "../api";
import { syncInstalledModelDownloads } from "./useModelDownloads";

/**
 * The installed-model list, shared by every consumer.
 *
 * This existed as a copy-pasted fetch in ParametersTab, and moving the Models section out
 * to its own tab would have produced a second identical copy in ModelsTab -- two sources of
 * truth for the same inventory, which is exactly the kind of drift that shows up later as
 * "the Models tab says a model is missing but Generate can use it".
 *
 * Returns the raw `/api/models` array rather than the normalised shape from
 * `useModelConfig`, because DefaultsSection indexes it directly and changing that contract
 * is a separate piece of work.
 */
export function useModelsList(active = false) {
  const [models, setModels] = useState([]);
  const [loading, setLoading] = useState(true);
  const requestId = useRef(0);

  const refresh = useCallback(async () => {
    const id = ++requestId.current;
    try {
      const list = await api("/api/models");
      if (id === requestId.current) {
        if (Array.isArray(list)) syncInstalledModelDownloads(list);
        setModels(Array.isArray(list) ? list : []);
      }
    } catch {
      // Leave the previous list in place: a failed poll should not blank a populated table.
    } finally {
      if (id === requestId.current) setLoading(false);
    }
  }, []);

  useEffect(() => {
    refresh();
  }, [refresh]);

  useEffect(() => {
    const onModelsChanged = () => { refresh(); };
    window.addEventListener("mlx:models-changed", onModelsChanged);
    return () => window.removeEventListener("mlx:models-changed", onModelsChanged);
  }, [refresh]);

  useEffect(() => {
    if (!active) return undefined;
    const refreshVisible = () => {
      if (!document.hidden) refresh();
    };
    const interval = window.setInterval(refreshVisible, 10000);
    refreshVisible();
    window.addEventListener("focus", refreshVisible);
    document.addEventListener("visibilitychange", refreshVisible);
    return () => {
      window.clearInterval(interval);
      window.removeEventListener("focus", refreshVisible);
      document.removeEventListener("visibilitychange", refreshVisible);
    };
  }, [active, refresh]);

  return { models, loading, refresh };
}