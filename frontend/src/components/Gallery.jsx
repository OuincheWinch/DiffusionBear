import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { createPortal } from "react-dom";
import { api, downloadImage, imageUrl, svgUrl, hasRuntimeApiToken, downloadSvgDocument, openSvgDocument } from "../api";
import { licenceSummaryFor } from "../data/licences.js";
import {
  bindFullImageDrag,
  copyFullImageToClipboard,
  revealImageInFinder,
  exportImageNatively,
  exportImagesNatively,
  nativeDragSuppression,
} from "../utils/dragDrop";
import { copyText } from "../clipboard";
import { formatModelDisplayName } from "../utils/modelLinks";
import ImageActions from "./ImageActions";
import LayerAssets from "./LayerAssets";
import LazyGalleryImage from "./LazyGalleryImage";
import FillBrush from "./FillBrush";
import RemoveBgDialog from "./RemoveBgDialog";
import RemoveBgProgress from "./RemoveBgProgress";
import VectorizeProgress from "./VectorizeProgress";
import { notifyRmbgFinished, notifyRmbgStarted } from "../hooks/useRmbgStatus";
import { notifyVectorizeFinished, notifyVectorizeStarted, useVectorizeStatus } from "../hooks/useVectorizeStatus";
import GalleryInputs, { resolveMaskAssetUrl } from "./GalleryInputs";
import GallerySelectionMenu from "./GallerySelectionMenu";
import GallerySpatialBoxOverlay from "./GallerySpatialBoxOverlay";
import LicenceAcceptDialog from "./LicenceAcceptDialog";
import { hasGalleryBoxes } from "../utils/galleryBoxes";
import { useGalleryGrid } from "../hooks/useGalleryGrid";
import { clampPage, shouldNavigatePage } from "../utils/galleryPage";
import { hasReferenceInput } from "../utils/galleryFilters";
import { selectOnly, selectRange, toggleSelection } from "../utils/gallerySelection";
import { useI18n } from "../i18n/I18nContext";

const PRIVACY_BLUR_STORAGE_KEY = "diffusionbear.galleryPrivacyBlur";

function readPrivacyBlurPreference() {
  try {
    return globalThis.localStorage?.getItem(PRIVACY_BLUR_STORAGE_KEY) === "1";
  } catch {
    return false;
  }
}

export default function Gallery({ refreshKey, onReuse, onSetReference, maxReferenceImages = 1, activeTab = "browser", newImage = null, onImageDeleted, onOpenModels }) {
  const { t } = useI18n();
  const [items, setItems] = useState([]);
  const [total, setTotal] = useState(0);
  const [loaded, setLoaded] = useState(false);
  const [query, setQuery] = useState("");
  const [tags, setTags] = useState("");
  const [sort, setSort] = useState("newest");
  const [model, setModel] = useState("");
  const [models, setModels] = useState([]);
  const [lora, setLora] = useState("");
  const [loraStats, setLoraStats] = useState({ total: 0, with_lora: 0, without_lora: 0, loras: [] });
  const [favoriteOnly, setFavoriteOnly] = useState(false);
  const [referenceOnly, setReferenceOnly] = useState(false);
  const [revealedBlurredIds, setRevealedBlurredIds] = useState(() => new Set());
  const [privacyBlur, setPrivacyBlur] = useState(readPrivacyBlurPreference);
  const [page, setPage] = useState(1);
  const [pageDraft, setPageDraft] = useState("1");
  const [selected, setSelected] = useState(null);
  const [selectedIds, setSelectedIds] = useState(() => new Set());
  const [selectionAnchorId, setSelectionAnchorId] = useState(null);
  const [selectionMenu, setSelectionMenu] = useState(null);
  const [galleryError, setGalleryError] = useState(null);
  // Set when the last gallery error was a structured "model not installed"
  // (e.detail.code === "model_not_installed"): the banner then offers a
  // download CTA instead of a bare text error. Holds the model_id to fetch.
  const [galleryErrorCta, setGalleryErrorCta] = useState(null);
  const [ctaBusy, setCtaBusy] = useState(false);
  const [utilityLicenseOpen, setUtilityLicenseOpen] = useState(false);
  const pendingDeleteConfirmationsRef = useRef(new Set());
  const [boxesPreviewId, setBoxesPreviewId] = useState(null);
  const [maskPreviewId, setMaskPreviewId] = useState(null);
  const { galleryRef, gridRef, columns, pageSize } = useGalleryGrid(activeTab === "browser");
  const showSpatialBoxes = Boolean(selected?.id && boxesPreviewId === selected.id);
  const maskOverlayUrl = resolveMaskAssetUrl(selected);
  const showMaskOverlay = Boolean(selected?.id && maskOverlayUrl && maskPreviewId === selected.id);
  const selectedContentBlurred = Boolean(
    selected?.id && (selected.blurred || privacyBlur) && !revealedBlurredIds.has(selected.id)
  );

  const abortRef = useRef(null);
  const selectedIdsRef = useRef(selectedIds);
  const itemByIdRef = useRef(new Map());

  // Typing in the search boxes used to re-run the full gallery query per
  // keystroke, and each run copies + filters + sorts the whole index server-side
  // (~1469 entries) for a result that is thrown away a few ms later. The inputs
  // stay instant; only the request is debounced.
  const [debouncedQuery, setDebouncedQuery] = useState(query);
  const [debouncedTags, setDebouncedTags] = useState(tags);
  useEffect(() => {
    const timer = setTimeout(() => {
      setDebouncedQuery(query);
      setDebouncedTags(tags);
    }, 200);
    return () => clearTimeout(timer);
  }, [query, tags]);

  useEffect(() => {
    try {
      if (privacyBlur) {
        globalThis.localStorage?.setItem(PRIVACY_BLUR_STORAGE_KEY, "1");
      } else {
        globalThis.localStorage?.removeItem(PRIVACY_BLUR_STORAGE_KEY);
      }
    } catch {
      // Privacy still works for the session when storage is unavailable.
    }
  }, [privacyBlur]);

  useEffect(() => {
    api("/api/models").then(setModels).catch(() => {});
  }, []);

  // When a newly generated image arrives, prepend it immediately to items and reset to page 1
  useEffect(() => {
    if (!newImage || !newImage.id) return;
    if (itemByIdRef.current.has(newImage.id)) return;
    if (favoriteOnly && !newImage.favorite) return;
    if (referenceOnly && !hasReferenceInput(newImage)) return;
    setItems((prev) => {
      if (prev.some((it) => it.id === newImage.id)) return prev;
      return [newImage, ...prev];
    });
    setTotal((t) => t + 1);
    setPage(1);
  }, [newImage, favoriteOnly, referenceOnly]);

  useEffect(() => {
    if (activeTab !== "browser") return;
    let alive = true;
    api(`/api/gallery/loras${model ? `?model=${encodeURIComponent(model)}` : ""}`)
      .then((stats) => {
        if (alive && stats) setLoraStats(stats);
      })
      .catch(() => {});
    return () => {
      alive = false;
    };
  }, [model, refreshKey, activeTab]);

  const labelFor = (repo) =>
    models.find((m) => m.repo === repo)?.label ??
    (repo?.includes("z-image") ? "Z-Image Turbo" : formatModelDisplayName(repo) || "FLUX.2-klein 4B");

  const lastLoadedPageRef = useRef(null);
  const loadRequestIdRef = useRef(0);

  const fetchPage = useCallback(
    async (targetPage, signal) => {
      const params = new URLSearchParams({
        query: debouncedQuery.trim(),
        tags: debouncedTags,
        sort,
        page: targetPage,
        limit: pageSize,
        model,
        lora,
        ...(favoriteOnly ? { favorite: "true" } : {}),
        ...(referenceOnly ? { reference: "true" } : {}),
      });
      return api(`/api/gallery?${params}`, { signal });
    },
    [debouncedQuery, debouncedTags, sort, pageSize, model, lora, favoriteOnly, referenceOnly]
  );

  const toggleFavorite = useCallback(async (imageId, newStatus) => {
    setItems((prev) =>
      prev.map((it) => (it.id === imageId ? { ...it, favorite: newStatus } : it))
    );
    setSelected((sel) => (sel?.id === imageId ? { ...sel, favorite: newStatus } : sel));
    try {
      await api(`/api/images/${imageId}/flags`, {
        method: "POST",
        body: JSON.stringify({ favorite: newStatus }),
      });
    } catch (err) {
      console.warn("[Gallery] Failed to update favorite flag:", err);
      setItems((prev) =>
        prev.map((it) => (it.id === imageId ? { ...it, favorite: !newStatus } : it))
      );
      setSelected((sel) => (sel?.id === imageId ? { ...sel, favorite: !newStatus } : sel));
    }
  }, []);

  const toggleBlur = useCallback(async (imageId, newStatus) => {
    if (newStatus) {
      setRevealedBlurredIds((prev) => {
        const next = new Set(prev);
        next.delete(imageId);
        return next;
      });
    }
    setItems((prev) =>
      prev.map((it) => (it.id === imageId ? { ...it, blurred: newStatus } : it))
    );
    setSelected((sel) => (sel?.id === imageId ? { ...sel, blurred: newStatus } : sel));
    try {
      await api(`/api/images/${imageId}/flags`, {
        method: "POST",
        body: JSON.stringify({ blurred: newStatus }),
      });
    } catch (err) {
      console.warn("[Gallery] Failed to update blur flag:", err);
      setItems((prev) =>
        prev.map((it) => (it.id === imageId ? { ...it, blurred: !newStatus } : it))
      );
      setSelected((sel) => (sel?.id === imageId ? { ...sel, blurred: !newStatus } : sel));
    }
  }, []);

  const load = useCallback(async (force = false) => {
    if (!force && lastLoadedPageRef.current === page) return;
    lastLoadedPageRef.current = page;
    const requestId = ++loadRequestIdRef.current;
    if (debouncedQuery.length > 200) {
      setGalleryError(t("gallery.searchTooLong"));
      setItems([]);
      setTotal(0);
      setSelected(null);
      setLoaded(true);
      return;
    }
    setGalleryError(null);
    const controller = new AbortController();
    abortRef.current?.abort();
    abortRef.current = controller;
    try {
      const data = await fetchPage(page, controller.signal);
      if (requestId !== loadRequestIdRef.current) return;
      setItems(data.items || []);
      setTotal(data.total || 0);
      setLoaded(true);
    } catch (e) {
      if (e.name !== "AbortError" && requestId === loadRequestIdRef.current) {
        setGalleryError(e.message || t("gallery.searchFailed"));
        setItems([]);
        setTotal(0);
        setSelected(null);
        setLoaded(true);
      }
    }
  }, [debouncedQuery, fetchPage, page, t]);

  // Load immediately on tab switch, refreshKey or filter changes
  useEffect(() => {
    if (activeTab !== "browser") return;
    lastLoadedPageRef.current = null;
    load();
    return () => {
      abortRef.current?.abort();
    };
  }, [load, refreshKey, activeTab]);

  useEffect(() => {
    selectedIdsRef.current = selectedIds;
  }, [selectedIds]);

  useEffect(() => {
    itemByIdRef.current = new Map(items.map((item) => [item.id, item]));
  }, [items]);

  useEffect(() => {
    setSelectedIds(new Set());
    setSelectionAnchorId(null);
    setSelectionMenu(null);
  }, [page, debouncedQuery, debouncedTags, sort, model, lora, favoriteOnly, referenceOnly]);

  // Recalculate gallery immediately when an image is deleted anywhere in the app
  useEffect(() => {
    const handleImageDeleted = (e) => {
      const deletedId = e?.detail?.id;
      if (!deletedId) return;
      // deleteImage already decremented and refetched; reacting to our own
      // broadcast would decrement twice and repaint through a stale page.
      if (e.detail?.source === "gallery") return;
      setItems((prev) => prev.filter((it) => it.id !== deletedId));
      setSelectedIds((prev) => {
        if (!prev.has(deletedId)) return prev;
        const next = new Set(prev);
        next.delete(deletedId);
        return next;
      });
      setSelectionAnchorId((prev) => (prev === deletedId ? null : prev));
      setSelectionMenu(null);
      setTotal((t) => Math.max(0, t - 1));
      lastLoadedPageRef.current = null;
      if (activeTab === "browser") {
        load(true);
      }
    };
    window.addEventListener("mlx:image-deleted", handleImageDeleted);
    return () => window.removeEventListener("mlx:image-deleted", handleImageDeleted);
  }, [activeTab, load]);

  // True only inside the native shell. In a browser the bridge is absent and the
  // <a download> fallback is the correct thing to render.
  const hasNativeBridge = () =>
    typeof window !== "undefined" && Boolean(window.webkit?.messageHandlers?.native);

  // Hand the shell the on-screen rect of every image, so a drag can start natively
  // without a JavaScript round-trip at press time.
  //
  // The dependency is a SIGNATURE OF THE IDS, not items.length. That distinction was the
  // bug reported as "I grab one image and get a different one": a new generation refreshes
  // the gallery with the same page size, so the length is unchanged, the effect never
  // re-ran, and the shell kept the previous ids at the previous positions -- which is the
  // state after every generation. `selected?.id` is included because the detail view's
  // image sits above the cells and must win the hit test.
  // Report which image is under the cursor, as the cursor moves.
  //
  // This is what the shell uses to resolve a drag, in preference to the rect index it
  // used before. The index drifted from the live layout and produced the reported
  // "grab N, drop N+4" -- exactly one grid row -- and then, once the grid went to six
  // columns, cells that resolved to nothing at all. Any cache of geometry has to be
  // invalidated by every possible relayout and that list is unbounded.
  //
  // The page hit-tests instead, because WebKit exposes no way for the shell to convert a
  // mouse point into page coordinates. A pointermove always precedes the mouseDown that
  // starts a drag, so the answer is current by construction.
  //
  // Throttled with a timer rather than requestAnimationFrame: rAF stops entirely when the
  // window is occluded, and a cursor position that has silently stopped updating resolves
  // to whatever was last seen -- the very bug this removes.
  useEffect(() => {
    if (activeTab !== "browser" || !hasNativeBridge()) return undefined;
    const bridge = window.webkit.messageHandlers.native;

    let last = null;
    let pending = null;
    let timer = null;
    const flush = () => {
      timer = null;
      const point = pending;
      pending = null;
      if (!point) return;
      const hit = document.elementFromPoint(point.x, point.y);
      const target = hit && hit.closest ? hit.closest("[data-mlx-file-url]") : null;
      const targetId = target?.getAttribute("data-mlx-image-id") || null;
      const selected = selectedIdsRef.current;
      const dragIds = targetId && selected.has(targetId)
        ? Array.from(selected)
        : targetId
          ? [targetId]
          : [];
      const dragItems = dragIds
        .map((id) => itemByIdRef.current.get(id))
        .filter((item) => item?.file_url);
      const fileUrls = dragItems.map((item) => item.file_url);
      const signature = fileUrls.join("\n");
      if (signature === last) return;
      last = signature;
      try {
        bridge.postMessage({
          action: "dragCandidate",
          imageId: targetId,
          fileUrl: fileUrls[0] || null,
          imageIds: dragItems.map((item) => item.id),
          fileUrls,
        });
      } catch (err) {
        // No native shell (the dev server in a browser), or the bridge refused the
        // message. Drag-and-drop to the Desktop is unavailable, and the user should be
        // able to find that out from the console rather than by wondering.
        console.debug("[DiffusionBear] drag bridge unavailable:", err);
      }
    };

    const onMove = (event) => {
      pending = { x: event.clientX, y: event.clientY };
      if (timer == null) timer = window.setTimeout(flush, 16);
    };
    window.addEventListener("pointermove", onMove, { passive: true });

    return () => {
      window.removeEventListener("pointermove", onMove);
      if (timer != null) window.clearTimeout(timer);
    };
  }, [activeTab]);

  // The list rows are the full sidecar dicts, so opening one needs no extra
  // round-trip to /api/images/{id}.
  function applySelection(result) {
    setSelectedIds(new Set(result.ids));
    setSelectionAnchorId(result.anchor);
  }

  function openDetail(item) {
    applySelection(selectOnly(item.id));
    setSelected(item);
  }

  const filtersActive = Boolean(query || tags || model || lora || favoriteOnly || referenceOnly);
  const galleryEmpty = loaded && items.length === 0 && page === 1 && !filtersActive;

  const clearFilters = () => {
    setQuery("");
    setTags("");
    setModel("");
    setLora("");
    setFavoriteOnly(false);
    setReferenceOnly(false);
    setPage(1);
  };

  const selectedIndex = selected
    ? items.findIndex((it) => it.id === selected.id)
    : -1;

  const pages = Math.max(1, Math.ceil(total / pageSize));

  useEffect(() => {
    setPageDraft(String(page));
  }, [page]);

  const goToPage = useCallback(
    (value) => {
      const next = clampPage(value, pages);
      if (next == null) {
        setPageDraft(String(page));
        return;
      }
      setPageDraft(String(next));
      setPage(next);
    },
    [page, pages]
  );

  const previousPageSizeRef = useRef(pageSize);
  useEffect(() => {
    const previous = previousPageSizeRef.current;
    if (previous === pageSize) return;
    previousPageSizeRef.current = pageSize;
    setPage((current) => {
      const start = (current - 1) * previous;
      const next = Math.floor(start / pageSize) + 1;
      return Math.min(Math.max(1, next), pages);
    });
  }, [pageSize, pages]);

  const visibleItems = useMemo(() => {
    if (!columns || items.length === 0) return items;
    const remainder = items.length % columns;
    if (remainder === 0 || page >= pages) return items;
    return items.slice(0, items.length - remainder);
  }, [items, columns, page, pages]);

  const selectedItems = useMemo(
    () => items.filter((item) => selectedIds.has(item.id)),
    [items, selectedIds]
  );

  function clearSelection() {
    setSelectedIds(new Set());
    setSelectionAnchorId(null);
    setSelectionMenu(null);
  }

  function handleCardClick(event, item) {
    if (event.metaKey || event.ctrlKey) {
      applySelection(toggleSelection(selectedIds, item.id));
      return;
    }
    if (event.shiftKey) {
      applySelection(selectRange(visibleItems.map((entry) => entry.id), selectionAnchorId, item.id));
      return;
    }
    openDetail(item);
  }

  function openSelectionMenu(event, item) {
    event.preventDefault();
    event.stopPropagation();
    let ids = Array.from(selectedIds);
    if (!selectedIds.has(item.id)) {
      ids = [item.id];
      setSelectedIds(new Set(ids));
      setSelectionAnchorId(item.id);
    }
    setSelectionMenu({ x: event.clientX, y: event.clientY, ids });
  }

  const isPagingRef = useRef(false);

  const navigateDetail = useCallback(
    async (delta) => {
      if (isPagingRef.current) return;
      if (selectedIndex < 0) return;
      const targetIndex = selectedIndex + delta;

      if (targetIndex >= 0 && targetIndex < items.length) {
        setSelected(items[targetIndex]);
        return;
      }

      if (delta > 0 && page < pages) {
        isPagingRef.current = true;
        try {
          const nextPage = page + 1;
          const data = await fetchPage(nextPage);
          if (data?.items?.length) {
            lastLoadedPageRef.current = nextPage;
            setPage(nextPage);
            setItems(data.items);
            if (data.total != null) setTotal(data.total);
            setSelected(data.items[0]);
          }
        } catch (err) {
          console.warn("[Gallery] Next page navigation error:", err);
        } finally {
          isPagingRef.current = false;
        }
        return;
      }

      if (delta < 0 && page > 1) {
        isPagingRef.current = true;
        try {
          const prevPage = page - 1;
          const data = await fetchPage(prevPage);
          if (data?.items?.length) {
            lastLoadedPageRef.current = prevPage;
            setPage(prevPage);
            setItems(data.items);
            if (data.total != null) setTotal(data.total);
            setSelected(data.items[data.items.length - 1]);
          }
        } catch (err) {
          console.warn("[Gallery] Prev page navigation error:", err);
        } finally {
          isPagingRef.current = false;
        }
      }
    },
    [selectedIndex, items, page, pages, fetchPage]
  );

  useEffect(() => {
    if (!selected) return;
    function onKey(e) {
      if (e.defaultPrevented) return;
      if (["INPUT", "TEXTAREA"].includes(e.target?.tagName)) return;
      if (e.key === "ArrowLeft") navigateDetail(-1);
      else if (e.key === "ArrowRight") navigateDetail(1);
      else if (e.key === "Escape") setSelected(null);
    }
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [selected, navigateDetail]);

  async function deleteImages(ids) {
    const unique = [...new Set(ids)].filter(Boolean);
    if (unique.length === 0) return;
    setSelectionMenu(null);

    const deleted = [];
    const failures = [];
    for (const id of unique) {
      try {
        await api(`/api/images/${id}`, { method: "DELETE" });
        deleted.push(id);
      } catch (err) {
        failures.push({ id, error: err });
      }
    }

    if (deleted.length > 0) {
      const deletedSet = new Set(deleted);

      // 1. Optimistic removal & count update
      setSelected((prev) => (prev && deletedSet.has(prev.id) ? null : prev));
      setSelectedIds((prev) => {
        const next = new Set(prev);
        deleted.forEach((id) => next.delete(id));
        return next;
      });
      setSelectionAnchorId((prev) => (deletedSet.has(prev) ? null : prev));
      setItems((prev) => prev.filter((it) => !deletedSet.has(it.id)));
      const nextTotal = Math.max(0, total - deleted.length);
      setTotal(nextTotal);

      // 2. Adjust page if last item on page > 1 was deleted
      const maxPages = Math.max(1, Math.ceil(nextTotal / pageSize));
      let targetPage = page;
      if (page > maxPages) {
        targetPage = maxPages;
        setPage(targetPage);
      }

      // 3. Clear cache ref so load() is never ignored
      lastLoadedPageRef.current = null;

      // 4. Force reload page to fill vacated slot from server
      const controller = new AbortController();
      abortRef.current?.abort();
      abortRef.current = controller;
      try {
        const data = await fetchPage(targetPage, controller.signal);
        lastLoadedPageRef.current = targetPage;
        setItems(data.items || []);
        setTotal(data.total ?? nextTotal);
      } catch (e) {
        if (e.name !== "AbortError") {
          console.warn("[Gallery] Failed to refresh page after deletion:", e);
        }
      }

      // 5. Refresh LoRA stats for accurate counts in filter dropdown
      api(`/api/gallery/loras${model ? `?model=${encodeURIComponent(model)}` : ""}`)
        .then((stats) => {
          if (stats) setLoraStats(stats);
        })
        .catch(() => {});

      // 6. Notify parent & broadcast deletion event
      for (const id of deleted) {
        onImageDeleted?.(id);
        window.dispatchEvent(new CustomEvent("mlx:image-deleted", { detail: { id, source: "gallery" } }));
      }
    }

    if (failures.length > 0) {
      const message = failures.map(({ error }) => error?.message || String(error)).join("; ");
      console.error("[Gallery] Failed to delete image(s):", failures);
      setCopyError(t("gallery.deleteSelectedFailed", { message }));
    }
  }

  function confirmAndDeleteImages(ids, message) {
    const unique = [...new Set(ids)].filter(Boolean);
    if (unique.length === 0) return;
    const confirmationKey = [...unique].sort().join("\0");
    if (pendingDeleteConfirmationsRef.current.has(confirmationKey)) return;

    pendingDeleteConfirmationsRef.current.add(confirmationKey);
    if (!window.confirm(message)) {
      window.setTimeout(() => pendingDeleteConfirmationsRef.current.delete(confirmationKey), 0);
      return;
    }
    deleteImages(unique).finally(() => {
      pendingDeleteConfirmationsRef.current.delete(confirmationKey);
    });
  }

  async function saveImages(ids) {
    const wanted = new Set(ids);
    const ordered = visibleItems.filter((item) => wanted.has(item.id));
    const fallback = ids.map((id) => itemByIdRef.current.get(id)).filter(Boolean);
    const images = ordered.length > 0 ? ordered : fallback;
    if (images.length === 0) return;
    setSelectionMenu(null);

    if (hasNativeBridge() && exportImagesNatively(images.map((item) => item.id))) return;

    if (ids.length > 1) {
      if (ids.length > 500) {
        setCopyError(t("gallery.exportLimit", { max: 500 }));
        return;
      }
      try {
        const response = await api("/api/images/export.zip", {
          method: "POST",
          body: JSON.stringify({ ids }),
          responseType: "blob",
        });
        const url = URL.createObjectURL(response.data);
        const link = document.createElement("a");
        link.href = url;
        link.download = "diffusionbear-images.zip";
        document.body.appendChild(link);
        link.click();
        link.remove();
        window.setTimeout(() => URL.revokeObjectURL(url), 1000);
        const unknownCount = Number(response.headers.get("X-Export-Unknown-Count") || 0);
        if (unknownCount > 0) {
          setCopyError(t("gallery.exportUnknown", { count: unknownCount }));
        }
      } catch (err) {
        setCopyError(t("gallery.saveFailed", { message: err?.message || String(err) }));
      }
      return;
    }

    for (const item of images) {
      try {
        await downloadImage(item.id, item.file || `${item.id}.${item.format || "png"}`);
      } catch (err) {
        console.error("[Gallery] Failed to save image:", err);
        setCopyError(t("gallery.saveFailed", { message: err?.message || String(err) }));
        return;
      }
    }
  }

  async function saveTags(id, tagString) {
    const updated = await api(`/api/images/${id}/tags`, {
      method: "POST",
      body: JSON.stringify({
        tags: tagString.split(",").map((t) => t.trim()).filter(Boolean),
      }),
    });
    // Same ordering as upscale: the list has to contain the new id before the
    // detail view points at it, or the panel renders a selection that is not on
    // screen.
    lastLoadedPageRef.current = null;
    await load(true);
    setSelected(updated);
  }

  const [copied, setCopied] = useState(false);
  const [promptCopied, setPromptCopied] = useState(false);
  const [imageCopied, setImageCopied] = useState(false);
  const [revealed, setRevealed] = useState(false);
  // The image being filled, or null. Null means the brush is closed.
  const [fillTarget, setFillTarget] = useState(null);

  useEffect(() => {
    if (activeTab !== "browser") return undefined;
    const handlePageKey = (event) => {
      const blocked = Boolean(selected || selectionMenu || fillTarget);
      if (!shouldNavigatePage(event, { blocked })) return;
      event.preventDefault();
      goToPage(page + (event.key === "ArrowLeft" ? -1 : 1));
    };
    window.addEventListener("keydown", handlePageKey);
    return () => window.removeEventListener("keydown", handlePageKey);
  }, [activeTab, selected, selectionMenu, fillTarget, page, goToPage]);
  const [fillResult, setFillResult] = useState(null);
  const [cardCopiedId, setCardCopiedId] = useState(null);
  // The SCALE, not a boolean: the shared action bar shows which button is busy.
  // A plain boolean makes both buttons read "Upscaling..." at once.
  const [upscaling, setUpscaling] = useState(null);
  const [removeBgOpen, setRemoveBgOpen] = useState(false);
  const [removingBg, setRemovingBg] = useState(false);
  const [vectorizing, setVectorizing] = useState(false);
  const vectorizeStatus = useVectorizeStatus();
  const isVectorizeActive = Boolean(vectorizing || vectorizeStatus?.running);
  const [removeBgError, setRemoveBgError] = useState(null);
  const [importing, setImporting] = useState(false);

  async function handleImportImage(event) {
    const file = event.target?.files?.[0];
    if (event.target) event.target.value = "";
    if (!file) return;
    setImporting(true);
    setGalleryError(null);
    try {
      const formData = new FormData();
      formData.append("file", file);
      const imported = await api("/api/images/import", {
        method: "POST",
        body: formData,
      });
      lastLoadedPageRef.current = null;
      await load(true);
      setSelected(imported);
    } catch (e) {
      setGalleryError(t("gallery.importError", { message: e?.message || String(e) }));
    } finally {
      setImporting(false);
    }
  }

  async function handleRemoveBg({ subject, maxSide }) {
    if (!selected?.id) return;
    setRemoveBgOpen(false);
    setRemovingBg(true);
    setRemoveBgError(null);
    setGalleryError(null);
    notifyRmbgStarted();
    try {
      const cutout = await api(`/api/images/${selected.id}/remove-background`, {
        method: "POST",
        body: JSON.stringify({ subject, max_side: maxSide }),
      });
      lastLoadedPageRef.current = null;
      await load(true);
      setSelected(cutout);
    } catch (e) {
      if (e?.detail?.code === "model_not_installed") {
        setGalleryError(e.detail.message || t("fill.rmbgError"));
        setGalleryErrorCta(e.detail.model_id || "rmbg-3.0");
      } else {
        setGalleryError(e?.message || t("fill.rmbgError"));
        setGalleryErrorCta(null);
      }
    } finally {
      notifyRmbgFinished();
      setRemovingBg(false);
    }
  }

  async function handleVectorize() {
    if (!selected?.id) return;
    setVectorizing(true);
    setGalleryError(null);
    notifyVectorizeStarted();
    try {
      const result = await api(`/api/images/${selected.id}/vectorize`, {
        method: "POST",
        body: JSON.stringify({}),
      });
      lastLoadedPageRef.current = null;
      await load(true);
      setSelected(result);
    } catch (e) {
      if (e?.detail?.code === "model_not_installed") {
        setGalleryError(e.detail.message || t("fill.vectorizeError"));
        setGalleryErrorCta(e.detail.model_id || "unlimited-svg");
      } else {
        setGalleryError(e?.message || t("fill.vectorizeError"));
        setGalleryErrorCta(null);
      }
    } finally {
      notifyVectorizeFinished();
      setVectorizing(false);
    }
  }

  async function handleDownloadMissingModel() {
    if (!galleryErrorCta || ctaBusy) return;
    setCtaBusy(true);
    try {
      await api("/api/models/download", {
        method: "POST",
        body: JSON.stringify({ model_id: galleryErrorCta, license_accepted: true }),
      });
      setGalleryError(galleryErrorCta === "unlimited-svg" ? t("fill.vectorizeDownloadStarted") : t("fill.rmbgDownloadStarted"));
      setGalleryErrorCta(null);
    } catch (e) {
      setGalleryError(e?.message || t("fill.rmbgError"));
      setGalleryErrorCta(null);
    } finally {
      setCtaBusy(false);
    }
  }

  function renderGalleryError(extraClass = "") {
    if (!galleryError) return null;
    return (
      <>
        <div className={`gallery-error-banner${extraClass ? ` ${extraClass}` : ""}`} role="alert">
          <span>{galleryError}</span>
          {galleryErrorCta && (
            <button
              type="button"
              className="btn-mini"
              onClick={() => setUtilityLicenseOpen(true)}
              disabled={ctaBusy}
            >
              {galleryErrorCta === "unlimited-svg" ? t("fill.vectorizeNotInstalledCta") : t("fill.rmbgNotInstalledCta")}
            </button>
          )}
          <button
            type="button"
            className="btn-mini"
            onClick={() => {
              setGalleryError(null);
              setGalleryErrorCta(null);
              setUtilityLicenseOpen(false);
            }}
          >
            {t("app.dismiss")}
          </button>
        </div>
        <LicenceAcceptDialog
          open={utilityLicenseOpen && Boolean(galleryErrorCta)}
          modelName={galleryErrorCta === "unlimited-svg" ? "Unlimited-SVG" : "Bria RMBG-3.0"}
          summary={licenceSummaryFor({ id: galleryErrorCta })}
          sourceLabel={galleryErrorCta === "unlimited-svg"
            ? "Ouinche/Unlimited-SVG-MLX-q8"
            : "Ouinche/RMBG-3.0-MLX-4bit"}
          onAccept={() => {
            setUtilityLicenseOpen(false);
            void handleDownloadMissingModel();
          }}
          onCancel={() => setUtilityLicenseOpen(false)}
        />
      </>
    );
  }

  const copyImage = useCallback(async (img = selected) => {
    if (!img?.id) return;
    try {
      await copyFullImageToClipboard(img);
      if (img.id === selected?.id) {
        setImageCopied(true);
        setTimeout(() => setImageCopied(false), 2500);
      }
      setCardCopiedId(img.id);
      setTimeout(() => setCardCopiedId(null), 2000);
    } catch {
      window.open(imageUrl(img.id), "_blank");
    }
  }, [selected]);

  const handleReveal = useCallback(async (img = selected) => {
    if (!img?.id) return;
    const ok = await revealImageInFinder(img);
    if (ok) {
      setRevealed(true);
      setTimeout(() => setRevealed(false), 2500);
    }
  }, [selected]);

  useEffect(() => {
    if (!selected) return;
    const handleKeyDown = (e) => {
      if (["INPUT", "TEXTAREA"].includes(e.target?.tagName)) return;
      if ((e.metaKey || e.ctrlKey) && e.key === "c") {
        e.preventDefault();
        copyImage(selected);
      }
    };
    window.addEventListener("keydown", handleKeyDown);
    return () => window.removeEventListener("keydown", handleKeyDown);
  }, [selected, copyImage]);

  // Copy failures are shown, not swallowed. A button that silently does nothing is
  // indistinguishable from a broken app.
  const [copyError, setCopyError] = useState("");
  // The prompt is clamped until asked for; a 400-word prompt should not push the
  // metadata and the buttons off the panel.
  const [promptExpanded, setPromptExpanded] = useState(false);
  useEffect(() => { setPromptExpanded(false); }, [selected?.id]);
  useEffect(() => {
    if (!copyError) return undefined;
    const timer = window.setTimeout(() => setCopyError(""), 4000);
    return () => window.clearTimeout(timer);
  }, [copyError]);

  async function copySeed() {
    // Reports failure instead of swallowing it. `navigator.clipboard` does not exist
    // outside a secure context, so from another machine on the LAN these two buttons
    // did absolutely nothing and said nothing.
    const ok = await copyText(String(selected.seed));
    if (!ok) {
      setCopyError(t("gallery.copyFailed", { what: t("gallery.seedCopiedBtn") }));
      return;
    }
    setCopied(true);
    setTimeout(() => setCopied(false), 1500);
  }

  async function copyPrompt() {
    const ok = await copyText(selected.prompt || "");
    if (!ok) {
      setCopyError(t("gallery.copyFailed", { what: t("gallery.copyPromptBtn") }));
      return;
    }
    setPromptCopied(true);
    setTimeout(() => setPromptCopied(false), 1500);
  }


  async function handleUpscale(scale = 2) {
    setUpscaling(scale);
    try {
      const upscaled = await api(`/api/images/${selected.id}/upscale`, {
        method: "POST",
        body: JSON.stringify({ scale }),
      });
      // await load(), do not fire and forget. It was called without await, so the
      // detail view kept rendering the OLD id while the grid was still on the
      // previous page; the user saw nothing happen, pressed upscale again, and
      // every press made another upscale. Several near-identical upscaled images in
      // the gallery were that loop, not a backend fault.
      lastLoadedPageRef.current = null;
      await load(true);
      setSelected(upscaled);
    } catch (e) {
      setGalleryError(t("gallery.upscaleError", { message: e.message || e }));
    } finally {
      setUpscaling(null);
    }
  }

  return (
    <div className="gallery" ref={galleryRef}>
      <RemoveBgDialog
        open={removeBgOpen}
        onClose={() => setRemoveBgOpen(false)}
        onConfirm={handleRemoveBg}
        busy={removingBg}
        error={removeBgError}
      />
      {/* Portaled to <body>: rendered inline inside .gallery, the fixed dialog
          lands in the grid's stacking context and opens UNDER the card detail
          modal (.modal z-index 1000 > .fill-brush 60), with the top nav's
          Generate button bleeding through on top of it. */}
      {fillTarget && createPortal(
        <FillBrush
          onOpenModels={() => {
            setFillTarget(null);
            onOpenModels?.();
          }}
          image={fillTarget}
          imageUrl={imageUrl(fillTarget.id)}
          onClose={() => setFillTarget(null)}
          onComplete={(result) => {
            setFillResult(result);
            // The new image has to reach the grid, not just the backend: a fill
            // writes a sidecar and the index, but this view renders from `items`.
            lastLoadedPageRef.current = null;
            load(true);
          }}
        />,
        document.body,
      )}
      {fillResult && (
        <div className="fill-done-banner" role="status">
          {t("fill.doneBanner")}
          <button type="button" className="btn-mini" onClick={() => setFillResult(null)}>
            {t("app.dismiss")}
          </button>
        </div>
      )}
      {!selected && renderGalleryError()}
      {!galleryEmpty && (
      <>
      <div className="gallery-controls">
        <div className="gallery-search-wrap">
          <svg className="gallery-search-icon" width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
            <circle cx="11" cy="11" r="8" />
            <line x1="21" y1="21" x2="16.65" y2="16.65" />
          </svg>
          <input
            className="search"
            placeholder={t("gallery.searchPlaceholder")}
            aria-label={t("gallery.searchPlaceholder")}
            value={query}
            aria-invalid={query.length > 200}
            aria-describedby={query.length > 200 ? "gallery-search-error" : undefined}
            onChange={(e) => {
              const value = e.target.value;
              setQuery(value);
              setPage(1);
              if (value.length > 200) {
                setGalleryError(t("gallery.searchTooLong"));
                setItems([]);
                setTotal(0);
                setSelected(null);
              } else {
                setGalleryError(null);
              }
            }}
          />
          {query.length > 200 && (
            <span id="gallery-search-error" className="gallery-search-error" role="alert">
              {t("gallery.searchTooLong")}
            </span>
          )}
        </div>
        <input
          className="gallery-tags-input"
          placeholder={t("gallery.tagsPlaceholder")}
          aria-label={t("gallery.tagsPlaceholder")}
          value={tags}
          onChange={(e) => {
            setTags(e.target.value);
            setPage(1);
          }}
        />
        <select value={sort} onChange={(e) => setSort(e.target.value)} aria-label={t("gallery.sortNewest")}>
          <option value="newest">{t("gallery.sortNewest")}</option>
          <option value="oldest">{t("gallery.sortOldest")}</option>
        </select>
        <select
          className="model-filter"
          value={model}
          onChange={(e) => {
            setModel(e.target.value);
            setPage(1);
          }}
          aria-label={t("gallery.allModels")}
        >
          <option value="">{t("gallery.allModels")}</option>
          {models.map((m) => (
            <option key={m.id} value={m.id}>
              {m.label}
            </option>
          ))}
        </select>
        <select
          className="lora-filter"
          value={lora}
          onChange={(e) => {
            setLora(e.target.value);
            setPage(1);
          }}
          title={t("gallery.loraFilterTitle")}
          aria-label={t("gallery.loraFilterTitle")}
        >
          <option value="">{t("gallery.loraOptionAll", { count: loraStats?.total ?? total })}</option>
          <option value="__none__">{t("gallery.loraOptionNone", { count: loraStats?.without_lora ?? 0 })}</option>
          <option value="__any__">{t("gallery.loraOptionAny", { count: loraStats?.with_lora ?? 0 })}</option>
          {loraStats?.loras?.length > 0 && (
            <optgroup label={t("gallery.loraOptgroup")}>
              {loraStats.loras.map((l) => (
                <option key={l.name} value={l.name}>
                  {l.name} ({l.count})
                </option>
              ))}
            </optgroup>
          )}
        </select>
        <button
          type="button"
          className={`gallery-fav-filter-btn ${favoriteOnly ? "active" : ""}`}
          onClick={() => {
            setFavoriteOnly((v) => !v);
            setPage(1);
          }}
          title={favoriteOnly ? t("gallery.favFilterActiveTitle") : t("gallery.favFilterTitle")}
          aria-label={t("gallery.favFilterBtn")}
          aria-pressed={favoriteOnly}
        >
          <svg width="14" height="14" viewBox="0 0 24 24" fill={favoriteOnly ? "currentColor" : "none"} stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
            <polygon points="12 2 15.09 8.26 22 9.27 17 14.14 18.18 21.02 12 17.77 5.82 21.02 7 14.14 2 9.27 8.91 8.26 12 2" />
          </svg>
          <span>{t("gallery.favFilterBtn")}</span>
        </button>
        <button
          type="button"
          className={`gallery-fav-filter-btn gallery-ref-filter-btn ${referenceOnly ? "active" : ""}`}
          onClick={() => {
            setReferenceOnly((v) => !v);
            setPage(1);
          }}
          title={t("gallery.refFilterTitle")}
          aria-label={t("gallery.refFilterBtn")}
          aria-pressed={referenceOnly}
        >
          <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
            <rect x="3" y="3" width="18" height="18" rx="2" />
            <circle cx="8.5" cy="8.5" r="1.5" />
            <path d="m21 15-5-5L5 21" />
          </svg>
          <span>{t("gallery.refFilterBtn")}</span>
        </button>
        <button
          type="button"
          className={`gallery-fav-filter-btn gallery-privacy-blur-btn ${privacyBlur ? "active" : ""}`}
          onClick={() => {
            if (!privacyBlur) setRevealedBlurredIds(new Set());
            setPrivacyBlur((value) => !value);
          }}
          title={privacyBlur ? t("gallery.privacyBlurActiveTitle") : t("gallery.privacyBlurTitle")}
          aria-label={t("gallery.privacyBlurBtn")}
          aria-pressed={privacyBlur}
        >
          <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
            <path d="M17.94 17.94A10.07 10.07 0 0 1 12 20c-7 0-11-8-11-8a18.45 18.45 0 0 1 5.06-5.94M9.9 4.24A9.12 9.12 0 0 1 12 4c7 0 11 8 11 8a18.5 18.5 0 0 1-2.16 3.19m-6.72-1.07a3 3 0 1 1-4.24-4.24" />
            <line x1="1" y1="1" x2="23" y2="23" />
          </svg>
          <span>{t("gallery.privacyBlurBtn")}</span>
        </button>
        <span className="count">
          {total === 1 ? t("gallery.countOne", { count: total }) : t("gallery.countMany", { count: total })}
        </span>
        {selectedIds.size > 0 && (
          <div className="gallery-selection-chip">
            <span>{t("gallery.selectionCount", { count: selectedIds.size })}</span>
            <button type="button" className="selection-clear-btn" onClick={clearSelection}>
              {t("gallery.clearSelection")}
            </button>
          </div>
        )}
        <label
          className="gallery-fav-filter-btn"
          style={{
            marginLeft: "auto",
            display: "inline-flex",
            flexDirection: "row",
            alignItems: "center",
            gap: "6px",
            cursor: importing ? "wait" : "pointer",
            opacity: importing ? 0.65 : 1,
          }}
          title={t("gallery.importTitle")}
          aria-label={t("gallery.importBtn")}
        >
          <input
            type="file"
            accept="image/png,image/jpeg,image/webp,.heic,.HEIC,image/heic,image/heif"
            disabled={importing}
            style={{ display: "none" }}
            onChange={handleImportImage}
          />
          <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
            <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4" />
            <polyline points="17 8 12 3 7 8" />
            <line x1="12" y1="3" x2="12" y2="15" />
          </svg>
          <span>{importing ? t("gallery.importing") : t("gallery.importBtn")}</span>
        </label>
      </div>

      <div className="gallery-lora-tabs-bar">
        <div className="gallery-lora-tabs-header">
          <span className="lora-tabs-title">{t("gallery.loraPrefix")}</span>
          {lora && (
            <button
              type="button"
              className="lora-clear-btn"
              onClick={() => {
                setLora("");
                setPage(1);
              }}
              title={t("gallery.loraResetTitle")}
            >
              {t("gallery.loraClearBtn")}
            </button>
          )}
        </div>
        <div className="gallery-lora-tabs">
          <button
            type="button"
            className={`lora-tab-btn ${lora === "" ? "active" : ""}`}
            onClick={() => {
              setLora("");
              setPage(1);
            }}
          >
            {t("gallery.loraTabAll")} <span className="lora-tab-count">{loraStats?.total ?? total}</span>
          </button>
          <button
            type="button"
            className={`lora-tab-btn ${lora === "__none__" ? "active" : ""}`}
            onClick={() => {
              setLora(lora === "__none__" ? "" : "__none__");
              setPage(1);
            }}
          >
            {t("gallery.loraTabNone")} <span className="lora-tab-count">{loraStats?.without_lora ?? 0}</span>
          </button>
          <button
            type="button"
            className={`lora-tab-btn ${lora === "__any__" ? "active" : ""}`}
            onClick={() => {
              setLora(lora === "__any__" ? "" : "__any__");
              setPage(1);
            }}
          >
            {t("gallery.loraTabAny")} <span className="lora-tab-count">{loraStats?.with_lora ?? 0}</span>
          </button>
          {loraStats?.loras?.map((l) => (
            <button
              key={l.name}
              type="button"
              className={`lora-tab-btn ${lora === l.name ? "active" : ""}`}
              onClick={() => {
                setLora(lora === l.name ? "" : l.name);
                setPage(1);
              }}
              title={l.count === 1 ? t("gallery.loraTabTitleOne", { name: l.name, count: l.count }) : t("gallery.loraTabTitleMany", { name: l.name, count: l.count })}
            >
              <span className="lora-tab-name">{l.name}</span>
              <span className="lora-tab-count">{l.count}</span>
            </button>
          ))}
        </div>
      </div>

      </>
      )}

      {galleryEmpty ? (
        <div className="gallery-empty-state">
          <div className="empty-icon" aria-hidden="true">
            <svg width="40" height="40" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round">
              <rect width="18" height="18" x="3" y="3" rx="2" ry="2" />
              <circle cx="9" cy="9" r="2" />
              <path d="m21 15-3.086-3.086a2 2 0 0 0-2.828 0L6 21" />
            </svg>
          </div>
          <h2 className="empty-title">{t("gallery.emptyTitle")}</h2>
          <p className="empty-subtitle">{t("gallery.emptyBody")}</p>
          <button
            type="button"
            className="gallery-empty-cta"
            onClick={() => window.dispatchEvent(new CustomEvent("db-menu-action", { detail: { action: "tab", tab: "generate" } }))}
          >
            {t("gallery.emptyCta")}
          </button>
          <label className="gallery-empty-import" title={t("gallery.importTitle")}>
            <input
              type="file"
              accept="image/png,image/jpeg,image/webp,.heic,.HEIC,image/heic,image/heif"
              disabled={importing}
              className="visually-hidden"
              onChange={handleImportImage}
            />
            {importing ? t("gallery.importing") : t("gallery.importBtn")}
          </label>
        </div>
      ) : items.length === 0 ? (
        loaded && (
          <div className="gallery-empty-filtered">
            <p className="hint">{favoriteOnly ? t("gallery.emptyFavorites") : t("gallery.emptyFiltered")}</p>
            {filtersActive && (
              <button type="button" className="btn-mini" onClick={clearFilters}>
                {t("gallery.clearFilters")}
              </button>
            )}
          </div>
        )
      ) : (
        <div
          className="grid"
          ref={gridRef}
          onClick={(event) => {
            if (event.target === event.currentTarget) clearSelection();
          }}
        >
          {visibleItems.map((item) => {
            const itemBlurred = Boolean(item.blurred);
            const isBlurred = itemBlurred || privacyBlur;
            const isFav = Boolean(item.favorite);
            const isSelected = selectedIds.has(item.id);
            return (
              <div
                key={item.id}
                role="button"
                tabIndex={0}
                className={`cell ${isBlurred ? "cell-blurred" : ""} ${isSelected ? "is-selected" : ""}`}
                aria-pressed={isSelected}
                onClick={(event) => handleCardClick(event, item)}
                onContextMenu={(event) => openSelectionMenu(event, item)}
                onKeyDown={(e) => {
                  if (e.target !== e.currentTarget) return;
                  if (e.key === "Enter" || e.key === " ") {
                    e.preventDefault();
                    openDetail(item);
                  }
                }}
                title={t("gallery.cellTitle")}
                {...bindFullImageDrag(item, {}, () => (selectedIds.has(item.id) ? selectedItems : [item]))}
              >
                <LazyGalleryImage item={item} isBlurred={isBlurred} />
                {isSelected && (
                  <div className="cell-selected-badge" aria-hidden="true">
                    <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="3" strokeLinecap="round" strokeLinejoin="round">
                      <polyline points="20 6 9 17 4 12" />
                    </svg>
                  </div>
                )}
                {isFav && (
                  <div className="cell-fav-badge" title={t("gallery.favFilterBtn")}>
                    <svg width="12" height="12" viewBox="0 0 24 24" fill="#eab308" stroke="#ca8a04" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
                      <polygon points="12 2 15.09 8.26 22 9.27 17 14.14 18.18 21.02 12 17.77 5.82 21.02 7 14.14 2 9.27 8.91 8.26 12 2" />
                    </svg>
                  </div>
                )}
                {itemBlurred && (
                  <div className="cell-blurred-badge" title={t("gallery.blurredBadge")}>
                    <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
                      <path d="M17.94 17.94A10.07 10.07 0 0 1 12 20c-7 0-11-8-11-8a18.45 18.45 0 0 1 5.06-5.94M9.9 4.24A9.12 9.12 0 0 1 12 4c7 0 11 8 11 8a18.5 18.5 0 0 1-2.16 3.19m-6.72-1.07a3 3 0 1 1-4.24-4.24" />
                      <line x1="1" y1="1" x2="23" y2="23" />
                    </svg>
                    <span>{t("gallery.blurredBadge")}</span>
                  </div>
                )}
                <div className="cell-quick-actions" onClick={(e) => e.stopPropagation()}>
                  <button
                    type="button"
                    className={`cell-quick-btn cell-fav-btn ${isFav ? "active" : ""}`}
                    title={isFav ? t("gallery.favoriteRemove") : t("gallery.favoriteAdd")}
                    aria-label={isFav ? t("gallery.favoriteRemove") : t("gallery.favoriteAdd")}
                    onClick={(e) => {
                      e.stopPropagation();
                      toggleFavorite(item.id, !isFav);
                    }}
                  >
                    <svg width="13" height="13" viewBox="0 0 24 24" fill={isFav ? "#eab308" : "none"} stroke={isFav ? "#ca8a04" : "currentColor"} strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
                      <polygon points="12 2 15.09 8.26 22 9.27 17 14.14 18.18 21.02 12 17.77 5.82 21.02 7 14.14 2 9.27 8.91 8.26 12 2" />
                    </svg>
                  </button>
                  <button
                    type="button"
                    className={`cell-quick-btn cell-blur-btn ${itemBlurred ? "active" : ""}`}
                    title={itemBlurred ? t("gallery.blurToggleOff") : t("gallery.blurToggleOn")}
                    aria-label={itemBlurred ? t("gallery.blurToggleOff") : t("gallery.blurToggleOn")}
                    onClick={(e) => {
                      e.stopPropagation();
                      toggleBlur(item.id, !itemBlurred);
                    }}
                  >
                    {itemBlurred ? (
                      <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
                        <path d="M1 12s4-8 11-8 11 8 11 8-4 8-11 8-11-8-11-8z" />
                        <circle cx="12" cy="12" r="3" />
                      </svg>
                    ) : (
                      <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
                        <path d="M17.94 17.94A10.07 10.07 0 0 1 12 20c-7 0-11-8-11-8a18.45 18.45 0 0 1 5.06-5.94M9.9 4.24A9.12 9.12 0 0 1 12 4c7 0 11 8 11 8a18.5 18.5 0 0 1-2.16 3.19m-6.72-1.07a3 3 0 1 1-4.24-4.24" />
                        <line x1="1" y1="1" x2="23" y2="23" />
                      </svg>
                    )}
                  </button>
                  <button
                    type="button"
                    className="cell-quick-btn"
                    title={t("gallery.cellCopyTitle")}
                    aria-label={t("gallery.cellCopyTitle")}
                    onClick={(e) => {
                      e.stopPropagation();
                      copyImage(item);
                    }}
                  >
                  {cardCopiedId === item.id ? (
                    <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
                      <polyline points="20 6 9 17 4 12" />
                    </svg>
                  ) : (
                    <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
                      <rect width="14" height="14" x="8" y="8" rx="2" ry="2" />
                      <path d="M4 16c-1.1 0-2-.9-2-2V4c0-1.1.9-2 2-2h10c1.1 0 2 .9 2 2" />
                    </svg>
                  )}
                </button>
                <button
                  type="button"
                  className="cell-quick-btn"
                  title={t("gallery.cellRevealTitle")}
                  aria-label={t("gallery.cellRevealTitle")}
                  onClick={(e) => {
                    e.stopPropagation();
                    handleReveal(item);
                  }}
                >
                  <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
                    <path d="M22 19a2 2 0 0 1-2 2H4a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h5l2 3h9a2 2 0 0 1 2 2z" />
                  </svg>
                </button>
                <button
                  type="button"
                  className="cell-quick-btn cell-delete-btn"
                  title={t("gallery.deleteBtn")}
                  aria-label={`${t("gallery.deleteBtn")} — ${item.prompt || item.id}`}
                  onClick={(e) => {
                    e.stopPropagation();
                    confirmAndDeleteImages([item.id], t("gallery.deleteConfirm"));
                  }}
                >
                  <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
                    <polyline points="3 6 5 6 21 6" />
                    <path d="M19 6v14a2 2 0 0 1-2 2H7a2 2 0 0 1-2-2V6m3 0V4a2 2 0 0 1 2-2h4a2 2 0 0 1 2 2v2" />
                  </svg>
                </button>
                {/* Fill is deliberately NOT inside .cell-quick-actions. Those are
                    opacity:0 until hover, which suits copy and reveal but not an
                    action you have to see in order to start. A fill also needs the
                    full-resolution image under the brush -- a thumbnail would make
                    the user judge the result at thumbnail resolution. */}
                <button
                  type="button"
                  className="cell-fill-btn"
                  title={t("fill.cardButton")}
                  aria-label={`${t("fill.cardButton")} — ${labelFor(item.model)}`}
                  onClick={(e) => {
                    e.stopPropagation();
                    setFillTarget(item);
                  }}
                >
                  <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
                    <path d="m18 15-6-6" />
                    <path d="m14 2 8 8" />
                    <path d="m11 5 8 8" />
                    <path d="m9 13-5 5v3h3l5-5" />
                  </svg>
                </button>
              </div>
              <span className="cell-model-badge">{labelFor(item.model)}</span>
              {item.filled_from && (
                <span className="cell-edited-badge" title={t("fill.editedBadge")}>
                  {t("fill.editedBadge")}
                </span>
              )}
              <div className="cell-caption">{item.prompt}</div>
            </div>
          );
        })}
        </div>
      )}

      {pages > 1 && (
        <div className="pagination">
          <button disabled={page <= 1} onClick={() => goToPage(page - 1)}>
            ←
          </button>
          <label className="pagination-page">
            <input
              type="number"
              min="1"
              max={pages}
              value={pageDraft}
              aria-label={t("gallery.pageInputLabel")}
              title={t("gallery.pageInputTitle")}
              onFocus={(event) => event.target.select()}
              onChange={(event) => setPageDraft(event.target.value)}
              onBlur={() => setPageDraft(String(page))}
              onKeyDown={(event) => {
                if (event.key === "Enter") {
                  event.preventDefault();
                  goToPage(pageDraft);
                } else if (event.key === "Escape") {
                  event.preventDefault();
                  setPageDraft(String(page));
                  event.currentTarget.blur();
                }
              }}
            />
            <span>/ {pages}</span>
          </label>
          <button disabled={page >= pages} onClick={() => goToPage(page + 1)}>
            →
          </button>
        </div>
      )}

      {selectionMenu && (
        <GallerySelectionMenu
          x={selectionMenu.x}
          y={selectionMenu.y}
          count={selectionMenu.ids.length}
          onSave={() => saveImages(selectionMenu.ids)}
          onDelete={() => {
            const ids = selectionMenu.ids;
            setSelectionMenu(null);
            confirmAndDeleteImages(ids, t("gallery.deleteSelectedConfirm", { count: ids.length }));
          }}
          onClose={() => setSelectionMenu(null)}
        />
      )}

      {selected && (
        <div className="modal" onClick={() => setSelected(null)}>
          {(selectedIndex > 0 || page > 1) && (
            <button
              className="nav-arrow nav-prev"
              onClick={(e) => {
                e.stopPropagation();
                navigateDetail(-1);
              }}
              title={t("gallery.detailPrevTitle")}
              aria-label={t("gallery.detailPrevTitle")}
            >
              ←
            </button>
          )}
          {selectedIndex >= 0 && (selectedIndex < items.length - 1 || page < pages) && (
            <button
              className="nav-arrow nav-next"
              onClick={(e) => {
                e.stopPropagation();
                navigateDetail(1);
              }}
              title={t("gallery.detailNextTitle")}
              aria-label={t("gallery.detailNextTitle")}
            >
              →
            </button>
          )}
<div className="modal-body" onClick={(e) => e.stopPropagation()}>
              {renderGalleryError("gallery-error-banner-detail")}
              {(() => {
                const isModalBlurred = selectedContentBlurred;
                return (
                  <div
                    className="gallery-detail-frame"
                    data-is-blurred={isModalBlurred ? "true" : undefined}
                    onClick={
                      isModalBlurred
                        ? () => setRevealedBlurredIds((prev) => new Set(prev).add(selected.id))
                        : undefined
                    }
                  >
                    <img
                      className={`gallery-detail-img${isModalBlurred ? " detail-img-blurred" : ""}${selected.transparent ? " alpha-checkerboard" : ""}`}
                      style={nativeDragSuppression()}
                      data-mlx-image-id={selected.id}
                      data-mlx-file-url={selected.file_url || ""}
                      src={imageUrl(selected.id)}
                      alt={selected.prompt}
                      title={isModalBlurred ? t("gallery.clickToUnblur") : t("gallery.dragFullResTitle")}
                      {...(!isModalBlurred ? bindFullImageDrag(selected) : {})}
                    />
                    {isModalBlurred && (
                      <div
                        className="detail-blur-overlay"
                        role="button"
                        tabIndex={0}
                        aria-label={t("gallery.clickToUnblur")}
                        onKeyDown={(e) => {
                          if (e.key === "Enter" || e.key === " ") {
                            e.preventDefault();
                            setRevealedBlurredIds((prev) => new Set(prev).add(selected.id));
                          }
                        }}
                      >
                        <span className="blur-overlay-pill">
                          <svg
                            width="14"
                            height="14"
                            viewBox="0 0 24 24"
                            fill="none"
                            stroke="currentColor"
                            strokeWidth="2"
                            strokeLinecap="round"
                            strokeLinejoin="round"
                            aria-hidden="true"
                          >
                            <path d="M1 12s4-8 11-8 11 8 11 8-4 8-11 8-11-8-11-8z" />
                            <circle cx="12" cy="12" r="3" />
                          </svg>
                          {t("gallery.clickToUnblur")}
                        </span>
                      </div>
                    )}
                    {hasGalleryBoxes(selected) && (
                      <>
                        {showSpatialBoxes && <GallerySpatialBoxOverlay item={selected} />}
                        <button
                          type="button"
                          className="gallery-box-toggle"
                          aria-pressed={showSpatialBoxes}
                          title={showSpatialBoxes ? t("gallery.boxesHide") : t("gallery.boxesShow")}
                          onClick={(event) => {
                            event.stopPropagation();
                            setBoxesPreviewId((value) => (
                              value === selected.id ? null : selected.id
                            ));
                          }}
                        >
                          <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
                            <rect x="3" y="3" width="18" height="18" rx="2" strokeDasharray="4 3" />
                            <path d="M8 8h8v8H8z" />
                          </svg>
                          {showSpatialBoxes ? t("gallery.boxesHide") : t("gallery.boxesShow")}
                        </button>
                      </>
                    )}
                    {maskOverlayUrl && (
                      <>
                        {showMaskOverlay && (
                          <img
                            src={maskOverlayUrl}
                            alt={t("gallery.inputMask")}
                            className="gallery-mask-overlay"
                          />
                        )}
                        <button
                          type="button"
                          className="gallery-box-toggle gallery-mask-toggle"
                          style={hasGalleryBoxes(selected) ? { top: "38px" } : undefined}
                          aria-pressed={showMaskOverlay}
                          title={showMaskOverlay ? t("gallery.maskHide") : t("gallery.maskShow")}
                          onClick={(event) => {
                            event.stopPropagation();
                            setMaskPreviewId((value) => (
                              value === selected.id ? null : selected.id
                            ));
                          }}
                        >
                          <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
                            <circle cx="12" cy="12" r="9" strokeDasharray="3 3" />
                            <path d="M9 12a3 3 0 1 0 6 0 3 3 0 0 0-6 0" />
                          </svg>
                          {showMaskOverlay ? t("gallery.maskHide") : t("gallery.maskShow")}
                        </button>
                      </>
                    )}
                  </div>
                );
              })()}
            <div className="detail">
              <p className={`detail-prompt${promptExpanded ? " expanded" : ""}`}>
                {selected.prompt}
              </p>
              {(selected.prompt || "").length > 280 && (
                <button
                  type="button"
                  className="btn-mini"
                  onClick={() => setPromptExpanded((v) => !v)}
                >
                  {promptExpanded ? t("gallery.promptLess") : t("gallery.promptMore")}
                </button>
              )}
              <GalleryInputs item={selected} blurred={selectedContentBlurred} />
              <LayerAssets
                key={`layer-assets-${selected.id}`}
                image={selected}
                blurred={selectedContentBlurred}
                onReveal={() => setRevealedBlurredIds((prev) => new Set(prev).add(selected.id))}
              />
              <dl>
                <dt>{t("gallery.fieldModel")}</dt>
                <dd>{labelFor(selected.model)}</dd>
                <dt>{t("gallery.fieldSeed")}</dt>
                <dd>{selected.seed}</dd>
                <dt>{t("gallery.fieldSize")}</dt>
                <dd>
                  {selected.width} × {selected.height}
                </dd>
                <dt>{t("gallery.fieldSteps")}</dt>
                <dd>{selected.steps}</dd>
                <dt>{t("gallery.fieldGuidance")}</dt>
                <dd>{selected.guidance}</dd>
                {selected.sampler && (
                  <>
                    <dt>{t("gallery.fieldSampler")}</dt>
                    <dd>{selected.sampler}</dd>
                  </>
                )}
                {selected.negative_prompt && (
                  <>
                    <dt>{t("gallery.fieldNegative")}</dt>
                    <dd>{selected.negative_prompt}</dd>
                  </>
                )}
                {selected.quantization != null && (
                  <>
                    <dt>{t("gallery.fieldQuantization")}</dt>
                    <dd>{selected.quantization}-bit</dd>
                  </>
                )}
                <dt>{t("gallery.fieldTime")}</dt>
                <dd>{selected.generation_time}s</dd>
                {selected.loras?.length > 0 && (
                  <>
                    <dt>{t("gallery.fieldLoras")}</dt>
                    <dd>
                      {selected.loras
                        .map((l) => {
                          const name = l.name || (l.path ? l.path.split("/").pop() : String(l));
                          return l.scale !== undefined ? `${name} (${l.scale})` : name;
                        })
                        .join(", ")}
                    </dd>
                  </>
                )}
              </dl>
              <TagEditor key={`tag-editor-${selected.id}`} item={selected} onSave={(t) => saveTags(selected.id, t)} />
              <RemoveBgProgress active={removingBg} />
              <VectorizeProgress active={isVectorizeActive} />
              {selected.svg_file && (
                <p className="vectorize-result">
                  <a className="action-btn" href={svgUrl(selected.id, true)} download onClick={(event) => { event.preventDefault(); void downloadSvgDocument(selected.id); }}>
                    {t("fill.vectorizeDownloadSvg")}
                  </a>
                  {" "}
                  <a className="action-btn" href={svgUrl(selected.id)} target="_blank" rel="noreferrer" onClick={(event) => { if (!hasRuntimeApiToken()) return; event.preventDefault(); void openSvgDocument(selected.id); }}>
                    {t("fill.vectorizeOpenSvg")}
                  </a>
                  {selected.svg_tokens ? ` · ${selected.svg_tokens} tok @ ${selected.svg_tokens_per_second} tok/s` : ""}
                </p>
              )}
              {copyError && <p className="error" role="alert">{copyError}</p>}
              <ImageActions
                onCopyImage={() => copyImage(selected)}
                onCopyPrompt={copyPrompt}
                onCopySeed={copySeed}
                onReveal={() => handleReveal(selected)}
                onUpscale2={() => handleUpscale(2)}
                onUpscale4={() => handleUpscale(4)}
                onReuse={selected.fill_method !== "moebius-erase" ? () => { onReuse(selected); setSelected(null); } : undefined}
                onFill={() => setFillTarget(selected)}
                onRemoveBg={() => { setRemoveBgError(null); setRemoveBgOpen(true); }}
                removingBg={removingBg}
                onVectorize={handleVectorize}
                vectorizing={isVectorizeActive}
                onSetReference={onSetReference ? () => {
                  const filename = selected.file || `${selected.id}.${selected.format || "png"}`;
                  onSetReference({ path: filename, preview: imageUrl(selected.id) });
                  setSelected(null);
                } : undefined}
                referenceTitle={t("canvas.action.useAsRefTitle", { max: maxReferenceImages })}
                onDownload={() => {
                  /* "Export..." opens a real save panel and writes the file at full
                     resolution, which is the one dependable way out of the app:
                     dragging a card to the Desktop writes a .webloc link stub instead
                     of the image. The <a download> stays as the fallback for the dev
                     server in a browser, where there is no native bridge. */
                  if (hasNativeBridge()) exportImageNatively(selected);
                  else {
                    const a = document.createElement("a");
                    a.href = imageUrl(selected.id);
                    a.download = selected.file || `${selected.id}.${selected.format || "png"}`;
                    a.click();
                  }
                }}
                onDelete={() => {
                  confirmAndDeleteImages([selected.id], t("gallery.deleteConfirm"));
                }}
                isFavorite={Boolean(selected.favorite)}
                onToggleFavorite={() => toggleFavorite(selected.id, !selected.favorite)}
                isBlurred={Boolean(selected.blurred)}
                onToggleBlur={() => toggleBlur(selected.id, !selected.blurred)}
                upscaling={upscaling}
                copied={imageCopied ? "image" : promptCopied ? "prompt" : copied ? "seed" : null}
                revealed={revealed}
              />
              <div className="detail-actions">
                <button type="button" className="action-btn" onClick={() => setSelected(null)}>
                  {t("gallery.closeBtn")}
                </button>
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

function TagEditor({ item, onSave }) {
  const { t } = useI18n();
  const [value, setValue] = useState((item.tags || []).join(", "));
  return (
    <div className="tag-editor">
      <label>
        {t("gallery.tagsLabel")}
        <input value={value} onChange={(e) => setValue(e.target.value)} />
      </label>
      <button onClick={() => onSave(value)}>{t("gallery.saveTags")}</button>
    </div>
  );
}
