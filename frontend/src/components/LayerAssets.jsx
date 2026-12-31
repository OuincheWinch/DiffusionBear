import { useEffect, useRef, useState } from "react";
import { layerImageUrl } from "../api";
import { useI18n } from "../i18n/I18nContext";

function cleanLayerFiles(value) {
  if (!Array.isArray(value)) return [];
  return value
    .map((name) => String(name || ""))
    .filter((name) => name && !name.includes("/") && !name.includes("\\"));
}

function layerLabel(filename, index, fallback) {
  const stem = filename.replace(/\.png$/i, "");
  const match = stem.match(/(\d+)$/);
  if (!match) return stem || `${fallback} ${index + 1}`;
  return `${fallback} ${Number.parseInt(match[1], 10)}`;
}

export default function LayerAssets({ image, blurred = false, onReveal = null }) {
  const { t } = useI18n();
  const [preview, setPreview] = useState(null);
  const closeButtonRef = useRef(null);
  const triggerRef = useRef(null);
  useEffect(() => {
    if (!preview) return undefined;
    closeButtonRef.current?.focus();
    const closeOnEscape = (event) => {
      if (event.key !== "Escape") return;
      event.stopPropagation();
      setPreview(null);
    };
    window.addEventListener("keydown", closeOnEscape, true);
    return () => {
      window.removeEventListener("keydown", closeOnEscape, true);
      triggerRef.current?.focus?.();
    };
  }, [preview]);

  if (!image?.id || image.task !== "layer-decompose") return null;
  const layerFiles = cleanLayerFiles(image.layer_files);
  if (!layerFiles.length) return null;

  const compositeFile = String(image.composite_file || "composite.png");
  const assets = [
    {
      filename: compositeFile,
      label: t("gallery.layerAssetsComposite"),
      key: "composite",
    },
    ...layerFiles.map((filename, index) => ({
      filename,
      label: layerLabel(filename, index, t("gallery.layerAssetsLayer")),
      key: `${index}-${filename}`,
    })),
  ];

  const openAsset = (asset, trigger) => {
    if (blurred) {
      onReveal?.();
      return;
    }
    triggerRef.current = trigger || null;
    setPreview({ ...asset, imageId: image.id });
  };
  const activePreview = preview?.imageId === image.id ? preview : null;

  return (
    <section className="layer-assets" aria-label={t("gallery.layerAssetsTitle")}>
      <div className="layer-assets-header">
        <span className="layer-assets-title">{t("gallery.layerAssetsTitle")}</span>
        <span className="layer-assets-count">
          {t("gallery.layerAssetsCount", { count: layerFiles.length })}
        </span>
      </div>
      <div className="layer-assets-grid">
        {assets.map((asset) => {
          const url = layerImageUrl(image.id, asset.filename);
          return (
            <button
              key={asset.key}
              type="button"
              className="layer-asset-card"
              title={blurred ? t("gallery.clickToUnblur") : asset.filename}
              onClick={(event) => openAsset(asset, event.currentTarget)}
              onAuxClick={(event) => {
                if (event.button !== 1) return;
                event.preventDefault();
                openAsset(asset, event.currentTarget);
              }}
            >
              <img className={`layer-asset-img alpha-checkerboard${blurred ? " layer-asset-img-blurred" : ""}`} src={url} alt={asset.label} loading="lazy" />
              <span className="layer-asset-label">{asset.label}</span>
            </button>
          );
        })}
      </div>
      {activePreview && (
        <div className="layer-preview-backdrop" role="dialog" aria-modal="true" aria-label={activePreview.label} onClick={() => setPreview(null)}>
          <button ref={closeButtonRef} type="button" className="layer-preview-close" aria-label={t("gallery.closeBtn")} onClick={() => setPreview(null)}>×</button>
          <img
            className="layer-preview-img alpha-checkerboard"
            src={layerImageUrl(image.id, activePreview.filename)}
            alt={activePreview.label}
            onClick={(event) => event.stopPropagation()}
          />
          <span className="layer-preview-label">{activePreview.label}</span>
        </div>
      )}
    </section>
  );
}
