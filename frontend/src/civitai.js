import { withOutboundAppUrl } from "./utils/outboundLinks.js";

const CIVITAI_ORIGIN = "https://civitai.com";

export function civitaiModelUrl(modelId, versionId) {
  const id = String(modelId || "").trim();
  const url = new URL(`/models/${encodeURIComponent(id)}`, CIVITAI_ORIGIN);
  const version = String(versionId || "").trim();
  if (version) url.searchParams.set("modelVersionId", version);
  return withOutboundAppUrl(url.href);
}
