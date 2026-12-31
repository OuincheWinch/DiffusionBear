const CIVITAI_HOST = /(^|\.)civitai\.(com|red|green)$/i;
const API_OR_DOWNLOAD = /(?:^|\/)(?:api|resolve|downloads?|raw|lfs)(?:\/|$)|\.(?:ckpt|safetensors|gguf|pt|pth|bin|onnx|zip|gz|tar|dmg|pkg|webm|mp4|png|jpe?g|webp|pdf|py)$/i;

export function withOutboundAppUrl(value) {
  if (typeof value !== "string" || !/^https?:\/\//i.test(value)) return value;
  try {
    const url = new URL(value);
    if (API_OR_DOWNLOAD.test(url.pathname) || /(?:^api\.|^cdn\.|^localhost$|\.ts\.net$|^\d|^\[)/i.test(url.hostname) || url.port || url.searchParams.has("download")) {
      return value;
    }
    if (CIVITAI_HOST.test(url.hostname)) url.searchParams.delete("ref_code");
    url.searchParams.set("utm_source", "diffusionbear.com");
    url.searchParams.set("utm_medium", "app");
    return url.href;
  } catch {
    return value;
  }
}
