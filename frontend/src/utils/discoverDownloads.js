export function isDiscoverDownloadSupported(source, kind) {
  if (!["huggingface", "civitai"].includes(source)) return false;
  const normalizedKind = String(kind || "").toLowerCase();
  if (source === "civitai") {
    return ["checkpoint", "diffusion", "lora"].includes(normalizedKind);
  }
  return ["diffusion", "lora"].includes(normalizedKind);
}
