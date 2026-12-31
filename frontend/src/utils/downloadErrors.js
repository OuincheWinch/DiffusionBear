const ERROR_CODE = /(?:^|:\s*)([A-Z][A-Z0-9_]+):/;

export function downloadErrorCode(download) {
  const explicit = typeof download?.error_code === "string" ? download.error_code.trim() : "";
  if (explicit) return explicit;
  const match = ERROR_CODE.exec(String(download?.error || ""));
  return match?.[1] || null;
}

export function isCivitaiPaidAccess(download) {
  if (downloadErrorCode(download) === "CIVITAI_PAID_ACCESS") return true;
  const text = `${download?.error || ""} ${download?.status_text || ""}`.toLowerCase();
  return /requires buzz|requires paid access|paid access required|paid licen[cs]e/.test(text);
}

export function isHfGatedAccess(download) {
  return downloadErrorCode(download) === "HF_GATED";
}

export function isAuthRequired(download) {
  return ["AUTH_REQUIRED", "HF_TOKEN_REQUIRED"].includes(downloadErrorCode(download));
}

const MODEL_ERROR_CLASSES = ["unavailable", "network", "disk", "unknown"];

export function modelDownloadErrorClass(download) {
  const code = typeof download?.error_class === "string" ? download.error_class.trim() : "";
  return MODEL_ERROR_CLASSES.includes(code) ? code : null;
}

// hf_service raises curated errors whose message IS the recovery instruction
// ("Hugging Face repository 'x' is gated. Accept its licence on Hugging Face,
// then retry" / "requires authentication"). Those must always display verbatim:
// replacing them with the generic class message strands the user without the
// steps that make a retry succeed.
export function isCuratedHfAccessError(download) {
  const text = String(download?.error || "");
  return /is gated\.|requires authentication|denied access/i.test(text);
}

/**
 * Single display priority for a failed model download, compact and non-compact:
 *   (a) curated gated/auth error -> the raw record (main's behavior: it carries instructions)
 *   (b) error_class "unavailable" -> the translated class message, never error_hint
 *       (a non-curated 401/404 hint would at best be absent, at worst talk about
 *       login or tokens, which is wrong for a not-yet-public repo)
 *   (c) error_hint when the backend produced one
 *   (d) the translated class message for any other class
 *   (e) the raw error text
 */
export function modelDownloadFailureReason(task, t) {
  if (!task || task.status !== "error") return null;
  if (isHfGatedAccess(task) || isAuthRequired(task) || isCuratedHfAccessError(task)) {
    return task.error_hint || task.error || null;
  }
  const errorClass = modelDownloadErrorClass(task);
  if (errorClass === "unavailable") return t(`installer.downloadError.${errorClass}`);
  if (task.error_hint) return task.error_hint;
  if (errorClass) return t(`installer.downloadError.${errorClass}`);
  return task.error || null;
}
