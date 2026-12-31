export function apiErrorMessage(detail, t) {
  if (detail?.code === "model_integrity_repair_required" && typeof t === "function") {
    return t("generate.integrity.repairRequired");
  }
  if (typeof detail === "string") return detail;
  if (Array.isArray(detail)) {
    const messages = detail
      .map((item) => {
        const location = Array.isArray(item?.loc)
          ? item.loc.filter((part) => part !== "body" && part !== "query" && part !== "path").join(".")
          : "";
        const message = item?.msg || item?.message;
        if (!message) return "";
        return location ? `${location}: ${message}` : message;
      })
      .filter(Boolean);
    return messages.length ? messages.join("; ") : null;
  }
  if (detail && typeof detail === "object") {
    return typeof detail.message === "string" ? detail.message : JSON.stringify(detail);
  }
  return null;
}

export function errorDetailForNextError(nextError, detail, currentDetail) {
  if (typeof nextError === "function") return currentDetail;
  return detail && typeof detail === "object" && !Array.isArray(detail) ? detail : null;
}

export function modelRepairNavigationDetail(modelId) {
  return {
    action: "tab",
    tab: "models",
    section: "installed",
    modelId,
  };
}
