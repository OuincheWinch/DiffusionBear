export function formatMaskCoverage(percent) {
  return percent > 0 && percent < 0.05 ? "<0.1" : percent.toFixed(1);
}

export function shouldShowLargeEraseMaskHint(erase, percent) {
  return erase && percent > 20;
}
