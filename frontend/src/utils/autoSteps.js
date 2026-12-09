export function autoStepsForModel(modelInfo, referenceImages = []) {
  const fallback = Number(modelInfo?.default_steps ?? modelInfo?.presets?.[0]?.steps ?? 4);
  const conditional = modelInfo?.conditional_default_steps;
  if (!conditional) return fallback;
  const hasReference = (referenceImages || []).some((image) => {
    if (typeof image === "string") return image.trim().length > 0;
    return typeof image?.path === "string" && image.path.trim().length > 0;
  });
  const value = hasReference ? conditional.reference : conditional.text_to_image;
  return Number(value) || fallback;
}

export function explicitStepsPayload(steps, stepsIsAuto) {
  return stepsIsAuto ? undefined : Number(steps);
}
