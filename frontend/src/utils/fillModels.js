const FILL_MODEL_STORAGE_KEY = "diffusionbear.lastFillModel";

export function readFillModel() {
  try {
    return globalThis.localStorage?.getItem(FILL_MODEL_STORAGE_KEY) || null;
  } catch {
    return null;
  }
}

export function rememberFillModel(id) {
  try {
    globalThis.localStorage?.setItem(FILL_MODEL_STORAGE_KEY, id);
  } catch {
    // Fill still works when storage is unavailable.
  }
}

export function getFillModels(models, engines) {
  const byId = new Map(models.map((model) => [model.id, model]));
  return engines.flatMap((engine) => {
    const model = byId.get(engine.id);
    return model ? [{ ...model, fillSteps: engine.default_steps }] : [];
  }).sort((a, b) => Number(b.installed === true) - Number(a.installed === true));
}

export function defaultFillModel(models, lastPicked, fallback) {
  const installed = models.filter((model) => model.installed === true);
  return installed.find((model) => model.id === lastPicked)
    || installed[0]
    || models.find((model) => model.id === fallback)
    || models[0];
}
