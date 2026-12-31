export function submitGalleryFill(api, imageId, { mask, prompt, engine, steps, eraseModel, token }) {
  return api(`/api/images/${imageId}/fill`, {
    method: "POST",
    body: JSON.stringify(eraseModel
      ? { mask, model: eraseModel, token }
      : { mask, prompt: prompt.trim(), model: engine || undefined, steps, token }),
  });
}
