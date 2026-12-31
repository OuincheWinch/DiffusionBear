export const MAX_SAFE_SEED = Number.MAX_SAFE_INTEGER;

export function isValidSeed(value) {
  if (value == null || String(value).trim() === "") return true;
  const seed = Number(value);
  return Number.isSafeInteger(seed) && seed >= 0 && seed <= MAX_SAFE_SEED;
}

export function incrementSeedValue(value, delta) {
  if (value == null || String(value).trim() === "") return String(delta);
  const current = Number(value);
  if (!Number.isSafeInteger(current) || current < 0 || current > MAX_SAFE_SEED) {
    return value;
  }
  const next = current + delta;
  return Number.isSafeInteger(next) && next <= MAX_SAFE_SEED ? String(next) : value;
}
