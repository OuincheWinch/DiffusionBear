export const MAX_ENHANCER_PROMPT_BYTES = 16 * 1024;

export function utf8ByteLength(value) {
  return new TextEncoder().encode(String(value ?? "")).length;
}
