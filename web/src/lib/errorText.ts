/** Maximum UTF-8 size of error text the dashboard will inspect or render. */
export const MAX_ERROR_TEXT_BYTES = 100 * 1024;

/** Stable fallback used instead of parsing or rendering oversized error text. */
export const ERROR_TEXT_TOO_LARGE = "The error message was too large to show.";

/** Stable fallback for malformed or non-string error payloads. */
export const ERROR_TEXT_FALLBACK = "Request failed";

function normalizeErrorText(value: unknown, fallback: string): string {
  if (typeof value === "string") {
    return value;
  }
  if (typeof value === "number" || typeof value === "boolean" || typeof value === "bigint") {
    return String(value);
  }
  return fallback;
}

/** Check the byte limit before any regex, trimming, or classification reads error text. */
export function isErrorTextTooLarge(text: unknown): boolean {
  if (typeof text !== "string") {
    return false;
  }
  if (text.length > MAX_ERROR_TEXT_BYTES) {
    return true;
  }
  return new TextEncoder().encode(text).byteLength > MAX_ERROR_TEXT_BYTES;
}

/** Return bounded error text suitable for rendering, even for malformed payloads. */
export function boundedErrorText(
  text: unknown,
  fallback: string = ERROR_TEXT_FALLBACK,
): string {
  const fallbackText =
    typeof fallback === "string" && fallback.length > 0 ? fallback : ERROR_TEXT_FALLBACK;
  const normalized = normalizeErrorText(text, fallbackText);
  return isErrorTextTooLarge(normalized) ? ERROR_TEXT_TOO_LARGE : normalized;
}

/** Extract a bounded message without exposing oversized Error or string payloads. */
export function safeErrorMessage(error: unknown, fallback: string): string {
  if (error instanceof Error) {
    return boundedErrorText(error.message, fallback);
  }
  if (typeof error === "string") {
    return boundedErrorText(error, fallback);
  }
  return boundedErrorText(fallback, ERROR_TEXT_FALLBACK);
}
