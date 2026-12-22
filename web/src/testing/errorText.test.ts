import { describe, expect, it } from "vitest";
import {
  boundedErrorText,
  ERROR_TEXT_FALLBACK,
  ERROR_TEXT_TOO_LARGE,
  isErrorTextTooLarge,
  MAX_ERROR_TEXT_BYTES,
  safeErrorMessage,
} from "@/lib/errorText";

describe("safeErrorMessage", () => {
  it("normalizes malformed non-string error payloads without throwing", () => {
    expect(boundedErrorText(undefined)).toBe(ERROR_TEXT_FALLBACK);
    expect(boundedErrorText(null)).toBe(ERROR_TEXT_FALLBACK);
    expect(boundedErrorText({ message: "nested" })).toBe(ERROR_TEXT_FALLBACK);
    expect(boundedErrorText(42)).toBe("42");
    expect(isErrorTextTooLarge(undefined)).toBe(false);
    expect(safeErrorMessage(null, "fallback")).toBe("fallback");
  });

  it("keeps error text at or below 100 KiB", () => {
    const below = "x".repeat(MAX_ERROR_TEXT_BYTES - 1);
    const atLimit = "x".repeat(MAX_ERROR_TEXT_BYTES);

    expect(safeErrorMessage(new Error(below), "fallback")).toBe(below);
    expect(safeErrorMessage(new Error(atLimit), "fallback")).toBe(atLimit);
  });

  it("replaces text above 100 KiB before rendering", () => {
    const above = "x".repeat(MAX_ERROR_TEXT_BYTES + 1);

    expect(safeErrorMessage(new Error(above), "fallback")).toBe(ERROR_TEXT_TOO_LARGE);
    expect(safeErrorMessage(above, "fallback")).toBe(ERROR_TEXT_TOO_LARGE);
  });

  it("measures multibyte text by UTF-8 bytes", () => {
    const multibyte = "é".repeat(MAX_ERROR_TEXT_BYTES / 2 + 1);

    expect(multibyte.length).toBeLessThan(MAX_ERROR_TEXT_BYTES);
    expect(safeErrorMessage(multibyte, "fallback")).toBe(ERROR_TEXT_TOO_LARGE);
  });
});
