/**
 * Public peer-prompt contract helpers.
 *
 * A `message.start` for a visible human turn can carry the prompt fields a
 * viewer that did not submit the turn needs: the text, bounded `@image:` /
 * `@file:` refs, the submitter's submission id, and deferral markers. These
 * helpers bound and format that data on the client, matching
 * `crates/hermes-core/src/peer_prompt.rs`, so a hostile or buggy frame can
 * never grow the transcript without limit.
 */

import type { Message } from "@/api/types";

export const MAX_PEER_PROMPT_TEXT_CHARS = 65_536;
export const MAX_PEER_PROMPT_ATTACHMENT_REFS = 32;
export const MAX_PEER_PROMPT_ATTACHMENT_REF_CHARS = 4_096;

const ATTACHMENT_REF_PREFIX = /^@(?:image|file):/;
const ATTACHMENT_REF_RANGE = /^:\d+(?:-\d+)?$/;

/** Public human-prompt fields carried on a `message.start` frame. */
export interface PeerUserPromptFields {
  user_text?: string;
  user_attachment_refs?: string[];
  user_submission_id?: string;
  user_prompt_deferred?: boolean;
  user_prompt_batch?: boolean;
}

/** True when the frame names any public human-prompt field. */
export function hasPeerUserPrompt(fields: PeerUserPromptFields): boolean {
  return Boolean(
    (fields.user_text ?? "").trim() ||
      (fields.user_attachment_refs?.length ?? 0) > 0 ||
      (fields.user_submission_id ?? "").trim() ||
      fields.user_prompt_deferred === true ||
      fields.user_prompt_batch === true,
  );
}

/** Keep only well-formed, bounded, deduplicated attachment refs. */
export function boundedPeerAttachmentRefs(value: unknown): string[] {
  if (!Array.isArray(value)) {
    return [];
  }
  const refs: string[] = [];
  const seen = new Set<string>();
  for (const item of value) {
    if (refs.length >= MAX_PEER_PROMPT_ATTACHMENT_REFS) {
      break;
    }
    if (typeof item !== "string") {
      continue;
    }
    const ref = item.trim();
    if (
      !ref ||
      ref.length > MAX_PEER_PROMPT_ATTACHMENT_REF_CHARS ||
      seen.has(ref) ||
      !ATTACHMENT_REF_PREFIX.test(ref)
    ) {
      continue;
    }
    seen.add(ref);
    refs.push(ref);
  }
  return refs;
}

/** Merge refs lifted from the text with the refs the gateway carried. */
export function mergeAttachmentRefs(
  extracted: readonly string[],
  wire: readonly string[],
): string[] {
  const merged: string[] = [];
  const seen = new Set<string>();
  for (const candidate of [...extracted, ...wire]) {
    if (merged.length >= MAX_PEER_PROMPT_ATTACHMENT_REFS) {
      break;
    }
    const ref = candidate.trim();
    if (
      !ref ||
      ref.length > MAX_PEER_PROMPT_ATTACHMENT_REF_CHARS ||
      seen.has(ref) ||
      !ATTACHMENT_REF_PREFIX.test(ref)
    ) {
      continue;
    }
    seen.add(ref);
    merged.push(ref);
  }
  return merged;
}

/**
 * Lift a leading block of bare attachment-ref lines off a user prompt, matching
 * how the desktop renders a paste block below its bubble instead of inline.
 * Only whole leading lines are lifted; an inline ref stays in the text.
 */
export function splitLeadingAttachmentRefs(text: string): { refs: string[]; text: string } {
  const lines = text.trimStart().split("\n");
  const refs: string[] = [];
  while (lines.length > 0 && refs.length < MAX_PEER_PROMPT_ATTACHMENT_REFS) {
    const line = lines[0];
    if (!line || !isAttachmentRefLine(line)) {
      break;
    }
    refs.push(line.trim());
    lines.shift();
  }
  return refs.length > 0 ? { refs, text: lines.join("\n").trim() } : { refs, text };
}

function isAttachmentRefLine(line: string): boolean {
  const trimmed = line.trim();
  if (!ATTACHMENT_REF_PREFIX.test(trimmed)) {
    return false;
  }
  const value = trimmed.slice(trimmed.indexOf(":") + 1);
  if (!value || value.length > MAX_PEER_PROMPT_ATTACHMENT_REF_CHARS) {
    return false;
  }
  const quote = value[0];
  if (quote === "`" || quote === '"' || quote === "'") {
    const close = value.indexOf(quote, 1);
    if (close < 0) {
      return false;
    }
    const rest = value.slice(close + 1);
    return rest === "" || ATTACHMENT_REF_RANGE.test(rest);
  }
  return !/\s/.test(value);
}

/** The path a ref names, without its prefix, quotes, or line range. */
export function attachmentRefPath(ref: string): string {
  const value = ref.trim().replace(ATTACHMENT_REF_PREFIX, "");
  const quote = value[0];
  if ((quote === "`" || quote === '"' || quote === "'") && value.length >= 2) {
    const close = value.indexOf(quote, 1);
    if (close > 0) {
      return value.slice(1, close);
    }
  }
  return value.replace(/:\d+(?:-\d+)?$/, "");
}

/** A short, readable label for one attachment ref. */
export function attachmentRefLabel(ref: string): string {
  const path = attachmentRefPath(ref);
  const name = path.split(/[\\/]/).pop() ?? "";
  return name || path || ref;
}

/** The submission identity a message carries, from its bubble or stored row. */
export function messageSubmissionId(message: Message): string {
  const direct = typeof message.submission_id === "string" ? message.submission_id.trim() : "";
  if (direct) {
    return direct;
  }
  const metadata = message.display_metadata;
  if (metadata && typeof metadata.submission_id === "string") {
    return metadata.submission_id.trim();
  }
  return "";
}
