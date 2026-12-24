/**
 * Peer-client user prompt rendering for the live dashboard.
 *
 * When another client starts a turn on the session this window is watching,
 * its `message.start` carries the public prompt fields. This module appends the
 * matching user bubble exactly once: an id from the submission id or turn id
 * wins, a re-sent frame is ignored, and a prompt this window already painted
 * optimistically is never duplicated.
 */

import type { Message } from "@/api/types";
import {
  mergeAttachmentRefs,
  messageSubmissionId,
  splitLeadingAttachmentRefs,
} from "@/lib/peerPrompt";

/** Public prompt fields plus the frame identity needed to dedupe the bubble. */
export interface PeerUserPromptStart {
  session_id: string;
  turn_id?: string;
  display_kind?: string;
  user_text?: string;
  user_attachment_refs?: string[];
  user_submission_id?: string;
  user_prompt_deferred?: boolean;
  user_prompt_batch?: boolean;
}

export interface PeerPromptAppendResult {
  messages: Message[];
  appended: boolean;
  /** The frame deferred its prompt; hydrate stored history on settle. */
  deferred: boolean;
  /** The deferred prompt joins several sends into one stored row. */
  deferredBatch: boolean;
}

/** Whether this frame must be followed by a stored-history read at settle. */
export function peerPromptDefersHydration(start: PeerUserPromptStart): boolean {
  return start.user_prompt_deferred === true || start.user_prompt_batch === true;
}

/**
 * Whether the transcript already holds the prompt this `message.start`
 * describes. A prompt bubble this window painted optimistically has no stored
 * identity (no `message_uid`), so it matches only while this window is awaiting
 * its own turn start; a stored row matches by submission identity.
 */
export function hasExistingTurnPrompt(
  messages: readonly Message[],
  submissionId: string,
  awaitingLocalStart: boolean,
): boolean {
  if (submissionId) {
    const expectedId = `user-${submissionId}`;
    for (let index = messages.length - 1; index >= 0; index -= 1) {
      const message = messages[index];
      if (!message) {
        continue;
      }
      if (
        message.role === "user" &&
        (message.message_uid === expectedId || messageSubmissionId(message) === submissionId)
      ) {
        return true;
      }
    }
  }

  for (let index = messages.length - 1; index >= 0; index -= 1) {
    const message = messages[index];
    if (!message) {
      continue;
    }

    if (message.display_kind === "hidden") {
      continue;
    }

    if (message.role === "user") {
      return matchesTailUserBubble(message, submissionId, awaitingLocalStart);
    }

    if (awaitingLocalStart && message.role === "system") {
      continue;
    }

    return false;
  }

  return false;
}

function matchesTailUserBubble(
  message: Message,
  submissionId: string,
  awaitingLocalStart: boolean,
): boolean {
  const uid = message.message_uid ?? "";
  const isProjection = uid.startsWith("user-queued-") || uid.startsWith("user-inflight-");
  const bubbleSubmission = messageSubmissionId(message);
  const hasStoredIdentity = Boolean(uid);

  if (awaitingLocalStart) {
    if (
      submissionId &&
      hasStoredIdentity &&
      bubbleSubmission &&
      bubbleSubmission !== submissionId
    ) {
      return false;
    }

    return true;
  }

  return !hasStoredIdentity && (!submissionId || isProjection);
}

/**
 * Append a visible user bubble for a peer client's prompt. A no-op when the
 * frame defers, is a producer notice, or the prompt is already on screen.
 */
export function appendPeerUserPrompt(
  messages: Message[],
  start: PeerUserPromptStart,
  occurredAt: string,
  awaitingLocalStart: boolean,
): PeerPromptAppendResult {
  const deferred = start.user_prompt_deferred === true;
  const deferredBatch = start.user_prompt_batch === true;
  const unchanged = { messages, appended: false, deferred, deferredBatch };

  if (start.display_kind || deferred) {
    return unchanged;
  }

  const submissionId = (start.user_submission_id ?? "").trim();
  const messageId = peerPromptMessageId(start, submissionId, occurredAt);

  if (messages.some((message) => message.message_uid === messageId)) {
    return unchanged;
  }

  if (hasExistingTurnPrompt(messages, submissionId, awaitingLocalStart)) {
    return unchanged;
  }

  const rawText = typeof start.user_text === "string" ? start.user_text : "";
  const wireRefs = start.user_attachment_refs ?? [];
  const extracted = rawText
    ? splitLeadingAttachmentRefs(rawText)
    : { refs: [] as string[], text: "" };
  const attachmentRefs = mergeAttachmentRefs(extracted.refs, wireRefs);
  const text = extracted.text;

  if (!text.trim() && attachmentRefs.length === 0) {
    return unchanged;
  }

  const bubble: Message = {
    role: "user",
    content: text,
    message_uid: messageId,
    created_at: occurredAt,
    ...(submissionId ? { submission_id: submissionId } : {}),
    ...(attachmentRefs.length > 0 ? { attachment_refs: attachmentRefs } : {}),
  };

  return {
    messages: [...messages, bubble],
    appended: true,
    deferred: false,
    deferredBatch: false,
  };
}

function peerPromptMessageId(
  start: PeerUserPromptStart,
  submissionId: string,
  occurredAt: string,
): string {
  // `queued-*` submission ids belong to a projected next-turn placeholder, so
  // a real drain's bubble must never take that namespace.
  if (submissionId && !submissionId.startsWith("queued-")) {
    return `user-${submissionId}`;
  }

  const turnId = (start.turn_id ?? "").trim();

  if (turnId) {
    return `user-peer-${turnId}`;
  }

  return `user-peer-${start.session_id}-${occurredAt}`;
}
