import { describe, expect, it } from "vitest";
import type { Message } from "@/api/types";
import {
  appendPeerUserPrompt,
  hasExistingTurnPrompt,
  peerPromptDefersHydration,
} from "@/state/peerPrompts";

const START = {
  session_id: "s-peer",
  turn_id: "turn-peer-1",
  user_text: "Look at these two error screenshots",
  user_attachment_refs: ["@image:`/tmp/err 1.png`", "@file:/tmp/trace.log"],
  user_submission_id: "sub-phone-1",
};

function storedUserRow(submissionId: string): Message {
  return {
    role: "user",
    content: "stored prompt",
    message_uid: "stored-uid",
    display_metadata: { submission_id: submissionId },
    created_at: "2026-01-01T00:00:00Z",
  };
}

describe("peer user prompt rendering", () => {
  it("appends one live bubble with its bounded attachment refs", () => {
    const first = appendPeerUserPrompt([], START, "2026-01-01T00:00:01Z", false);
    expect(first.appended).toBe(true);
    expect(first.messages).toEqual([
      {
        role: "user",
        content: START.user_text,
        message_uid: "user-sub-phone-1",
        submission_id: "sub-phone-1",
        attachment_refs: ["@image:`/tmp/err 1.png`", "@file:/tmp/trace.log"],
        created_at: "2026-01-01T00:00:01Z",
      },
    ]);

    // A re-sent frame of the same turn never paints a second row.
    const replayed = appendPeerUserPrompt(
      first.messages,
      START,
      "2026-01-01T00:00:02Z",
      false,
    );
    expect(replayed.appended).toBe(false);
    expect(replayed.messages).toHaveLength(1);
  });

  it("keeps identical prompts from different submissions as separate rows", () => {
    const first = appendPeerUserPrompt([], START, "2026-01-01T00:00:01Z", false);
    const second = appendPeerUserPrompt(
      first.messages,
      { ...START, turn_id: "turn-peer-2", user_submission_id: "sub-phone-2" },
      "2026-01-01T00:00:02Z",
      false,
    );
    expect(second.appended).toBe(true);
    expect(second.messages.map((message) => message.message_uid)).toEqual([
      "user-sub-phone-1",
      "user-sub-phone-2",
    ]);
  });

  it("never duplicates this window's own optimistic prompt bubble", () => {
    const optimistic: Message = {
      role: "user",
      content: "typed here",
      created_at: "2026-01-01T00:00:00Z",
    };
    const whileAwaiting = appendPeerUserPrompt(
      [optimistic],
      { ...START, user_submission_id: undefined, user_attachment_refs: undefined },
      "2026-01-01T00:00:01Z",
      true,
    );
    expect(whileAwaiting.appended).toBe(false);
    expect(whileAwaiting.messages).toHaveLength(1);

    // A peer prompt that names a different submission is not ours to dedupe
    // while the tail is a stored row.
    const stored = appendPeerUserPrompt(
      [storedUserRow("sub-other")],
      START,
      "2026-01-01T00:00:01Z",
      false,
    );
    expect(stored.appended).toBe(true);
  });

  it("matches a stored row by its recorded submission identity", () => {
    expect(hasExistingTurnPrompt([storedUserRow("sub-phone-1")], "sub-phone-1", false)).toBe(true);
    expect(hasExistingTurnPrompt([storedUserRow("sub-other")], "sub-phone-1", false)).toBe(false);
  });

  it("reports deferred prompts instead of painting a partial bubble", () => {
    const deferred = appendPeerUserPrompt(
      [],
      { ...START, user_text: undefined, user_prompt_deferred: true, user_prompt_batch: true },
      "2026-01-01T00:00:01Z",
      false,
    );
    expect(deferred.appended).toBe(false);
    expect(deferred.messages).toEqual([]);
    expect(deferred.deferred).toBe(true);
    expect(deferred.deferredBatch).toBe(true);
    expect(peerPromptDefersHydration({ session_id: "s-peer", user_prompt_deferred: true })).toBe(
      true,
    );
    expect(peerPromptDefersHydration({ session_id: "s-peer", user_prompt_batch: true })).toBe(true);
    expect(peerPromptDefersHydration({ session_id: "s-peer", user_text: "hi" })).toBe(false);
  });

  it("lifts a leading ref block and merges it with the wire refs", () => {
    const appended = appendPeerUserPrompt(
      [],
      {
        ...START,
        user_text: "@image:/tmp/one.png\n@file:/tmp/two.log\n\nPlease review both",
        user_attachment_refs: ["@image:/tmp/one.png", "@image:/tmp/three.png"],
      },
      "2026-01-01T00:00:01Z",
      false,
    );
    expect(appended.messages.map((message) => message.content)).toEqual(["Please review both"]);
    expect(appended.messages[0]?.attachment_refs).toEqual([
      "@image:/tmp/one.png",
      "@file:/tmp/two.log",
      "@image:/tmp/three.png",
    ]);
  });

  it("ignores producer-notice and hidden starts", () => {
    expect(
      appendPeerUserPrompt([], { ...START, display_kind: "process_complete" }, "now", false)
        .appended,
    ).toBe(false);
  });

  it("drops an empty peer prompt frame", () => {
    const empty = appendPeerUserPrompt(
      [],
      { session_id: "s-peer", turn_id: "turn-empty" },
      "2026-01-01T00:00:01Z",
      false,
    );
    expect(empty.appended).toBe(false);
    expect(empty.messages).toEqual([]);
  });

  it("never takes the projected queued-prompt namespace for a real drain", () => {
    const appended = appendPeerUserPrompt(
      [],
      {
        ...START,
        user_submission_id: "queued-17",
        user_attachment_refs: undefined,
      },
      "2026-01-01T00:00:01Z",
      false,
    );
    expect(appended.messages.map((message) => message.message_uid)).toEqual([
      "user-peer-turn-peer-1",
    ]);
  });

  it("falls back to a session-scoped id for a legacy frame without identities", () => {
    const appended = appendPeerUserPrompt(
      [],
      { session_id: "s-peer", user_text: "legacy peer prompt" },
      "2026-01-01T00:00:01Z",
      false,
    );
    expect(appended.messages.map((message) => message.message_uid)).toEqual([
      "user-peer-s-peer-2026-01-01T00:00:01Z",
    ]);
  });
});
