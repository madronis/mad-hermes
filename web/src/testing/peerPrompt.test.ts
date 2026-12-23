import { describe, expect, it } from "vitest";
import {
  attachmentRefLabel,
  attachmentRefPath,
  boundedPeerAttachmentRefs,
  hasPeerUserPrompt,
  MAX_PEER_PROMPT_ATTACHMENT_REFS,
  MAX_PEER_PROMPT_ATTACHMENT_REF_CHARS,
  MAX_PEER_PROMPT_TEXT_CHARS,
  mergeAttachmentRefs,
  messageSubmissionId,
  splitLeadingAttachmentRefs,
} from "@/lib/peerPrompt";

describe("peer prompt wire bounds", () => {
  it("keeps only bounded, well-formed, deduplicated attachment refs", () => {
    const refs = boundedPeerAttachmentRefs([
      "@image:`/tmp/err 1.png`",
      "@file:/tmp/trace.log",
      "@file:/tmp/trace.log",
      "not-a-reference",
      42,
      "",
      `@image:/tmp/${"y".repeat(MAX_PEER_PROMPT_ATTACHMENT_REF_CHARS)}.png`,
    ]);
    expect(refs).toEqual(["@image:`/tmp/err 1.png`", "@file:/tmp/trace.log"]);
    expect(boundedPeerAttachmentRefs(null)).toEqual([]);
    expect(boundedPeerAttachmentRefs({ refs: [] })).toEqual([]);
  });

  it("caps how many refs one frame may carry", () => {
    const many = Array.from(
      { length: MAX_PEER_PROMPT_ATTACHMENT_REFS + 6 },
      (_, index) => `@image:/tmp/shot-${index}.png`,
    );
    const refs = boundedPeerAttachmentRefs(many);
    expect(refs).toHaveLength(MAX_PEER_PROMPT_ATTACHMENT_REFS);
    expect(refs.at(-1)).toBe(`@image:/tmp/shot-${MAX_PEER_PROMPT_ATTACHMENT_REFS - 1}.png`);
  });

  it("merges extracted and wire refs without duplicates", () => {
    expect(
      mergeAttachmentRefs(["@image:/tmp/a.png"], ["@image:/tmp/a.png", "@file:/tmp/b.log"]),
    ).toEqual(["@image:/tmp/a.png", "@file:/tmp/b.log"]);
  });

  it("lifts only a leading block of whole ref lines", () => {
    expect(
      splitLeadingAttachmentRefs(
        "@image:/tmp/one.png\n@file:`/tmp/two files.log`:10-20\nCheck both",
      ),
    ).toEqual({
      refs: ["@image:/tmp/one.png", "@file:`/tmp/two files.log`:10-20"],
      text: "Check both",
    });

    // An inline ref is the user's prose, not a leading paste block.
    expect(splitLeadingAttachmentRefs("look at @image:/tmp/one.png please")).toEqual({
      refs: [],
      text: "look at @image:/tmp/one.png please",
    });

    // An unterminated quote is not a reference line.
    expect(splitLeadingAttachmentRefs('@image:"/tmp/one.png\nnext')).toEqual({
      refs: [],
      text: '@image:"/tmp/one.png\nnext',
    });
  });

  it("reads a ref's path and label without its prefix, quotes, or range", () => {
    expect(attachmentRefPath("@image:`/tmp/err 1.png`")).toBe("/tmp/err 1.png");
    expect(attachmentRefPath("@file:/tmp/trace.log:10-50")).toBe("/tmp/trace.log");
    expect(attachmentRefLabel("@image:`/tmp/err 1.png`")).toBe("err 1.png");
    expect(attachmentRefLabel("@file:C:\\work\\trace.log")).toBe("trace.log");
  });

  it("recognizes only frames that carry a public prompt field", () => {
    expect(hasPeerUserPrompt({})).toBe(false);
    expect(hasPeerUserPrompt({ user_text: "   " })).toBe(false);
    expect(hasPeerUserPrompt({ user_text: "hello" })).toBe(true);
    expect(hasPeerUserPrompt({ user_attachment_refs: ["@image:/tmp/a.png"] })).toBe(true);
    expect(hasPeerUserPrompt({ user_submission_id: "sub-1" })).toBe(true);
    expect(hasPeerUserPrompt({ user_prompt_deferred: true })).toBe(true);
    expect(hasPeerUserPrompt({ user_prompt_batch: true })).toBe(true);
    expect(MAX_PEER_PROMPT_TEXT_CHARS).toBe(65_536);
  });

  it("reads a stored row's submission identity from its display metadata", () => {
    expect(
      messageSubmissionId({
        role: "user",
        content: "stored",
        created_at: "2026-01-01T00:00:00Z",
        display_metadata: { submission_id: " sub-stored " },
      }),
    ).toBe("sub-stored");
    expect(
      messageSubmissionId({
        role: "user",
        content: "live",
        submission_id: "sub-live",
        display_metadata: { submission_id: "sub-stored" },
        created_at: "2026-01-01T00:00:00Z",
      }),
    ).toBe("sub-live");
    expect(
      messageSubmissionId({
        role: "user",
        content: "none",
        created_at: "2026-01-01T00:00:00Z",
      }),
    ).toBe("");
  });
});
