import { describe, expect, it } from "vitest";
import type { Message } from "@/api/types";
import {
  MAX_CACHED_MESSAGE_FIELD_CHARS,
  MAX_CACHED_MESSAGES_PER_SESSION,
  MAX_CACHED_TRANSCRIPTS,
  MAX_TOTAL_CACHE_BYTES,
  SessionTranscriptCache,
} from "@/state/sessionTranscriptCache";

function message(content: string): Message {
  return { role: "user", content, created_at: "2026-01-01T00:00:00Z" };
}

function toolMessage(argumentsValue: unknown): Message {
  return {
    role: "assistant",
    content: "calling a tool",
    created_at: "2026-01-01T00:00:00Z",
    tool_calls: [{ id: "call-1", name: "write_file", arguments: argumentsValue }],
  };
}

describe("SessionTranscriptCache", () => {
  it("returns the messages last painted for a session without sharing the array", () => {
    const cache = new SessionTranscriptCache();
    const painted = [message("hello")];
    cache.set("sess-a", painted);

    painted.push(message("late mutation"));

    const cached = cache.get("sess-a");
    expect(cached?.map((entry) => entry.content)).toEqual(["hello"]);
    expect(cache.get("sess-b")).toBeUndefined();
    expect(cache.size).toBe(1);
  });

  it("ignores an empty session id and forgets a deleted session", () => {
    const cache = new SessionTranscriptCache();
    cache.set("", [message("ignored")]);
    expect(cache.size).toBe(0);

    cache.set("sess-a", [message("hello")]);
    cache.forget("sess-a");
    expect(cache.get("sess-a")).toBeUndefined();
    expect(cache.size).toBe(0);
  });

  it("keeps the most recently painted sessions up to the bound", () => {
    const cache = new SessionTranscriptCache();
    for (let index = 0; index < MAX_CACHED_TRANSCRIPTS; index += 1) {
      cache.set(`sess-${index}`, [message(`m${index}`)]);
    }
    expect(cache.size).toBe(MAX_CACHED_TRANSCRIPTS);

    // Re-painting the oldest makes it the newest, so the next write evicts the
    // session that is actually least recently painted.
    cache.set("sess-0", [message("again")]);
    cache.set("sess-new", [message("new")]);

    expect(cache.size).toBe(MAX_CACHED_TRANSCRIPTS);
    expect(cache.get("sess-0")?.map((entry) => entry.content)).toEqual(["again"]);
    expect(cache.get("sess-1")).toBeUndefined();
    expect(cache.get("sess-new")?.map((entry) => entry.content)).toEqual(["new"]);
  });

  it("keeps only the newest messages for one session", () => {
    const cache = new SessionTranscriptCache();
    const total = MAX_CACHED_MESSAGES_PER_SESSION + 25;
    const messages = Array.from({ length: total }, (_, index) => message(`m${index}`));

    cache.set("sess-a", messages);

    const cached = cache.get("sess-a");
    expect(cached).toHaveLength(MAX_CACHED_MESSAGES_PER_SESSION);
    expect(cached?.[0]?.content).toBe("m25");
    expect(cached?.at(-1)?.content).toBe(`m${total - 1}`);
  });

  it("truncates an oversized message field before caching", () => {
    const cache = new SessionTranscriptCache();
    const oversized = "x".repeat(MAX_CACHED_MESSAGE_FIELD_CHARS + 128);

    cache.set("sess-a", [message(oversized)]);

    const cached = cache.get("sess-a");
    expect(cached?.[0]?.content).toHaveLength(MAX_CACHED_MESSAGE_FIELD_CHARS);
    expect(cache.totalBytes).toBeLessThanOrEqual(MAX_TOTAL_CACHE_BYTES);
  });

  it("bounds oversized tool call arguments to the cached field cap", () => {
    const cache = new SessionTranscriptCache();
    const oversized = "x".repeat(300 * 1024);

    cache.set("sess-a", [toolMessage(oversized)]);

    const bounded = cache.get("sess-a")?.[0]?.tool_calls?.[0]?.arguments;
    expect(typeof bounded).toBe("string");
    expect((bounded as string).length).toBeLessThanOrEqual(MAX_CACHED_MESSAGE_FIELD_CHARS);
    expect((JSON.stringify(bounded) ?? "").length).toBeLessThanOrEqual(
      MAX_CACHED_MESSAGE_FIELD_CHARS,
    );
    expect(cache.totalBytes).toBeLessThanOrEqual(MAX_TOTAL_CACHE_BYTES);
  });

  it("bounds hostile tool call argument depth without dropping the message", () => {
    const cache = new SessionTranscriptCache();
    let deep: unknown = "leaf";
    for (let depth = 0; depth < 10_000; depth += 1) {
      deep = { next: deep };
    }

    cache.set("sess-a", [toolMessage(deep)]);

    const bounded = cache.get("sess-a")?.[0]?.tool_calls?.[0]?.arguments;
    expect(bounded).toBeDefined();
    const serialized = JSON.stringify(bounded) ?? "";
    expect(serialized).toContain("[truncated]");
    expect(serialized.length).toBeLessThanOrEqual(MAX_CACHED_MESSAGE_FIELD_CHARS);
  });

  it("evicts the least recently painted session under the total byte budget", () => {
    const cache = new SessionTranscriptCache();
    const large = "x".repeat(MAX_CACHED_MESSAGE_FIELD_CHARS);
    for (let index = 0; index < 7; index += 1) {
      cache.set(`sess-${index}`, [message(large)]);
    }
    expect(cache.size).toBe(7);
    expect(cache.totalBytes).toBeLessThanOrEqual(MAX_TOTAL_CACHE_BYTES);

    // Re-painting sess-0 moves it to the newest end of the LRU order.
    cache.set("sess-0", [message(large)]);
    cache.set("sess-7", [message(large)]);

    expect(cache.totalBytes).toBeLessThanOrEqual(MAX_TOTAL_CACHE_BYTES);
    expect(cache.get("sess-0")).toBeDefined();
    expect(cache.get("sess-1")).toBeUndefined();
    expect(cache.get("sess-7")).toBeDefined();
  });

  it("clears every session on disconnect", () => {
    const cache = new SessionTranscriptCache();
    cache.set("sess-a", [message("a")]);
    cache.set("sess-b", [message("b")]);
    cache.clear();
    expect(cache.size).toBe(0);
    expect(cache.totalBytes).toBe(0);
  });

  it("sanitizes a BigInt tool argument without throwing", () => {
    const cache = new SessionTranscriptCache();

    expect(() => cache.set("sess-a", [toolMessage({ count: BigInt(42) })])).not.toThrow();

    const cached = cache.get("sess-a");
    expect(cached).toHaveLength(1);
    const bounded = cached?.[0]?.tool_calls?.[0]?.arguments;
    expect(typeof bounded).toBe("string");
    expect(bounded as string).toContain("unserializable");
    expect(cache.totalBytes).toBeLessThanOrEqual(MAX_TOTAL_CACHE_BYTES);
  });

  it("sanitizes a circular tool argument without throwing", () => {
    const cache = new SessionTranscriptCache();
    const circular: Record<string, unknown> = { label: "loop" };
    circular.self = circular;

    expect(() => cache.set("sess-a", [toolMessage(circular)])).not.toThrow();

    const cached = cache.get("sess-a");
    expect(cached).toHaveLength(1);
    const bounded = cached?.[0]?.tool_calls?.[0]?.arguments;
    expect(bounded).toBeDefined();
    const serialized = JSON.stringify(bounded) ?? "";
    expect(serialized).toContain("[truncated]");
    expect(serialized.length).toBeLessThanOrEqual(MAX_CACHED_MESSAGE_FIELD_CHARS);
  });

  it("preserves display metadata, submission id, and attachment refs without aliasing", () => {
    const cache = new SessionTranscriptCache();
    const metadata = { submission_id: "sub-1", labels: ["queued"], detail: { source: "peer" } };
    const attachmentRefs = ["@image:/tmp/err 1.png", "@file:/tmp/trace.log"];
    const painted: Message = {
      role: "user",
      content: "see attached",
      created_at: "2026-01-01T00:00:00Z",
      display_metadata: metadata,
      submission_id: "sub-1",
      attachment_refs: attachmentRefs,
    };

    cache.set("sess-a", [painted]);

    // Mutating the painted message after the write must not reach the cache.
    metadata.labels.push("late");
    metadata.submission_id = "sub-late";
    metadata.detail.source = "late";
    attachmentRefs.push("@file:/tmp/late.log");
    painted.submission_id = "sub-late";

    const cached = cache.get("sess-a")?.[0];
    expect(cached?.display_metadata).toEqual({
      submission_id: "sub-1",
      labels: ["queued"],
      detail: { source: "peer" },
    });
    expect(cached?.submission_id).toBe("sub-1");
    expect(cached?.attachment_refs).toEqual(["@image:/tmp/err 1.png", "@file:/tmp/trace.log"]);
    expect(cached?.display_metadata).not.toBe(metadata);
    expect(cached?.attachment_refs).not.toBe(attachmentRefs);

    // Mutating the cached copy must not reach the painted message either.
    const cachedMetadata = cached?.display_metadata;
    expect(cachedMetadata).toBeDefined();
    if (cachedMetadata) {
      cachedMetadata.submission_id = "sub-cache";
      (cachedMetadata.labels as string[]).push("cached");
      (cachedMetadata.detail as { source: string }).source = "cached";
    }
    cached?.attachment_refs?.push("@file:/tmp/cached.log");

    expect(metadata.submission_id).toBe("sub-late");
    expect(metadata.labels).toEqual(["queued", "late"]);
    expect(metadata.detail.source).toBe("late");
    expect(attachmentRefs).toEqual([
      "@image:/tmp/err 1.png",
      "@file:/tmp/trace.log",
      "@file:/tmp/late.log",
    ]);
  });
});
