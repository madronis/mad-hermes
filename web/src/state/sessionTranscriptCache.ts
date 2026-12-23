import type { Message } from "@/api/types";

/** Sessions whose last painted transcript stays cached for an instant re-open. */
export const MAX_CACHED_TRANSCRIPTS = 24;

/** Newest messages retained for one session. */
export const MAX_CACHED_MESSAGES_PER_SESSION = 200;

/** Longest string retained for one message field. */
export const MAX_CACHED_MESSAGE_FIELD_CHARS = 256 * 1024;

/** Largest serialized message retained; oversized messages are skipped. */
export const MAX_CACHED_MESSAGE_BYTES = 512 * 1024;

/** Total serialized transcript budget across all cached sessions. */
export const MAX_TOTAL_CACHE_BYTES = 2 * 1024 * 1024;

/** Deepest tool argument nesting copied; deeper values become a placeholder. */
const MAX_CACHED_ARGUMENT_DEPTH = 8;

/** Most attachment refs retained on one cached message, matching the peer prompt bound. */
const MAX_CACHED_ATTACHMENT_REFS = 32;

/** Longest attachment ref retained on one cached message, matching the peer prompt bound. */
const MAX_CACHED_ATTACHMENT_REF_CHARS = 4_096;

/** Marker replacing an argument value nested deeper than the cache copies. */
const TRUNCATED_ARGUMENT_DEPTH = "[truncated]";

/** Marker replacing arguments that cannot be serialized within the budget. */
const UNSERIALIZABLE_ARGUMENTS = "[unserializable tool arguments]";

interface CacheEntry {
  messages: Message[];
  bytes: number;
}

const encoder = new TextEncoder();

function utf8Bytes(value: string): number {
  return encoder.encode(value).byteLength;
}

function serializedBytes(value: unknown): number {
  try {
    const serialized = JSON.stringify(value);
    return serialized === undefined ? 0 : utf8Bytes(serialized);
  } catch {
    return Number.POSITIVE_INFINITY;
  }
}

function truncateField(value: string): string {
  return value.length > MAX_CACHED_MESSAGE_FIELD_CHARS
    ? value.slice(0, MAX_CACHED_MESSAGE_FIELD_CHARS)
    : value;
}

/** Longest prefix of `value` whose JSON serialization fits `maxBytes`. */
function truncateToSerializedBytes(value: string, maxBytes: number): string {
  if (serializedBytes(value) <= maxBytes) {
    return value;
  }
  let low = 0;
  let high = value.length;
  while (low < high) {
    const mid = Math.ceil((low + high) / 2);
    if (serializedBytes(value.slice(0, mid)) <= maxBytes) {
      low = mid;
    } else {
      high = mid - 1;
    }
  }
  return value.slice(0, low);
}

/** Recursively bound every string inside one tool argument payload. */
function boundArgumentValue(value: unknown, depth: number): unknown {
  if (typeof value === "string") {
    return truncateField(value);
  }
  if (value === null || typeof value !== "object") {
    return value;
  }
  if (depth >= MAX_CACHED_ARGUMENT_DEPTH) {
    return TRUNCATED_ARGUMENT_DEPTH;
  }
  if (Array.isArray(value)) {
    return value.map((item) => boundArgumentValue(item, depth + 1));
  }
  const entries: [string, unknown][] = [];
  for (const [key, item] of Object.entries(value as Record<string, unknown>)) {
    entries.push([truncateField(key), boundArgumentValue(item, depth + 1)]);
  }
  return Object.fromEntries(entries);
}

/**
 * Bound `ToolCall.arguments`, which is otherwise opaque: strings are capped at
 * every depth, nesting stops at a fixed depth so hostile JSON cannot exhaust
 * the stack, and a payload still over the serialized budget becomes a bounded
 * textual prefix instead of riding into the cache uncapped.
 */
function boundToolArguments(value: unknown): unknown {
  let bounded: unknown;
  try {
    bounded = boundArgumentValue(value, 0);
  } catch {
    return UNSERIALIZABLE_ARGUMENTS;
  }
  const bytes = serializedBytes(bounded);
  if (!Number.isFinite(bytes)) {
    return UNSERIALIZABLE_ARGUMENTS;
  }
  if (bytes <= MAX_CACHED_MESSAGE_FIELD_CHARS) {
    return bounded;
  }
  if (typeof bounded === "string") {
    return truncateToSerializedBytes(bounded, MAX_CACHED_MESSAGE_FIELD_CHARS);
  }
  try {
    return truncateToSerializedBytes(JSON.stringify(bounded) ?? "", MAX_CACHED_MESSAGE_FIELD_CHARS);
  } catch {
    return UNSERIALIZABLE_ARGUMENTS;
  }
}

/**
 * Deep-copy `Message.display_metadata` so the cache never aliases a painted
 * message's object. Values are bounded like tool arguments; metadata that
 * cannot be serialized within one field budget is dropped rather than taking
 * the whole message with it.
 */
function copyDisplayMetadata(
  value: Record<string, unknown> | null,
): Record<string, unknown> | undefined {
  if (value === null || typeof value !== "object" || Array.isArray(value)) {
    return undefined;
  }
  let bounded: unknown;
  try {
    bounded = boundArgumentValue(value, 0);
  } catch {
    return undefined;
  }
  if (bounded === null || typeof bounded !== "object" || Array.isArray(bounded)) {
    return undefined;
  }
  const bytes = serializedBytes(bounded);
  if (!Number.isFinite(bytes) || bytes > MAX_CACHED_MESSAGE_FIELD_CHARS) {
    return undefined;
  }
  return bounded as Record<string, unknown>;
}

/**
 * Copy `Message.attachment_refs` so the cached array is independent of the
 * painted message's array. Refs are bounded like the peer prompt contract
 * bounds them, and non-string entries from an untyped frame are dropped.
 */
function copyAttachmentRefs(refs: readonly unknown[]): string[] {
  const copied: string[] = [];
  for (const ref of refs) {
    if (copied.length >= MAX_CACHED_ATTACHMENT_REFS) {
      break;
    }
    if (typeof ref !== "string") {
      continue;
    }
    const bounded =
      ref.length > MAX_CACHED_ATTACHMENT_REF_CHARS
        ? ref.slice(0, MAX_CACHED_ATTACHMENT_REF_CHARS)
        : ref;
    if (bounded) {
      copied.push(bounded);
    }
  }
  return copied;
}

function copyMessage(message: Message): Message | null {
  const copy: Message = {
    role: message.role,
    content: truncateField(message.content),
    created_at: truncateField(message.created_at),
  };
  if (message.reasoning !== undefined) {
    copy.reasoning =
      typeof message.reasoning === "string" ? truncateField(message.reasoning) : message.reasoning;
  }
  if (message.tool_calls !== undefined) {
    copy.tool_calls = message.tool_calls.map((call) => ({
      ...call,
      id: truncateField(call.id),
      name: truncateField(call.name),
      arguments: boundToolArguments(call.arguments),
    }));
  }
  if (message.tool_call_id !== undefined) {
    copy.tool_call_id =
      typeof message.tool_call_id === "string"
        ? truncateField(message.tool_call_id)
        : message.tool_call_id;
  }
  if (message.name !== undefined) {
    copy.name = typeof message.name === "string" ? truncateField(message.name) : message.name;
  }
  if (message.display_kind !== undefined) {
    copy.display_kind =
      typeof message.display_kind === "string"
        ? truncateField(message.display_kind)
        : message.display_kind;
  }
  if (message.message_uid !== undefined) {
    copy.message_uid =
      typeof message.message_uid === "string"
        ? truncateField(message.message_uid)
        : message.message_uid;
  }
  if (message.live_background === true) {
    copy.live_background = true;
  }
  if (message.display_metadata !== undefined) {
    const metadata = copyDisplayMetadata(message.display_metadata);
    if (metadata !== undefined) {
      copy.display_metadata = metadata;
    }
  }
  if (message.submission_id !== undefined) {
    copy.submission_id =
      typeof message.submission_id === "string"
        ? truncateField(message.submission_id)
        : message.submission_id;
  }
  if (Array.isArray(message.attachment_refs)) {
    copy.attachment_refs = copyAttachmentRefs(message.attachment_refs);
  }
  const bytes = serializedBytes(copy);
  if (!Number.isFinite(bytes) || bytes > MAX_CACHED_MESSAGE_BYTES) {
    return null;
  }
  return copy;
}

function sanitizeMessages(messages: readonly Message[]): Message[] {
  const newest = messages.slice(-MAX_CACHED_MESSAGES_PER_SESSION);
  const cached: Message[] = [];
  for (const message of newest) {
    const copy = copyMessage(message);
    if (copy !== null) {
      cached.push(copy);
    }
  }
  return cached;
}

function entryBytes(sessionId: string, messages: readonly Message[]): number {
  return utf8Bytes(sessionId) + serializedBytes(messages);
}

/**
 * The transcript last painted for each session.
 *
 * Opening a chat shows the messages already read for it while the history read
 * (or `session.resume`) is still out, instead of blanking the pane to a
 * spinner. Every entry is bounded by message count, per-field and per-message
 * size, and the whole cache evicts least recently painted or read sessions past
 * its total byte budget so a long-lived dashboard cannot grow it without limit.
 */
export class SessionTranscriptCache {
  private readonly entries = new Map<string, CacheEntry>();
  private cacheBytes = 0;

  /** Messages last painted for `sessionId`, or `undefined` when never read. */
  get(sessionId: string): Message[] | undefined {
    const entry = this.entries.get(sessionId);
    if (entry === undefined) {
      return undefined;
    }
    // Reading a cached transcript makes it the newest LRU entry.
    this.entries.delete(sessionId);
    this.entries.set(sessionId, entry);
    return entry.messages.slice();
  }

  /** Remember the transcript now on screen for `sessionId`. */
  set(sessionId: string, messages: readonly Message[]): void {
    if (!sessionId) {
      return;
    }
    this.remove(sessionId);
    const cached = sanitizeMessages(messages);
    let bytes = entryBytes(sessionId, cached);
    while (bytes > MAX_TOTAL_CACHE_BYTES && cached.length > 0) {
      cached.shift();
      bytes = entryBytes(sessionId, cached);
    }
    if (bytes > MAX_TOTAL_CACHE_BYTES) {
      return;
    }
    this.entries.set(sessionId, { messages: cached, bytes });
    this.cacheBytes += bytes;
    while (this.entries.size > MAX_CACHED_TRANSCRIPTS || this.cacheBytes > MAX_TOTAL_CACHE_BYTES) {
      const oldest = this.entries.keys().next();
      if (oldest.done) {
        break;
      }
      this.remove(oldest.value);
    }
  }

  /** Drop one session's cached transcript, for a delete or a fork. */
  forget(sessionId: string): void {
    this.remove(sessionId);
  }

  /** Drop every cached transcript, for a disconnect. */
  clear(): void {
    this.entries.clear();
    this.cacheBytes = 0;
  }

  /** Number of sessions currently cached. */
  get size(): number {
    return this.entries.size;
  }

  /** Serialized bytes currently retained across every cached session. */
  get totalBytes(): number {
    return this.cacheBytes;
  }

  private remove(sessionId: string): void {
    const entry = this.entries.get(sessionId);
    if (entry === undefined) {
      return;
    }
    this.cacheBytes -= entry.bytes;
    this.entries.delete(sessionId);
  }
}
