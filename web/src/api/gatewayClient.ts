import {
  boundedErrorText,
  ERROR_TEXT_FALLBACK,
  ERROR_TEXT_TOO_LARGE,
  isErrorTextTooLarge,
  MAX_ERROR_TEXT_BYTES,
} from "@/lib/errorText";
import {
  boundedPeerAttachmentRefs,
  hasPeerUserPrompt,
  MAX_PEER_PROMPT_TEXT_CHARS,
} from "@/lib/peerPrompt";
import {
  type AgentEvent,
  type ApprovalChoice,
  type ApprovalRespondResult,
  type AuthResult,
  type CompactSessionResponse,
  type ConnectionState,
  type CreateJobRequest,
  type CreateLocalRoomRequest,
  type CronJobRecord,
  type CronRunRecord,
  type DashboardMemoryEntry,
  type FailedDelegationTask,
  type ForkSessionRequest,
  GatewayApiError,
  type GatewayConfigResponse,
  type GatewayEventNotification,
  type GatewayStatusResponse,
  type HealthCheckResult,
  type HealthResponse,
  type JobToggleResponse,
  JSONRPC_VERSION,
  type KanbanCardItem,
  type LocalRoom,
  type LocalRoomDeletionResult,
  type LocalRoomMembershipResult,
  type LocalRoomsResponse,
  type MemoryEntry,
  type MemoryScope,
  type MemorySearchResponse,
  type Message,
  type OpenAiChatRequest,
  type OpenAiChatResponse,
  type OpenAiModelEntry,
  type OpenAiModelList,
  type PairingStatusResponse,
  type RiskTier,
  type RpcRequest,
  type RpcResponse,
  type SessionMetadata,
  type SetSessionModelResponse,
  type SettledDelegationTask,
  type SkillContent,
  type SkillSummary,
  type SkillsResponse,
  type SubagentListResult,
  type SubagentStatus,
  type TokenUsage,
  type ToolDescriptor,
  type ToolsetSummary,
  type ToolsetsResponse,
  type TurnCancelResult,
  type TurnSendResult,
  type TurnSteerResult,
  type UndoSessionResponse,
  type UpsertMemoryRequest,
} from "./types";

export { GatewayApiError };

const BEARER_SESSION_STORAGE_KEY = "hermes.gateway.bearerToken";
const GATEWAY_URL_STORAGE_KEY = "hermes.gateway.baseUrl";

const DEFAULT_FALLBACK_ORIGIN = "http://127.0.0.1:8787";
const DEFAULT_RPC_TIMEOUT_MS = 30_000;
const CONNECT_HANDSHAKE_TIMEOUT_MS = 10_000;
const AUTH_RPC_TIMEOUT_MS = 5_000;
const TURN_RPC_TIMEOUT_MS = 300_000;
const MAX_ERROR_BODY_BYTES = 16 * 1024;
const MAX_ERROR_MESSAGE_CHARS = 512;
export const MAX_MEMORY_QUERY_BYTES = 256;
export const MAX_MODEL_NAME_BYTES = 128;
/** Maximum characters of a sanitized room title or description. */
export const MAX_ROOM_TEXT_CHARS = 128;
/** Maximum number of local rooms the gateway keeps. */
export const MAX_LOCAL_ROOMS = 64;
/** Maximum number of sessions one local room keeps. */
export const MAX_ROOM_MEMBERS = 32;

export class GatewayRpcError extends Error {
  readonly code: number;
  readonly data?: unknown;

  constructor(code: number, message: string, data?: unknown) {
    super(message);
    this.name = "GatewayRpcError";
    this.code = code;
    this.data = data;
  }
}

export interface WebSocketLike {
  readonly readyState: number;
  onopen: ((event: Event) => void) | null;
  onclose: ((event: CloseEvent) => void) | null;
  onerror: ((event: Event) => void) | null;
  onmessage: ((event: MessageEvent) => void) | null;
  send(data: string): void;
  close(code?: number, reason?: string): void;
}

export type WebSocketFactory = (url: string) => WebSocketLike;

export interface NormalizeGatewayUrlOptions {
  allowInsecureHttp?: boolean;
}

export interface GatewayClientOptions {
  baseUrl?: string;
  wsPath?: string;
  fallbackWsPath?: string | null;
  bearerToken?: string;
  allowInsecureHttp?: boolean;
  connectTimeoutMs?: number;
  fetchImpl?: typeof fetch;
  webSocketFactory?: WebSocketFactory;
}

export interface StreamChatCallbacks {
  onRole?: (role: string) => void;
  onDelta: (delta: string) => void;
  onFinish?: (reason: string | null) => void;
  onError?: (message: string) => void;
}

function isLoopbackHostname(hostname: string): boolean {
  const lower = hostname.toLowerCase();
  const bare = lower.startsWith("[") && lower.endsWith("]") ? lower.slice(1, -1) : lower;
  if (bare === "localhost" || bare === "::1") {
    return true;
  }
  return /^127(?:\.\d{1,3}){3}$/.test(bare);
}

export function getDefaultGatewayUrl(): string {
  if (typeof window !== "undefined" && window.location?.origin) {
    const origin = window.location.origin;
    if (origin.startsWith("https://")) {
      return origin;
    }
    if (origin.startsWith("http://")) {
      try {
        if (isLoopbackHostname(new URL(origin).hostname)) {
          return origin;
        }
      } catch {
        // Fall back to the loopback default below.
      }
    }
  }
  return DEFAULT_FALLBACK_ORIGIN;
}

export function normalizeGatewayBaseUrl(
  raw?: string,
  options: NormalizeGatewayUrlOptions = {},
): string {
  const candidate = (raw ?? "").trim();
  if (!candidate) {
    return getDefaultGatewayUrl();
  }
  const parsed = new URL(candidate);
  if (parsed.protocol !== "http:" && parsed.protocol !== "https:") {
    throw new Error("Gateway URL must use http:// or https://");
  }
  if (
    parsed.protocol === "http:" &&
    !options.allowInsecureHttp &&
    !isLoopbackHostname(parsed.hostname)
  ) {
    throw new Error(
      "Cleartext http:// gateway URLs are only permitted for loopback hosts (use https:// instead)",
    );
  }
  parsed.username = "";
  parsed.password = "";
  parsed.search = "";
  parsed.hash = "";
  return parsed.toString().replace(/\/+$/, "");
}

/**
 * Build a sanitized WebSocket endpoint URL without any query string, fragment,
 * or embedded credentials so bearer tokens can never appear in URLs.
 */
export function buildWebSocketUrl(
  baseUrl: string,
  wsPath = "/ws",
  options?: NormalizeGatewayUrlOptions,
): string {
  const normalized = normalizeGatewayBaseUrl(baseUrl, options);
  const url = new URL(normalized);
  url.protocol = url.protocol === "https:" ? "wss:" : "ws:";
  const cleanPath = wsPath.startsWith("/") ? wsPath : `/${wsPath}`;
  const basePath = url.pathname.replace(/\/+$/, "");
  url.pathname = `${basePath}${cleanPath}`;
  url.username = "";
  url.password = "";
  url.search = "";
  url.hash = "";
  return url.toString();
}

export function readStoredGatewayUrl(): string {
  try {
    const stored = window.sessionStorage.getItem(GATEWAY_URL_STORAGE_KEY);
    return stored ? normalizeGatewayBaseUrl(stored) : getDefaultGatewayUrl();
  } catch {
    return getDefaultGatewayUrl();
  }
}

export function writeStoredGatewayUrl(url: string): void {
  try {
    window.sessionStorage.setItem(GATEWAY_URL_STORAGE_KEY, normalizeGatewayBaseUrl(url));
  } catch {
    // Storage unavailable (private mode or sandboxed frame); stay in memory.
  }
}

export function readSessionBearerToken(): string {
  try {
    return window.sessionStorage.getItem(BEARER_SESSION_STORAGE_KEY) ?? "";
  } catch {
    return "";
  }
}

export function writeSessionBearerToken(token: string, persistInSession: boolean): void {
  try {
    if (persistInSession && token.trim().length > 0) {
      window.sessionStorage.setItem(BEARER_SESSION_STORAGE_KEY, token.trim());
    } else {
      window.sessionStorage.removeItem(BEARER_SESSION_STORAGE_KEY);
    }
  } catch {
    // Ignore storage unavailability; caller still holds token in memory.
  }
}

export function clearSessionBearerToken(): void {
  try {
    window.sessionStorage.removeItem(BEARER_SESSION_STORAGE_KEY);
  } catch {
    // Ignore storage unavailability.
  }
}

export function normalizeRiskTier(raw: string | undefined): RiskTier {
  const value = (raw ?? "medium").trim().toLowerCase();
  if (value === "low" || value === "medium" || value === "high" || value === "critical") {
    return value;
  }
  return "medium";
}

export function hasControlChars(value: string): boolean {
  for (let i = 0; i < value.length; i += 1) {
    const code = value.charCodeAt(i);
    if (code <= 0x1f || (code >= 0x7f && code <= 0x9f)) {
      return true;
    }
  }
  return false;
}

function requirePathSegment(value: string, label: string): string {
  if (
    value.length === 0 ||
    value.trim().length === 0 ||
    value === "." ||
    value === ".." ||
    hasControlChars(value)
  ) {
    throw new Error(`Invalid ${label}`);
  }
  return value;
}

function requireMemorySearchQuery(query: string): string {
  const trimmed = query.trim();
  if (
    trimmed.length === 0 ||
    new TextEncoder().encode(query).length > MAX_MEMORY_QUERY_BYTES ||
    hasControlChars(query)
  ) {
    throw new Error("Invalid search query");
  }
  return trimmed;
}

export function hasForbiddenModelChars(value: string): boolean {
  for (let i = 0; i < value.length; ) {
    const cp = value.codePointAt(i) ?? 0;
    if (
      cp <= 0x1f ||
      (cp >= 0x7f && cp <= 0x9f) ||
      cp === 0x00ad ||
      cp === 0x034f ||
      cp === 0x061c ||
      cp === 0x180e ||
      (cp >= 0x200b && cp <= 0x200f) ||
      (cp >= 0x2028 && cp <= 0x202e) ||
      (cp >= 0x2060 && cp <= 0x2064) ||
      (cp >= 0x2066 && cp <= 0x2069) ||
      cp === 0xfeff ||
      (cp >= 0xe0000 && cp <= 0xe007f)
    ) {
      return true;
    }
    i += cp > 0xffff ? 2 : 1;
  }
  return false;
}

export function validateModelName(model: string): string | null {
  const trimmed = model.trim();
  if (trimmed.length === 0) {
    return "Model name is required.";
  }
  if (hasForbiddenModelChars(model)) {
    return "Model name contains unsupported control or invisible characters.";
  }
  if (/\s/.test(trimmed)) {
    return "Model name must not contain whitespace.";
  }
  if (new TextEncoder().encode(trimmed).length > MAX_MODEL_NAME_BYTES) {
    return `Model name must be ${MAX_MODEL_NAME_BYTES} UTF-8 bytes or fewer.`;
  }
  return null;
}

function requireModelName(model: string): string {
  if (validateModelName(model) !== null) {
    throw new Error("Invalid model name");
  }
  return model.trim();
}

function isNonNegativeSafeInteger(value: unknown): value is number {
  return typeof value === "number" && Number.isSafeInteger(value) && value >= 0;
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return value !== null && typeof value === "object" && !Array.isArray(value);
}

function asRecord(value: unknown): Record<string, unknown> | null {
  return isRecord(value) ? value : null;
}

/**
 * Return `value` as an array, or an empty array when the gateway sends
 * `null`, `undefined`, an object wrapper, or any other non-array payload.
 */
export function asArray<T>(value: unknown): T[] {
  return Array.isArray(value) ? (value as T[]) : [];
}

/**
 * Return only the non-null plain-object elements of `value`. Primitive,
 * `null`, and nested array elements are dropped instead of being cast to a
 * record type the renderer would later dereference.
 */
export function asRecordArray<T>(value: unknown): T[] {
  return Array.isArray(value) ? (value.filter(isRecord) as T[]) : [];
}

/**
 * Normalize a list payload that may be a bare array or an object wrapper such
 * as `{ jobs: [...] }`. Only known container keys are inspected.
 */
export function asArrayField<T>(value: unknown, ...keys: string[]): T[] {
  return asRecordArrayField<T>(value, ...keys);
}

/**
 * Like {@link asArrayField}, but drops every element that is not a non-null
 * plain object record so malformed payloads cannot crash field access.
 */
export function asRecordArrayField<T>(value: unknown, ...keys: string[]): T[] {
  if (Array.isArray(value)) {
    return asRecordArray<T>(value);
  }
  const rec = asRecord(value);
  if (!rec) {
    return [];
  }
  for (const key of keys) {
    const candidate = rec[key];
    if (Array.isArray(candidate)) {
      return asRecordArray<T>(candidate);
    }
  }
  return [];
}

function asString(value: unknown, fallback = ""): string {
  return typeof value === "string" ? value : fallback;
}

function asNumber(value: unknown, fallback = 0): number {
  return typeof value === "number" && Number.isFinite(value) ? value : fallback;
}

function asNullableString(value: unknown): string | null {
  return typeof value === "string" ? value : null;
}

function asStringArray(value: unknown): string[] {
  return Array.isArray(value)
    ? value.filter((item): item is string => typeof item === "string")
    : [];
}

function asUsage(value: unknown): TokenUsage {
  const rec = asRecord(value);
  return {
    input_tokens: asNumber(rec?.input_tokens),
    output_tokens: asNumber(rec?.output_tokens),
    cache_read_tokens: asNumber(rec?.cache_read_tokens),
    cache_write_tokens: asNumber(rec?.cache_write_tokens),
    reasoning_tokens: asNumber(rec?.reasoning_tokens),
  };
}

export function normalizeToolDescriptor(value: unknown): ToolDescriptor {
  const rec = asRecord(value) ?? {};
  const enabled = typeof rec.enabled === "boolean" ? rec.enabled : true;
  const requiresApproval =
    typeof rec.requiresApproval === "boolean"
      ? rec.requiresApproval
      : rec.requires_approval === true;
  return {
    name: asString(rec.name),
    toolset: asString(rec.toolset),
    description: asString(rec.description),
    risk: normalizeRiskTier(typeof rec.risk === "string" ? rec.risk : undefined),
    requiresApproval,
    enabled,
  };
}

export function normalizeKanbanCard(value: unknown): KanbanCardItem {
  const rec = asRecord(value) ?? {};
  const column =
    rec.column === "backlog" ||
    rec.column === "in_progress" ||
    rec.column === "review" ||
    rec.column === "done"
      ? rec.column
      : "backlog";
  const priority =
    rec.priority === "low" || rec.priority === "medium" || rec.priority === "high"
      ? rec.priority
      : "medium";
  const card: KanbanCardItem = {
    id: asString(rec.id),
    title: asString(rec.title),
    column,
    owner: asString(rec.owner),
    priority,
  };
  if (typeof rec.sessionId === "string") {
    card.sessionId = rec.sessionId;
  }
  return card;
}

export function normalizeCronJob(value: unknown): CronJobRecord {
  const rec = asRecord(value) ?? {};
  const job: CronJobRecord = {
    id: asString(rec.id),
    name: asString(rec.name),
    schedule: asString(rec.schedule),
    prompt: asString(rec.prompt),
    platform: asString(rec.platform),
    enabled: typeof rec.enabled === "boolean" ? rec.enabled : false,
    created_at: asString(rec.created_at),
  };
  if (typeof rec.target === "string") {
    job.target = rec.target;
  }
  if (typeof rec.next_run_at === "string") {
    job.next_run_at = rec.next_run_at;
  }
  if (typeof rec.last_run_at === "string") {
    job.last_run_at = rec.last_run_at;
  }
  if (typeof rec.last_status === "string") {
    job.last_status = rec.last_status;
  }
  return job;
}

export function normalizeCronRun(value: unknown): CronRunRecord {
  const rec = asRecord(value) ?? {};
  const run: CronRunRecord = {
    id: asNumber(rec.id),
    job_id: asString(rec.job_id),
    started_at: asString(rec.started_at),
    status: asString(rec.status),
    summary: asString(rec.summary),
  };
  if (typeof rec.finished_at === "string") {
    run.finished_at = rec.finished_at;
  }
  return run;
}

/** Normalize one live roster row of a `subagent.list` reply. */
export function normalizeSubagentStatusRow(value: unknown): SubagentStatus {
  const rec = asRecord(value) ?? {};
  const delegationId = asString(rec.delegation_id);
  const taskIndex = typeof rec.task_index === "number" ? rec.task_index : undefined;
  const startedAt =
    typeof rec.started_at === "number"
      ? rec.started_at
      : rec.started_at === null
        ? null
        : undefined;
  const apiCalls = typeof rec.api_calls === "number" ? rec.api_calls : undefined;
  const reason = asString(rec.reason);
  const childId = asString(rec.child_session_id);
  return {
    childId,
    label: asString(rec.label) || childId,
    state: asString(rec.status, "running"),
    ...(delegationId ? { delegationId } : {}),
    ...(taskIndex === undefined ? {} : { taskIndex }),
    ...(startedAt === undefined ? {} : { startedAt }),
    ...(apiCalls === undefined ? {} : { apiCalls }),
    ...(reason ? { reason } : {}),
  };
}

/** Normalize one recently failed durable delegation task. */
export function normalizeFailedDelegationTask(value: unknown): FailedDelegationTask {
  const rec = asRecord(value) ?? {};
  return {
    delegationId: asString(rec.delegation_id),
    taskIndex: asNumber(rec.task_index),
    status: asString(rec.status),
    goal: asString(rec.goal),
    error: asNullableString(rec.error),
    dispatchedAt: asNumber(rec.dispatched_at),
    completedAt: typeof rec.completed_at === "number" ? rec.completed_at : null,
  };
}

/** Normalize one settled durable delegation task. */
export function normalizeSettledDelegationTask(value: unknown): SettledDelegationTask {
  const rec = asRecord(value) ?? {};
  return {
    delegationId: asString(rec.delegation_id),
    taskIndex: asNumber(rec.task_index),
    status: asString(rec.status),
  };
}

/**
 * Normalize one local workspace room as the gateway reports it over `room.*`.
 * Missing or malformed fields fall back to inert values instead of throwing in
 * the renderer.
 */
export function normalizeLocalRoom(value: unknown): LocalRoom {
  const rec = asRecord(value) ?? {};
  const session_ids = asStringArray(rec.session_ids);
  return {
    id: asString(rec.id),
    title: asString(rec.title),
    description: asString(rec.description),
    session_ids,
    member_count: isNonNegativeSafeInteger(rec.member_count)
      ? rec.member_count
      : session_ids.length,
  };
}

export function normalizeMemoryEntry(value: unknown): MemoryEntry {
  const rec = asRecord(value) ?? {};
  const scope =
    rec.scope === "user" ||
    rec.scope === "session" ||
    rec.scope === "project" ||
    rec.scope === "agent"
      ? rec.scope
      : "agent";
  const content = typeof rec.content === "string" ? rec.content : undefined;
  const entry: MemoryEntry = {
    id: asString(rec.id),
    scope,
    key: asString(rec.key),
    summary: asString(rec.summary, content ?? ""),
    updatedAt: asString(rec.updatedAt, asString(rec.updated_at)),
  };
  if (content !== undefined) {
    entry.content = content;
  }
  if (Array.isArray(rec.tags)) {
    entry.tags = asStringArray(rec.tags);
  }
  return entry;
}

export function normalizeDashboardMemoryEntry(value: unknown): DashboardMemoryEntry {
  const rec = asRecord(value) ?? {};
  return {
    id: asString(rec.id),
    scope: rec.scope === "user" ? "user" : "agent",
    key: asString(rec.key),
    content: asString(rec.content),
    tags: asStringArray(rec.tags),
    updated_at: asString(rec.updated_at, asString(rec.updatedAt)),
  };
}

export function normalizeSkillSummary(value: unknown): SkillSummary {
  const rec = asRecord(value) ?? {};
  return {
    name: asString(rec.name),
    description: asString(rec.description),
    category: asNullableString(rec.category),
    path: typeof rec.path === "string" ? rec.path : undefined,
    revoked: typeof rec.revoked === "string" ? rec.revoked : undefined,
    enabled: typeof rec.enabled === "boolean" ? rec.enabled : undefined,
    locked: typeof rec.locked === "boolean" ? rec.locked : undefined,
  };
}

export function selectableSkills(skills: readonly SkillSummary[]): SkillSummary[] {
  return skills.filter((skill) => !skill.revoked);
}

export function normalizeToolsetSummary(value: unknown): ToolsetSummary {
  const rec = asRecord(value) ?? {};
  return {
    name: asString(rec.name),
    tool_count: asNumber(rec.tool_count),
    tools: asStringArray(rec.tools),
  };
}

function asSessionUsage(value: unknown): TokenUsage {
  const rec = asRecord(value);
  const usage: TokenUsage = {
    input_tokens: asNumber(rec?.input_tokens),
    output_tokens: asNumber(rec?.output_tokens),
  };
  const optionalKeys = ["cache_read_tokens", "cache_write_tokens", "reasoning_tokens"] as const;
  for (const key of optionalKeys) {
    const candidate = rec?.[key];
    if (typeof candidate === "number" && Number.isFinite(candidate)) {
      usage[key] = candidate;
    }
  }
  return usage;
}

export function normalizeSessionMetadata(value: unknown): SessionMetadata {
  const rec = asRecord(value) ?? {};
  const session: SessionMetadata = {
    id: asString(rec.id),
    title: asString(rec.title),
    platform: asString(rec.platform),
    provider: asString(rec.provider),
    model: asString(rec.model),
    cwd: asString(rec.cwd),
    usage: asSessionUsage(rec.usage),
    message_count: asNumber(rec.message_count),
    created_at: asString(rec.created_at),
    updated_at: asString(rec.updated_at),
  };
  if (typeof rec.parent_session_id === "string") {
    session.parent_session_id = rec.parent_session_id;
  }
  return session;
}

export function normalizeModelEntry(value: unknown): OpenAiModelEntry {
  const rec = asRecord(value) ?? {};
  return {
    id: asString(rec.id),
    object: asString(rec.object, "model"),
    created: asNumber(rec.created),
    owned_by: asString(rec.owned_by),
  };
}

const EVENT_TYPE_ALIASES: Record<string, AgentEvent["type"]> = {
  turn_started: "turn_started",
  TurnStarted: "turn_started",
  text_delta: "text_delta",
  TextDelta: "text_delta",
  reasoning_delta: "reasoning_delta",
  ReasoningDelta: "reasoning_delta",
  tool_started: "tool_started",
  ToolStarted: "tool_started",
  tool_completed: "tool_completed",
  ToolCompleted: "tool_completed",
  context_compressed: "context_compressed",
  ContextCompressed: "context_compressed",
  subagent_updated: "subagent_updated",
  SubagentUpdated: "subagent_updated",
  turn_completed: "turn_completed",
  TurnCompleted: "turn_completed",
  status: "status",
  Status: "status",
  approval_requested: "approval_requested",
  ApprovalRequested: "approval_requested",
  session_switched: "session_switched",
  SessionSwitched: "session_switched",
  turn_failed: "turn_failed",
  TurnFailed: "turn_failed",
};

/**
 * Normalize either Rust snake_case (`text_delta`) or PascalCase (`TextDelta`)
 * event payloads into the canonical `AgentEvent` union.
 */
export function normalizeAgentEvent(raw: unknown): AgentEvent | null {
  const rec = asRecord(raw);
  if (!rec) {
    return null;
  }
  const rawType = asString(rec.type);
  const canonicalType = Object.hasOwn(EVENT_TYPE_ALIASES, rawType)
    ? EVENT_TYPE_ALIASES[rawType]
    : undefined;
  if (!canonicalType) {
    return null;
  }

  switch (canonicalType) {
    case "turn_started":
      return {
        type: "turn_started",
        session_id: asString(rec.session_id),
        turn: asNumber(rec.turn, 1),
      };
    case "text_delta":
      return {
        type: "text_delta",
        delta: asString(rec.delta),
      };
    case "reasoning_delta":
      return {
        type: "reasoning_delta",
        delta: asString(rec.delta),
      };
    case "tool_started":
      return {
        type: "tool_started",
        call_id: asString(rec.call_id),
        name: asString(rec.name),
        summary: asString(rec.summary),
      };
    case "tool_completed":
      return {
        type: "tool_completed",
        call_id: asString(rec.call_id),
        name: asString(rec.name),
        ok: Boolean(rec.ok),
        duration_ms: asNumber(rec.duration_ms),
        preview: asString(rec.preview),
      };
    case "context_compressed":
      return {
        type: "context_compressed",
        before_messages: asNumber(rec.before_messages),
        after_messages: asNumber(rec.after_messages),
      };
    case "subagent_updated": {
      const delegationId = asString(rec.delegation_id);
      const taskIndex = typeof rec.task_index === "number" ? rec.task_index : undefined;
      const startedAt =
        typeof rec.started_at === "number"
          ? rec.started_at
          : rec.started_at === null
            ? null
            : undefined;
      const apiCalls = typeof rec.api_calls === "number" ? rec.api_calls : undefined;
      const reason = asString(rec.reason);
      return {
        type: "subagent_updated",
        child_id: asString(rec.child_id),
        label: asString(rec.label),
        state: asString(rec.state, "running"),
        // A continued run of the same child reports a new run identity; the
        // field is optional because the gateway need not send one.
        ...(delegationId ? { delegation_id: delegationId } : {}),
        ...(taskIndex === undefined ? {} : { task_index: taskIndex }),
        ...(startedAt === undefined ? {} : { started_at: startedAt }),
        ...(apiCalls === undefined ? {} : { api_calls: apiCalls }),
        ...(reason ? { reason } : {}),
      };
    }
    case "turn_completed":
      return {
        type: "turn_completed",
        session_id: asString(rec.session_id),
        final_response: asString(rec.final_response),
        usage: asUsage(rec.usage),
      };
    case "status":
      return {
        type: "status",
        level: asString(rec.level, "info"),
        message: boundedErrorText(asString(rec.message)),
      };
    case "approval_requested":
      return {
        type: "approval_requested",
        call_id: asString(rec.call_id),
        tool: asString(rec.tool),
        command_preview: asString(rec.command_preview),
        risk: asString(rec.risk, "medium"),
        reason: asString(rec.reason),
      };
    case "session_switched":
      return {
        type: "session_switched",
        session_id: asString(rec.session_id),
        title: asString(rec.title),
        usage: asUsage(rec.usage),
      };
    case "turn_failed":
      return {
        type: "turn_failed",
        session_id: asString(rec.session_id),
        error: boundedErrorText(asString(rec.error, "Unknown agent error")),
      };
    default:
      return null;
  }
}

export function normalizeMessageStart(raw: unknown): AgentEvent | null {
  const params = asRecord(raw);
  if (!params || asString(params.type) !== "message.start") {
    return null;
  }
  const payload = asRecord(params.payload);
  if (!payload) {
    return null;
  }
  const turnId = asString(payload.turn_id);
  const displayKind = asString(payload.display_kind);
  const displayText = asString(payload.display_text);
  const rawUserText = asString(payload.user_text);
  const oversizedUserText = rawUserText.length > MAX_PEER_PROMPT_TEXT_CHARS;
  const userText = oversizedUserText ? "" : rawUserText;
  const userAttachmentRefs = boundedPeerAttachmentRefs(payload.user_attachment_refs);
  const userSubmissionId = asString(payload.user_submission_id).trim();
  const userPromptDeferred = payload.user_prompt_deferred === true || oversizedUserText;
  const userPromptBatch = payload.user_prompt_batch === true;
  const peerFields = {
    user_text: userText,
    user_attachment_refs: userAttachmentRefs,
    user_submission_id: userSubmissionId,
    user_prompt_deferred: userPromptDeferred,
    user_prompt_batch: userPromptBatch,
  };
  // A start frame is only meaningful with its turn identity or, for a peer
  // prompt, at least one public prompt field. Anything else is a legacy frame
  // with nothing for the dashboard to paint.
  if (!turnId && !hasPeerUserPrompt(peerFields)) {
    return null;
  }
  return {
    type: "message_start",
    session_id: asString(params.session_id ?? params.sessionId),
    turn_id: turnId,
    text: asString(payload.text),
    ...(displayKind ? { display_kind: displayKind } : {}),
    ...(displayText ? { display_text: displayText } : {}),
    ...(userText ? { user_text: userText } : {}),
    ...(userAttachmentRefs.length > 0 ? { user_attachment_refs: userAttachmentRefs } : {}),
    ...(userSubmissionId ? { user_submission_id: userSubmissionId } : {}),
    ...(userPromptDeferred ? { user_prompt_deferred: true } : {}),
    ...(userPromptBatch ? { user_prompt_batch: true } : {}),
  };
}

/**
 * Normalize the upstream (`prompt.submit`) reply frames a peer viewer can
 * receive: `message.delta` and `message.complete`. The submitting connection
 * streams native events instead, so these only arrive for a turn this window
 * subscribed to. A non-complete terminal status surfaces as `turn_failed`.
 */
export function normalizeUpstreamMessageEvent(raw: unknown): AgentEvent | null {
  const params = asRecord(raw);
  const payload = asRecord(params?.payload);
  if (!params || !payload) {
    return null;
  }
  const sessionId = asString(params.session_id ?? params.sessionId);
  switch (asString(params.type)) {
    case "message.delta": {
      const delta = asString(payload.text);
      return delta ? { type: "text_delta", delta } : null;
    }
    case "message.complete": {
      const status = asString(payload.status);
      if (!status || status === "complete") {
        return {
          type: "turn_completed",
          session_id: sessionId,
          final_response: asString(payload.text),
          usage: asUsage(normalizeUpstreamUsage(payload.usage)),
        };
      }
      const fallback = status === "interrupted" ? "Turn interrupted" : "Turn failed";
      return {
        type: "turn_failed",
        session_id: sessionId,
        error: boundedErrorText(asString(payload.error, fallback)),
      };
    }
    default:
      return null;
  }
}

/**
 * Copy the gateway's upstream usage aliases onto their native `TokenUsage`
 * key names so a subscribed viewer's `message.complete` carries real token
 * counts. The gateway reports `input`, `output`, `reasoning`, `cache_read`,
 * and `cache_write`; a native snake_case key already present wins over its
 * upstream alias, and `asUsage` still bounds every value it reads.
 */
function normalizeUpstreamUsage(value: unknown): unknown {
  const rec = asRecord(value);
  if (!rec) {
    return value;
  }
  const usage: Record<string, unknown> = { ...rec };
  const aliases: ReadonlyArray<readonly [string, string]> = [
    ["input", "input_tokens"],
    ["output", "output_tokens"],
    ["reasoning", "reasoning_tokens"],
    ["cache_read", "cache_read_tokens"],
    ["cache_write", "cache_write_tokens"],
  ];
  for (const [upstream, native] of aliases) {
    if (usage[native] === undefined && rec[upstream] !== undefined) {
      usage[native] = rec[upstream];
    }
  }
  return usage;
}

export interface ParsedSseFrame {
  done: boolean;
  role?: string;
  contentDelta?: string;
  finishReason?: string | null;
  errorMessage?: string;
}

function isJsonWhitespace(character: string | undefined): boolean {
  return character === " " || character === "\n" || character === "\r" || character === "\t";
}

function skipJsonWhitespace(data: string, index: number): number {
  while (index < data.length && isJsonWhitespace(data[index])) {
    index += 1;
  }
  return index;
}

function isJsonValueDelimiter(character: string | undefined): boolean {
  return (
    character === undefined ||
    isJsonWhitespace(character) ||
    character === "," ||
    character === "}" ||
    character === "]"
  );
}

function scanJsonStringEnd(data: string, startIndex: number): number | null {
  if (data[startIndex] !== '"') {
    return null;
  }
  let index = startIndex + 1;
  while (index < data.length) {
    const character = data[index];
    if (character === '"') {
      return index + 1;
    }
    if (character === "\\") {
      index += 2;
      continue;
    }
    index += 1;
  }
  return null;
}

function decodeJsonStringContent(data: string, start: number, end: number): string {
  let decoded = "";
  for (let index = start; index < end; index += 1) {
    const character = data[index];
    if (character !== "\\") {
      decoded += character;
      continue;
    }
    index += 1;
    if (index >= end) {
      break;
    }
    const escaped = data[index];
    switch (escaped) {
      case '"':
      case "\\":
      case "/":
        decoded += escaped;
        break;
      case "b":
        decoded += "\b";
        break;
      case "f":
        decoded += "\f";
        break;
      case "n":
        decoded += "\n";
        break;
      case "r":
        decoded += "\r";
        break;
      case "t":
        decoded += "\t";
        break;
      case "u": {
        const hex = data.slice(index + 1, index + 5);
        if (/^[0-9a-fA-F]{4}$/.test(hex)) {
          decoded += String.fromCharCode(Number.parseInt(hex, 16));
          index += 4;
        } else {
          decoded += "u";
        }
        break;
      }
      default:
        decoded += escaped;
        break;
    }
  }
  return decoded;
}

type JsonScanFrameState = "keyOrEnd" | "key" | "colon" | "value" | "valueOrEnd" | "commaOrEnd";

interface JsonScanFrame {
  kind: "object" | "array";
  state: JsonScanFrameState;
  pendingKey: string | null;
  isTopLevel: boolean;
  isErrorObject: boolean;
  isTopLevelErrorObject: boolean;
}

interface JsonFrameScan {
  isObject: boolean;
  hasTopLevelError: boolean;
  hasTopLevelResult: boolean;
  hasTopLevelMethod: boolean;
  hasUsableId: boolean;
  id: string | number | null;
  errorCode: number | null;
  oversizedErrorText: boolean;
}

/**
 * Inspect the JSON shape needed for error routing without calling `JSON.parse`.
 * The walk tracks container depth and string escapes so only a top-level
 * response's own fields and each `error` object's direct `message` value are
 * measured; nested values such as `data.message` are ignored.
 */
function scanJsonFrame(data: string): JsonFrameScan {
  const result: JsonFrameScan = {
    isObject: false,
    hasTopLevelError: false,
    hasTopLevelResult: false,
    hasTopLevelMethod: false,
    hasUsableId: false,
    id: null,
    errorCode: null,
    oversizedErrorText: false,
  };
  const rootStart = skipJsonWhitespace(data, 0);
  if (rootStart >= data.length || data[rootStart] !== "{") {
    return result;
  }
  result.isObject = true;

  const markErrorText = (start: number, end: number): void => {
    if (result.oversizedErrorText) {
      return;
    }
    if (end - start > MAX_ERROR_TEXT_BYTES || isErrorTextTooLarge(data.slice(start, end))) {
      result.oversizedErrorText = true;
    }
  };

  const recordStringMember = (
    frame: JsonScanFrame,
    key: string,
    contentStart: number,
    contentEnd: number,
  ): void => {
    if (frame.isTopLevel) {
      if (key === "id") {
        result.id = decodeJsonStringContent(data, contentStart, contentEnd);
        result.hasUsableId = true;
      } else if (key === "method") {
        result.hasTopLevelMethod = true;
      } else if (key === "result") {
        result.hasTopLevelResult = true;
      } else if (key === "error") {
        result.hasTopLevelError = true;
      }
    }
    if (key === "error") {
      markErrorText(contentStart, contentEnd);
    }
    if (frame.isErrorObject && key === "message") {
      markErrorText(contentStart, contentEnd);
    }
  };

  const recordContainerMember = (frame: JsonScanFrame, key: string): void => {
    if (!frame.isTopLevel) {
      return;
    }
    if (key === "method") {
      result.hasTopLevelMethod = true;
    } else if (key === "result") {
      result.hasTopLevelResult = true;
    } else if (key === "error") {
      result.hasTopLevelError = true;
    }
  };

  const recordPrimitiveMember = (
    frame: JsonScanFrame,
    key: string,
    start: number,
    end: number,
  ): void => {
    if (frame.isTopLevelErrorObject && key === "code") {
      const numericCode = Number(data.slice(start, end));
      if (Number.isFinite(numericCode)) {
        result.errorCode = numericCode;
      }
    }
    if (!frame.isTopLevel) {
      return;
    }
    if (key === "id") {
      const raw = data.slice(start, end);
      if (raw !== "null") {
        const numericId = Number(raw);
        if (Number.isFinite(numericId)) {
          result.id = numericId;
          result.hasUsableId = true;
        }
      }
    } else if (key === "method") {
      result.hasTopLevelMethod = true;
    } else if (key === "result") {
      result.hasTopLevelResult = true;
    } else if (key === "error") {
      result.hasTopLevelError = true;
    }
  };

  const stack: JsonScanFrame[] = [
    {
      kind: "object",
      state: "keyOrEnd",
      pendingKey: null,
      isTopLevel: true,
      isErrorObject: false,
      isTopLevelErrorObject: false,
    },
  ];
  let index = rootStart + 1;
  let rootClosed = false;

  const closeContainer = (): void => {
    stack.pop();
    index += 1;
    const parent = stack[stack.length - 1];
    if (!parent) {
      rootClosed = true;
      return;
    }
    parent.state = "commaOrEnd";
    parent.pendingKey = null;
  };

  while (index < data.length && !rootClosed) {
    index = skipJsonWhitespace(data, index);
    if (index >= data.length) {
      break;
    }
    const frame = stack[stack.length - 1];
    if (!frame) {
      break;
    }
    const character = data[index];

    if (frame.kind === "array") {
      if (frame.state === "commaOrEnd") {
        if (character === ",") {
          frame.state = "value";
          index += 1;
          continue;
        }
        if (character === "]") {
          closeContainer();
          continue;
        }
        break;
      }
      if (frame.state === "valueOrEnd" && character === "]") {
        closeContainer();
        continue;
      }
      if (character === "{" || character === "[") {
        stack.push({
          kind: character === "{" ? "object" : "array",
          state: character === "{" ? "keyOrEnd" : "valueOrEnd",
          pendingKey: null,
          isTopLevel: false,
          isErrorObject: false,
          isTopLevelErrorObject: false,
        });
        index += 1;
        continue;
      }
      if (character === '"') {
        const stringEnd = scanJsonStringEnd(data, index);
        if (stringEnd === null) {
          break;
        }
        frame.state = "commaOrEnd";
        index = stringEnd;
        continue;
      }
      let valueEnd = index;
      while (valueEnd < data.length && !isJsonValueDelimiter(data[valueEnd])) {
        valueEnd += 1;
      }
      if (valueEnd === index) {
        break;
      }
      frame.state = "commaOrEnd";
      index = valueEnd;
      continue;
    }

    if (frame.state === "keyOrEnd" || frame.state === "key") {
      if (character === "}" && frame.state === "keyOrEnd") {
        closeContainer();
        continue;
      }
      if (character !== '"') {
        break;
      }
      const keyEnd = scanJsonStringEnd(data, index);
      if (keyEnd === null) {
        break;
      }
      frame.pendingKey = decodeJsonStringContent(data, index + 1, keyEnd - 1);
      frame.state = "colon";
      index = keyEnd;
      continue;
    }

    if (frame.state === "colon") {
      if (character !== ":") {
        break;
      }
      frame.state = "value";
      index += 1;
      continue;
    }

    if (frame.state === "commaOrEnd") {
      if (character === ",") {
        frame.state = "key";
        index += 1;
        continue;
      }
      if (character === "}") {
        closeContainer();
        continue;
      }
      break;
    }

    const key = frame.pendingKey ?? "";
    if (character === "{" || character === "[") {
      recordContainerMember(frame, key);
      stack.push({
        kind: character === "{" ? "object" : "array",
        state: character === "{" ? "keyOrEnd" : "valueOrEnd",
        pendingKey: null,
        isTopLevel: false,
        isErrorObject: character === "{" && key === "error",
        isTopLevelErrorObject: frame.isTopLevel && character === "{" && key === "error",
      });
      index += 1;
      continue;
    }
    if (character === '"') {
      const stringEnd = scanJsonStringEnd(data, index);
      if (stringEnd === null) {
        break;
      }
      recordStringMember(frame, key, index + 1, stringEnd - 1);
      frame.state = "commaOrEnd";
      frame.pendingKey = null;
      index = stringEnd;
      continue;
    }
    let valueEnd = index;
    while (valueEnd < data.length && !isJsonValueDelimiter(data[valueEnd])) {
      valueEnd += 1;
    }
    if (valueEnd === index) {
      break;
    }
    recordPrimitiveMember(frame, key, index, valueEnd);
    frame.state = "commaOrEnd";
    frame.pendingKey = null;
    index = valueEnd;
  }

  return result;
}

/** Find oversized wire-level error text without parsing the full JSON frame. */
function isOversizedJsonErrorFrame(data: string): boolean {
  const frame = scanJsonFrame(data);
  return frame.hasTopLevelError && frame.oversizedErrorText;
}

/** Parse one SSE `data: ...` payload emitted by `/v1/chat/completions`. */
export function parseOpenAiSseData(data: string): ParsedSseFrame | null {
  if (isOversizedJsonErrorFrame(data)) {
    return { done: false, errorMessage: ERROR_TEXT_TOO_LARGE };
  }
  const trimmed = data.trim();
  if (!trimmed) {
    return null;
  }
  if (trimmed === "[DONE]") {
    return { done: true };
  }
  try {
    const parsed = JSON.parse(trimmed) as Record<string, unknown>;
    const errObj = asRecord(parsed.error);
    if (errObj) {
      return {
        done: false,
        errorMessage: boundedErrorText(asString(errObj.message, "Streaming completion error")),
      };
    }
    const choices = Array.isArray(parsed.choices) ? parsed.choices : [];
    const first = asRecord(choices[0]);
    const delta = asRecord(first?.delta);
    const finishRaw = first?.finish_reason;
    const finishReason =
      typeof finishRaw === "string" ? finishRaw : finishRaw === null ? null : undefined;
    return {
      done: false,
      role: typeof delta?.role === "string" ? delta.role : undefined,
      contentDelta: typeof delta?.content === "string" ? delta.content : undefined,
      finishReason,
    };
  } catch {
    return null;
  }
}

interface PendingRpc {
  resolve: (value: unknown) => void;
  reject: (reason: Error) => void;
  timer: ReturnType<typeof setTimeout>;
}

const WS_OPEN = 1;

export class HermesGatewayClient {
  #baseUrl: string;
  #wsPath: string;
  #fallbackWsPath: string | null;
  #bearerToken: string;
  #allowInsecureHttp: boolean;
  #connectTimeoutMs: number;
  #useSessionStorageFallback: boolean;
  #fetchImpl: typeof fetch;
  #webSocketFactory: WebSocketFactory;

  #socket: WebSocketLike | null = null;
  #state: ConnectionState = "disconnected";
  #nextRequestId = 1;
  #connectGeneration = 0;
  #rejectPendingConnect: ((error: Error) => void) | null = null;
  #connectTimer: ReturnType<typeof setTimeout> | null = null;
  #pending = new Map<number | string, PendingRpc>();
  #eventListeners = new Set<(notification: GatewayEventNotification) => void>();
  #stateListeners = new Set<(state: ConnectionState) => void>();
  #activeWsUrl = "";

  constructor(options: GatewayClientOptions = {}) {
    this.#allowInsecureHttp = Boolean(options.allowInsecureHttp);
    this.#connectTimeoutMs =
      typeof options.connectTimeoutMs === "number" &&
      Number.isFinite(options.connectTimeoutMs) &&
      options.connectTimeoutMs > 0
        ? options.connectTimeoutMs
        : CONNECT_HANDSHAKE_TIMEOUT_MS;
    this.#baseUrl = normalizeGatewayBaseUrl(options.baseUrl, {
      allowInsecureHttp: this.#allowInsecureHttp,
    });
    this.#wsPath = options.wsPath ?? "/ws";
    this.#fallbackWsPath =
      options.fallbackWsPath === undefined ? "/api/ws" : options.fallbackWsPath;
    this.#bearerToken = (options.bearerToken ?? "").trim();
    this.#useSessionStorageFallback = options.bearerToken === undefined;
    this.#fetchImpl = options.fetchImpl ?? ((...args) => globalThis.fetch(...args));
    this.#webSocketFactory =
      options.webSocketFactory ?? ((url: string) => new WebSocket(url) as unknown as WebSocketLike);
  }

  get baseUrl(): string {
    return this.#baseUrl;
  }

  get connectionState(): ConnectionState {
    return this.#state;
  }

  get activeWebSocketUrl(): string {
    return this.#activeWsUrl;
  }

  #effectiveBearerToken(): string {
    if (this.#bearerToken.length > 0) {
      return this.#bearerToken;
    }
    if (this.#useSessionStorageFallback) {
      return readSessionBearerToken().trim();
    }
    return "";
  }

  get hasBearerToken(): boolean {
    return this.#effectiveBearerToken().length > 0;
  }

  configure(update: {
    baseUrl?: string;
    bearerToken?: string;
    wsPath?: string;
    allowInsecureHttp?: boolean;
  }): void {
    const nextAllowInsecureHttp =
      update.allowInsecureHttp !== undefined ? update.allowInsecureHttp : this.#allowInsecureHttp;
    if (update.baseUrl !== undefined) {
      this.#baseUrl = normalizeGatewayBaseUrl(update.baseUrl, {
        allowInsecureHttp: nextAllowInsecureHttp,
      });
    } else if (update.allowInsecureHttp === false) {
      this.#baseUrl = normalizeGatewayBaseUrl(this.#baseUrl, { allowInsecureHttp: false });
    }
    this.#allowInsecureHttp = nextAllowInsecureHttp;
    if (update.bearerToken !== undefined) {
      this.#bearerToken = update.bearerToken.trim();
      this.#useSessionStorageFallback = false;
    }
    if (update.wsPath !== undefined && update.wsPath.trim().length > 0) {
      this.#wsPath = update.wsPath.trim();
    }
  }

  onEvent(listener: (notification: GatewayEventNotification) => void): () => void {
    this.#eventListeners.add(listener);
    return () => {
      this.#eventListeners.delete(listener);
    };
  }

  onStateChange(listener: (state: ConnectionState) => void): () => void {
    this.#stateListeners.add(listener);
    return () => {
      this.#stateListeners.delete(listener);
    };
  }

  #setState(next: ConnectionState): void {
    if (this.#state === next) {
      return;
    }
    this.#state = next;
    for (const listener of this.#stateListeners) {
      listener(next);
    }
  }

  #authHeaders(extra?: Record<string, string>): Record<string, string> {
    const headers: Record<string, string> = { ...extra };
    const token = this.#effectiveBearerToken();
    if (token.length > 0) {
      headers.Authorization = `Bearer ${token}`;
    }
    return headers;
  }

  async getHealth(signal?: AbortSignal): Promise<HealthCheckResult> {
    const started = typeof performance !== "undefined" ? performance.now() : Date.now();
    const response = await this.#fetchImpl(`${this.#baseUrl}/healthz`, {
      method: "GET",
      headers: { Accept: "application/json" },
      signal,
    });
    if (!response.ok) {
      throw new Error(`Gateway health check failed (${response.status})`);
    }
    const health = (await response.json()) as HealthResponse;
    const ended = typeof performance !== "undefined" ? performance.now() : Date.now();
    return {
      health,
      latencyMs: Math.max(0, Math.round(ended - started)),
    };
  }

  async listModels(signal?: AbortSignal): Promise<OpenAiModelEntry[]> {
    const response = await this.#fetchImpl(`${this.#baseUrl}/v1/models`, {
      method: "GET",
      headers: this.#authHeaders({ Accept: "application/json" }),
      signal,
    });
    if (!response.ok) {
      throw new Error(`Failed to fetch models (${response.status})`);
    }
    const payload = (await response.json()) as OpenAiModelList;
    return asRecordArrayField<unknown>(payload, "data").map(normalizeModelEntry);
  }

  async chatCompletions(
    request: OpenAiChatRequest,
    options: { sessionId?: string; signal?: AbortSignal } = {},
  ): Promise<OpenAiChatResponse> {
    const headers = this.#authHeaders({
      "Content-Type": "application/json",
      Accept: "application/json",
    });
    if (options.sessionId) {
      headers["x-hermes-session-id"] = options.sessionId;
    }
    const response = await this.#fetchImpl(`${this.#baseUrl}/v1/chat/completions`, {
      method: "POST",
      headers,
      body: JSON.stringify({ ...request, stream: false }),
      signal: options.signal,
    });
    if (!response.ok) {
      const detail = await this.#readErrorMessage(response);
      throw new Error(detail);
    }
    return (await response.json()) as OpenAiChatResponse;
  }

  async streamChatCompletions(
    request: OpenAiChatRequest,
    callbacks: StreamChatCallbacks,
    options: { sessionId?: string; signal?: AbortSignal } = {},
  ): Promise<string> {
    const headers = this.#authHeaders({
      "Content-Type": "application/json",
      Accept: "text/event-stream",
    });
    if (options.sessionId) {
      headers["x-hermes-session-id"] = options.sessionId;
    }
    const response = await this.#fetchImpl(`${this.#baseUrl}/v1/chat/completions`, {
      method: "POST",
      headers,
      body: JSON.stringify({ ...request, stream: true }),
      signal: options.signal,
    });
    if (!response.ok) {
      const detail = await this.#readErrorMessage(response);
      throw new Error(detail);
    }
    if (!response.body) {
      throw new Error("Streaming response body is unavailable");
    }

    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    let fullText = "";
    let sawDone = false;

    const processLine = (line: string): boolean => {
      if (!line.startsWith("data:")) {
        return false;
      }
      const frame = parseOpenAiSseData(line.slice(5));
      if (!frame) {
        return false;
      }
      if (frame.done) {
        sawDone = true;
        return true;
      }
      if (frame.errorMessage) {
        callbacks.onError?.(frame.errorMessage);
        throw new Error(frame.errorMessage);
      }
      if (frame.role) {
        callbacks.onRole?.(frame.role);
      }
      if (frame.contentDelta) {
        fullText += frame.contentDelta;
        callbacks.onDelta(frame.contentDelta);
      }
      if (typeof frame.finishReason === "string" && frame.finishReason.length > 0) {
        sawDone = true;
        callbacks.onFinish?.(frame.finishReason);
      }
      return false;
    };

    try {
      while (true) {
        const { value, done } = await reader.read();
        if (done) {
          break;
        }
        buffer += decoder.decode(value, { stream: true });
        const lines = buffer.split(/\r?\n/);
        buffer = lines.pop() ?? "";
        for (const line of lines) {
          if (processLine(line)) {
            return fullText;
          }
        }
      }

      buffer += decoder.decode();
      if (buffer.length > 0) {
        for (const line of buffer.split(/\r?\n/)) {
          if (processLine(line)) {
            return fullText;
          }
        }
      }

      if (!sawDone) {
        const message = "Streaming response ended unexpectedly before completion";
        callbacks.onError?.(message);
        throw new Error(message);
      }

      return fullText;
    } finally {
      await reader.cancel().catch(() => {});
      reader.releaseLock();
    }
  }

  async #fetchRest(
    method: "GET" | "POST" | "PUT" | "DELETE",
    path: string,
    options: { body?: unknown; signal?: AbortSignal } = {},
  ): Promise<Response> {
    const extraHeaders: Record<string, string> = { Accept: "application/json" };
    const isJsonMethod = method === "POST" || method === "PUT";
    if (isJsonMethod) {
      // Dashboard auth middleware requires Content-Type: application/json on all POST/PUT routes.
      extraHeaders["Content-Type"] = "application/json";
    }
    const init: RequestInit = {
      method,
      headers: this.#authHeaders(extraHeaders),
      signal: options.signal,
    };
    if (isJsonMethod && options.body !== undefined) {
      init.body = JSON.stringify(options.body);
    }
    const response = await this.#fetchImpl(`${this.#baseUrl}${path}`, init);
    if (!response.ok) {
      const message = await this.#readErrorMessage(response);
      throw new GatewayApiError(response.status, message);
    }
    return response;
  }

  async #readJsonRecord(response: Response, label: string): Promise<Record<string, unknown>> {
    let parsed: unknown;
    try {
      parsed = await response.json();
    } catch {
      throw new GatewayApiError(response.status, `Invalid ${label} response`);
    }
    const rec = asRecord(parsed);
    if (!rec) {
      throw new GatewayApiError(response.status, `Invalid ${label} response`);
    }
    return rec;
  }

  async getStatus(signal?: AbortSignal): Promise<GatewayStatusResponse> {
    const response = await this.#fetchRest("GET", "/api/status", { signal });
    const rec = await this.#readJsonRecord(response, "gateway status");
    if (
      typeof rec.status !== "string" ||
      typeof rec.version !== "string" ||
      typeof rec.session_count !== "number" ||
      !Number.isFinite(rec.session_count) ||
      typeof rec.job_count !== "number" ||
      !Number.isFinite(rec.job_count)
    ) {
      throw new GatewayApiError(response.status, "Invalid gateway status response");
    }
    return {
      status: rec.status,
      version: rec.version,
      session_count: rec.session_count,
      job_count: rec.job_count,
    };
  }

  async forkSession(
    id: string,
    body?: ForkSessionRequest,
    signal?: AbortSignal,
  ): Promise<SessionMetadata> {
    const encodedId = encodeURIComponent(requirePathSegment(id, "session id"));
    const response = await this.#fetchRest("POST", `/api/sessions/${encodedId}/fork`, {
      body,
      signal,
    });
    const rec = await this.#readJsonRecord(response, "fork session");
    const session = asRecord(rec.session);
    if (!session || typeof session.id !== "string") {
      throw new GatewayApiError(response.status, "Invalid fork session response");
    }
    return session as unknown as SessionMetadata;
  }

  async deleteSession(id: string, signal?: AbortSignal): Promise<void> {
    const encodedId = encodeURIComponent(requirePathSegment(id, "session id"));
    await this.#fetchRest("DELETE", `/api/sessions/${encodedId}`, { signal });
  }

  async setSessionModel(
    sessionId: string,
    model: string,
    signal?: AbortSignal,
  ): Promise<SetSessionModelResponse> {
    const rawSessionId = requirePathSegment(sessionId, "session id");
    const encodedId = encodeURIComponent(rawSessionId);
    const trimmed = requireModelName(model);
    const response = await this.#fetchRest("POST", `/api/sessions/${encodedId}/model`, {
      body: { model: trimmed },
      signal,
    });
    const rec = await this.#readJsonRecord(response, "set session model");
    if (
      typeof rec.session_id !== "string" ||
      rec.session_id.trim().length === 0 ||
      rec.session_id !== rawSessionId ||
      typeof rec.model !== "string" ||
      rec.model.trim().length === 0 ||
      typeof rec.scope !== "string" ||
      rec.scope.trim().length === 0
    ) {
      throw new GatewayApiError(response.status, "Invalid set session model response");
    }
    return {
      session_id: rec.session_id,
      model: rec.model,
      scope: rec.scope,
    };
  }

  async compactSession(sessionId: string, signal?: AbortSignal): Promise<CompactSessionResponse> {
    const rawSessionId = requirePathSegment(sessionId, "session id");
    const encodedId = encodeURIComponent(rawSessionId);
    const response = await this.#fetchRest("POST", `/api/sessions/${encodedId}/compact`, {
      body: {},
      signal,
    });
    const rec = await this.#readJsonRecord(response, "compact session");
    if (
      typeof rec.session_id !== "string" ||
      rec.session_id.trim().length === 0 ||
      rec.session_id !== rawSessionId ||
      typeof rec.compressed !== "boolean" ||
      !isNonNegativeSafeInteger(rec.before_messages) ||
      !isNonNegativeSafeInteger(rec.after_messages)
    ) {
      throw new GatewayApiError(response.status, "Invalid compact session response");
    }
    return {
      session_id: rec.session_id,
      compressed: rec.compressed,
      before_messages: rec.before_messages,
      after_messages: rec.after_messages,
    };
  }

  async undoSession(sessionId: string, signal?: AbortSignal): Promise<UndoSessionResponse> {
    const rawSessionId = requirePathSegment(sessionId, "session id");
    const encodedId = encodeURIComponent(rawSessionId);
    const response = await this.#fetchRest("POST", `/api/sessions/${encodedId}/undo`, {
      body: {},
      signal,
    });
    const rec = await this.#readJsonRecord(response, "undo session");
    if (
      typeof rec.session_id !== "string" ||
      rec.session_id.trim().length === 0 ||
      rec.session_id !== rawSessionId ||
      typeof rec.restored !== "boolean"
    ) {
      throw new GatewayApiError(response.status, "Invalid undo session response");
    }
    if (rec.restored) {
      if (!isNonNegativeSafeInteger(rec.turn)) {
        throw new GatewayApiError(response.status, "Invalid undo session response");
      }
      return {
        session_id: rec.session_id,
        restored: true,
        turn: rec.turn,
      };
    }
    if (rec.turn !== null) {
      throw new GatewayApiError(response.status, "Invalid undo session response");
    }
    return {
      session_id: rec.session_id,
      restored: false,
      turn: null,
    };
  }

  async listToolsets(signal?: AbortSignal): Promise<ToolsetsResponse> {
    const response = await this.#fetchRest("GET", "/v1/toolsets", { signal });
    const rec = await this.#readJsonRecord(response, "toolsets");
    if (
      !Array.isArray(rec.toolsets) ||
      !isNonNegativeSafeInteger(rec.count) ||
      !isNonNegativeSafeInteger(rec.total_tools) ||
      rec.count !== rec.toolsets.length
    ) {
      throw new GatewayApiError(response.status, "Invalid toolsets response");
    }
    const toolsets: ToolsetSummary[] = [];
    for (const item of rec.toolsets) {
      const entry = asRecord(item);
      if (
        !entry ||
        typeof entry.name !== "string" ||
        entry.name.trim().length === 0 ||
        !isNonNegativeSafeInteger(entry.tool_count) ||
        !Array.isArray(entry.tools) ||
        entry.tools.some((tool) => typeof tool !== "string") ||
        (entry.tools.length > 0 && entry.tool_count < entry.tools.length)
      ) {
        throw new GatewayApiError(response.status, "Invalid toolsets response");
      }
      toolsets.push({
        name: entry.name,
        tool_count: entry.tool_count,
        tools: [...(entry.tools as string[])],
      });
    }
    return {
      toolsets,
      count: rec.count,
      total_tools: rec.total_tools,
    };
  }

  async listSkills(signal?: AbortSignal): Promise<SkillsResponse> {
    const response = await this.#fetchRest("GET", "/v1/skills", { signal });
    const rec = await this.#readJsonRecord(response, "skills");
    if (
      !Array.isArray(rec.skills) ||
      !isNonNegativeSafeInteger(rec.count) ||
      rec.count !== rec.skills.length
    ) {
      throw new GatewayApiError(response.status, "Invalid skills response");
    }
    const skills: SkillSummary[] = [];
    for (const item of rec.skills) {
      const entry = asRecord(item);
      if (
        !entry ||
        typeof entry.name !== "string" ||
        entry.name.trim().length === 0 ||
        typeof entry.description !== "string" ||
        (entry.category !== null && typeof entry.category !== "string") ||
        (entry.path !== undefined && typeof entry.path !== "string") ||
        (entry.revoked !== undefined && typeof entry.revoked !== "string") ||
        (entry.enabled !== undefined && typeof entry.enabled !== "boolean") ||
        (entry.locked !== undefined && typeof entry.locked !== "boolean")
      ) {
        throw new GatewayApiError(response.status, "Invalid skills response");
      }
      skills.push(normalizeSkillSummary(entry));
    }
    return {
      skills,
      count: rec.count,
    };
  }

  async getSkillContent(name: string, path?: string, signal?: AbortSignal): Promise<SkillContent> {
    const query = new URLSearchParams({ name });
    if (path !== undefined) {
      query.set("path", path);
    }
    const response = await this.#fetchRest("GET", `/api/skills/content?${query.toString()}`, {
      signal,
    });
    const rec = await this.#readJsonRecord(response, "skill content");
    if (
      typeof rec.name !== "string" ||
      typeof rec.content !== "string" ||
      (rec.path !== undefined && typeof rec.path !== "string")
    ) {
      throw new GatewayApiError(response.status, "Invalid skill content response");
    }
    return rec as unknown as SkillContent;
  }

  async updateSkillContent(
    name: string,
    content: string,
    path?: string,
    signal?: AbortSignal,
  ): Promise<{ success: boolean; name?: string; path?: string }> {
    const response = await this.#fetchRest("PUT", "/api/skills/content", {
      body: { name, content, path },
      signal,
    });
    const rec = await this.#readJsonRecord(response, "update skill content");
    if (rec.success !== true) {
      throw new GatewayApiError(response.status, "Invalid update skill response");
    }
    return rec as unknown as { success: boolean; name?: string; path?: string };
  }

  async toggleSkill(
    name: string,
    enabled: boolean,
    path?: string,
    signal?: AbortSignal,
  ): Promise<{ ok: boolean; name: string; enabled: boolean }> {
    const response = await this.#fetchRest("PUT", "/api/skills/toggle", {
      body: { name, enabled, path },
      signal,
    });
    const rec = await this.#readJsonRecord(response, "toggle skill");
    if (rec.ok !== true || typeof rec.name !== "string" || typeof rec.enabled !== "boolean") {
      throw new GatewayApiError(response.status, "Invalid toggle skill response");
    }
    return rec as unknown as { ok: boolean; name: string; enabled: boolean };
  }

  async lockSkill(
    name: string,
    locked: boolean,
    path?: string,
    signal?: AbortSignal,
  ): Promise<{ ok: boolean; name: string; locked: boolean }> {
    const response = await this.#fetchRest("PUT", "/api/skills/lock", {
      body: { name, locked, path },
      signal,
    });
    const rec = await this.#readJsonRecord(response, "lock skill");
    if (rec.ok !== true || typeof rec.name !== "string" || typeof rec.locked !== "boolean") {
      throw new GatewayApiError(response.status, "Invalid lock skill response");
    }
    return rec as unknown as { ok: boolean; name: string; locked: boolean };
  }

  async createJob(body: CreateJobRequest, signal?: AbortSignal): Promise<CronJobRecord> {
    const response = await this.#fetchRest("POST", "/api/jobs", { body, signal });
    const rec = await this.#readJsonRecord(response, "create job");
    const job = asRecord(rec.job);
    if (!job || typeof job.id !== "string") {
      throw new GatewayApiError(response.status, "Invalid create job response");
    }
    return job as unknown as CronJobRecord;
  }

  async deleteJob(id: string, signal?: AbortSignal): Promise<void> {
    const encodedId = encodeURIComponent(requirePathSegment(id, "job id"));
    await this.#fetchRest("DELETE", `/api/jobs/${encodedId}`, { signal });
  }

  async pauseJob(id: string, signal?: AbortSignal): Promise<JobToggleResponse> {
    const encodedId = encodeURIComponent(requirePathSegment(id, "job id"));
    const response = await this.#fetchRest("POST", `/api/jobs/${encodedId}/pause`, { signal });
    return this.#parseJobToggle(response, "pause job");
  }

  async resumeJob(id: string, signal?: AbortSignal): Promise<JobToggleResponse> {
    const encodedId = encodeURIComponent(requirePathSegment(id, "job id"));
    const response = await this.#fetchRest("POST", `/api/jobs/${encodedId}/resume`, { signal });
    return this.#parseJobToggle(response, "resume job");
  }

  async runJob(id: string, signal?: AbortSignal): Promise<CronRunRecord> {
    const encodedId = encodeURIComponent(requirePathSegment(id, "job id"));
    const response = await this.#fetchRest("POST", `/api/jobs/${encodedId}/run`, { signal });
    const rec = await this.#readJsonRecord(response, "run job");
    const run = asRecord(rec.run);
    if (
      !run ||
      !isNonNegativeSafeInteger(run.id) ||
      typeof run.job_id !== "string" ||
      typeof run.started_at !== "string" ||
      typeof run.status !== "string" ||
      typeof run.summary !== "string" ||
      (run.finished_at !== undefined &&
        run.finished_at !== null &&
        typeof run.finished_at !== "string")
    ) {
      throw new GatewayApiError(response.status, "Invalid run job response");
    }
    return {
      id: run.id,
      job_id: run.job_id,
      started_at: run.started_at,
      finished_at: run.finished_at ?? null,
      status: run.status,
      summary: run.summary,
    };
  }

  async #parseJobToggle(response: Response, label: string): Promise<JobToggleResponse> {
    const rec = await this.#readJsonRecord(response, label);
    if (typeof rec.id !== "string" || typeof rec.enabled !== "boolean") {
      throw new GatewayApiError(response.status, `Invalid ${label} response`);
    }
    return { id: rec.id, enabled: rec.enabled };
  }

  async getJobRuns(id: string, limit?: number, signal?: AbortSignal): Promise<CronRunRecord[]> {
    const encodedId = encodeURIComponent(requirePathSegment(id, "job id"));
    const params = new URLSearchParams();
    if (limit !== undefined && Number.isFinite(limit) && limit >= 1) {
      params.set("limit", String(Math.floor(limit)));
    }
    const query = params.toString();
    const response = await this.#fetchRest(
      "GET",
      `/api/jobs/${encodedId}/runs${query ? `?${query}` : ""}`,
      { signal },
    );
    const rec = await this.#readJsonRecord(response, "job runs");
    if (!Array.isArray(rec.runs)) {
      throw new GatewayApiError(response.status, "Invalid job runs response");
    }
    return asRecordArray<unknown>(rec.runs).map(normalizeCronRun);
  }

  async listMemory(
    scope?: MemoryScope,
    limit?: number,
    signal?: AbortSignal,
  ): Promise<DashboardMemoryEntry[]> {
    const params = new URLSearchParams();
    if (scope !== undefined) {
      params.set("scope", scope);
    }
    if (limit !== undefined && Number.isFinite(limit) && limit >= 1) {
      params.set("limit", String(Math.floor(limit)));
    }
    const query = params.toString();
    const response = await this.#fetchRest("GET", `/api/memory${query ? `?${query}` : ""}`, {
      signal,
    });
    const rec = await this.#readJsonRecord(response, "memory list");
    if (!Array.isArray(rec.memories)) {
      throw new GatewayApiError(response.status, "Invalid memory list response");
    }
    return asRecordArray<unknown>(rec.memories).map(normalizeDashboardMemoryEntry);
  }

  async searchMemory(
    query: string,
    scope?: MemoryScope,
    limit?: number,
    signal?: AbortSignal,
  ): Promise<MemorySearchResponse> {
    const validated = requireMemorySearchQuery(query);
    const params = new URLSearchParams();
    params.set("q", validated);
    if (scope !== undefined) {
      params.set("scope", scope);
    }
    if (limit !== undefined && Number.isFinite(limit) && limit >= 1) {
      params.set("limit", String(Math.floor(limit)));
    }
    const response = await this.#fetchRest("GET", `/api/memory/search?${params.toString()}`, {
      signal,
    });
    const rec = await this.#readJsonRecord(response, "memory search");
    if (!Array.isArray(rec.entries) || !isNonNegativeSafeInteger(rec.count)) {
      throw new GatewayApiError(response.status, "Invalid memory search response");
    }
    return {
      entries: asRecordArray<unknown>(rec.entries).map(normalizeDashboardMemoryEntry),
      count: rec.count,
    };
  }

  async getConfig(signal?: AbortSignal): Promise<GatewayConfigResponse> {
    const response = await this.#fetchRest("GET", "/api/config", { signal });
    const rec = await this.#readJsonRecord(response, "gateway config");
    if (
      typeof rec.bind !== "string" ||
      !isNonNegativeSafeInteger(rec.port) ||
      typeof rec.enable_openai_api !== "boolean" ||
      !isNonNegativeSafeInteger(rec.allow_from_count) ||
      !isNonNegativeSafeInteger(rec.allow_admin_from_count) ||
      typeof rec.whatsapp_configured !== "boolean" ||
      typeof rec.msgraph_configured !== "boolean" ||
      typeof rec.memory_enabled !== "boolean" ||
      !isNonNegativeSafeInteger(rec.memory_max_entries) ||
      !isNonNegativeSafeInteger(rec.cron_max_concurrency) ||
      !isNonNegativeSafeInteger(rec.cron_job_timeout_secs) ||
      typeof rec.managed_locked !== "boolean"
    ) {
      throw new GatewayApiError(response.status, "Invalid gateway config response");
    }
    return {
      bind: rec.bind,
      port: rec.port,
      enable_openai_api: rec.enable_openai_api,
      allow_from_count: rec.allow_from_count,
      allow_admin_from_count: rec.allow_admin_from_count,
      whatsapp_configured: rec.whatsapp_configured,
      msgraph_configured: rec.msgraph_configured,
      memory_enabled: rec.memory_enabled,
      memory_max_entries: rec.memory_max_entries,
      cron_max_concurrency: rec.cron_max_concurrency,
      cron_job_timeout_secs: rec.cron_job_timeout_secs,
      managed_locked: rec.managed_locked,
    };
  }

  async upsertMemory(
    body: UpsertMemoryRequest,
    signal?: AbortSignal,
  ): Promise<DashboardMemoryEntry> {
    const response = await this.#fetchRest("PUT", "/api/memory", { body, signal });
    const rec = await this.#readJsonRecord(response, "upsert memory");
    const memory = asRecord(rec.memory);
    if (!memory || typeof memory.id !== "string") {
      throw new GatewayApiError(response.status, "Invalid upsert memory response");
    }
    return memory as unknown as DashboardMemoryEntry;
  }

  async deleteMemory(scope: MemoryScope, key: string, signal?: AbortSignal): Promise<void> {
    const encodedScope = encodeURIComponent(requirePathSegment(scope, "memory scope"));
    const encodedKey = encodeURIComponent(requirePathSegment(key, "memory key"));
    await this.#fetchRest("DELETE", `/api/memory/${encodedScope}/${encodedKey}`, { signal });
  }

  async getPairingStatus(signal?: AbortSignal): Promise<PairingStatusResponse> {
    const response = await this.#fetchRest("GET", "/api/pairing", { signal });
    const rec = await this.#readJsonRecord(response, "pairing status");
    if (
      typeof rec.tracked_senders !== "number" ||
      !Number.isFinite(rec.tracked_senders) ||
      typeof rec.locked !== "boolean"
    ) {
      throw new GatewayApiError(response.status, "Invalid pairing status response");
    }
    return {
      tracked_senders: rec.tracked_senders,
      locked: rec.locked,
    };
  }

  async #readBoundedText(response: Response): Promise<string> {
    if (!response.body) {
      return (await response.text()).slice(0, MAX_ERROR_BODY_BYTES);
    }
    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let totalBytes = 0;
    let text = "";
    try {
      while (totalBytes < MAX_ERROR_BODY_BYTES) {
        const { value, done } = await reader.read();
        if (done) {
          break;
        }
        const remaining = MAX_ERROR_BODY_BYTES - totalBytes;
        const slice = value.byteLength > remaining ? value.subarray(0, remaining) : value;
        totalBytes += slice.byteLength;
        text += decoder.decode(slice, { stream: totalBytes < MAX_ERROR_BODY_BYTES });
      }
      text += decoder.decode();
    } finally {
      await reader.cancel().catch(() => {});
      reader.releaseLock();
    }
    return text;
  }

  async #readErrorMessage(response: Response): Promise<string> {
    try {
      const raw = await this.#readBoundedText(response);
      if (raw.length > 0) {
        const body = JSON.parse(raw) as { error?: { message?: unknown } };
        if (typeof body.error?.message === "string" && body.error.message.trim().length > 0) {
          const token = this.#effectiveBearerToken();
          let sanitized = body.error.message;
          if (token.length > 0) {
            sanitized = sanitized.replaceAll(token, "[REDACTED]");
            const encodedToken = encodeURIComponent(token);
            if (encodedToken !== token) {
              sanitized = sanitized.replaceAll(encodedToken, "[REDACTED]");
            }
          }
          return sanitized.slice(0, MAX_ERROR_MESSAGE_CHARS);
        }
      }
    } catch {
      // Ignore parse failure and fall back to status code.
    }
    return `Gateway request failed (${response.status})`;
  }

  #clearConnectTimer(): void {
    if (this.#connectTimer !== null) {
      clearTimeout(this.#connectTimer);
      this.#connectTimer = null;
    }
  }

  #detachAndCloseSocket(socket: WebSocketLike, code?: number, reason?: string): void {
    socket.onopen = null;
    socket.onmessage = null;
    socket.onerror = null;
    socket.onclose = null;
    try {
      if (code !== undefined) {
        socket.close(code, reason);
      } else {
        socket.close();
      }
    } catch {
      // Ignore close errors on already-closed sockets.
    }
  }

  async connect(): Promise<void> {
    this.disconnect();
    const generation = ++this.#connectGeneration;
    const urlOptions: NormalizeGatewayUrlOptions = {
      allowInsecureHttp: this.#allowInsecureHttp,
    };
    const primaryUrl = buildWebSocketUrl(this.#baseUrl, this.#wsPath, urlOptions);
    try {
      await this.#openSocket(primaryUrl, generation);
      return;
    } catch (primaryError) {
      if (generation !== this.#connectGeneration) {
        throw primaryError;
      }
      if (primaryError instanceof GatewayRpcError) {
        this.#setState("error");
        throw primaryError;
      }
      if (this.#fallbackWsPath && this.#fallbackWsPath !== this.#wsPath) {
        const fallbackUrl = buildWebSocketUrl(this.#baseUrl, this.#fallbackWsPath, urlOptions);
        try {
          await this.#openSocket(fallbackUrl, generation);
          return;
        } catch (fallbackError) {
          if (generation !== this.#connectGeneration) {
            throw fallbackError;
          }
          this.#setState("error");
          throw primaryError;
        }
      }
      this.#setState("error");
      throw primaryError;
    }
  }

  #openSocket(url: string, generation: number): Promise<void> {
    if (generation !== this.#connectGeneration) {
      return Promise.reject(new Error("WebSocket disconnected"));
    }
    this.#setState("connecting");
    this.#activeWsUrl = url;

    return new Promise<void>((resolve, reject) => {
      let settled = false;
      let authenticating = false;
      const socket = this.#webSocketFactory(url);
      this.#socket = socket;

      const isCurrent = (): boolean =>
        generation === this.#connectGeneration && this.#socket === socket;

      let handshakeTimer: ReturnType<typeof setTimeout> | null = null;
      const clearHandshakeTimer = (): void => {
        if (handshakeTimer !== null) {
          clearTimeout(handshakeTimer);
          if (this.#connectTimer === handshakeTimer) {
            this.#connectTimer = null;
          }
          handshakeTimer = null;
        }
      };

      const settleReject = (error: Error): void => {
        if (settled) {
          return;
        }
        settled = true;
        clearHandshakeTimer();
        if (this.#rejectPendingConnect === settleReject) {
          this.#rejectPendingConnect = null;
        }
        reject(error);
      };

      const settleResolve = (): void => {
        if (settled) {
          return;
        }
        settled = true;
        clearHandshakeTimer();
        if (this.#rejectPendingConnect === settleReject) {
          this.#rejectPendingConnect = null;
        }
        resolve();
      };

      this.#rejectPendingConnect = settleReject;
      this.#clearConnectTimer();
      handshakeTimer = setTimeout(() => {
        if (this.#connectTimer === handshakeTimer) {
          this.#connectTimer = null;
        }
        handshakeTimer = null;
        if (!isCurrent() || settled || authenticating) {
          return;
        }
        this.#socket = null;
        this.#detachAndCloseSocket(socket, 4000, "handshake timeout");
        settleReject(
          new Error(`WebSocket handshake timed out after ${this.#connectTimeoutMs}ms for ${url}`),
        );
      }, this.#connectTimeoutMs);
      this.#connectTimer = handshakeTimer;

      socket.onopen = () => {
        if (!isCurrent() || settled) {
          return;
        }
        clearHandshakeTimer();
        const token = this.#effectiveBearerToken();
        if (token.length > 0) {
          authenticating = true;
          void this.request<AuthResult>("auth", { token }, AUTH_RPC_TIMEOUT_MS)
            .then(() => {
              authenticating = false;
              if (!isCurrent() || settled) {
                return;
              }
              this.#setState("connected");
              settleResolve();
            })
            .catch((error: unknown) => {
              authenticating = false;
              const authError =
                error instanceof Error ? error : new Error("WebSocket authentication failed");
              if (isCurrent()) {
                this.#socket = null;
                this.#detachAndCloseSocket(socket, 4001, "authentication failed");
                this.#setState("error");
              }
              settleReject(authError);
            });
          return;
        }
        this.#setState("connected");
        settleResolve();
      };

      socket.onmessage = (event: MessageEvent) => {
        if (!isCurrent()) {
          return;
        }
        this.#handleIncomingFrame(event.data);
      };

      socket.onerror = () => {
        if (!isCurrent()) {
          return;
        }
        if (!settled && !authenticating) {
          this.#socket = null;
          this.#detachAndCloseSocket(socket);
          settleReject(new Error(`WebSocket connection failed for ${url}`));
        }
      };

      socket.onclose = () => {
        if (!isCurrent()) {
          return;
        }
        clearHandshakeTimer();
        this.#socket = null;
        this.#rejectAllPending(new Error("WebSocket connection closed"));
        if (authenticating) {
          this.#setState("error");
          return;
        }
        if (!settled) {
          this.#setState("error");
          settleReject(new Error(`WebSocket closed before handshake for ${url}`));
        } else {
          this.#setState("disconnected");
        }
      };
    });
  }

  disconnect(): void {
    this.#connectGeneration += 1;
    this.#clearConnectTimer();
    const rejectPendingConnect = this.#rejectPendingConnect;
    this.#rejectPendingConnect = null;
    const socket = this.#socket;
    this.#socket = null;
    const disconnectError = new Error("WebSocket disconnected");
    this.#rejectAllPending(disconnectError);
    if (socket) {
      this.#detachAndCloseSocket(socket, 1000, "client disconnect");
    }
    this.#setState("disconnected");
    rejectPendingConnect?.(disconnectError);
  }

  #settlePending(requestId: number | string, settle: (entry: PendingRpc) => void): void {
    const entry = this.#pending.get(requestId);
    if (!entry) {
      return;
    }
    clearTimeout(entry.timer);
    try {
      settle(entry);
    } catch (error) {
      try {
        entry.reject(
          error instanceof Error ? error : new Error("Failed to settle JSON-RPC request"),
        );
      } catch {
        // Settlement was attempted before the pending entry is removed.
      }
    } finally {
      this.#pending.delete(requestId);
    }
  }

  #rejectAllPending(error: Error): void {
    for (const requestId of [...this.#pending.keys()]) {
      this.#settlePending(requestId, (entry) => entry.reject(error));
    }
  }

  #rejectOversizedRpcError(frame: JsonFrameScan): void {
    const requestId = frame.id;
    if (!frame.hasUsableId || requestId === null) {
      this.#rejectAllPending(new Error(ERROR_TEXT_TOO_LARGE));
      return;
    }
    this.#settlePending(requestId, (entry) => {
      entry.reject(new GatewayRpcError(frame.errorCode ?? -32603, ERROR_TEXT_TOO_LARGE));
    });
  }

  #handleIncomingFrame(rawData: unknown): void {
    if (typeof rawData !== "string") {
      return;
    }
    const frame = scanJsonFrame(rawData);
    if (
      frame.oversizedErrorText &&
      frame.hasTopLevelError &&
      !frame.hasTopLevelMethod &&
      !frame.hasTopLevelResult
    ) {
      this.#rejectOversizedRpcError(frame);
      return;
    }
    let parsed: Record<string, unknown>;
    try {
      const value: unknown = JSON.parse(rawData);
      const rec = asRecord(value);
      if (!rec) {
        return;
      }
      parsed = rec;
    } catch {
      return;
    }

    if (typeof parsed.method === "string" && parsed.id === undefined) {
      if (parsed.method === "event") {
        const params = asRecord(parsed.params);
        const sessionId = asString(params?.session_id ?? params?.sessionId);
        const event =
          normalizeAgentEvent(params?.event) ??
          normalizeMessageStart(params) ??
          normalizeUpstreamMessageEvent(params);
        if (event) {
          const notification: GatewayEventNotification = { sessionId, event };
          for (const listener of this.#eventListeners) {
            listener(notification);
          }
        }
      }
      return;
    }

    const response = parsed as unknown as RpcResponse;
    const responseId = response.id;
    if (responseId === undefined || responseId === null) {
      return;
    }
    let rpcError: GatewayRpcError | null = null;
    if (response.error !== undefined && response.error !== null) {
      const errorRecord = asRecord(response.error);
      const code =
        typeof errorRecord?.code === "number" && Number.isFinite(errorRecord.code)
          ? errorRecord.code
          : -32603;
      const message = boundedErrorText(
        errorRecord ? errorRecord.message : response.error,
        ERROR_TEXT_FALLBACK,
      );
      rpcError = new GatewayRpcError(code, message, errorRecord?.data);
    }
    this.#settlePending(responseId, (entry) => {
      if (rpcError) {
        entry.reject(rpcError);
        return;
      }
      entry.resolve(response.result);
    });
  }

  request<TResult = unknown>(
    method: string,
    params: Record<string, unknown> = {},
    timeoutMs = DEFAULT_RPC_TIMEOUT_MS,
  ): Promise<TResult> {
    if (!this.#socket || this.#socket.readyState !== WS_OPEN) {
      return Promise.reject(new Error("WebSocket is not connected"));
    }

    const id = this.#nextRequestId++;
    const frame: RpcRequest = {
      jsonrpc: JSONRPC_VERSION,
      id,
      method,
      params,
    };

    return new Promise<TResult>((resolve, reject) => {
      const timer = setTimeout(() => {
        this.#pending.delete(id);
        reject(new Error(`RPC timeout for ${method} after ${timeoutMs}ms`));
      }, timeoutMs);

      this.#pending.set(id, {
        resolve: (value) => resolve(value as TResult),
        reject,
        timer,
      });

      try {
        this.#socket?.send(JSON.stringify(frame));
      } catch (error) {
        clearTimeout(timer);
        this.#pending.delete(id);
        reject(error instanceof Error ? error : new Error("Failed to transmit JSON-RPC frame"));
      }
    });
  }

  rpcHealth(): Promise<HealthResponse> {
    return this.request<HealthResponse>("health", {});
  }

  createSession(params: { session_id?: string; model?: string } = {}): Promise<SessionMetadata> {
    return this.request<SessionMetadata>("session.create", params);
  }

  async listSessions(params: { limit?: number; offset?: number } = {}): Promise<SessionMetadata[]> {
    const result = await this.request<unknown>("session.list", params);
    return asRecordArrayField<unknown>(result, "sessions").map(normalizeSessionMetadata);
  }

  /** Read the local workspace rooms kept in the gateway's Hermes home. */
  async listLocalRooms(): Promise<LocalRoomsResponse> {
    const result = await this.request<unknown>("room.list", {});
    const rooms = asRecordArrayField<unknown>(result, "rooms").map(normalizeLocalRoom);
    return { rooms, count: asNumber(asRecord(result)?.count, rooms.length) };
  }

  /** Create a local room; the gateway sanitizes the text onto one line. */
  async createLocalRoom(input: CreateLocalRoomRequest): Promise<LocalRoom> {
    const result = await this.request<unknown>("room.create", { ...input });
    return normalizeLocalRoom(asRecord(result)?.room);
  }

  /** Add a session to a local room. Resolving `changed: false` means it was already a member. */
  async joinLocalRoom(roomId: string, sessionId: string): Promise<LocalRoomMembershipResult> {
    const result = await this.request<unknown>("room.join", {
      room_id: roomId,
      session_id: sessionId,
    });
    return {
      room: normalizeLocalRoom(asRecord(result)?.room),
      changed: asRecord(result)?.joined === true,
    };
  }

  /** Remove a session from a local room. Resolving `changed: false` means it was not a member. */
  async leaveLocalRoom(roomId: string, sessionId: string): Promise<LocalRoomMembershipResult> {
    const result = await this.request<unknown>("room.leave", {
      room_id: roomId,
      session_id: sessionId,
    });
    return {
      room: normalizeLocalRoom(asRecord(result)?.room),
      changed: asRecord(result)?.left === true,
    };
  }

  /** Delete a local room. Deleting an absent room resolves `deleted: false`. */
  async deleteLocalRoom(roomId: string): Promise<LocalRoomDeletionResult> {
    const result = await this.request<unknown>("room.delete", { room_id: roomId });
    const record = asRecord(result);
    return {
      room_id: asString(record?.room_id, roomId),
      deleted: record?.deleted === true,
    };
  }

  async getSessionHistory(sessionId: string): Promise<Message[]> {
    const result = await this.request<unknown>("session.history", { session_id: sessionId });
    return asRecordArrayField<Message>(result, "messages", "history");
  }

  /**
   * Read one session's subagent state over `subagent.list`: its live roster
   * rows plus the settled durable task records of its reloaded fan-outs, so
   * a client that just loaded or switched to the session can hydrate what
   * finished while it was away.
   */
  async subagentList(sessionId: string): Promise<SubagentListResult> {
    const result = await this.request<unknown>("subagent.list", { session_id: sessionId });
    return {
      subagents: asRecordArrayField<unknown>(result, "subagents").map(normalizeSubagentStatusRow),
      delegations: asRecordArrayField<unknown>(result, "delegations").map(
        normalizeFailedDelegationTask,
      ),
      outcomes: asRecordArrayField<unknown>(result, "outcomes").map(normalizeSettledDelegationTask),
    };
  }

  sendTurn(sessionId: string, prompt: string): Promise<TurnSendResult> {
    return this.request<TurnSendResult>(
      "turn.send",
      { session_id: sessionId, prompt },
      TURN_RPC_TIMEOUT_MS,
    );
  }

  steerTurn(sessionId: string, prompt: string): Promise<TurnSteerResult> {
    return this.request<TurnSteerResult>("turn.steer", { session_id: sessionId, prompt });
  }

  cancelTurn(sessionId: string): Promise<TurnCancelResult> {
    return this.request<TurnCancelResult>("turn.cancel", { session_id: sessionId });
  }

  /**
   * Attach this connection to the session's currently running turn so its
   * `message.start` and reply frames arrive live without this window having
   * submitted the turn. Resolves `true` only when the gateway reports an active
   * subscription; an idle or already completed turn resolves `false`, so
   * callers can forget the session and subscribe again when a later peer turn
   * starts. A live subscription ends by itself when the turn settles or the
   * socket closes; the gateway has no unsubscribe RPC.
   */
  async subscribeTurn(sessionId: string): Promise<boolean> {
    const result = await this.request<unknown>("turn.subscribe", { session_id: sessionId });
    return asRecord(result)?.subscribed === true;
  }

  respondApproval(
    approvalId: string,
    choice: ApprovalChoice,
    sessionId?: string,
  ): Promise<ApprovalRespondResult> {
    const params: Record<string, unknown> = {
      approval_id: approvalId,
      choice,
    };
    const trimmedSessionId = sessionId?.trim();
    if (trimmedSessionId) {
      params.session_id = trimmedSessionId;
    }
    return this.request<ApprovalRespondResult>("approval.respond", params);
  }

  async listCronJobs(): Promise<CronJobRecord[]> {
    const result = await this.request<unknown>("cron.list", {});
    return asRecordArrayField<unknown>(result, "jobs", "cron_jobs").map(normalizeCronJob);
  }

  async listToolsOptional(): Promise<ToolDescriptor[] | null> {
    const result = await this.#optionalRpc<unknown>("tools.list");
    if (result === null) {
      return null;
    }
    return asRecordArrayField<unknown>(result, "tools").map(normalizeToolDescriptor);
  }

  async listMemoryOptional(): Promise<MemoryEntry[] | null> {
    const result = await this.#optionalRpc<unknown>("memory.list");
    if (result === null) {
      return null;
    }
    return asRecordArrayField<unknown>(result, "memories", "entries").map(normalizeMemoryEntry);
  }

  async listKanbanOptional(): Promise<KanbanCardItem[] | null> {
    const result = await this.#optionalRpc<unknown>("kanban.list");
    if (result === null) {
      return null;
    }
    return asRecordArrayField<unknown>(result, "kanban", "cards", "items").map(normalizeKanbanCard);
  }

  async #optionalRpc<T>(method: string): Promise<T | null> {
    try {
      return await this.request<T>(method, {});
    } catch (error) {
      if (error instanceof GatewayRpcError && error.code === -32601) {
        return null;
      }
      return null;
    }
  }
}

/** The room methods the workspace rooms panel needs, satisfied by a client or a test double. */
export type LocalRoomsClient = Pick<
  HermesGatewayClient,
  "createLocalRoom" | "deleteLocalRoom" | "joinLocalRoom" | "leaveLocalRoom" | "listLocalRooms"
>;
