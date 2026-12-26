/**
 * Canonical TypeScript DTOs mirroring `hermes-core`, `hermes-gateway`, and
 * `hermes-storage` wire formats.
 */

export const JSONRPC_VERSION = "2.0" as const;
export const EXPECTED_PROTOCOL_VERSION = "hermes-gateway-v1" as const;

export type ConnectionState = "disconnected" | "connecting" | "connected" | "error";

export type Role = "system" | "user" | "assistant" | "tool";

export type ApprovalChoice = "approve_once" | "approve_session" | "deny";

export type RiskTier = "low" | "medium" | "high" | "critical";

export interface HealthResponse {
  status: string;
  protocol: string;
  version: string;
}

export interface HealthCheckResult {
  health: HealthResponse;
  latencyMs: number;
}

export interface TokenUsage {
  input_tokens: number;
  output_tokens: number;
  cache_read_tokens?: number;
  cache_write_tokens?: number;
  reasoning_tokens?: number;
}

export interface ToolCall {
  id: string;
  name: string;
  arguments: unknown;
}

export interface Message {
  role: Role;
  content: string;
  reasoning?: string | null;
  tool_calls?: ToolCall[];
  tool_call_id?: string | null;
  name?: string | null;
  display_kind?: string | null;
  message_uid?: string | null;
  live_background?: boolean;
  /** Stored presentation metadata; a queued correction's row records its
   *  `submission_id` here so a peer bubble can be matched to the row. */
  display_metadata?: Record<string, unknown> | null;
  /** Client-side submission identity for an optimistic or peer user bubble. */
  submission_id?: string | null;
  /** Bounded `@image:` / `@file:` refs a peer user bubble renders below its text. */
  attachment_refs?: string[];
  created_at: string;
}

export interface SessionMetadata {
  id: string;
  title: string;
  platform: string;
  provider: string;
  model: string;
  cwd: string;
  parent_session_id?: string | null;
  usage: TokenUsage;
  message_count: number;
  created_at: string;
  updated_at: string;
}

export interface CronJobRecord {
  id: string;
  name: string;
  schedule: string;
  prompt: string;
  platform: string;
  target?: string | null;
  enabled: boolean;
  next_run_at?: string | null;
  last_run_at?: string | null;
  last_status?: string | null;
  created_at: string;
}

/** Wire DTO mirroring `hermes_storage::CronRunRecord` returned by `GET /api/jobs/{id}/runs`. */
export interface CronRunRecord {
  id: number;
  job_id: string;
  started_at: string;
  finished_at?: string | null;
  status: string;
  summary: string;
}

/** Wire DTO mirroring `dashboard_api::CreateJobRequest` accepted by `POST /api/jobs`. */
export interface CreateJobRequest {
  name: string;
  schedule: string;
  prompt: string;
  platform?: string;
  target?: string;
}

/** Response returned by `POST /api/jobs/{id}/pause` and `POST /api/jobs/{id}/resume`. */
export interface JobToggleResponse {
  id: string;
  enabled: boolean;
}

/** Response returned by `GET /api/status`. */
export interface GatewayStatusResponse {
  status: string;
  version: string;
  session_count: number;
  job_count: number;
}

/** Read-only non-secret configuration returned by `GET /api/config`. */
export interface GatewayConfigResponse {
  bind: string;
  port: number;
  enable_openai_api: boolean;
  allow_from_count: number;
  allow_admin_from_count: number;
  whatsapp_configured: boolean;
  msgraph_configured: boolean;
  memory_enabled: boolean;
  memory_max_entries: number;
  cron_max_concurrency: number;
  cron_job_timeout_secs: number;
  managed_locked: boolean;
}

/** Optional body accepted by `POST /api/sessions/{id}/fork`. */
export interface ForkSessionRequest {
  title?: string;
}

/** Wire DTO mirroring `hermes_storage::MemoryScope` (`#[serde(rename_all = "lowercase")]`). */
export type MemoryScope = "agent" | "user";

/** Wire DTO mirroring `hermes_storage::MemoryEntry` returned by `/api/memory`. */
export interface DashboardMemoryEntry {
  id: string;
  scope: MemoryScope;
  key: string;
  content: string;
  tags: string[];
  updated_at: string;
}

/** Wire DTO mirroring `dashboard_api::UpsertMemoryRequest` accepted by `PUT /api/memory`. */
export interface UpsertMemoryRequest {
  scope: MemoryScope;
  key: string;
  content: string;
  tags?: string[];
}

/** Wire DTO mirroring `dashboard_api::MemorySearchResponse` returned by `GET /api/memory/search`. */
export interface MemorySearchResponse {
  entries: DashboardMemoryEntry[];
  count: number;
}

/** Counts-only response mirroring `dashboard_api::PairingStatusResponse` (`GET /api/pairing`). */
export interface PairingStatusResponse {
  tracked_senders: number;
  locked: boolean;
}

/**
 * Wire DTO mirroring `hermes_gateway::rooms::LocalRoom` as one connection sees
 * it: `session_ids` withholds members owned by another live connection while
 * `member_count` reports every member of the room.
 */
export interface LocalRoom {
  id: string;
  title: string;
  description: string;
  session_ids: string[];
  member_count: number;
}

/** Body of the `room.create` WebSocket JSON-RPC request. */
export interface CreateLocalRoomRequest {
  title: string;
  description?: string;
  session_ids?: string[];
}

/** Result of the `room.list` WebSocket JSON-RPC request. */
export interface LocalRoomsResponse {
  rooms: LocalRoom[];
  count: number;
}

/** Result of `room.join` and `room.leave`: the room and whether it changed. */
export interface LocalRoomMembershipResult {
  room: LocalRoom;
  changed: boolean;
}

/** Result of `room.delete`: the room ID and whether a room was removed. */
export interface LocalRoomDeletionResult {
  room_id: string;
  deleted: boolean;
}

/** Per-toolset entry mirroring `dashboard_api::ToolsetSummary` (`GET /v1/toolsets`). */
export interface ToolsetSummary {
  name: string;
  tool_count: number;
  tools: string[];
}

/** Response mirroring `dashboard_api::ToolsetsResponse` (`GET /v1/toolsets`). */
export interface ToolsetsResponse {
  toolsets: ToolsetSummary[];
  count: number;
  total_tools: number;
}

/** Per-skill metadata entry mirroring `dashboard_api::SkillSummary` (`GET /v1/skills`). */
export interface SkillSummary {
  name: string;
  description: string;
  category: string | null;
  path?: string;
  revoked?: string;
  enabled?: boolean;
  locked?: boolean;
}

export interface SkillContent {
  name: string;
  content: string;
  path?: string;
}

/** Response mirroring `dashboard_api::SkillsResponse` (`GET /v1/skills`). */
export interface SkillsResponse {
  skills: SkillSummary[];
  count: number;
}

/** Response mirroring `dashboard_api::SetSessionModelResponse` (`POST /api/sessions/{id}/model`). */
export interface SetSessionModelResponse {
  session_id: string;
  model: string;
  scope: string;
}

/** Response returned by `POST /api/sessions/{id}/compact`. */
export interface CompactSessionResponse {
  session_id: string;
  compressed: boolean;
  before_messages: number;
  after_messages: number;
}

/** Response returned by `POST /api/sessions/{id}/undo`. */
export interface UndoSessionResponse {
  session_id: string;
  restored: boolean;
  turn: number | null;
}

const MANAGED_LOCK_MESSAGE_RE = /managed|read-only|pinned|lock/i;

/** Typed HTTP error thrown by authenticated dashboard REST calls. */
export class GatewayApiError extends Error {
  readonly status: number;
  readonly isManagedLocked: boolean;

  constructor(status: number, message: string, isManagedLocked?: boolean) {
    super(message);
    this.name = "GatewayApiError";
    this.status = status;
    this.isManagedLocked =
      isManagedLocked !== undefined
        ? isManagedLocked
        : status === 409 && MANAGED_LOCK_MESSAGE_RE.test(message);
  }
}

export interface ToolDescriptor {
  name: string;
  toolset: string;
  description: string;
  risk: RiskTier;
  requiresApproval: boolean;
  enabled: boolean;
}

export interface MemoryEntry {
  id: string;
  scope: MemoryScope | "session" | "project";
  key: string;
  summary: string;
  content?: string;
  tags?: string[];
  updatedAt: string;
}

export type KanbanColumn = "backlog" | "in_progress" | "review" | "done";

export interface KanbanCardItem {
  id: string;
  title: string;
  column: KanbanColumn;
  owner: string;
  priority: "low" | "medium" | "high";
  sessionId?: string;
}

export interface RpcRequest {
  jsonrpc: "2.0";
  id: number | string;
  method: string;
  params: Record<string, unknown>;
}

export interface RpcErrorObject {
  code: number;
  message: string;
  data?: unknown;
}

export interface RpcResponse<TResult = unknown> {
  jsonrpc: "2.0";
  id: number | string | null;
  protocol?: string;
  result?: TResult;
  error?: RpcErrorObject;
}

export interface RpcNotification {
  jsonrpc: "2.0";
  method: string;
  params: Record<string, unknown>;
}

export interface AuthResult {
  authenticated: boolean;
}

export interface TurnSendResult {
  session_id: string;
  response: string;
  usage: TokenUsage;
}

export interface TurnSteerResult {
  session_id: string;
  queued: boolean;
}

export interface TurnCancelResult {
  session_id: string;
  cancelled: boolean;
}

export interface ApprovalRespondResult {
  approval_id: string;
  accepted: boolean;
}

export interface OpenAiChatMessage {
  role: string;
  content: string | null;
  name?: string;
  tool_call_id?: string;
}

export interface OpenAiChatRequest {
  model: string;
  messages: OpenAiChatMessage[];
  temperature?: number;
  top_p?: number;
  max_tokens?: number;
  stream?: boolean;
  stop?: string[];
}

export interface OpenAiUsage {
  prompt_tokens: number;
  completion_tokens: number;
  total_tokens: number;
}

export interface OpenAiChoice {
  index: number;
  message: OpenAiChatMessage;
  finish_reason?: string | null;
}

export interface OpenAiChatResponse {
  id: string;
  object: string;
  created: number;
  model: string;
  choices: OpenAiChoice[];
  usage?: OpenAiUsage | null;
}

export interface OpenAiModelEntry {
  id: string;
  object: string;
  created: number;
  owned_by: string;
}

export interface OpenAiModelList {
  object: string;
  data: OpenAiModelEntry[];
}

export type AgentEvent =
  | { type: "turn_started"; session_id: string; turn: number }
  | {
      type: "message_start";
      session_id: string;
      /** Turn identity stamped by the gateway; empty only for legacy frames. */
      turn_id: string;
      text: string;
      display_kind?: string;
      display_text?: string;
      /** Public prompt text for a viewer that did not submit this turn. */
      user_text?: string;
      /** Bounded `@image:` / `@file:` refs staged for the peer prompt. */
      user_attachment_refs?: string[];
      /** The submitting client's idempotent submission id. */
      user_submission_id?: string;
      /** The viewer hydrates the canonical stored row when the turn settles. */
      user_prompt_deferred?: boolean;
      /** The deferred prompt is a compiled queue batch joining several sends. */
      user_prompt_batch?: boolean;
    }
  | { type: "text_delta"; delta: string }
  | { type: "reasoning_delta"; delta: string }
  | { type: "tool_started"; call_id: string; name: string; summary: string }
  | {
      type: "tool_completed";
      call_id: string;
      name: string;
      ok: boolean;
      duration_ms: number;
      preview: string;
    }
  | { type: "context_compressed"; before_messages: number; after_messages: number }
  | {
      type: "subagent_updated";
      child_id: string;
      label: string;
      state: string;
      delegation_id?: string;
      /** Dispatch position in the delegate call, when the backend sends it. */
      task_index?: number;
      /** Run start in Unix seconds; null or absent while the child is queued. */
      started_at?: number | null;
      /** Real model-call count reported by the live child, when known. */
      api_calls?: number;
      /** Why a queued or never-started child is waiting. */
      reason?: string;
    }
  | { type: "turn_completed"; session_id: string; final_response: string; usage: TokenUsage }
  | { type: "status"; level: string; message: string }
  | {
      type: "approval_requested";
      call_id: string;
      tool: string;
      command_preview: string;
      risk: string;
      reason: string;
    }
  | { type: "session_switched"; session_id: string; title: string; usage: TokenUsage }
  | { type: "turn_failed"; session_id: string; error: string };

export interface GatewayEventNotification {
  sessionId: string;
  event: AgentEvent;
}

export interface LiveToolRun {
  callId: string;
  name: string;
  summary: string;
  status: "running" | "succeeded" | "failed";
  durationMs?: number;
  preview?: string;
}

export interface PendingApproval {
  callId: string;
  sessionId: string;
  tool: string;
  commandPreview: string;
  risk: RiskTier;
  reason: string;
}

export interface SubagentStatus {
  childId: string;
  label: string;
  state: string;
  /** Run identity, when the gateway reports one: a continued run changes it. */
  delegationId?: string;
  /** Dispatch position in the delegate call, when known. */
  taskIndex?: number;
  /** Run start in Unix seconds; null means the child never started. */
  startedAt?: number | null;
  /** Real model-call count reported by the live child, when known. */
  apiCalls?: number;
  /** Why a queued or never-started child is waiting. */
  reason?: string;
}

/** One recently failed durable delegation task, newest first. */
export interface FailedDelegationTask {
  delegationId: string;
  taskIndex: number;
  status: string;
  goal: string;
  error: string | null;
  dispatchedAt: number;
  completedAt: number | null;
}

/** One settled durable delegation task, oldest finished unit first. */
export interface SettledDelegationTask {
  delegationId: string;
  taskIndex: number;
  status: string;
}

/** One `subagent.list` reply: live roster rows plus settled task records. */
export interface SubagentListResult {
  subagents: SubagentStatus[];
  delegations: FailedDelegationTask[];
  outcomes: SettledDelegationTask[];
}
