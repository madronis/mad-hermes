import { useCallback, useEffect, useRef, useState } from "react";
import {
  asRecordArray,
  asRecordArrayField,
  clearSessionBearerToken,
  GatewayApiError,
  HermesGatewayClient,
  type LocalRoomsClient,
  normalizeCronJob,
  normalizeDashboardMemoryEntry,
  normalizeGatewayBaseUrl,
  normalizeKanbanCard,
  normalizeMemoryEntry,
  normalizeModelEntry,
  normalizeRiskTier,
  normalizeSessionMetadata,
  normalizeSkillSummary,
  normalizeToolDescriptor,
  normalizeToolsetSummary,
  readSessionBearerToken,
  readStoredGatewayUrl,
  writeSessionBearerToken,
  writeStoredGatewayUrl,
} from "@/api/gatewayClient";
import type {
  ApprovalChoice,
  CompactSessionResponse,
  ConnectionState,
  CreateJobRequest,
  CronJobRecord,
  CronRunRecord,
  DashboardMemoryEntry,
  ForkSessionRequest,
  GatewayConfigResponse,
  GatewayEventNotification,
  GatewayStatusResponse,
  HealthResponse,
  JobToggleResponse,
  KanbanCardItem,
  LiveToolRun,
  MemoryEntry,
  MemoryScope,
  Message,
  PairingStatusResponse,
  PendingApproval,
  SessionMetadata,
  SetSessionModelResponse,
  SkillsResponse,
  SubagentListResult,
  SubagentStatus,
  ToolDescriptor,
  ToolsetsResponse,
  UndoSessionResponse,
  UpsertMemoryRequest,
} from "@/api/types";
import { safeErrorMessage } from "@/lib/errorText";
import {
  appendBackgroundMessageStart,
  isProducerNoticeKind,
  mergeHydratedBackgroundMessages,
} from "./backgroundResults";
import { DEFAULT_MEMORY_PREVIEW, DEFAULT_TOOL_CATALOG } from "./offlineCatalog";
import { appendPeerUserPrompt, peerPromptDefersHydration } from "./peerPrompts";
import { SessionTranscriptCache } from "./sessionTranscriptCache";
import {
  applySubagentList,
  applySubagentUpdate,
  beginSubagentTurn,
  EMPTY_SUBAGENT_ROLLUP,
  type SubagentRollup,
} from "./subagents";

export type ChatTransportMode = "ws" | "sse" | "http";

export interface CreateJobInput extends CreateJobRequest {
  enabled?: boolean;
}

export interface DashboardOptions {
  client?: HermesGatewayClient;
  autoConnect?: boolean;
}

export interface GatewayDashboardState {
  gatewayUrl: string;
  bearerToken: string;
  persistTokenInSession: boolean;
  connectionState: ConnectionState;
  activeWsUrl: string;
  health: HealthResponse | null;
  latencyMs: number | null;
  lastError: string | null;

  sessions: SessionMetadata[];
  /** The live client for the local workspace rooms panel, or none before it exists. */
  localRoomsClient: LocalRoomsClient | null;
  activeSessionId: string | null;
  messages: Message[];
  loadingSessions: boolean;
  loadingHistory: boolean;
  compactingSessionId: string | null;
  undoingSessionId: string | null;
  sessionActionPending: boolean;

  transportMode: ChatTransportMode;
  selectedModel: string;
  availableModels: string[];
  isTurnRunning: boolean;
  streamText: string;
  streamReasoning: string;
  liveTools: LiveToolRun[];
  subagents: SubagentStatus[];
  statusBanner: { level: string; message: string } | null;
  pendingApproval: PendingApproval | null;
  pendingApprovalCount: number;
  respondingApproval: boolean;

  cronJobs: CronJobRecord[];
  tools: ToolDescriptor[];
  toolsets: ToolsetsResponse | null;
  toolsetsLoading: boolean;
  toolsetsError: string | null;
  skills: SkillsResponse | null;
  skillsLoading: boolean;
  skillsError: string | null;
  memory: MemoryEntry[];
  memoryDisabled: boolean;
  kanban: KanbanCardItem[];
  gatewayStatus: GatewayStatusResponse | null;
  gatewayConfig: GatewayConfigResponse | null;
  pairingStatus: PairingStatusResponse | null;
  usingOfflineCatalog: boolean;
  managedLocked: boolean;
  managedLockMessage: string | null;

  setTransportMode: (mode: ChatTransportMode) => void;
  setSelectedModel: (model: string) => void;
  updateConnectionSettings: (
    nextUrl: string,
    nextToken: string,
    persistInSession: boolean,
  ) => Promise<void>;
  clearBearerToken: () => void;
  connectGateway: () => Promise<void>;
  disconnectGateway: () => void;
  pingHealth: () => Promise<void>;
  refreshSessions: () => Promise<void>;
  refreshOperations: () => Promise<void>;
  refreshToolsets: () => Promise<boolean>;
  refreshSkills: () => Promise<boolean>;
  refreshMemory: (scope?: MemoryScope, limit?: number) => Promise<void>;
  searchMemory: (query: string, scope?: MemoryScope, limit?: number) => Promise<boolean>;
  createSession: (model?: string) => Promise<SessionMetadata | null>;
  selectSession: (sessionId: string) => Promise<void>;
  switchSessionModel: (sessionId: string, model: string) => Promise<SetSessionModelResponse | null>;
  compactSession: (sessionId: string) => Promise<CompactSessionResponse | null>;
  undoSession: (sessionId: string) => Promise<UndoSessionResponse | null>;
  forkSession: (sessionId: string, body?: ForkSessionRequest) => Promise<SessionMetadata | null>;
  deleteSession: (sessionId: string) => Promise<boolean>;
  createJob: (input: CreateJobInput) => Promise<CronJobRecord | null>;
  deleteJob: (id: string) => Promise<boolean>;
  pauseJob: (id: string) => Promise<JobToggleResponse | null>;
  resumeJob: (id: string) => Promise<JobToggleResponse | null>;
  runJob: (id: string) => Promise<CronRunRecord | null>;
  getJobRuns: (id: string, limit?: number) => Promise<CronRunRecord[]>;
  upsertMemory: (body: UpsertMemoryRequest) => Promise<DashboardMemoryEntry | null>;
  deleteMemory: (scope: MemoryScope, key: string) => Promise<boolean>;
  sendMessage: (prompt: string) => Promise<void>;
  steerTurn: (instruction: string) => Promise<void>;
  cancelTurn: () => Promise<void>;
  respondApproval: (callId: string, choice: ApprovalChoice, sessionId?: string) => Promise<void>;
  dismissError: () => void;
}

function toMemoryEntry(entry: unknown): MemoryEntry {
  const normalized = normalizeDashboardMemoryEntry(entry);
  return {
    id: normalized.id,
    scope: normalized.scope,
    key: normalized.key,
    summary: normalized.content,
    content: normalized.content,
    tags: normalized.tags,
    updatedAt: normalized.updated_at,
  };
}

function normalizeToolsetsResponse(value: unknown): ToolsetsResponse | null {
  if (value === null || typeof value !== "object" || Array.isArray(value)) {
    return null;
  }
  const rec = value as Record<string, unknown>;
  const groups = asRecordArray<unknown>(rec.toolsets).map(normalizeToolsetSummary);
  const count = typeof rec.count === "number" ? rec.count : groups.length;
  const totalTools =
    typeof rec.total_tools === "number"
      ? rec.total_tools
      : groups.reduce((total, group) => total + group.tools.length, 0);
  return { toolsets: groups, count, total_tools: totalTools };
}

function normalizeSkillsResponse(value: unknown): SkillsResponse | null {
  if (value === null || typeof value !== "object" || Array.isArray(value)) {
    return null;
  }
  const rec = value as Record<string, unknown>;
  const skills = asRecordArray<unknown>(rec.skills).map(normalizeSkillSummary);
  const count = typeof rec.count === "number" ? rec.count : skills.length;
  return { skills, count };
}

function isSameApproval(item: PendingApproval, sessionId: string, callId: string): boolean {
  return item.sessionId === sessionId && item.callId === callId;
}

/**
 * Read one session's stored subagent state (live roster rows plus settled
 * durable outcomes) for hydration while its history loads. Older clients
 * without the RPC and failed reads degrade to no hydration instead of
 * surfacing an error.
 */
async function readSubagentList(
  client: HermesGatewayClient,
  sessionId: string,
): Promise<SubagentListResult | null> {
  if (typeof client.subagentList !== "function") {
    return null;
  }
  try {
    return await client.subagentList(sessionId);
  } catch {
    return null;
  }
}

export function useGatewayDashboard(options: DashboardOptions = {}): GatewayDashboardState {
  const initialUrl = options.client ? options.client.baseUrl : readStoredGatewayUrl();
  const initialToken = readSessionBearerToken();

  const [stableClient] = useState<HermesGatewayClient>(
    () =>
      options.client ??
      new HermesGatewayClient({
        baseUrl: initialUrl,
        bearerToken: initialToken,
      }),
  );
  const clientRef = useRef<HermesGatewayClient>(stableClient);
  const abortControllerRef = useRef<AbortController | null>(null);

  const [gatewayUrl, setGatewayUrl] = useState(initialUrl);
  const [bearerToken, setBearerToken] = useState(initialToken);
  const [persistTokenInSession, setPersistTokenInSession] = useState(true);
  const [connectionState, setConnectionState] = useState<ConnectionState>(
    stableClient.connectionState,
  );
  const [activeWsUrl, setActiveWsUrl] = useState(stableClient.activeWebSocketUrl);
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [latencyMs, setLatencyMs] = useState<number | null>(null);
  const [lastError, setLastError] = useState<string | null>(null);

  const [sessions, setSessions] = useState<SessionMetadata[]>([]);
  const [activeSessionId, setActiveSessionId] = useState<string | null>(null);
  const [messages, setMessages] = useState<Message[]>([]);
  const [loadingSessions, setLoadingSessions] = useState(false);
  const [loadingHistory, setLoadingHistory] = useState(false);
  const [compactingSessionId, setCompactingSessionId] = useState<string | null>(null);
  const [undoingSessionId, setUndoingSessionId] = useState<string | null>(null);

  const [transportMode, setTransportMode] = useState<ChatTransportMode>("ws");
  const [selectedModel, setSelectedModel] = useState("hermes");
  const [availableModels, setAvailableModels] = useState<string[]>(["hermes"]);
  const [isTurnRunning, setIsTurnRunning] = useState(false);
  const [streamText, setStreamText] = useState("");
  const [streamReasoning, setStreamReasoning] = useState("");
  const [liveTools, setLiveTools] = useState<LiveToolRun[]>([]);
  const [subagentRollup, setSubagentRollup] = useState<SubagentRollup>(EMPTY_SUBAGENT_ROLLUP);
  const subagents = subagentRollup.rows;
  const [statusBanner, setStatusBanner] = useState<{ level: string; message: string } | null>(null);
  const [pendingApprovals, setPendingApprovals] = useState<PendingApproval[]>([]);
  const [respondingApproval, setRespondingApproval] = useState(false);

  const [cronJobs, setCronJobs] = useState<CronJobRecord[]>([]);
  const [tools, setTools] = useState<ToolDescriptor[]>(DEFAULT_TOOL_CATALOG);
  const [toolsets, setToolsets] = useState<ToolsetsResponse | null>(null);
  const [toolsetsLoading, setToolsetsLoading] = useState(false);
  const [toolsetsError, setToolsetsError] = useState<string | null>(null);
  const [skills, setSkills] = useState<SkillsResponse | null>(null);
  const [skillsLoading, setSkillsLoading] = useState(false);
  const [skillsError, setSkillsError] = useState<string | null>(null);
  const [memory, setMemory] = useState<MemoryEntry[]>(DEFAULT_MEMORY_PREVIEW);
  const [memoryDisabled, setMemoryDisabled] = useState(false);
  const [kanban, setKanban] = useState<KanbanCardItem[]>([]);
  const [gatewayStatus, setGatewayStatus] = useState<GatewayStatusResponse | null>(null);
  const [gatewayConfig, setGatewayConfig] = useState<GatewayConfigResponse | null>(null);
  const [pairingStatus, setPairingStatus] = useState<PairingStatusResponse | null>(null);
  const [usingOfflineCatalog, setUsingOfflineCatalog] = useState(true);
  const [managedLocked, setManagedLocked] = useState(false);
  const [managedLockMessage, setManagedLockMessage] = useState<string | null>(null);

  const gatewayUrlRef = useRef(gatewayUrl);
  gatewayUrlRef.current = gatewayUrl;

  const bearerTokenRef = useRef(bearerToken);
  bearerTokenRef.current = bearerToken;

  const activeSessionRef = useRef<string | null>(activeSessionId);
  activeSessionRef.current = activeSessionId;

  // Which session the painted `messages` actually belong to. The cache may only
  // be written when this matches `activeSessionId`, so a late history response
  // or a state transition cannot file one session's transcript under another.
  const messagesSessionIdRef = useRef<string | null>(null);

  // The transcript last painted for each session, so opening a chat paints its
  // messages before the history read answers instead of blanking to a spinner.
  const transcriptsRef = useRef(new SessionTranscriptCache());

  const streamReasoningRef = useRef(streamReasoning);
  streamReasoningRef.current = streamReasoning;

  const pendingApprovalsRef = useRef<PendingApproval[]>(pendingApprovals);
  pendingApprovalsRef.current = pendingApprovals;

  const inFlightApprovalKeysRef = useRef(new Set<string>());
  // Session ids this connection holds a live subscription for: added while the
  // subscribe RPC is in flight and kept only when the gateway reports an active
  // turn. An idle, completed, or failed subscribe releases the id, and a turn
  // settling clears it, so a later A -> B -> A switch can subscribe again.
  const subscribedSessionsRef = useRef(new Set<string>());
  const connectionEpochRef = useRef(0);
  const prevConnectionStateRef = useRef<ConnectionState>(stableClient.connectionState);
  const sessionRequestSeqRef = useRef(0);
  const turnRequestSeqRef = useRef(0);
  const operationsRequestSeqRef = useRef(0);
  const memoryRequestSeqRef = useRef(0);
  const toolsetsSeqRef = useRef(0);
  const skillsSeqRef = useRef(0);
  const modelSwitchSeqRef = useRef(0);
  const modelsSeqRef = useRef(0);
  const sessionActionSeqRef = useRef(0);
  const sessionActionPendingRef = useRef(false);

  // This window's own turn is running (it painted the optimistic prompt), so a
  // peer prompt start must not be mistaken for a brand new bubble.
  const isTurnRunningRef = useRef(isTurnRunning);
  isTurnRunningRef.current = isTurnRunning;

  // A peer prompt deferred its live bubble: read stored history at settle so
  // the canonical row (a joined batch or quoted reply) replaces the guess.
  const deferredPeerPromptRef = useRef(false);
  const deferredBatchPeerPromptRef = useRef(false);

  const pendingApproval = pendingApprovals[0] ?? null;
  const pendingApprovalCount = pendingApprovals.length;
  const sessionActionPending = compactingSessionId !== null || undoingSessionId !== null;

  // Keep the transcript last painted for the active session, so reopening it
  // shows those messages while the history read is still out.
  useEffect(() => {
    if (activeSessionId === null || messagesSessionIdRef.current !== activeSessionId) {
      return;
    }
    transcriptsRef.current.set(activeSessionId, messages);
  }, [activeSessionId, messages]);

  // Attach this window to the active session's live turn while connected, so
  // a peer client's `message.start` and reply frames stream here without this
  // window having submitted the turn. The gateway reports whether it now holds
  // an active subscription: an idle or completed turn resolves `false`, so the
  // session is forgotten and a later visit subscribes again once a new peer
  // turn starts. Older gateways, failing RPCs, and client doubles without
  // `subscribeTurn` degrade silently instead of surfacing an error.
  useEffect(() => {
    if (connectionState !== "connected" || activeSessionId === null) {
      return;
    }
    const client = clientRef.current;
    if (!client || typeof client.subscribeTurn !== "function") {
      return;
    }
    const sessionId = activeSessionId;
    if (subscribedSessionsRef.current.has(sessionId)) {
      return;
    }
    subscribedSessionsRef.current.add(sessionId);
    const connectionEpoch = connectionEpochRef.current;
    // Only this attempt may release the id: a connection change clears the set
    // and a late reply from the previous connection must not delete it again.
    const releaseSubscription = (): void => {
      if (connectionEpochRef.current !== connectionEpoch) {
        return;
      }
      subscribedSessionsRef.current.delete(sessionId);
    };
    try {
      void client
        .subscribeTurn(sessionId)
        .then((subscribed) => {
          // Anything but an active subscription (idle, completed, legacy void)
          // has nothing live to keep, so let a later peer turn subscribe again.
          if (subscribed !== true) {
            releaseSubscription();
          }
        })
        .catch(releaseSubscription);
    } catch {
      releaseSubscription();
      // A missing or throwing subscribeTurn must never break the dashboard.
    }
  }, [connectionState, activeSessionId]);

  const resetLiveAdminState = useCallback(() => {
    setManagedLocked(false);
    setManagedLockMessage(null);
    setMemoryDisabled(false);
    setGatewayStatus(null);
    setGatewayConfig(null);
    setPairingStatus(null);
    setToolsets(null);
    setToolsetsLoading(false);
    setToolsetsError(null);
    setSkills(null);
    setSkillsLoading(false);
    setSkillsError(null);
    sessionActionPendingRef.current = false;
    setCompactingSessionId(null);
    setUndoingSessionId(null);
  }, []);

  // Drop every transcript and invalidate reads and turns that started before a
  // credential or endpoint change. Bumping the sequence refs synchronously is
  // what stops a late response from painting or re-caching the old transcript.
  const resetSessionTranscript = useCallback(() => {
    connectionEpochRef.current += 1;
    sessionRequestSeqRef.current += 1;
    turnRequestSeqRef.current += 1;
    subscribedSessionsRef.current.clear();
    transcriptsRef.current.clear();
    messagesSessionIdRef.current = null;
    activeSessionRef.current = null;
    deferredPeerPromptRef.current = false;
    deferredBatchPeerPromptRef.current = false;
    setMessages([]);
    setActiveSessionId(null);
    setIsTurnRunning(false);
    setLoadingHistory(false);
    setStreamText("");
    setStreamReasoning("");
    setLiveTools([]);
    setSubagentRollup(EMPTY_SUBAGENT_ROLLUP);
  }, []);

  const handleMutationError = useCallback((error: unknown, fallback: string) => {
    if (error instanceof GatewayApiError && error.isManagedLocked) {
      const message = safeErrorMessage(error, fallback);
      setManagedLocked(true);
      setManagedLockMessage(message);
      setLastError(message);
      return;
    }
    setLastError(safeErrorMessage(error, fallback));
  }, []);

  const updatePendingApprovals = useCallback(
    (updater: (prev: PendingApproval[]) => PendingApproval[]) => {
      const next = updater(pendingApprovalsRef.current);
      pendingApprovalsRef.current = next;
      setPendingApprovals(next);
    },
    [],
  );

  const refreshSessions = useCallback(async () => {
    const client = clientRef.current;
    if (client?.connectionState !== "connected") {
      return;
    }
    const epoch = connectionEpochRef.current;
    setLoadingSessions(true);
    try {
      const listed = await client.listSessions({ limit: 50, offset: 0 });
      if (connectionEpochRef.current !== epoch) {
        return;
      }
      const list = asRecordArrayField<unknown>(listed, "sessions").map(normalizeSessionMetadata);
      setSessions(list);
      if (!activeSessionRef.current && list[0]) {
        const firstId = list[0].id;
        sessionRequestSeqRef.current += 1;
        const requestSeq = sessionRequestSeqRef.current;
        setLoadingHistory(false);
        messagesSessionIdRef.current = firstId;
        setMessages([]);
        activeSessionRef.current = firstId;
        setActiveSessionId(firstId);
        void readSubagentList(client, firstId).then((listedSubagents) => {
          if (
            listedSubagents !== null &&
            connectionEpochRef.current === epoch &&
            sessionRequestSeqRef.current === requestSeq &&
            activeSessionRef.current === firstId
          ) {
            setSubagentRollup((current) => applySubagentList(current, listedSubagents));
          }
        });
        const listedHistory = await client.getSessionHistory(firstId);
        if (connectionEpochRef.current !== epoch) {
          return;
        }
        const history = asRecordArrayField<Message>(listedHistory, "messages", "history");
        if (sessionRequestSeqRef.current === requestSeq && activeSessionRef.current === firstId) {
          messagesSessionIdRef.current = firstId;
          setMessages((current) => mergeHydratedBackgroundMessages(history, current));
        }
      }
    } catch (error) {
      if (connectionEpochRef.current !== epoch) {
        return;
      }
      setLastError(safeErrorMessage(error, "Failed to load sessions"));
    } finally {
      setLoadingSessions(false);
    }
  }, []);

  const refreshMemory = useCallback(async (scope?: MemoryScope, limit?: number) => {
    const client = clientRef.current;
    if (client?.connectionState !== "connected") {
      setMemoryDisabled(false);
      setMemory(DEFAULT_MEMORY_PREVIEW);
      return;
    }
    const epoch = connectionEpochRef.current;
    memoryRequestSeqRef.current += 1;
    const reqSeq = memoryRequestSeqRef.current;
    try {
      const entries = asRecordArrayField<unknown>(
        await client.listMemory(scope, limit),
        "memories",
        "entries",
      );
      if (connectionEpochRef.current !== epoch || memoryRequestSeqRef.current !== reqSeq) {
        return;
      }
      setMemoryDisabled(false);
      setMemory(entries.map(toMemoryEntry));
      setUsingOfflineCatalog(false);
      setLastError(null);
    } catch (error) {
      if (connectionEpochRef.current !== epoch || memoryRequestSeqRef.current !== reqSeq) {
        return;
      }
      if (error instanceof GatewayApiError && error.status === 404) {
        setMemoryDisabled(true);
        setMemory([]);
        return;
      }
      setLastError(safeErrorMessage(error, "Failed to load memory entries"));
    }
  }, []);

  const searchMemory = useCallback(
    async (query: string, scope?: MemoryScope, limit?: number): Promise<boolean> => {
      const client = clientRef.current;
      if (client?.connectionState !== "connected") {
        return false;
      }
      const epoch = connectionEpochRef.current;
      memoryRequestSeqRef.current += 1;
      const reqSeq = memoryRequestSeqRef.current;
      try {
        const result = await client.searchMemory(query, scope, limit);
        if (connectionEpochRef.current !== epoch || memoryRequestSeqRef.current !== reqSeq) {
          return false;
        }
        setMemoryDisabled(false);
        setMemory(
          asRecordArrayField<unknown>(result.entries, "entries", "memories").map(toMemoryEntry),
        );
        setUsingOfflineCatalog(false);
        setLastError(null);
        return true;
      } catch (error) {
        if (connectionEpochRef.current !== epoch || memoryRequestSeqRef.current !== reqSeq) {
          return false;
        }
        if (
          error instanceof GatewayApiError &&
          error.status === 404 &&
          error.message.toLowerCase().includes("disabled")
        ) {
          setMemoryDisabled(true);
          setMemory([]);
          return false;
        }
        setLastError(safeErrorMessage(error, "Failed to search memory entries"));
        return false;
      }
    },
    [],
  );

  const refreshToolsets = useCallback(async (): Promise<boolean> => {
    const client = clientRef.current;
    if (client?.connectionState !== "connected") {
      setToolsets(null);
      setToolsetsLoading(false);
      setToolsetsError(null);
      return false;
    }
    const epoch = connectionEpochRef.current;
    toolsetsSeqRef.current += 1;
    const reqSeq = toolsetsSeqRef.current;
    setToolsetsLoading(true);
    setToolsetsError(null);
    try {
      const result = await client.listToolsets();
      if (connectionEpochRef.current !== epoch || toolsetsSeqRef.current !== reqSeq) {
        return false;
      }
      setToolsets(normalizeToolsetsResponse(result));
      setToolsetsLoading(false);
      setToolsetsError(null);
      return true;
    } catch (error) {
      if (connectionEpochRef.current !== epoch || toolsetsSeqRef.current !== reqSeq) {
        return false;
      }
      setToolsetsLoading(false);
      setToolsetsError(safeErrorMessage(error, "Failed to load toolsets"));
      return false;
    }
  }, []);

  const refreshSkills = useCallback(async (): Promise<boolean> => {
    const client = clientRef.current;
    if (client?.connectionState !== "connected") {
      setSkills(null);
      setSkillsLoading(false);
      setSkillsError(null);
      return false;
    }
    const epoch = connectionEpochRef.current;
    skillsSeqRef.current += 1;
    const reqSeq = skillsSeqRef.current;
    setSkillsLoading(true);
    setSkillsError(null);
    try {
      const result = await client.listSkills();
      if (connectionEpochRef.current !== epoch || skillsSeqRef.current !== reqSeq) {
        return false;
      }
      setSkills(normalizeSkillsResponse(result));
      setSkillsLoading(false);
      setSkillsError(null);
      return true;
    } catch (error) {
      if (connectionEpochRef.current !== epoch || skillsSeqRef.current !== reqSeq) {
        return false;
      }
      setSkillsLoading(false);
      setSkillsError(safeErrorMessage(error, "Failed to load skills"));
      return false;
    }
  }, []);

  const refreshOperations = useCallback(async () => {
    const client = clientRef.current;
    if (client?.connectionState !== "connected") {
      setUsingOfflineCatalog(true);
      setGatewayStatus(null);
      setGatewayConfig(null);
      setPairingStatus(null);
      setToolsets(null);
      setToolsetsLoading(false);
      setToolsetsError(null);
      setSkills(null);
      setSkillsLoading(false);
      setSkillsError(null);
      setMemoryDisabled(false);
      return;
    }
    const epoch = connectionEpochRef.current;
    operationsRequestSeqRef.current += 1;
    const opsSeq = operationsRequestSeqRef.current;
    memoryRequestSeqRef.current += 1;
    const memSeq = memoryRequestSeqRef.current;
    toolsetsSeqRef.current += 1;
    const tsSeq = toolsetsSeqRef.current;
    setToolsetsLoading(true);
    setToolsetsError(null);
    skillsSeqRef.current += 1;
    const skillsSeq = skillsSeqRef.current;
    setSkillsLoading(true);
    setSkillsError(null);
    try {
      const memoryPromise = client
        .listMemory()
        .then((entries) => ({ kind: "ok" as const, entries }))
        .catch((error: unknown) => {
          if (error instanceof GatewayApiError && error.status === 404) {
            return { kind: "disabled" as const };
          }
          return { kind: "unavailable" as const };
        });
      const toolsetsPromise = client
        .listToolsets()
        .then((data) => ({ kind: "ok" as const, data }))
        .catch((error: unknown) => ({
          kind: "error" as const,
          message: safeErrorMessage(error, "Failed to load toolsets"),
        }));
      const skillsPromise = client
        .listSkills()
        .then((data) => ({ kind: "ok" as const, data }))
        .catch((error: unknown) => ({
          kind: "error" as const,
          message: safeErrorMessage(error, "Failed to load skills"),
        }));
      const [
        jobs,
        remoteTools,
        memoryOutcome,
        remoteKanban,
        status,
        pairing,
        config,
        toolsetsOutcome,
        skillsOutcome,
      ] = await Promise.all([
        client.listCronJobs().catch(() => [] as CronJobRecord[]),
        client.listToolsOptional(),
        memoryPromise,
        client.listKanbanOptional(),
        client.getStatus().catch(() => null),
        client.getPairingStatus().catch(() => null),
        client.getConfig().catch(() => null),
        toolsetsPromise,
        skillsPromise,
      ]);
      if (connectionEpochRef.current !== epoch || operationsRequestSeqRef.current !== opsSeq) {
        return;
      }
      setCronJobs(asRecordArrayField<unknown>(jobs, "jobs", "cron_jobs").map(normalizeCronJob));
      setTools(
        remoteTools === null
          ? DEFAULT_TOOL_CATALOG
          : asRecordArrayField<unknown>(remoteTools, "tools").map(normalizeToolDescriptor),
      );
      setKanban(
        remoteKanban === null
          ? []
          : asRecordArrayField<unknown>(remoteKanban, "kanban", "cards", "items").map(
              normalizeKanbanCard,
            ),
      );
      setGatewayStatus(status);
      setPairingStatus(pairing);
      setGatewayConfig(config);
      if (config !== null) {
        if (config.managed_locked) {
          setManagedLocked(true);
          setManagedLockMessage((prev) => prev ?? "Gateway is managed (read-only).");
        } else {
          setManagedLocked(false);
          setManagedLockMessage(null);
        }
      }
      if (toolsetsSeqRef.current === tsSeq) {
        setToolsetsLoading(false);
        if (toolsetsOutcome.kind === "ok") {
          setToolsets(normalizeToolsetsResponse(toolsetsOutcome.data));
          setToolsetsError(null);
        } else {
          setToolsetsError(toolsetsOutcome.message);
        }
      }
      if (skillsSeqRef.current === skillsSeq) {
        setSkillsLoading(false);
        if (skillsOutcome.kind === "ok") {
          setSkills(normalizeSkillsResponse(skillsOutcome.data));
          setSkillsError(null);
        } else {
          setSkillsError(skillsOutcome.message);
        }
      }

      let legacyMemory: MemoryEntry[] | null = null;
      if (memoryRequestSeqRef.current === memSeq) {
        if (memoryOutcome.kind === "ok") {
          setMemoryDisabled(false);
          setMemory(
            asRecordArrayField<unknown>(memoryOutcome.entries, "memories", "entries").map(
              toMemoryEntry,
            ),
          );
        } else if (memoryOutcome.kind === "disabled") {
          setMemoryDisabled(true);
          setMemory([]);
        } else {
          legacyMemory = await client.listMemoryOptional();
          if (connectionEpochRef.current !== epoch || operationsRequestSeqRef.current !== opsSeq) {
            return;
          }
          if (memoryRequestSeqRef.current === memSeq) {
            setMemoryDisabled(false);
            setMemory(
              legacyMemory === null
                ? DEFAULT_MEMORY_PREVIEW
                : asRecordArrayField<unknown>(legacyMemory, "memories", "entries").map(
                    normalizeMemoryEntry,
                  ),
            );
          }
        }
      }
      if (connectionEpochRef.current !== epoch || operationsRequestSeqRef.current !== opsSeq) {
        return;
      }
      setUsingOfflineCatalog(
        remoteTools === null &&
          memoryOutcome.kind === "unavailable" &&
          legacyMemory === null &&
          remoteKanban === null,
      );
    } catch (error) {
      if (connectionEpochRef.current !== epoch || operationsRequestSeqRef.current !== opsSeq) {
        return;
      }
      if (toolsetsSeqRef.current === tsSeq) {
        setToolsetsLoading(false);
      }
      if (skillsSeqRef.current === skillsSeq) {
        setSkillsLoading(false);
      }
      setLastError(safeErrorMessage(error, "Failed to inspect gateway operations"));
    }
  }, []);

  // Replace the live transcript with stored history after a turn settles, but
  // only while this window still shows the same session and no newer turn has
  // started. Live background cards survive the merge.
  const refreshActiveSessionHistory = useCallback(async (sessionId: string) => {
    const client = clientRef.current;
    if (!client || client.connectionState !== "connected") {
      return;
    }
    const epoch = connectionEpochRef.current;
    const sessionSeq = sessionRequestSeqRef.current;
    const turnSeq = turnRequestSeqRef.current;
    try {
      const history = asRecordArrayField<Message>(
        await client.getSessionHistory(sessionId),
        "messages",
        "history",
      );
      if (
        connectionEpochRef.current !== epoch ||
        sessionRequestSeqRef.current !== sessionSeq ||
        turnRequestSeqRef.current !== turnSeq ||
        activeSessionRef.current !== sessionId ||
        messagesSessionIdRef.current !== sessionId
      ) {
        return;
      }
      setMessages((current) => mergeHydratedBackgroundMessages(history, current));
    } catch (error) {
      // A failed catch-up leaves the live transcript on screen.
      setLastError(safeErrorMessage(error, "Failed to load session history"));
    }
  }, []);

  const handleGatewayEvent = useCallback(
    (notification: GatewayEventNotification) => {
      const { event, sessionId } = notification;
      const eventSessionId = sessionId || ("session_id" in event ? event.session_id : "");

      if (event.type === "approval_requested") {
        const resolvedSessionId = eventSessionId || activeSessionRef.current || "";
        const nextApproval: PendingApproval = {
          callId: event.call_id,
          sessionId: resolvedSessionId,
          tool: event.tool,
          commandPreview: event.command_preview,
          risk: normalizeRiskTier(event.risk),
          reason: event.reason,
        };
        updatePendingApprovals((prev) => {
          if (
            prev.some((item) => isSameApproval(item, nextApproval.sessionId, nextApproval.callId))
          ) {
            return prev;
          }
          return [...prev, nextApproval];
        });
        return;
      }

      if (event.type === "turn_completed" || event.type === "turn_failed") {
        const settledSessionId = eventSessionId || activeSessionRef.current;
        if (settledSessionId) {
          subscribedSessionsRef.current.delete(settledSessionId);
          updatePendingApprovals((prev) =>
            prev.filter((item) => item.sessionId !== settledSessionId),
          );
        }
      }

      const filterSessionId = event.type === "session_switched" ? sessionId : eventSessionId;
      if (filterSessionId && filterSessionId !== activeSessionRef.current) {
        return;
      }

      switch (event.type) {
        case "message_start": {
          setIsTurnRunning(true);
          if (isProducerNoticeKind(event.display_kind)) {
            setMessages((previous) =>
              appendBackgroundMessageStart(previous, event, new Date().toISOString()),
            );
            break;
          }
          // A peer client (Mobile, another window) started this turn: paint its
          // message and attachments now, and let stored history replace a
          // deferred prompt (a joined batch or quoted reply) at settle.
          const deferred = peerPromptDefersHydration(event);
          const awaitingLocalStart = isTurnRunningRef.current;
          if (deferred) {
            deferredPeerPromptRef.current = event.user_prompt_deferred === true;
            deferredBatchPeerPromptRef.current = event.user_prompt_batch === true;
            break;
          }
          const occurredAt = new Date().toISOString();
          setMessages(
            (previous) =>
              appendPeerUserPrompt(previous, event, occurredAt, awaitingLocalStart).messages,
          );
          break;
        }
        case "turn_started":
          setIsTurnRunning(true);
          // A new turn prunes the finished rows the previous one left behind.
          setSubagentRollup(beginSubagentTurn);
          setStatusBanner({ level: "info", message: `Turn ${event.turn} started.` });
          break;
        case "text_delta":
          setStreamText((prev) => prev + event.delta);
          break;
        case "reasoning_delta":
          setStreamReasoning((prev) => prev + event.delta);
          break;
        case "tool_started":
          setLiveTools((prev) => [
            ...prev.filter((item) => item.callId !== event.call_id),
            {
              callId: event.call_id,
              name: event.name,
              summary: event.summary,
              status: "running",
            },
          ]);
          break;
        case "tool_completed":
          setLiveTools((prev) => {
            const exists = prev.some((item) => item.callId === event.call_id);
            const updated: LiveToolRun = {
              callId: event.call_id,
              name: event.name,
              summary: prev.find((item) => item.callId === event.call_id)?.summary ?? "",
              status: event.ok ? "succeeded" : "failed",
              durationMs: event.duration_ms,
              preview: event.preview,
            };
            if (!exists) {
              return [...prev, updated];
            }
            return prev.map((item) => (item.callId === event.call_id ? updated : item));
          });
          break;
        case "subagent_updated":
          setSubagentRollup((prev) =>
            applySubagentUpdate(prev, {
              childId: event.child_id,
              label: event.label,
              state: event.state,
              delegationId: event.delegation_id,
              taskIndex: event.task_index,
              startedAt: event.started_at,
              apiCalls: event.api_calls,
              reason: event.reason,
            }),
          );
          break;
        case "context_compressed":
          setStatusBanner({
            level: "info",
            message: `Context compacted (${event.before_messages} → ${event.after_messages} messages).`,
          });
          break;
        case "status":
          setStatusBanner({ level: event.level, message: event.message });
          break;
        case "session_switched": {
          sessionRequestSeqRef.current += 1;
          const requestSeq = sessionRequestSeqRef.current;
          const epoch = connectionEpochRef.current;
          turnRequestSeqRef.current += 1;
          activeSessionRef.current = event.session_id;
          // Switch the transcript and its owner before the active session, so
          // the cache effect cannot file the previous transcript under this id.
          messagesSessionIdRef.current = event.session_id;
          setMessages(transcriptsRef.current.get(event.session_id) ?? []);
          setActiveSessionId(event.session_id);
          setIsTurnRunning(false);
          deferredPeerPromptRef.current = false;
          deferredBatchPeerPromptRef.current = false;
          setLoadingHistory(false);
          setStreamText("");
          setStreamReasoning("");
          setLiveTools([]);
          setSubagentRollup(EMPTY_SUBAGENT_ROLLUP);
          setStatusBanner({ level: "info", message: `Switched to session “${event.title}”.` });
          const switchedClient = clientRef.current;
          if (switchedClient?.connectionState === "connected") {
            const switchedSessionId = event.session_id;
            void readSubagentList(switchedClient, switchedSessionId).then((listedSubagents) => {
              if (
                listedSubagents !== null &&
                connectionEpochRef.current === epoch &&
                sessionRequestSeqRef.current === requestSeq &&
                activeSessionRef.current === switchedSessionId
              ) {
                setSubagentRollup((current) => applySubagentList(current, listedSubagents));
              }
            });
          }
          break;
        }
        case "turn_completed": {
          if (!eventSessionId && activeSessionRef.current) {
            const activeId = activeSessionRef.current;
            updatePendingApprovals((prev) => prev.filter((item) => item.sessionId !== activeId));
          }
          const hydrateDeferredPrompt =
            deferredPeerPromptRef.current || deferredBatchPeerPromptRef.current;
          deferredPeerPromptRef.current = false;
          deferredBatchPeerPromptRef.current = false;
          setIsTurnRunning(false);
          setStreamText("");
          setStreamReasoning("");
          setMessages((prev) => {
            if (!event.final_response.trim()) {
              return prev;
            }
            return [
              ...prev,
              {
                role: "assistant",
                content: event.final_response,
                reasoning: streamReasoningRef.current || null,
                created_at: new Date().toISOString(),
              },
            ];
          });
          if (hydrateDeferredPrompt) {
            const settledSession = eventSessionId || activeSessionRef.current;
            if (settledSession) {
              void refreshActiveSessionHistory(settledSession);
            }
          }
          setStatusBanner(null);
          break;
        }
        case "turn_failed":
          if (!eventSessionId && activeSessionRef.current) {
            const activeId = activeSessionRef.current;
            updatePendingApprovals((prev) => prev.filter((item) => item.sessionId !== activeId));
          }
          deferredPeerPromptRef.current = false;
          deferredBatchPeerPromptRef.current = false;
          setIsTurnRunning(false);
          setStatusBanner({ level: "error", message: event.error });
          setLastError(event.error);
          break;
      }
    },
    [refreshActiveSessionHistory, updatePendingApprovals],
  );

  useEffect(() => {
    const client = clientRef.current;
    if (!client) {
      return;
    }
    const offEvent = client.onEvent(handleGatewayEvent);
    const offState = client.onStateChange((next) => {
      const prev = prevConnectionStateRef.current;
      prevConnectionStateRef.current = next;
      setConnectionState(next);
      setActiveWsUrl(client.activeWebSocketUrl);
      if (next === "disconnected" || (prev === "connected" && next !== "connected")) {
        connectionEpochRef.current += 1;
        sessionRequestSeqRef.current += 1;
        turnRequestSeqRef.current += 1;
        operationsRequestSeqRef.current += 1;
        memoryRequestSeqRef.current += 1;
        toolsetsSeqRef.current += 1;
        skillsSeqRef.current += 1;
        modelSwitchSeqRef.current += 1;
        modelsSeqRef.current += 1;
        sessionActionSeqRef.current += 1;
        subscribedSessionsRef.current.clear();
        transcriptsRef.current.clear();
        messagesSessionIdRef.current = null;
        deferredPeerPromptRef.current = false;
        deferredBatchPeerPromptRef.current = false;
        setMessages([]);
        resetLiveAdminState();
        setMemory(DEFAULT_MEMORY_PREVIEW);
        setUsingOfflineCatalog(true);
      }
    });
    return () => {
      offEvent();
      offState();
    };
  }, [handleGatewayEvent, resetLiveAdminState]);

  const pingHealth = useCallback(async () => {
    const client = clientRef.current;
    if (!client) {
      return;
    }
    try {
      const result = await client.getHealth();
      setHealth(result.health);
      setLatencyMs(result.latencyMs);
      setLastError(null);
    } catch (error) {
      setHealth(null);
      setLatencyMs(null);
      setLastError(safeErrorMessage(error, "Gateway health check failed"));
    }
  }, []);

  const connectGateway = useCallback(async () => {
    const client = clientRef.current;
    if (!client) {
      return;
    }
    connectionEpochRef.current += 1;
    const epoch = connectionEpochRef.current;
    subscribedSessionsRef.current.clear();
    operationsRequestSeqRef.current += 1;
    memoryRequestSeqRef.current += 1;
    toolsetsSeqRef.current += 1;
    skillsSeqRef.current += 1;
    modelSwitchSeqRef.current += 1;
    modelsSeqRef.current += 1;
    sessionActionSeqRef.current += 1;
    setLastError(null);
    resetLiveAdminState();
    try {
      const result = await client.getHealth();
      setHealth(result.health);
      setLatencyMs(result.latencyMs);
    } catch {
      // Allow WebSocket attempt even when HTTP health fails or CORS blocks /healthz.
    }

    try {
      await client.connect();
      if (connectionEpochRef.current !== epoch) {
        return;
      }
      setActiveWsUrl(client.activeWebSocketUrl);
      const rpcHealth = await client.rpcHealth();
      if (connectionEpochRef.current !== epoch) {
        return;
      }
      setHealth(rpcHealth);
      modelsSeqRef.current += 1;
      const modelsSeq = modelsSeqRef.current;
      const models = asRecordArrayField<unknown>(
        await client.listModels().catch(() => []),
        "data",
      ).map(normalizeModelEntry);
      if (connectionEpochRef.current !== epoch) {
        return;
      }
      if (modelsSeqRef.current === modelsSeq && models.length > 0) {
        const ids = models.map((entry) => entry.id).filter(Boolean);
        if (ids.length > 0) {
          setAvailableModels(ids);
          setSelectedModel((prev) => (ids.includes(prev) ? prev : (ids[0] ?? "hermes")));
        }
      }
      await Promise.all([refreshSessions(), refreshOperations()]);
    } catch (error) {
      setLastError(safeErrorMessage(error, "Unable to connect to Hermes gateway WebSocket"));
    }
  }, [refreshOperations, refreshSessions, resetLiveAdminState]);

  const disconnectGateway = useCallback(() => {
    connectionEpochRef.current += 1;
    sessionRequestSeqRef.current += 1;
    turnRequestSeqRef.current += 1;
    operationsRequestSeqRef.current += 1;
    memoryRequestSeqRef.current += 1;
    toolsetsSeqRef.current += 1;
    skillsSeqRef.current += 1;
    modelSwitchSeqRef.current += 1;
    modelsSeqRef.current += 1;
    sessionActionSeqRef.current += 1;
    abortControllerRef.current?.abort();
    clientRef.current?.disconnect();
    subscribedSessionsRef.current.clear();
    transcriptsRef.current.clear();
    messagesSessionIdRef.current = null;
    setMessages([]);
    setIsTurnRunning(false);
    setLoadingHistory(false);
    setStreamText("");
    setStreamReasoning("");
    setLiveTools([]);
    resetLiveAdminState();
    setMemory(DEFAULT_MEMORY_PREVIEW);
    setUsingOfflineCatalog(true);
    updatePendingApprovals(() => []);
  }, [resetLiveAdminState, updatePendingApprovals]);

  useEffect(() => {
    if (options.autoConnect !== false) {
      void connectGateway();
    }
    return () => {
      abortControllerRef.current?.abort();
      if (!options.client) {
        clientRef.current?.disconnect();
      }
    };
  }, [connectGateway, options.autoConnect, options.client]);

  const updateConnectionSettings = useCallback(
    async (nextUrl: string, nextToken: string, persistInSession: boolean) => {
      let normalized: string;
      try {
        normalized = normalizeGatewayBaseUrl(nextUrl);
      } catch (error) {
        const message = safeErrorMessage(error, "Invalid gateway URL");
        setLastError(message);
        setStatusBanner({ level: "error", message });
        return;
      }
      const previousUrl = gatewayUrlRef.current;
      const previousToken = bearerTokenRef.current.trim();
      const trimmedToken = nextToken.trim();
      let originChanged = false;
      try {
        originChanged = new URL(normalized).origin !== new URL(previousUrl).origin;
      } catch {
        originChanged = normalized !== previousUrl;
      }
      const clearedForOriginChange =
        originChanged && trimmedToken.length > 0 && trimmedToken === previousToken;
      const effectiveToken = clearedForOriginChange ? "" : trimmedToken;
      const connectionChanged = normalized !== previousUrl || effectiveToken !== previousToken;

      if (connectionChanged) {
        resetSessionTranscript();
      }
      gatewayUrlRef.current = normalized;
      bearerTokenRef.current = effectiveToken;
      setGatewayUrl(normalized);
      setBearerToken(effectiveToken);
      setPersistTokenInSession(persistInSession);
      writeStoredGatewayUrl(normalized);
      writeSessionBearerToken(effectiveToken, persistInSession);
      clientRef.current?.configure({ baseUrl: normalized, bearerToken: effectiveToken });
      if (clearedForOriginChange) {
        setStatusBanner({
          level: "warn",
          message:
            "Gateway origin changed; cleared the saved bearer token. Re-enter a token for the new gateway if required.",
        });
      }
      await connectGateway();
    },
    [connectGateway, resetSessionTranscript],
  );

  const clearBearerToken = useCallback(() => {
    bearerTokenRef.current = "";
    setBearerToken("");
    clearSessionBearerToken();
    resetSessionTranscript();
    resetLiveAdminState();
    clientRef.current?.configure({ bearerToken: "" });
  }, [resetLiveAdminState, resetSessionTranscript]);

  const selectSession = useCallback(async (sessionId: string) => {
    sessionRequestSeqRef.current += 1;
    const requestSeq = sessionRequestSeqRef.current;
    turnRequestSeqRef.current += 1;
    activeSessionRef.current = sessionId;
    // Paint what this session last showed while the history read is out, and
    // never leave another session's transcript on screen or file it under the
    // newly selected id.
    messagesSessionIdRef.current = sessionId;
    setMessages(transcriptsRef.current.get(sessionId) ?? []);
    setActiveSessionId(sessionId);
    setStreamText("");
    setStreamReasoning("");
    setLiveTools([]);
    setIsTurnRunning(false);
    deferredPeerPromptRef.current = false;
    deferredBatchPeerPromptRef.current = false;
    setSubagentRollup(EMPTY_SUBAGENT_ROLLUP);
    const client = clientRef.current;
    if (client?.connectionState !== "connected") {
      setLoadingHistory(false);
      return;
    }
    setLoadingHistory(true);
    const epoch = connectionEpochRef.current;
    void readSubagentList(client, sessionId).then((listedSubagents) => {
      if (
        listedSubagents !== null &&
        connectionEpochRef.current === epoch &&
        sessionRequestSeqRef.current === requestSeq &&
        activeSessionRef.current === sessionId
      ) {
        setSubagentRollup((current) => applySubagentList(current, listedSubagents));
      }
    });
    try {
      const listedHistory = await client.getSessionHistory(sessionId);
      if (sessionRequestSeqRef.current !== requestSeq || activeSessionRef.current !== sessionId) {
        return;
      }
      const history = asRecordArrayField<Message>(listedHistory, "messages", "history");
      messagesSessionIdRef.current = sessionId;
      setMessages((current) => mergeHydratedBackgroundMessages(history, current));
      setLastError(null);
    } catch (error) {
      if (sessionRequestSeqRef.current !== requestSeq || activeSessionRef.current !== sessionId) {
        return;
      }
      setLastError(safeErrorMessage(error, "Failed to load session history"));
    } finally {
      if (sessionRequestSeqRef.current === requestSeq) {
        setLoadingHistory(false);
      }
    }
  }, []);

  const createSession = useCallback(
    async (model?: string): Promise<SessionMetadata | null> => {
      const client = clientRef.current;
      const targetModel = model ?? selectedModel;
      if (client?.connectionState !== "connected") {
        const localSession: SessionMetadata = {
          id: `local-${Date.now()}`,
          title: "Local Draft Session",
          platform: "web",
          provider: "gateway",
          model: targetModel,
          cwd: "/",
          usage: { input_tokens: 0, output_tokens: 0 },
          message_count: 0,
          created_at: new Date().toISOString(),
          updated_at: new Date().toISOString(),
        };
        sessionRequestSeqRef.current += 1;
        turnRequestSeqRef.current += 1;
        activeSessionRef.current = localSession.id;
        setSessions((prev) => [localSession, ...prev]);
        transcriptsRef.current.forget(localSession.id);
        messagesSessionIdRef.current = localSession.id;
        setMessages([]);
        setActiveSessionId(localSession.id);
        setIsTurnRunning(false);
        deferredPeerPromptRef.current = false;
        deferredBatchPeerPromptRef.current = false;
        setLoadingHistory(false);
        setStreamText("");
        setStreamReasoning("");
        setLiveTools([]);
        return localSession;
      }

      sessionRequestSeqRef.current += 1;
      const sessionSeq = sessionRequestSeqRef.current;
      turnRequestSeqRef.current += 1;
      setIsTurnRunning(false);
      deferredPeerPromptRef.current = false;
      deferredBatchPeerPromptRef.current = false;
      setLoadingHistory(false);
      setStreamText("");
      setStreamReasoning("");
      setLiveTools([]);
      try {
        const created = await client.createSession({ model: targetModel });
        if (sessionRequestSeqRef.current !== sessionSeq) {
          return null;
        }
        turnRequestSeqRef.current += 1;
        activeSessionRef.current = created.id;
        setSessions((prev) => [created, ...prev.filter((item) => item.id !== created.id)]);
        // Clear the old transcript and claim the new id before activating it.
        transcriptsRef.current.forget(created.id);
        messagesSessionIdRef.current = created.id;
        setMessages([]);
        setActiveSessionId(created.id);
        setIsTurnRunning(false);
        setLoadingHistory(false);
        setStreamText("");
        setStreamReasoning("");
        setLiveTools([]);
        const history = asRecordArrayField<Message>(
          await client.getSessionHistory(created.id).catch(() => [] as Message[]),
          "messages",
          "history",
        );
        if (
          sessionRequestSeqRef.current === sessionSeq &&
          activeSessionRef.current === created.id
        ) {
          messagesSessionIdRef.current = created.id;
          setMessages((current) => mergeHydratedBackgroundMessages(history, current));
          setLastError(null);
        }
        return created;
      } catch (error) {
        if (sessionRequestSeqRef.current === sessionSeq) {
          setLastError(safeErrorMessage(error, "Failed to create session"));
        }
        return null;
      }
    },
    [selectedModel],
  );

  const switchSessionModel = useCallback(
    async (sessionId: string, model: string): Promise<SetSessionModelResponse | null> => {
      const client = clientRef.current;
      if (client?.connectionState !== "connected") {
        return null;
      }
      const epoch = connectionEpochRef.current;
      modelSwitchSeqRef.current += 1;
      const reqSeq = modelSwitchSeqRef.current;
      try {
        const result = await client.setSessionModel(sessionId, model);
        if (connectionEpochRef.current !== epoch || modelSwitchSeqRef.current !== reqSeq) {
          return null;
        }
        setSelectedModel(result.model);
        setAvailableModels((prev) =>
          prev.includes(result.model) ? prev : [result.model, ...prev],
        );
        setLastError(null);
        modelsSeqRef.current += 1;
        const modelsSeq = modelsSeqRef.current;
        const refreshed = asRecordArrayField<unknown>(
          await client.listModels().catch(() => []),
          "data",
        ).map(normalizeModelEntry);
        if (connectionEpochRef.current !== epoch || modelSwitchSeqRef.current !== reqSeq) {
          return null;
        }
        if (modelsSeqRef.current === modelsSeq && refreshed.length > 0) {
          const ids = refreshed.map((entry) => entry.id).filter(Boolean);
          if (ids.length > 0) {
            setAvailableModels(ids.includes(result.model) ? ids : [result.model, ...ids]);
          }
        }
        return result;
      } catch (error) {
        if (connectionEpochRef.current !== epoch || modelSwitchSeqRef.current !== reqSeq) {
          return null;
        }
        handleMutationError(error, "Failed to switch model");
        return null;
      }
    },
    [handleMutationError],
  );

  const runSessionAction = useCallback(
    async <T>(
      sessionId: string,
      kind: "compact" | "undo",
      action: (client: HermesGatewayClient) => Promise<T>,
      fallbackError: string,
    ): Promise<T | null> => {
      const client = clientRef.current;
      if (client?.connectionState !== "connected" || sessionActionPendingRef.current) {
        return null;
      }
      const epoch = connectionEpochRef.current;
      sessionActionSeqRef.current += 1;
      const reqSeq = sessionActionSeqRef.current;
      sessionActionPendingRef.current = true;
      if (kind === "compact") {
        setCompactingSessionId(sessionId);
      } else {
        setUndoingSessionId(sessionId);
      }
      try {
        const result = await action(client);
        if (connectionEpochRef.current !== epoch || sessionActionSeqRef.current !== reqSeq) {
          return null;
        }
        setLastError(null);
        let refreshHistorySeq: number | null = null;
        if (activeSessionRef.current === sessionId) {
          sessionRequestSeqRef.current += 1;
          refreshHistorySeq = sessionRequestSeqRef.current;
          setLoadingHistory(false);
        }
        const [refreshedSessions, refreshedHistory] = await Promise.all([
          client.listSessions({ limit: 50, offset: 0 }).catch(() => null),
          refreshHistorySeq !== null
            ? client.getSessionHistory(sessionId).catch(() => null)
            : Promise.resolve(null),
        ]);
        if (connectionEpochRef.current !== epoch || sessionActionSeqRef.current !== reqSeq) {
          return null;
        }
        if (refreshedSessions !== null) {
          setSessions(
            asRecordArrayField<unknown>(refreshedSessions, "sessions").map(
              normalizeSessionMetadata,
            ),
          );
        }
        if (
          refreshHistorySeq !== null &&
          refreshedHistory !== null &&
          activeSessionRef.current === sessionId &&
          sessionRequestSeqRef.current === refreshHistorySeq
        ) {
          messagesSessionIdRef.current = sessionId;
          const history = asRecordArrayField<Message>(refreshedHistory, "messages", "history");
          setMessages((current) => mergeHydratedBackgroundMessages(history, current));
        }
        return result;
      } catch (error) {
        if (connectionEpochRef.current !== epoch || sessionActionSeqRef.current !== reqSeq) {
          return null;
        }
        handleMutationError(error, fallbackError);
        return null;
      } finally {
        if (connectionEpochRef.current === epoch && sessionActionSeqRef.current === reqSeq) {
          sessionActionPendingRef.current = false;
          if (kind === "compact") {
            setCompactingSessionId(null);
          } else {
            setUndoingSessionId(null);
          }
        }
      }
    },
    [handleMutationError],
  );

  const compactSession = useCallback(
    (sessionId: string): Promise<CompactSessionResponse | null> =>
      runSessionAction(
        sessionId,
        "compact",
        (client) => client.compactSession(sessionId),
        "Failed to compact session",
      ),
    [runSessionAction],
  );

  const undoSession = useCallback(
    (sessionId: string): Promise<UndoSessionResponse | null> =>
      runSessionAction(
        sessionId,
        "undo",
        (client) => client.undoSession(sessionId),
        "Failed to undo session",
      ),
    [runSessionAction],
  );

  const forkSession = useCallback(
    async (sessionId: string, body?: ForkSessionRequest): Promise<SessionMetadata | null> => {
      const client = clientRef.current;
      if (client?.connectionState !== "connected") {
        return null;
      }
      const epoch = connectionEpochRef.current;
      sessionRequestSeqRef.current += 1;
      const sessionSeq = sessionRequestSeqRef.current;
      try {
        const forked = await client.forkSession(sessionId, body);
        if (connectionEpochRef.current !== epoch || sessionRequestSeqRef.current !== sessionSeq) {
          return null;
        }
        setSessions((prev) => [forked, ...prev.filter((item) => item.id !== forked.id)]);
        turnRequestSeqRef.current += 1;
        activeSessionRef.current = forked.id;
        // A new fork has no painted transcript of its own; clear the old one
        // and claim the new id before activating it.
        transcriptsRef.current.forget(forked.id);
        messagesSessionIdRef.current = forked.id;
        setMessages([]);
        setActiveSessionId(forked.id);
        setIsTurnRunning(false);
        setLoadingHistory(false);
        setStreamText("");
        setStreamReasoning("");
        setLiveTools([]);
        const history = asRecordArrayField<Message>(
          await client.getSessionHistory(forked.id).catch(() => [] as Message[]),
          "messages",
          "history",
        );
        if (
          connectionEpochRef.current !== epoch ||
          sessionRequestSeqRef.current !== sessionSeq ||
          activeSessionRef.current !== forked.id
        ) {
          return forked;
        }
        messagesSessionIdRef.current = forked.id;
        setMessages((current) => mergeHydratedBackgroundMessages(history, current));
        setLastError(null);
        return forked;
      } catch (error) {
        if (connectionEpochRef.current !== epoch || sessionRequestSeqRef.current !== sessionSeq) {
          return null;
        }
        handleMutationError(error, "Failed to fork session");
        return null;
      }
    },
    [handleMutationError],
  );

  const deleteSession = useCallback(
    async (sessionId: string): Promise<boolean> => {
      const client = clientRef.current;
      if (client?.connectionState !== "connected") {
        return false;
      }
      const epoch = connectionEpochRef.current;
      try {
        await client.deleteSession(sessionId);
        if (connectionEpochRef.current !== epoch) {
          return false;
        }
        setSessions((prev) => prev.filter((item) => item.id !== sessionId));
        updatePendingApprovals((prev) => prev.filter((item) => item.sessionId !== sessionId));
        subscribedSessionsRef.current.delete(sessionId);
        // A deleted session has no transcript to show while a reopen is out.
        transcriptsRef.current.forget(sessionId);
        if (activeSessionRef.current === sessionId) {
          sessionRequestSeqRef.current += 1;
          turnRequestSeqRef.current += 1;
          activeSessionRef.current = null;
          messagesSessionIdRef.current = null;
          setMessages([]);
          setActiveSessionId(null);
          setIsTurnRunning(false);
          setLoadingHistory(false);
          setStreamText("");
          setStreamReasoning("");
          setLiveTools([]);
        }
        setLastError(null);
        return true;
      } catch (error) {
        if (connectionEpochRef.current !== epoch) {
          return false;
        }
        handleMutationError(error, "Failed to delete session");
        return false;
      }
    },
    [handleMutationError, updatePendingApprovals],
  );

  const createJob = useCallback(
    async (input: CreateJobInput): Promise<CronJobRecord | null> => {
      const client = clientRef.current;
      if (client?.connectionState !== "connected") {
        return null;
      }
      const epoch = connectionEpochRef.current;
      const payload: CreateJobRequest = {
        name: input.name,
        schedule: input.schedule,
        prompt: input.prompt,
      };
      if (input.platform !== undefined && input.platform.trim().length > 0) {
        payload.platform = input.platform.trim();
      }
      if (input.target !== undefined && input.target.trim().length > 0) {
        payload.target = input.target.trim();
      }
      try {
        const created = await client.createJob(payload);
        if (connectionEpochRef.current !== epoch) {
          return null;
        }
        setCronJobs((prev) => [created, ...prev.filter((item) => item.id !== created.id)]);
        if (input.enabled === false && created.enabled) {
          try {
            const toggled = await client.pauseJob(created.id);
            if (connectionEpochRef.current !== epoch) {
              return null;
            }
            const paused: CronJobRecord = { ...created, enabled: toggled.enabled };
            setCronJobs((prev) => prev.map((item) => (item.id === paused.id ? paused : item)));
            setLastError(null);
            return paused;
          } catch (pauseError) {
            if (connectionEpochRef.current !== epoch) {
              return null;
            }
            const detail = pauseError instanceof Error ? pauseError.message : "unknown error";
            const summary = `Job "${created.name}" was created (currently enabled), but could not be paused: ${detail}`;
            const wrapped =
              pauseError instanceof GatewayApiError
                ? new GatewayApiError(pauseError.status, summary, pauseError.isManagedLocked)
                : new Error(summary);
            handleMutationError(wrapped, summary);
            return created;
          }
        }
        setLastError(null);
        return created;
      } catch (error) {
        if (connectionEpochRef.current !== epoch) {
          return null;
        }
        handleMutationError(error, "Failed to create cron job");
        return null;
      }
    },
    [handleMutationError],
  );

  const deleteJob = useCallback(
    async (id: string): Promise<boolean> => {
      const client = clientRef.current;
      if (client?.connectionState !== "connected") {
        return false;
      }
      const epoch = connectionEpochRef.current;
      try {
        await client.deleteJob(id);
        if (connectionEpochRef.current !== epoch) {
          return false;
        }
        setCronJobs((prev) => prev.filter((item) => item.id !== id));
        setLastError(null);
        return true;
      } catch (error) {
        if (connectionEpochRef.current !== epoch) {
          return false;
        }
        handleMutationError(error, "Failed to delete cron job");
        return false;
      }
    },
    [handleMutationError],
  );

  const pauseJob = useCallback(
    async (id: string): Promise<JobToggleResponse | null> => {
      const client = clientRef.current;
      if (client?.connectionState !== "connected") {
        return null;
      }
      const epoch = connectionEpochRef.current;
      try {
        const toggled = await client.pauseJob(id);
        if (connectionEpochRef.current !== epoch) {
          return null;
        }
        setCronJobs((prev) =>
          prev.map((item) =>
            item.id === toggled.id ? { ...item, enabled: toggled.enabled } : item,
          ),
        );
        setLastError(null);
        return toggled;
      } catch (error) {
        if (connectionEpochRef.current !== epoch) {
          return null;
        }
        handleMutationError(error, "Failed to pause cron job");
        return null;
      }
    },
    [handleMutationError],
  );

  const resumeJob = useCallback(
    async (id: string): Promise<JobToggleResponse | null> => {
      const client = clientRef.current;
      if (client?.connectionState !== "connected") {
        return null;
      }
      const epoch = connectionEpochRef.current;
      try {
        const toggled = await client.resumeJob(id);
        if (connectionEpochRef.current !== epoch) {
          return null;
        }
        setCronJobs((prev) =>
          prev.map((item) =>
            item.id === toggled.id ? { ...item, enabled: toggled.enabled } : item,
          ),
        );
        setLastError(null);
        return toggled;
      } catch (error) {
        if (connectionEpochRef.current !== epoch) {
          return null;
        }
        handleMutationError(error, "Failed to resume cron job");
        return null;
      }
    },
    [handleMutationError],
  );

  const runJob = useCallback(
    async (id: string): Promise<CronRunRecord | null> => {
      const client = clientRef.current;
      if (client?.connectionState !== "connected") {
        return null;
      }
      const epoch = connectionEpochRef.current;
      try {
        const run = await client.runJob(id);
        if (connectionEpochRef.current !== epoch) {
          return null;
        }
        setCronJobs((prev) =>
          prev.map((item) =>
            item.id === run.job_id
              ? {
                  ...item,
                  last_run_at: run.finished_at ?? run.started_at,
                  last_status: run.status,
                }
              : item,
          ),
        );
        setLastError(null);
        return run;
      } catch (error) {
        if (connectionEpochRef.current !== epoch) {
          return null;
        }
        handleMutationError(error, "Failed to run cron job");
        return null;
      }
    },
    [handleMutationError],
  );

  const getJobRuns = useCallback(async (id: string, limit?: number): Promise<CronRunRecord[]> => {
    const client = clientRef.current;
    if (client?.connectionState !== "connected") {
      return [];
    }
    return client.getJobRuns(id, limit);
  }, []);

  const upsertMemory = useCallback(
    async (body: UpsertMemoryRequest): Promise<DashboardMemoryEntry | null> => {
      const client = clientRef.current;
      if (client?.connectionState !== "connected") {
        return null;
      }
      const epoch = connectionEpochRef.current;
      try {
        const saved = await client.upsertMemory(body);
        if (connectionEpochRef.current !== epoch) {
          return null;
        }
        const mapped = toMemoryEntry(saved);
        setMemoryDisabled(false);
        setMemory((prev) => {
          const exists = prev.some(
            (item) =>
              item.id === mapped.id || (item.scope === mapped.scope && item.key === mapped.key),
          );
          if (exists) {
            return prev.map((item) =>
              item.id === mapped.id || (item.scope === mapped.scope && item.key === mapped.key)
                ? mapped
                : item,
            );
          }
          return [mapped, ...prev];
        });
        setLastError(null);
        return saved;
      } catch (error) {
        if (connectionEpochRef.current !== epoch) {
          return null;
        }
        if (error instanceof GatewayApiError && error.status === 404) {
          setMemoryDisabled(true);
        }
        handleMutationError(error, "Failed to save memory entry");
        return null;
      }
    },
    [handleMutationError],
  );

  const deleteMemory = useCallback(
    async (scope: MemoryScope, key: string): Promise<boolean> => {
      const client = clientRef.current;
      if (client?.connectionState !== "connected") {
        return false;
      }
      const epoch = connectionEpochRef.current;
      try {
        await client.deleteMemory(scope, key);
        if (connectionEpochRef.current !== epoch) {
          return false;
        }
        setMemory((prev) => prev.filter((item) => !(item.scope === scope && item.key === key)));
        setLastError(null);
        return true;
      } catch (error) {
        if (connectionEpochRef.current !== epoch) {
          return false;
        }
        if (
          error instanceof GatewayApiError &&
          error.status === 404 &&
          error.message.toLowerCase().includes("disabled")
        ) {
          setMemoryDisabled(true);
        }
        handleMutationError(error, "Failed to delete memory entry");
        return false;
      }
    },
    [handleMutationError],
  );

  const steerTurn = useCallback(async (instruction: string) => {
    const trimmed = instruction.trim();
    const sessionId = activeSessionRef.current;
    const client = clientRef.current;
    if (!trimmed || !sessionId || !client) {
      return;
    }
    try {
      const res = await client.steerTurn(sessionId, trimmed);
      if (res.queued) {
        setStatusBanner({ level: "info", message: `Steering queued: “${trimmed}”` });
      }
    } catch (error) {
      setLastError(safeErrorMessage(error, "Failed to queue steering guidance"));
    }
  }, []);

  const cancelTurn = useCallback(async () => {
    abortControllerRef.current?.abort();
    abortControllerRef.current = null;
    const sessionId = activeSessionRef.current;
    const client = clientRef.current;
    if (sessionId && client && client.connectionState === "connected") {
      try {
        await client.cancelTurn(sessionId);
        setStatusBanner({ level: "warn", message: "Cancellation requested for active turn." });
      } catch (error) {
        setLastError(safeErrorMessage(error, "Failed to cancel active turn"));
      }
    }
    setIsTurnRunning(false);
    if (sessionId) {
      updatePendingApprovals((prev) => prev.filter((item) => item.sessionId !== sessionId));
    }
  }, [updatePendingApprovals]);

  const respondApproval = useCallback(
    async (callId: string, choice: ApprovalChoice, sessionId?: string) => {
      const client = clientRef.current;
      if (client?.connectionState !== "connected") {
        const message = "Cannot submit approval decision while gateway is disconnected.";
        setLastError(message);
        setStatusBanner({ level: "error", message });
        return;
      }
      const queue = pendingApprovalsRef.current;
      const request =
        sessionId !== undefined
          ? queue.find((item) => isSameApproval(item, sessionId, callId))
          : queue[0]?.callId === callId
            ? queue[0]
            : queue.find((item) => item.callId === callId);
      if (!request) {
        return;
      }
      const approvalKey = `${request.sessionId}\0${request.callId}`;
      if (inFlightApprovalKeysRef.current.has(approvalKey)) {
        return;
      }
      inFlightApprovalKeysRef.current.add(approvalKey);
      setRespondingApproval(true);
      try {
        const res = await client.respondApproval(
          request.callId,
          choice,
          request.sessionId || undefined,
        );
        updatePendingApprovals((prev) =>
          prev.filter((item) => !isSameApproval(item, request.sessionId, request.callId)),
        );
        if (!res.accepted) {
          setStatusBanner({
            level: "warn",
            message: "Approval decision was not accepted (request expired or already resolved).",
          });
          return;
        }
        const label =
          choice === "approve_once"
            ? "Approved once"
            : choice === "approve_session"
              ? "Approved for session"
              : "Denied";
        setStatusBanner({
          level: choice === "deny" ? "warn" : "info",
          message: `Approval decision sent: ${label}.`,
        });
      } catch (error) {
        const message = safeErrorMessage(error, "Failed to submit approval response");
        setLastError(message);
        setStatusBanner({ level: "error", message });
      } finally {
        inFlightApprovalKeysRef.current.delete(approvalKey);
        setRespondingApproval(inFlightApprovalKeysRef.current.size > 0);
      }
    },
    [updatePendingApprovals],
  );

  const sendMessage = useCallback(
    async (rawPrompt: string) => {
      const prompt = rawPrompt.trim();
      const client = clientRef.current;
      if (!prompt || !client) {
        return;
      }
      const epoch = connectionEpochRef.current;

      if (isTurnRunning) {
        if (prompt === "/stop" || prompt === "/cancel") {
          await cancelTurn();
          return;
        }
        const steerText = prompt.startsWith("/steer ") ? prompt.slice(7).trim() : prompt;
        await steerTurn(steerText);
        return;
      }

      setLastError(null);
      let targetSessionId = activeSessionRef.current;

      if (!targetSessionId) {
        const created = await createSession(selectedModel);
        if (connectionEpochRef.current !== epoch) {
          return;
        }
        targetSessionId = created?.id ?? `web-${Date.now()}`;
        if (activeSessionRef.current && activeSessionRef.current !== targetSessionId) {
          return;
        }
        activeSessionRef.current = targetSessionId;
      }

      turnRequestSeqRef.current += 1;
      const turnSeq = turnRequestSeqRef.current;
      const isCurrentTurn = (): boolean =>
        turnRequestSeqRef.current === turnSeq && activeSessionRef.current === targetSessionId;

      const userMessage: Message = {
        role: "user",
        content: prompt,
        created_at: new Date().toISOString(),
      };
      messagesSessionIdRef.current = targetSessionId;
      setMessages((prev) => [...prev, userMessage]);
      setStreamText("");
      setStreamReasoning("");
      setLiveTools([]);
      // A new turn prunes the finished rows the previous one left on display
      // but keeps their run identities retired.
      setSubagentRollup(beginSubagentTurn);
      setIsTurnRunning(true);

      let controller: AbortController | null = null;
      try {
        if (transportMode === "ws") {
          if (client.connectionState !== "connected") {
            throw new Error(
              "Gateway WebSocket is offline. Connect in Settings or switch chat transport to HTTP SSE.",
            );
          }
          const result = await client.sendTurn(targetSessionId, prompt);
          if (connectionEpochRef.current !== epoch) {
            return;
          }
          if (isCurrentTurn()) {
            setIsTurnRunning(false);
            setMessages((prev) => {
              const last = prev[prev.length - 1];
              if (last?.role === "assistant" && last.content === result.response) {
                return prev;
              }
              return [
                ...prev,
                {
                  role: "assistant",
                  content: result.response,
                  created_at: new Date().toISOString(),
                },
              ];
            });
            setStreamText("");
            setStreamReasoning("");
          }
          if (isCurrentTurn() && connectionEpochRef.current === epoch) {
            await refreshSessions();
          }
          return;
        }

        controller = new AbortController();
        abortControllerRef.current = controller;
        const transcript = [...messages, userMessage].map((item) => ({
          role: item.role,
          content: item.content,
        }));

        if (transportMode === "sse") {
          const finalContent = await client.streamChatCompletions(
            { model: selectedModel, messages: transcript, stream: true },
            {
              onDelta: (delta) => {
                if (isCurrentTurn()) {
                  setStreamText((prev) => prev + delta);
                }
              },
            },
            { sessionId: targetSessionId, signal: controller.signal },
          );
          if (connectionEpochRef.current !== epoch) {
            return;
          }
          if (isCurrentTurn()) {
            setMessages((prev) => [
              ...prev,
              {
                role: "assistant",
                content: finalContent,
                created_at: new Date().toISOString(),
              },
            ]);
            setStreamText("");
          }
        } else {
          const response = await client.chatCompletions(
            { model: selectedModel, messages: transcript, stream: false },
            { sessionId: targetSessionId, signal: controller.signal },
          );
          if (connectionEpochRef.current !== epoch) {
            return;
          }
          const reply = response.choices[0]?.message.content ?? "";
          if (isCurrentTurn()) {
            setMessages((prev) => [
              ...prev,
              {
                role: "assistant",
                content: reply,
                created_at: new Date().toISOString(),
              },
            ]);
          }
        }
      } catch (error) {
        if (
          connectionEpochRef.current === epoch &&
          isCurrentTurn() &&
          !(error instanceof DOMException && error.name === "AbortError")
        ) {
          const message = safeErrorMessage(error, "Turn execution failed");
          setLastError(message);
          setStatusBanner({ level: "error", message });
        }
      } finally {
        if (controller && abortControllerRef.current === controller) {
          abortControllerRef.current = null;
        }
        if (isCurrentTurn()) {
          setIsTurnRunning(false);
        }
      }
    },
    [
      cancelTurn,
      createSession,
      isTurnRunning,
      messages,
      refreshSessions,
      selectedModel,
      steerTurn,
      transportMode,
    ],
  );

  return {
    gatewayUrl,
    bearerToken,
    persistTokenInSession,
    connectionState,
    activeWsUrl,
    health,
    latencyMs,
    lastError,
    sessions,
    localRoomsClient: stableClient,
    activeSessionId,
    messages,
    loadingSessions,
    loadingHistory,
    compactingSessionId,
    undoingSessionId,
    sessionActionPending,
    transportMode,
    selectedModel,
    availableModels,
    isTurnRunning,
    streamText,
    streamReasoning,
    liveTools,
    subagents,
    statusBanner,
    pendingApproval,
    pendingApprovalCount,
    respondingApproval,
    cronJobs,
    tools,
    toolsets,
    toolsetsLoading,
    toolsetsError,
    skills,
    skillsLoading,
    skillsError,
    memory,
    memoryDisabled,
    kanban,
    gatewayStatus,
    gatewayConfig,
    pairingStatus,
    usingOfflineCatalog,
    managedLocked,
    managedLockMessage,
    setTransportMode,
    setSelectedModel,
    updateConnectionSettings,
    clearBearerToken,
    connectGateway,
    disconnectGateway,
    pingHealth,
    refreshSessions,
    refreshOperations,
    refreshToolsets,
    refreshSkills,
    refreshMemory,
    searchMemory,
    createSession,
    selectSession,
    switchSessionModel,
    compactSession,
    undoSession,
    forkSession,
    deleteSession,
    createJob,
    deleteJob,
    pauseJob,
    resumeJob,
    runJob,
    getJobRuns,
    upsertMemory,
    deleteMemory,
    sendMessage,
    steerTurn,
    cancelTurn,
    respondApproval,
    dismissError: () => setLastError(null),
  };
}
