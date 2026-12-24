import type { SubagentListResult, SubagentStatus } from "@/api/types";

/** States after which a subagent run never reports again. */
export const TERMINAL_SUBAGENT_STATES: readonly string[] = [
  "completed",
  "failed",
  "cancelled",
  "interrupted",
  "refused",
  "never_started",
  "error",
  "timeout",
];

/** How many finished run identities one session retires from display. */
export const MAX_RETIRED_SUBAGENTS = 256;

/** Whether `state` ends a subagent run. */
export function isTerminalSubagentState(state: string): boolean {
  return TERMINAL_SUBAGENT_STATES.includes(state);
}

/** Whether `state` ended a run without completing it successfully. */
export function isStoppedSubagentState(state: string): boolean {
  return state !== "completed" && isTerminalSubagentState(state);
}

/** One `subagent_updated` frame. */
export interface SubagentUpdate {
  childId: string;
  label: string;
  state: string;
  /** Run identity; a continued run of the same child reports a new one. */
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

/** States in which a child is announced but has not started running. */
export const QUEUED_SUBAGENT_STATES: readonly string[] = ["queued", "waiting", "spawn_requested"];

/** Whether a child is waiting for a worker slot rather than running. */
export function isQueuedSubagentState(state: string): boolean {
  return QUEUED_SUBAGENT_STATES.includes(state);
}

/** Live counts shown above the chat transcript. */
export interface SubagentCounts {
  running: number;
  waiting: number;
  done: number;
  cancelled: number;
}

/** Count running, waiting, completed, and stopped children. */
export function subagentCounts(rows: readonly SubagentStatus[]): SubagentCounts {
  return rows.reduce<SubagentCounts>(
    (counts, row) => {
      if (row.state === "running") {
        counts.running += 1;
      } else if (isQueuedSubagentState(row.state)) {
        counts.waiting += 1;
      } else if (row.state === "completed") {
        counts.done += 1;
      } else if (isTerminalSubagentState(row.state)) {
        counts.cancelled += 1;
      }
      return counts;
    },
    { running: 0, waiting: 0, done: 0, cancelled: 0 },
  );
}

/** Sort live work first and queued work last, then by dispatch position. */
export function sortSubagentRows(rows: readonly SubagentStatus[]): SubagentStatus[] {
  const rank = (row: SubagentStatus): number =>
    isQueuedSubagentState(row.state) ? 2 : isTerminalSubagentState(row.state) ? 1 : 0;
  return [...rows].sort(
    (a, b) =>
      rank(a) - rank(b) ||
      (a.startedAt ?? Number.MAX_SAFE_INTEGER) - (b.startedAt ?? Number.MAX_SAFE_INTEGER) ||
      (a.taskIndex ?? Number.MAX_SAFE_INTEGER) - (b.taskIndex ?? Number.MAX_SAFE_INTEGER) ||
      a.childId.localeCompare(b.childId),
  );
}

/** A child identity no live row owns any more. */
export interface RetiredSubagent {
  childId: string;
  delegationId: string;
}

/** Display rows plus the identities their finished runs retired. */
export interface SubagentRollup {
  rows: SubagentStatus[];
  retired: RetiredSubagent[];
}

/** No rows and no retired identities. */
export const EMPTY_SUBAGENT_ROLLUP: SubagentRollup = { rows: [], retired: [] };

/** Whether a finished run of `childId` owns `delegationId`. */
function isRetiredRun(
  retired: readonly RetiredSubagent[],
  childId: string,
  delegationId: string,
): boolean {
  return retired.some((entry) => entry.childId === childId && entry.delegationId === delegationId);
}

/** Whether any finished run of `childId` is retired. */
function hasRetiredRun(retired: readonly RetiredSubagent[], childId: string): boolean {
  return retired.some((entry) => entry.childId === childId);
}

/** The run identity a row reports, empty when the backend sends none. */
function rowDelegationId(row: SubagentStatus): string {
  return row.delegationId ?? "";
}

/**
 * Keep `childId`/`delegationId` retired exactly once, as the newest entry, so
 * a late frame of that finished run can never replace a live row.
 */
function withRetiredRun(
  retired: readonly RetiredSubagent[],
  childId: string,
  delegationId: string,
): RetiredSubagent[] {
  const next = retired.filter(
    (entry) => entry.childId !== childId || entry.delegationId !== delegationId,
  );
  next.push({ childId, delegationId });
  return next.slice(-MAX_RETIRED_SUBAGENTS);
}

/**
 * Apply one subagent frame.
 *
 * A row whose run finished is a record of what happened, not a slot a later
 * frame may reuse: only a continued run (a different delegation identity
 * reporting a live state) replaces it, and a late frame of a retired run never
 * recreates the row that run retired. A frame that omits the run identity
 * continues the run the child already reported - its row's own when one is
 * live, else the retired run it finished - so it never claims a fresh, bare
 * one. Everything else merges in place.
 */
export function applySubagentUpdate(
  rollup: SubagentRollup,
  update: SubagentUpdate,
): SubagentRollup {
  const delegationId = update.delegationId ?? "";
  const existing = rollup.rows.find((row) => row.childId === update.childId);
  // A delayed frame of a retired run must be dropped before it can replace a
  // newer live row. An identity-less frame is equally late when it could only
  // be continuing a row whose run identity is known.
  const childHasRetiredRun = hasRetiredRun(rollup.retired, update.childId);
  const lateOfRetiredRun =
    delegationId !== ""
      ? isRetiredRun(rollup.retired, update.childId, delegationId)
      : childHasRetiredRun && (existing === undefined || existing.delegationId !== undefined);
  if (lateOfRetiredRun) {
    return rollup;
  }
  // A frame that omits the run identity continues the row's own run rather
  // than claiming a fresh, bare one.
  const resolvedDelegationId = delegationId || (existing ? rowDelegationId(existing) : "");
  const continuedRun =
    existing !== undefined &&
    isTerminalSubagentState(existing.state) &&
    delegationId !== "" &&
    delegationId !== rowDelegationId(existing) &&
    !isTerminalSubagentState(update.state);
  const prior = continuedRun ? undefined : existing;
  const taskIndex = update.taskIndex ?? prior?.taskIndex;
  const startedAt = update.startedAt !== undefined ? update.startedAt : prior?.startedAt;
  const apiCalls = update.apiCalls ?? prior?.apiCalls;
  const reason = update.reason ?? prior?.reason;
  const next: SubagentStatus = {
    childId: update.childId,
    label: update.label,
    state: update.state,
    ...(resolvedDelegationId ? { delegationId: resolvedDelegationId } : {}),
    ...(taskIndex === undefined ? {} : { taskIndex }),
    ...(startedAt === undefined ? {} : { startedAt }),
    ...(apiCalls === undefined ? {} : { apiCalls }),
    ...(reason === undefined ? {} : { reason }),
  };

  if (existing === undefined) {
    return { rows: [...rollup.rows, next], retired: rollup.retired };
  }

  let retired = rollup.retired;
  if (isTerminalSubagentState(existing.state)) {
    const continued =
      delegationId !== "" &&
      delegationId !== rowDelegationId(existing) &&
      !isTerminalSubagentState(update.state);
    if (!continued) {
      return rollup;
    }
    // The continued run supersedes the finished row before any turn starts:
    // retire that run now so a delayed frame of it cannot replace live work.
    retired = withRetiredRun(retired, existing.childId, rowDelegationId(existing));
  }

  return {
    rows: rollup.rows.map((row) => (row.childId === update.childId ? next : row)),
    retired,
  };
}

/**
 * Start a turn: finished rows leave the display, and their identities stay
 * retired so a late frame cannot bring them back as live work.
 */
export function beginSubagentTurn(rollup: SubagentRollup): SubagentRollup {
  const finished = rollup.rows.filter((row) => isTerminalSubagentState(row.state));
  if (finished.length === 0) {
    return rollup;
  }
  const retired = [
    ...rollup.retired,
    ...finished.map((row) => ({ childId: row.childId, delegationId: rowDelegationId(row) })),
  ];
  return {
    rows: rollup.rows.filter((row) => !isTerminalSubagentState(row.state)),
    retired: retired.slice(-MAX_RETIRED_SUBAGENTS),
  };
}

/** The identity of one settled durable task of a `subagent.list` reply. */
function settledTaskIdentity(delegationId: string, taskIndex: number): string {
  return `${delegationId}:${taskIndex}`;
}

/**
 * Merge one `subagent.list` reply into the rollup.
 *
 * Live roster rows and settled durable outcomes hydrate through the same
 * frame rules as live updates, so a stale roster row can never overwrite a
 * newer terminal frame and a late frame of a retired run cannot reappear.
 * Stored child-session rows are skipped: they are not live work, and their
 * settled records arrive as outcome rows.
 */
export function applySubagentList(
  rollup: SubagentRollup,
  list: SubagentListResult,
): SubagentRollup {
  let next = rollup;
  for (const row of list.subagents) {
    if (row.state === "stored") {
      continue;
    }
    next = applySubagentUpdate(next, {
      childId: row.childId,
      label: row.label,
      state: row.state,
      delegationId: row.delegationId,
      taskIndex: row.taskIndex,
      startedAt: row.startedAt,
      apiCalls: row.apiCalls,
      reason: row.reason,
    });
  }
  const failedByTask = new Map(
    list.delegations.map((failed) => [
      settledTaskIdentity(failed.delegationId, failed.taskIndex),
      failed,
    ]),
  );
  for (const outcome of list.outcomes) {
    const failed = failedByTask.get(settledTaskIdentity(outcome.delegationId, outcome.taskIndex));
    next = applySubagentUpdate(next, {
      childId: settledTaskIdentity(outcome.delegationId, outcome.taskIndex),
      label: failed && failed.goal !== "" ? failed.goal : `Task ${outcome.taskIndex + 1}`,
      state: outcome.status,
      delegationId: outcome.delegationId,
      taskIndex: outcome.taskIndex,
      reason: failed?.error ?? undefined,
      startedAt: failed?.dispatchedAt ?? null,
    });
  }
  return next;
}
