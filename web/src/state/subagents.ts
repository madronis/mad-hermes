import type { SubagentStatus } from "@/api/types";

/** States after which a subagent run never reports again. */
export const TERMINAL_SUBAGENT_STATES: readonly string[] = ["completed", "failed", "cancelled"];

/** How many finished run identities one session retires from display. */
export const MAX_RETIRED_SUBAGENTS = 256;

/** Whether `state` ends a subagent run. */
export function isTerminalSubagentState(state: string): boolean {
  return TERMINAL_SUBAGENT_STATES.includes(state);
}

/** One `subagent_updated` frame. */
export interface SubagentUpdate {
  childId: string;
  label: string;
  state: string;
  /** Run identity; a continued run of the same child reports a new one. */
  delegationId?: string;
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
  const next: SubagentStatus = {
    childId: update.childId,
    label: update.label,
    state: update.state,
    ...(resolvedDelegationId ? { delegationId: resolvedDelegationId } : {}),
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
