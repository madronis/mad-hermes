import { describe, expect, it } from "vitest";
import { normalizeAgentEvent } from "@/api/gatewayClient";
import type { SubagentListResult } from "@/api/types";
import {
  applySubagentList,
  applySubagentUpdate,
  beginSubagentTurn,
  EMPTY_SUBAGENT_ROLLUP,
  isQueuedSubagentState,
  isStoppedSubagentState,
  isTerminalSubagentState,
  MAX_RETIRED_SUBAGENTS,
  type SubagentRollup,
  sortSubagentRows,
  subagentCounts,
  TERMINAL_SUBAGENT_STATES,
} from "@/state/subagents";

function runningRollup(childId = "child-1", delegationId?: string): SubagentRollup {
  return applySubagentUpdate(EMPTY_SUBAGENT_ROLLUP, {
    childId,
    label: "Researcher",
    state: "running",
    ...(delegationId === undefined ? {} : { delegationId }),
  });
}

/** Apply one gateway frame exactly the way the dashboard reducer does. */
function applyGatewayFrame(rollup: SubagentRollup, frame: unknown): SubagentRollup {
  const event = normalizeAgentEvent(frame);
  if (event === null || event.type !== "subagent_updated") {
    throw new Error(`frame did not normalize to a subagent update: ${JSON.stringify(frame)}`);
  }
  return applySubagentUpdate(rollup, {
    childId: event.child_id,
    label: event.label,
    state: event.state,
    delegationId: event.delegation_id,
  });
}

describe("subagent rollup", () => {
  it("counts running, waiting, done, and stopped children", () => {
    const rows = sortSubagentRows([
      { childId: "q-b", label: "Queued B", state: "queued", taskIndex: 1 },
      { childId: "r-b", label: "Running B", state: "running", startedAt: 20, taskIndex: 1 },
      { childId: "done", label: "Done", state: "completed", startedAt: 10, taskIndex: 0 },
      { childId: "r-a", label: "Running A", state: "running", startedAt: 5, taskIndex: 0 },
      { childId: "stopped", label: "Stopped", state: "cancelled", startedAt: 8, taskIndex: 2 },
      { childId: "q-a", label: "Queued A", state: "waiting", taskIndex: 3 },
    ]);

    expect(isQueuedSubagentState("queued")).toBe(true);
    expect(isQueuedSubagentState("running")).toBe(false);
    expect(rows.map((row) => row.childId)).toEqual(["r-a", "r-b", "stopped", "done", "q-b", "q-a"]);
    expect(subagentCounts(rows)).toEqual({
      running: 2,
      waiting: 2,
      done: 1,
      cancelled: 1,
    });
  });

  it("keeps a queued child's missing start time and a running child's task index", () => {
    const queued = applySubagentUpdate(EMPTY_SUBAGENT_ROLLUP, {
      childId: "child-q",
      label: "Queued",
      state: "queued",
      taskIndex: 1,
      startedAt: null,
      reason: "waiting for a worker slot",
    });
    expect(queued.rows[0]).toMatchObject({
      state: "queued",
      taskIndex: 1,
      startedAt: null,
      reason: "waiting for a worker slot",
    });

    const running = applySubagentUpdate(queued, {
      childId: "child-q",
      label: "Queued",
      state: "running",
      taskIndex: 1,
      startedAt: 42,
      apiCalls: 3,
    });
    expect(running.rows[0]).toMatchObject({
      state: "running",
      taskIndex: 1,
      startedAt: 42,
      apiCalls: 3,
    });
  });

  it("treats only finished states as terminal", () => {
    for (const state of TERMINAL_SUBAGENT_STATES) {
      expect(isTerminalSubagentState(state)).toBe(true);
    }
    for (const state of ["running", "queued", "waiting", ""]) {
      expect(isTerminalSubagentState(state)).toBe(false);
    }
  });

  it("retires interrupted, refused, never-started, errored, and timed-out rows like cancellations", () => {
    for (const state of ["interrupted", "refused", "never_started", "error", "timeout"]) {
      expect(isStoppedSubagentState(state)).toBe(true);
      const finished = applySubagentUpdate(EMPTY_SUBAGENT_ROLLUP, {
        childId: `child-${state}`,
        label: "Worker",
        state,
        delegationId: `run-${state}`,
      });
      expect(finished.rows[0]).toMatchObject({ state });

      // The finished row leaves at the next turn start, and a late frame of
      // its retired run cannot bring it back as live work.
      const pruned = beginSubagentTurn(finished);
      expect(pruned.rows.map((row) => row.childId)).toEqual([]);
      expect(
        applySubagentUpdate(pruned, {
          childId: `child-${state}`,
          label: "Worker",
          state: "running",
          delegationId: `run-${state}`,
        }),
      ).toBe(pruned);
    }
    expect(isStoppedSubagentState("completed")).toBe(false);
    expect(isStoppedSubagentState("running")).toBe(false);
  });

  it("counts stopped children across every terminal failure shape", () => {
    const counts = subagentCounts([
      { childId: "a", label: "A", state: "refused" },
      { childId: "b", label: "B", state: "never_started" },
      { childId: "c", label: "C", state: "error" },
      { childId: "d", label: "D", state: "timeout" },
      { childId: "e", label: "E", state: "interrupted" },
      { childId: "f", label: "F", state: "completed" },
      { childId: "g", label: "G", state: "running" },
      { childId: "h", label: "H", state: "queued" },
    ]);
    expect(counts).toEqual({ running: 1, waiting: 1, done: 1, cancelled: 5 });
  });

  it("keeps one row per child and merges later frames into it", () => {
    const rollup = runningRollup("child-1", "run-1");
    const merged = applySubagentUpdate(rollup, {
      childId: "child-1",
      label: "Researcher",
      state: "completed",
    });

    expect(merged.rows).toHaveLength(1);
    expect(merged.rows[0]).toMatchObject({ childId: "child-1", state: "completed" });
    // A frame without a run identity continues the row's own run.
    expect(merged.rows[0]?.delegationId).toBe("run-1");
  });

  it("never replaces a finished row with a late frame of the same run", () => {
    const finished = applySubagentUpdate(runningRollup("child-1", "run-1"), {
      childId: "child-1",
      label: "Researcher",
      state: "completed",
      delegationId: "run-1",
    });

    for (const late of [
      { childId: "child-1", label: "Researcher", state: "running", delegationId: "run-1" },
      { childId: "child-1", label: "Researcher", state: "running" },
      { childId: "child-1", label: "Researcher", state: "completed" },
    ]) {
      expect(applySubagentUpdate(finished, late)).toBe(finished);
    }
  });

  it("lets a continued run with a new delegation identity appear", () => {
    const finished = applySubagentUpdate(runningRollup("child-1", "run-1"), {
      childId: "child-1",
      label: "Researcher",
      state: "completed",
      delegationId: "run-1",
    });

    const continued = applySubagentUpdate(finished, {
      childId: "child-1",
      label: "Researcher",
      state: "running",
      delegationId: "run-2",
    });

    expect(continued.rows).toHaveLength(1);
    expect(continued.rows[0]).toMatchObject({ state: "running", delegationId: "run-2" });
    // A new delegation that is itself already finished stays a record.
    const finishedAgain = applySubagentUpdate(continued, {
      childId: "child-1",
      label: "Researcher",
      state: "failed",
      delegationId: "run-2",
    });
    expect(finishedAgain.rows[0]).toMatchObject({ state: "failed" });
  });

  it("retires a finished run superseded before a turn start, so its late frame cannot overwrite live work", () => {
    const finished = applySubagentUpdate(runningRollup("child-1", "run-1"), {
      childId: "child-1",
      label: "Researcher",
      state: "completed",
      delegationId: "run-1",
    });

    // No beginSubagentTurn here: the continued run alone must retire run-1.
    const continued = applySubagentUpdate(finished, {
      childId: "child-1",
      label: "Researcher",
      state: "running",
      delegationId: "run-2",
    });
    expect(continued.rows).toMatchObject([{ state: "running", delegationId: "run-2" }]);
    expect(continued.retired).toEqual([{ childId: "child-1", delegationId: "run-1" }]);

    const delayed = applySubagentUpdate(continued, {
      childId: "child-1",
      label: "Researcher",
      state: "completed",
      delegationId: "run-1",
    });
    expect(delayed).toBe(continued);
    expect(delayed.rows).toMatchObject([{ state: "running", delegationId: "run-2" }]);
  });

  it("prunes finished rows at a turn start and retires their runs", () => {
    let rollup = runningRollup("child-live", "run-live");
    rollup = applySubagentUpdate(rollup, {
      childId: "child-done",
      label: "Reviewer",
      state: "completed",
      delegationId: "run-done",
    });

    const next = beginSubagentTurn(rollup);
    expect(next.rows.map((row) => row.childId)).toEqual(["child-live"]);
    expect(next.retired).toEqual([{ childId: "child-done", delegationId: "run-done" }]);
    // Nothing finished means nothing to retire.
    expect(beginSubagentTurn(next)).toBe(next);
  });

  it("does not let a late frame recreate a retired run", () => {
    const retired = beginSubagentTurn(
      applySubagentUpdate(runningRollup("child-1", "run-1"), {
        childId: "child-1",
        label: "Researcher",
        state: "completed",
        delegationId: "run-1",
      }),
    );
    expect(retired.rows).toEqual([]);

    for (const late of [
      { childId: "child-1", label: "Researcher", state: "running", delegationId: "run-1" },
      { childId: "child-1", label: "Researcher", state: "running" },
      { childId: "child-1", label: "Researcher", state: "completed", delegationId: "run-1" },
    ]) {
      expect(applySubagentUpdate(retired, late)).toBe(retired);
    }

    // A genuinely continued run of that child is new work and does appear.
    const continued = applySubagentUpdate(retired, {
      childId: "child-1",
      label: "Researcher",
      state: "running",
      delegationId: "run-2",
    });
    expect(continued.rows.map((row) => row.delegationId)).toEqual(["run-2"]);
  });

  it("never lets a retired terminal frame replace a newer live run", () => {
    const retired = beginSubagentTurn(
      applySubagentUpdate(runningRollup("child-1", "run-1"), {
        childId: "child-1",
        label: "Researcher",
        state: "completed",
        delegationId: "run-1",
      }),
    );
    const live = applySubagentUpdate(retired, {
      childId: "child-1",
      label: "Researcher",
      state: "running",
      delegationId: "run-2",
    });
    expect(live.rows).toMatchObject([{ state: "running", delegationId: "run-2" }]);

    for (const late of [
      { childId: "child-1", label: "Researcher", state: "completed", delegationId: "run-1" },
      { childId: "child-1", label: "Researcher", state: "running", delegationId: "run-1" },
      { childId: "child-1", label: "Researcher", state: "completed" },
    ]) {
      expect(applySubagentUpdate(live, late)).toBe(live);
    }
    expect(live.rows).toMatchObject([{ state: "running", delegationId: "run-2" }]);
  });

  it("bounds the retired identities it keeps", () => {
    let rollup = EMPTY_SUBAGENT_ROLLUP;
    for (let index = 0; index < MAX_RETIRED_SUBAGENTS + 5; index += 1) {
      rollup = applySubagentUpdate(rollup, {
        childId: `child-${index}`,
        label: "Worker",
        state: "completed",
        delegationId: `run-${index}`,
      });
    }
    const next = beginSubagentTurn(rollup);
    expect(next.rows).toEqual([]);
    expect(next.retired).toHaveLength(MAX_RETIRED_SUBAGENTS);
    // The oldest identities fall out first.
    expect(next.retired[0]?.childId).toBe("child-5");
    expect(next.retired.at(-1)?.childId).toBe(`child-${MAX_RETIRED_SUBAGENTS + 4}`);
  });

  it("transitions a retired child cleanly through the gateway frames the backend emits", () => {
    // The frames below mirror the gateway's serialized `subagent_updated`
    // events: a run identity is present, fresh, and nonempty for every notice
    // of a run, and a continued run of the same child reports a new one.
    let rollup = applyGatewayFrame(EMPTY_SUBAGENT_ROLLUP, {
      type: "subagent_updated",
      child_id: "child-1",
      label: "Researcher",
      state: "running",
      delegation_id: "delegation-1",
    });
    expect(rollup.rows).toMatchObject([
      { childId: "child-1", state: "running", delegationId: "delegation-1" },
    ]);

    rollup = applyGatewayFrame(rollup, {
      type: "subagent_updated",
      child_id: "child-1",
      label: "Researcher",
      state: "completed",
      delegation_id: "delegation-1",
    });
    expect(rollup.rows[0]).toMatchObject({ state: "completed", delegationId: "delegation-1" });

    const pruned = beginSubagentTurn(rollup);
    expect(pruned.rows).toEqual([]);
    expect(pruned.retired).toEqual([{ childId: "child-1", delegationId: "delegation-1" }]);

    // The continued run's fresh identity retires the finished one and takes
    // the row; a late frame of the finished run never comes back.
    const continued = applyGatewayFrame(pruned, {
      type: "subagent_updated",
      child_id: "child-1",
      label: "Researcher",
      state: "running",
      delegation_id: "delegation-2",
    });
    expect(continued.rows).toMatchObject([
      { childId: "child-1", state: "running", delegationId: "delegation-2" },
    ]);
    expect(
      applyGatewayFrame(continued, {
        type: "subagent_updated",
        child_id: "child-1",
        label: "Researcher",
        state: "running",
        delegation_id: "delegation-1",
      }),
    ).toBe(continued);
  });

  it("hydrates a subagent.list reply so reloaded finished outcomes appear", () => {
    const list: SubagentListResult = {
      subagents: [
        { childId: "child-r", label: "Researcher", state: "running", taskIndex: 0, startedAt: 41 },
        { childId: "child-stored", label: "Stored child", state: "stored" },
      ],
      delegations: [
        {
          delegationId: "call-1",
          taskIndex: 1,
          status: "error",
          goal: "audit the worktree",
          error: "boom",
          dispatchedAt: 100,
          completedAt: 112,
        },
      ],
      outcomes: [
        { delegationId: "call-1", taskIndex: 0, status: "completed" },
        { delegationId: "call-1", taskIndex: 1, status: "error" },
      ],
    };

    const hydrated = applySubagentList(EMPTY_SUBAGENT_ROLLUP, list);
    // Stored child-session rows are not live work; the settled task records
    // appear as finished rows alongside the live roster row.
    expect(hydrated.rows.map((row) => row.childId)).toEqual(["child-r", "call-1:0", "call-1:1"]);
    expect(hydrated.rows[1]).toMatchObject({
      state: "completed",
      delegationId: "call-1",
      taskIndex: 0,
      label: "Task 1",
    });
    expect(hydrated.rows[2]).toMatchObject({
      state: "error",
      delegationId: "call-1",
      taskIndex: 1,
      label: "audit the worktree",
      reason: "boom",
      startedAt: 100,
    });

    // The settled rows are records of finished work: the next turn retires
    // them while the live roster row stays.
    const pruned = beginSubagentTurn(hydrated);
    expect(pruned.rows.map((row) => row.childId)).toEqual(["child-r"]);
    expect(pruned.retired).toEqual([
      { childId: "call-1:0", delegationId: "call-1" },
      { childId: "call-1:1", delegationId: "call-1" },
    ]);
  });

  it("never lets a stale roster row overwrite a newer terminal frame during hydration", () => {
    // The live frame said the child finished before the roster read answered.
    const live = applySubagentUpdate(EMPTY_SUBAGENT_ROLLUP, {
      childId: "child-r",
      label: "Researcher",
      state: "completed",
      delegationId: "run-1",
    });
    const hydrated = applySubagentList(live, {
      subagents: [{ childId: "child-r", label: "Researcher", state: "running" }],
      delegations: [],
      outcomes: [],
    });
    expect(hydrated.rows[0]).toMatchObject({ state: "completed", delegationId: "run-1" });
  });

  it("hydrates without duplicating a reply the session already carries", () => {
    const list: SubagentListResult = {
      subagents: [],
      delegations: [],
      outcomes: [{ delegationId: "call-1", taskIndex: 0, status: "completed" }],
    };
    const hydrated = applySubagentList(EMPTY_SUBAGENT_ROLLUP, list);
    // Re-applying the same settled outcome is a no-op for its finished row.
    expect(applySubagentList(hydrated, list)).toBe(hydrated);
  });
});
