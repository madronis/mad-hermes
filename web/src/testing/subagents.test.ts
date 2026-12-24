import { describe, expect, it } from "vitest";
import { normalizeAgentEvent } from "@/api/gatewayClient";
import {
  applySubagentUpdate,
  beginSubagentTurn,
  EMPTY_SUBAGENT_ROLLUP,
  isTerminalSubagentState,
  MAX_RETIRED_SUBAGENTS,
  type SubagentRollup,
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
  it("treats only finished states as terminal", () => {
    for (const state of TERMINAL_SUBAGENT_STATES) {
      expect(isTerminalSubagentState(state)).toBe(true);
    }
    for (const state of ["running", "queued", "waiting", ""]) {
      expect(isTerminalSubagentState(state)).toBe(false);
    }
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
});
