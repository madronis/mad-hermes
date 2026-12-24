import { describe, expect, it } from "vitest";
import type { Message } from "@/api/types";
import {
  appendBackgroundMessageStart,
  type BackgroundMessageStart,
  mergeHydratedBackgroundMessages,
} from "@/state/backgroundResults";

const START: BackgroundMessageStart = {
  turn_id: "turn-one",
  text: "identical delegation summary",
  display_kind: "async_delegation_complete",
};

function storedCompletion(turnId: string): Message {
  return {
    role: "user",
    content: START.text,
    display_kind: "async_delegation_complete",
    message_uid: turnId,
    created_at: "2026-01-01T00:00:00Z",
  };
}

describe("background result identity", () => {
  it("dedupes a same-turn replay but preserves identical text from another turn", () => {
    const first = appendBackgroundMessageStart([], START, "2026-01-01T00:00:00Z");
    const replayed = appendBackgroundMessageStart(first, START, "2026-01-01T00:00:01Z");
    const distinct = appendBackgroundMessageStart(
      replayed,
      { ...START, turn_id: "turn-two" },
      "2026-01-01T00:00:02Z",
    );

    expect(first).toHaveLength(1);
    expect(replayed).toHaveLength(1);
    expect(distinct).toHaveLength(2);
    expect(distinct.map((message) => message.message_uid)).toEqual(["turn-one", "turn-two"]);
    expect(distinct[0]?.content).toBe(distinct[1]?.content);
  });

  it("matches a hydrated card to its live replay by message_uid", () => {
    const replayed = appendBackgroundMessageStart(
      [storedCompletion("turn-one")],
      START,
      "2026-01-01T00:00:00Z",
    );

    expect(replayed).toHaveLength(1);
    expect(replayed[0]?.live_background).toBeUndefined();
  });

  it("keeps two identical-text live cards when only one stored row has hydrated", () => {
    const [liveOne] = appendBackgroundMessageStart([], START, "unused");
    const [liveTwo] = appendBackgroundMessageStart(
      [],
      { ...START, turn_id: "turn-two" },
      "2026-01-01T00:00:02Z",
    );
    if (!liveOne || !liveTwo) {
      throw new Error("expected two live background messages");
    }
    const merged = mergeHydratedBackgroundMessages(
      [storedCompletion("turn-one")],
      [liveOne, liveTwo],
    );

    expect(merged).toHaveLength(2);
    expect(merged.map((message) => message.message_uid)).toEqual(["turn-one", "turn-two"]);
    expect(
      mergeHydratedBackgroundMessages(merged, [liveOne, liveTwo]).map(
        (message) => message.message_uid,
      ),
    ).toEqual(["turn-one", "turn-two"]);
  });
});
