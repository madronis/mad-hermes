import { render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import type { Message } from "@/api/types";
import { ChatView, type ChatViewProps } from "@/views/ChatView";

function baseProps(): ChatViewProps {
  return {
    connectionState: "connected",
    sessions: [],
    activeSessionId: "sess-peer",
    messages: [],
    loadingHistory: false,
    transportMode: "ws",
    selectedModel: "hermes",
    availableModels: ["hermes"],
    isTurnRunning: false,
    streamText: "",
    streamReasoning: "",
    liveTools: [],
    subagents: [],
    statusBanner: null,
    onSelectSession: vi.fn(),
    onCreateSession: vi.fn(),
    onChangeTransport: vi.fn(),
    onChangeModel: vi.fn(),
    onSend: vi.fn(async () => {}),
    onSteer: vi.fn(async () => {}),
    onCancel: vi.fn(async () => {}),
  };
}

const peerMessage: Message = {
  role: "user",
  content: "Look at these two error screenshots",
  message_uid: "user-sub-phone-1",
  submission_id: "sub-phone-1",
  attachment_refs: ["@image:`/tmp/err 1.png`", "@file:/tmp/trace.log"],
  created_at: "2026-01-01T00:00:00Z",
};

describe("ChatView peer prompt attachments", () => {
  it("renders a peer user bubble with its bounded attachment chips", () => {
    render(<ChatView {...baseProps()} messages={[peerMessage]} />);

    expect(screen.getByText("Look at these two error screenshots")).toBeInTheDocument();
    expect(screen.getByRole("list", { name: "Prompt attachments" })).toBeInTheDocument();
    expect(screen.getByText("err 1.png")).toBeInTheDocument();
    expect(screen.getByText("trace.log")).toBeInTheDocument();
    expect(screen.getByTitle("@image:`/tmp/err 1.png`")).toBeInTheDocument();
    expect(screen.getByTitle("@file:/tmp/trace.log")).toBeInTheDocument();
  });

  it("keeps hidden rows out and adds no attachment list to a plain prompt", () => {
    render(
      <ChatView
        {...baseProps()}
        messages={[
          { ...peerMessage, display_kind: "hidden" },
          {
            role: "user",
            content: "plain prompt",
            created_at: "2026-01-01T00:00:01Z",
          },
        ]}
      />,
    );

    expect(screen.queryByText("Look at these two error screenshots")).toBeNull();
    expect(screen.getByText("plain prompt")).toBeInTheDocument();
    expect(screen.queryByRole("list", { name: "Prompt attachments" })).toBeNull();
  });

  it("lists running children before queued ones and reports live counts", () => {
    const { container } = render(
      <ChatView
        {...baseProps()}
        subagents={[
          { childId: "q-1", label: "Queued one", state: "queued" },
          { childId: "done-1", label: "Finished", state: "completed" },
          { childId: "run-1", label: "Running", state: "running", startedAt: 10, taskIndex: 0 },
          { childId: "q-2", label: "Queued two", state: "waiting" },
        ]}
      />,
    );

    expect(screen.getByLabelText("Subagent status summary")).toHaveTextContent(
      "1 running · 2 waiting · 1 done",
    );
    const states = Array.from(container.querySelectorAll("[data-subagent-state]")).map((node) =>
      node.getAttribute("data-subagent-state"),
    );
    expect(states).toEqual(["running", "completed", "queued", "waiting"]);
    expect(screen.queryByText("Queued one · running")).toBeNull();
    expect(screen.getByText("Queued one · queued")).toBeInTheDocument();
    expect(screen.getByText("Running · running")).toBeInTheDocument();
  });
});
