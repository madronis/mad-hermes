import { readFileSync } from "node:fs";
import path from "node:path";
import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import type React from "react";
import { describe, expect, it, vi } from "vitest";
import { normalizeLocalRoom } from "@/api/gatewayClient";
import type { LocalRoom, LocalRoomsResponse, SessionMetadata } from "@/api/types";
import { LocalRoomsPanel } from "@/components/LocalRoomsPanel";
import { MotionProvider, ThemeProvider, ToastProvider, TooltipProvider } from "../ui";
import { expectNoA11yViolations } from "./setup";

const WEB_ROOT = process.cwd();

interface ManifestIcon {
  src: string;
  sizes: string;
  type: string;
}

function readJson(name: string): Record<string, unknown> {
  return JSON.parse(readFileSync(path.join(WEB_ROOT, name), "utf8")) as Record<string, unknown>;
}

function Providers({ children }: { children: React.ReactNode }): React.JSX.Element {
  return (
    <ThemeProvider config={{ defaultAccent: "purple", defaultMode: "dark" }}>
      <MotionProvider reducedMotion="always">
        <TooltipProvider>
          <ToastProvider>{children}</ToastProvider>
        </TooltipProvider>
      </MotionProvider>
    </ThemeProvider>
  );
}

function renderPanel(ui: React.ReactElement): ReturnType<typeof render> {
  return render(ui, { wrapper: Providers });
}

const BASE_SESSION: SessionMetadata = {
  id: "sess-alpha",
  title: "Release Audit",
  platform: "ws",
  provider: "gateway",
  model: "hermes",
  cwd: "/workspace",
  usage: { input_tokens: 10, output_tokens: 5 },
  message_count: 2,
  created_at: "2026-12-17T00:00:00Z",
  updated_at: "2026-12-17T00:05:00Z",
};

const SESSIONS: SessionMetadata[] = [
  BASE_SESSION,
  {
    id: "sess-beta",
    title: "Nightly Sweep",
    platform: "ws",
    provider: "gateway",
    model: "hermes",
    cwd: "/workspace",
    usage: { input_tokens: 0, output_tokens: 0 },
    message_count: 0,
    created_at: "2026-12-17T01:00:00Z",
    updated_at: "2026-12-17T01:00:00Z",
  },
];

function room(overrides: Partial<LocalRoom> = {}): LocalRoom {
  return {
    id: "room-1",
    title: "Deploy review",
    description: "",
    session_ids: [],
    member_count: 0,
    ...overrides,
  };
}

function listed(rooms: LocalRoom[]): LocalRoomsResponse {
  return { rooms, count: rooms.length };
}

function makeClient() {
  return {
    listLocalRooms: vi.fn(async (): Promise<LocalRoomsResponse> => listed([])),
    createLocalRoom: vi.fn(async (): Promise<LocalRoom> => room()),
    joinLocalRoom: vi.fn(
      async (): Promise<{ room: LocalRoom; changed: boolean }> => ({ room: room(), changed: true }),
    ),
    leaveLocalRoom: vi.fn(
      async (): Promise<{ room: LocalRoom; changed: boolean }> => ({ room: room(), changed: true }),
    ),
    deleteLocalRoom: vi.fn(
      async (): Promise<{ room_id: string; deleted: boolean }> => ({
        room_id: "room-1",
        deleted: true,
      }),
    ),
  };
}

describe("installable web app manifest", () => {
  it("describes a standalone install of the local pure-Rust dashboard", () => {
    const manifest = readJson("public/manifest.webmanifest");
    expect(manifest.name).toBe("Hermes Dashboard");
    expect(manifest.short_name).toBe("Hermes");
    expect(manifest.start_url).toBe("/");
    expect(manifest.display).toBe("standalone");
    expect(manifest.background_color).toBe("#0f0a1a");
    expect(manifest.theme_color).toBe("#7c3aed");
    expect(String(manifest.description)).toMatch(/standalone local dashboard/i);
    expect(String(manifest.description)).toMatch(/pure-Rust/i);
  });

  it("declares PNG icons that exist at the advertised pixel sizes", () => {
    const manifest = readJson("public/manifest.webmanifest");
    const icons = manifest.icons as ManifestIcon[];
    expect(icons.map((icon) => icon.sizes).sort()).toEqual(["192x192", "512x512"]);
    const pngSignature = Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]);
    for (const icon of icons) {
      expect(icon.type).toBe("image/png");
      const bytes = readFileSync(path.join(WEB_ROOT, "public", icon.src));
      expect(bytes.subarray(0, 8)).toEqual(pngSignature);
      expect(`${bytes.readUInt32BE(16)}x${bytes.readUInt32BE(20)}`).toBe(icon.sizes);
    }
  });

  it("is linked from a dashboard shell that has no inline script", () => {
    const html = readFileSync(path.join(WEB_ROOT, "index.html"), "utf8");
    expect(html).toContain('<link rel="manifest" href="/manifest.webmanifest" />');
    expect(html).toContain('<meta name="theme-color" content="#7c3aed" />');
    const scripts = [...html.matchAll(/<script\b([^>]*)>([\s\S]*?)<\/script>/gi)];
    expect(scripts.length).toBeGreaterThan(0);
    for (const script of scripts) {
      expect(script[1]).toMatch(/\bsrc=/);
      expect(script[2]?.trim()).toBe("");
    }
  });
});

describe("LocalRoomsPanel", () => {
  it("renders rooms with resolved member titles and passes the a11y audit", async () => {
    const client = makeClient();
    client.listLocalRooms.mockResolvedValue(
      listed([
        room({
          description: "Everything for the cut",
          session_ids: ["sess-alpha", "gone"],
          member_count: 2,
        }),
      ]),
    );
    const { container } = renderPanel(
      <LocalRoomsPanel client={client} connectionState="connected" sessions={SESSIONS} />,
    );

    expect(await screen.findByText("Deploy review")).toBeInTheDocument();
    expect(screen.getByText("Everything for the cut")).toBeInTheDocument();
    expect(screen.getByText("Release Audit")).toBeInTheDocument();
    expect(screen.getByText("gone")).toBeInTheDocument();
    expect(screen.getByText("2/32 sessions")).toBeInTheDocument();
    expect(screen.getByText("1/64 rooms used")).toBeInTheDocument();
    expect(client.listLocalRooms).toHaveBeenCalledTimes(1);
    await expectNoA11yViolations(container);
  });

  it("creates a room from trimmed text and reloads the list", async () => {
    const client = makeClient();
    renderPanel(<LocalRoomsPanel client={client} connectionState="connected" sessions={[]} />);
    await screen.findByText("No workspace rooms yet.");

    fireEvent.change(screen.getByLabelText(/Room title/i), { target: { value: "  Launch  " } });
    fireEvent.change(screen.getByLabelText(/Description/i), {
      target: { value: " Nightly " },
    });
    fireEvent.click(screen.getByRole("button", { name: /Create room/i }));

    await waitFor(() =>
      expect(client.createLocalRoom).toHaveBeenCalledWith({
        title: "Launch",
        description: "Nightly",
      }),
    );
    await waitFor(() => expect(client.listLocalRooms).toHaveBeenCalledTimes(2));
    expect(screen.getByLabelText(/Room title/i)).toHaveValue("");
    expect(screen.getByLabelText(/Description/i)).toHaveValue("");
  });

  it("adds and removes sessions through join and leave", async () => {
    const client = makeClient();
    client.listLocalRooms.mockResolvedValue(
      listed([room({ session_ids: ["sess-alpha"], member_count: 1 })]),
    );
    renderPanel(
      <LocalRoomsPanel client={client} connectionState="connected" sessions={SESSIONS} />,
    );
    await screen.findByText("Release Audit");

    fireEvent.change(screen.getByLabelText("Add a session to Deploy review"), {
      target: { value: "sess-beta" },
    });
    fireEvent.click(screen.getByRole("button", { name: /^Add$/i }));
    await waitFor(() => expect(client.joinLocalRoom).toHaveBeenCalledWith("room-1", "sess-beta"));

    // The remove button stays disabled until the reload that follows the join ends.
    const remove = screen.getByRole("button", { name: "Remove Release Audit from Deploy review" });
    await waitFor(() => expect(remove).toBeEnabled());
    fireEvent.click(remove);
    await waitFor(() => expect(client.leaveLocalRoom).toHaveBeenCalledWith("room-1", "sess-alpha"));
  });

  it("deletes a room only after a second click and reports the result", async () => {
    const client = makeClient();
    client.listLocalRooms.mockResolvedValue(listed([room()]));
    renderPanel(<LocalRoomsPanel client={client} connectionState="connected" sessions={[]} />);
    await screen.findByText("Deploy review");

    fireEvent.click(screen.getByRole("button", { name: "Delete room Deploy review" }));
    expect(client.deleteLocalRoom).not.toHaveBeenCalled();
    fireEvent.click(screen.getByRole("button", { name: "Confirm deleting room Deploy review" }));

    await waitFor(() => expect(client.deleteLocalRoom).toHaveBeenCalledWith("room-1"));
    expect(await screen.findByRole("status")).toHaveTextContent("Deleted room Deploy review.");
  });

  it("ignores a second submit while the first change is still running", async () => {
    const client = makeClient();
    client.listLocalRooms.mockResolvedValue(
      listed([room({ session_ids: ["sess-alpha"], member_count: 1 })]),
    );
    let release: (value: { room: LocalRoom; changed: boolean }) => void = () => {};
    client.leaveLocalRoom.mockImplementation(
      () =>
        new Promise<{ room: LocalRoom; changed: boolean }>((resolve) => {
          release = resolve;
        }),
    );
    renderPanel(
      <LocalRoomsPanel client={client} connectionState="connected" sessions={SESSIONS} />,
    );
    await screen.findByText("Release Audit");

    const remove = screen.getByRole("button", { name: "Remove Release Audit from Deploy review" });
    fireEvent.click(remove);
    fireEvent.click(remove);
    expect(client.leaveLocalRoom).toHaveBeenCalledTimes(1);

    release({ room: room(), changed: true });
    await waitFor(() => expect(client.listLocalRooms).toHaveBeenCalledTimes(2));
    await waitFor(() => expect(remove).toBeEnabled());
  });

  it("clears a pending delete confirmation when the connection drops", async () => {
    const client = makeClient();
    client.listLocalRooms.mockResolvedValue(listed([room()]));
    const view = renderPanel(
      <LocalRoomsPanel client={client} connectionState="connected" sessions={[]} />,
    );
    await screen.findByText("Deploy review");
    fireEvent.click(screen.getByRole("button", { name: "Delete room Deploy review" }));
    expect(
      screen.getByRole("button", { name: "Confirm deleting room Deploy review" }),
    ).toBeInTheDocument();

    view.rerender(<LocalRoomsPanel client={client} connectionState="disconnected" sessions={[]} />);
    expect(
      screen.queryByRole("button", { name: "Confirm deleting room Deploy review" }),
    ).not.toBeInTheDocument();
    expect(
      screen.getByText("Connect to the gateway to manage workspace rooms."),
    ).toBeInTheDocument();
  });

  it("keeps a create started before a disconnect from clearing newly typed text", async () => {
    const client = makeClient();
    let releaseCreate: (room: LocalRoom) => void = () => {};
    client.createLocalRoom.mockImplementation(
      () =>
        new Promise<LocalRoom>((resolve) => {
          releaseCreate = resolve;
        }),
    );
    const view = renderPanel(
      <LocalRoomsPanel client={client} connectionState="connected" sessions={[]} />,
    );
    await screen.findByText("No workspace rooms yet.");

    fireEvent.change(screen.getByLabelText(/Room title/i), { target: { value: "Stale launch" } });
    fireEvent.change(screen.getByLabelText(/Description/i), {
      target: { value: "Stale notes" },
    });
    fireEvent.click(screen.getByRole("button", { name: /Create room/i }));
    await waitFor(() => expect(client.createLocalRoom).toHaveBeenCalledTimes(1));

    view.rerender(<LocalRoomsPanel client={client} connectionState="disconnected" sessions={[]} />);
    view.rerender(<LocalRoomsPanel client={client} connectionState="connected" sessions={[]} />);
    await waitFor(() => expect(client.listLocalRooms).toHaveBeenCalledTimes(2));

    // The user types fresh content after reconnecting.
    fireEvent.change(screen.getByLabelText(/Room title/i), { target: { value: "Fresh launch" } });
    fireEvent.change(screen.getByLabelText(/Description/i), {
      target: { value: "Fresh notes" },
    });

    // The stale create finally resolves; it must not erase the fresh draft.
    releaseCreate(room());
    await act(async () => {
      await new Promise((resolve) => {
        setTimeout(resolve, 0);
      });
    });

    expect(screen.getByLabelText(/Room title/i)).toHaveValue("Fresh launch");
    expect(screen.getByLabelText(/Description/i)).toHaveValue("Fresh notes");
    expect(screen.queryByRole("status")).not.toBeInTheDocument();
    expect(client.listLocalRooms).toHaveBeenCalledTimes(2);
  });

  it("keeps a delete started before a disconnect from showing stale feedback", async () => {
    const client = makeClient();
    client.listLocalRooms.mockResolvedValue(listed([room()]));
    let releaseDelete: (result: { room_id: string; deleted: boolean }) => void = () => {};
    client.deleteLocalRoom.mockImplementation(
      () =>
        new Promise<{ room_id: string; deleted: boolean }>((resolve) => {
          releaseDelete = resolve;
        }),
    );
    const view = renderPanel(
      <LocalRoomsPanel client={client} connectionState="connected" sessions={[]} />,
    );
    await screen.findByText("Deploy review");

    fireEvent.click(screen.getByRole("button", { name: "Delete room Deploy review" }));
    fireEvent.click(screen.getByRole("button", { name: "Confirm deleting room Deploy review" }));
    await waitFor(() => expect(client.deleteLocalRoom).toHaveBeenCalledTimes(1));

    view.rerender(<LocalRoomsPanel client={client} connectionState="disconnected" sessions={[]} />);
    view.rerender(<LocalRoomsPanel client={client} connectionState="connected" sessions={[]} />);
    await waitFor(() => expect(client.listLocalRooms).toHaveBeenCalledTimes(2));

    // The user starts typing a new room after reconnecting.
    fireEvent.change(screen.getByLabelText(/Room title/i), { target: { value: "Fresh launch" } });

    // The stale delete finally resolves; it must not show stale feedback.
    releaseDelete({ room_id: "room-1", deleted: true });
    await act(async () => {
      await new Promise((resolve) => {
        setTimeout(resolve, 0);
      });
    });

    expect(screen.getByLabelText(/Room title/i)).toHaveValue("Fresh launch");
    expect(screen.queryByRole("status")).not.toBeInTheDocument();
  });

  it("never lets an older failed reload clear newer feedback", async () => {
    const client = makeClient();
    let listCalls = 0;
    let rejectStaleReload: (error: Error) => void = () => {};
    client.listLocalRooms.mockImplementation(async () => {
      listCalls += 1;
      if (listCalls === 1) {
        return listed([room()]);
      }
      if (listCalls === 2) {
        return new Promise<LocalRoomsResponse>((_resolve, reject) => {
          rejectStaleReload = reject;
        });
      }
      if (listCalls === 3) {
        return listed([room()]);
      }
      return listed([]);
    });
    const view = renderPanel(
      <LocalRoomsPanel client={client} connectionState="connected" sessions={[]} />,
    );
    await screen.findByText("Deploy review");

    // The first delete succeeds; its reload stays in flight.
    fireEvent.click(screen.getByRole("button", { name: "Delete room Deploy review" }));
    fireEvent.click(screen.getByRole("button", { name: "Confirm deleting room Deploy review" }));
    await waitFor(() => expect(client.listLocalRooms).toHaveBeenCalledTimes(2));

    // A disconnect and reconnect while the stale reload is pending.
    view.rerender(<LocalRoomsPanel client={client} connectionState="disconnected" sessions={[]} />);
    view.rerender(<LocalRoomsPanel client={client} connectionState="connected" sessions={[]} />);
    await waitFor(() => expect(client.listLocalRooms).toHaveBeenCalledTimes(3));

    // A newer delete completes and shows its feedback.
    fireEvent.click(screen.getByRole("button", { name: "Delete room Deploy review" }));
    fireEvent.click(screen.getByRole("button", { name: "Confirm deleting room Deploy review" }));
    expect(await screen.findByRole("status")).toHaveTextContent("Deleted room Deploy review.");
    await waitFor(() => expect(client.listLocalRooms).toHaveBeenCalledTimes(4));

    // The stale reload finally fails; it must not clear the newer feedback.
    await act(async () => {
      rejectStaleReload(new Error("stale reload failed"));
      await new Promise((resolve) => {
        setTimeout(resolve, 0);
      });
    });
    expect(screen.getByRole("status")).toHaveTextContent("Deleted room Deploy review.");
    expect(client.listLocalRooms).toHaveBeenCalledTimes(4);
  });

  it("reports an already-removed room without claiming a delete", async () => {
    const client = makeClient();
    client.listLocalRooms.mockResolvedValue(listed([room()]));
    client.deleteLocalRoom.mockResolvedValue({ room_id: "room-1", deleted: false });
    renderPanel(<LocalRoomsPanel client={client} connectionState="connected" sessions={[]} />);
    await screen.findByText("Deploy review");

    fireEvent.click(screen.getByRole("button", { name: "Delete room Deploy review" }));
    fireEvent.click(screen.getByRole("button", { name: "Confirm deleting room Deploy review" }));

    await waitFor(() => expect(client.deleteLocalRoom).toHaveBeenCalledWith("room-1"));
    const status = await screen.findByRole("status");
    expect(status).toHaveTextContent("already removed");
    expect(status).not.toHaveTextContent("Deleted room");
    await waitFor(() => expect(client.listLocalRooms).toHaveBeenCalledTimes(2));
  });

  it("shows a gateway refusal and keeps the room", async () => {
    const client = makeClient();
    client.listLocalRooms.mockResolvedValue(listed([room()]));
    client.deleteLocalRoom.mockRejectedValue(
      new Error("the limit of 64 local rooms has been reached"),
    );
    renderPanel(<LocalRoomsPanel client={client} connectionState="connected" sessions={[]} />);
    await screen.findByText("Deploy review");

    fireEvent.click(screen.getByRole("button", { name: "Delete room Deploy review" }));
    fireEvent.click(screen.getByRole("button", { name: "Confirm deleting room Deploy review" }));

    expect(await screen.findByRole("alert")).toHaveTextContent(
      "the limit of 64 local rooms has been reached",
    );
    expect(screen.getByText("Deploy review")).toBeInTheDocument();
  });

  it("changes nothing while disconnected or on a managed installation", async () => {
    const client = makeClient();
    const disconnected = renderPanel(
      <LocalRoomsPanel client={client} connectionState="disconnected" sessions={SESSIONS} />,
    );
    expect(
      screen.getByText("Connect to the gateway to manage workspace rooms."),
    ).toBeInTheDocument();
    expect(client.listLocalRooms).not.toHaveBeenCalled();
    expect(screen.getByRole("button", { name: /Create room/i })).toBeDisabled();
    expect(screen.getByRole("button", { name: "Refresh workspace rooms" })).toBeDisabled();
    disconnected.unmount();

    const managed = makeClient();
    managed.listLocalRooms.mockResolvedValue(listed([room()]));
    renderPanel(
      <LocalRoomsPanel client={managed} connectionState="connected" disabled sessions={SESSIONS} />,
    );
    expect(await screen.findByText("Deploy review")).toBeInTheDocument();
    expect(screen.getByLabelText(/Room title/i)).toBeDisabled();
    expect(screen.getByLabelText(/Description/i)).toBeDisabled();
    expect(screen.getByRole("button", { name: "Delete room Deploy review" })).toBeDisabled();
  });

  it("never offers an unsaved local draft as a member", async () => {
    const client = makeClient();
    client.listLocalRooms.mockResolvedValue(listed([room()]));
    const draft: SessionMetadata = {
      ...BASE_SESSION,
      id: "local-draft",
      title: "Unsaved draft",
    };
    renderPanel(
      <LocalRoomsPanel
        client={client}
        connectionState="connected"
        sessions={[...SESSIONS, draft]}
      />,
    );
    await screen.findByText("Deploy review");

    const options = within(screen.getByLabelText("Add a session to Deploy review")).getAllByRole(
      "option",
    );
    expect(options.map((option) => option.textContent)).toEqual([
      "Add a session",
      "Release Audit",
      "Nightly Sweep",
    ]);
  });

  it("treats a room ID spelled like an inherited object member as unselected", async () => {
    const client = makeClient();
    client.listLocalRooms.mockResolvedValue(
      listed([room({ id: "constructor", title: "Built-in" })]),
    );
    renderPanel(
      <LocalRoomsPanel client={client} connectionState="connected" sessions={SESSIONS} />,
    );
    expect(await screen.findByText("Built-in")).toBeInTheDocument();

    const select = screen.getByLabelText("Add a session to Built-in");
    expect(select).toHaveValue("");
    expect(screen.getByRole("button", { name: /^Add$/i })).toBeDisabled();

    fireEvent.change(select, { target: { value: "sess-beta" } });
    fireEvent.click(screen.getByRole("button", { name: /^Add$/i }));
    await waitFor(() =>
      expect(client.joinLocalRoom).toHaveBeenCalledWith("constructor", "sess-beta"),
    );
  });

  it("normalizes malformed room rows instead of throwing", () => {
    expect(normalizeLocalRoom({ id: "r", title: 7, session_ids: ["a", 3] })).toEqual({
      id: "r",
      title: "",
      description: "",
      session_ids: ["a"],
      member_count: 1,
    });
    expect(normalizeLocalRoom({ id: "r", session_ids: ["a"], member_count: -1 })).toEqual({
      id: "r",
      title: "",
      description: "",
      session_ids: ["a"],
      member_count: 1,
    });
    expect(normalizeLocalRoom({ id: "r", session_ids: ["a"], member_count: 7 })).toEqual({
      id: "r",
      title: "",
      description: "",
      session_ids: ["a"],
      member_count: 7,
    });
    expect(normalizeLocalRoom(null)).toEqual({
      id: "",
      title: "",
      description: "",
      session_ids: [],
      member_count: 0,
    });
  });
});
