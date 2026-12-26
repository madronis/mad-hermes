import { Plus, RefreshCw, Trash2, X } from "lucide-react";
import type React from "react";
import { useCallback, useEffect, useId, useRef, useState } from "react";
import {
  type LocalRoomsClient,
  MAX_LOCAL_ROOMS,
  MAX_ROOM_MEMBERS,
  MAX_ROOM_TEXT_CHARS,
} from "@/api/gatewayClient";
import type { ConnectionState, LocalRoom, SessionMetadata } from "@/api/types";
import { safeErrorMessage } from "@/lib/errorText";
import { Alert, Badge, Button, Card, CardContent, CardHeader, CardTitle } from "../ui";

export interface LocalRoomsPanelProps {
  /** Gateway client or a double; the panel only calls its `room.*` methods. */
  client: LocalRoomsClient;
  /** Sessions offered as members; they also resolve member IDs to titles. */
  sessions: SessionMetadata[];
  connectionState?: ConnectionState;
  /** Disables every change, for a managed read-only installation. */
  disabled?: boolean;
}

function sessionLabel(sessionId: string, titles: ReadonlyMap<string, string>): string {
  return titles.get(sessionId) ?? sessionId;
}

/**
 * Local workspace rooms of the gateway's Hermes home.
 *
 * Rooms group related sessions on one machine. The panel reads and changes
 * them only through the `room.list`, `room.create`, `room.join`,
 * `room.leave`, and `room.delete` requests of its client and never stores
 * anything in the browser.
 */
export function LocalRoomsPanel({
  client,
  sessions,
  connectionState = "disconnected",
  disabled = false,
}: LocalRoomsPanelProps): React.JSX.Element {
  const [rooms, setRooms] = useState<LocalRoom[]>([]);
  const [loading, setLoading] = useState(true);
  const [pending, setPending] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [feedback, setFeedback] = useState<string | null>(null);
  const [title, setTitle] = useState("");
  const [description, setDescription] = useState("");
  const [selectedByRoom, setSelectedByRoom] = useState<Record<string, string>>({});
  const [confirmDeleteId, setConfirmDeleteId] = useState<string | null>(null);
  const loadSeqRef = useRef(0);
  const actionSeqRef = useRef(0);
  const pendingRef = useRef(false);
  const headingId = useId();
  const titleId = useId();
  const descriptionId = useId();

  const isConnected = connectionState === "connected";
  const locked = disabled || !isConnected || pending;
  const titles = new Map(sessions.map((session) => [session.id, session.title] as const));
  const candidates = sessions.filter((session) => !session.id.startsWith("local-"));

  const loadRooms = useCallback(async (): Promise<boolean> => {
    const seq = loadSeqRef.current + 1;
    loadSeqRef.current = seq;
    setLoading(true);
    let loaded = true;
    try {
      const listed = await client.listLocalRooms();
      if (loadSeqRef.current === seq) {
        setRooms(listed.rooms);
        setError(null);
      }
    } catch (err) {
      loaded = false;
      if (loadSeqRef.current === seq) {
        setError(safeErrorMessage(err, "Failed to load workspace rooms."));
      }
    } finally {
      if (loadSeqRef.current === seq) {
        setLoading(false);
      }
    }
    return loaded;
  }, [client]);

  useEffect(() => {
    if (isConnected) {
      void loadRooms();
      return;
    }
    loadSeqRef.current += 1;
    actionSeqRef.current += 1;
    pendingRef.current = false;
    setLoading(false);
    setPending(false);
    setConfirmDeleteId(null);
    setError(null);
    setFeedback(null);
  }, [isConnected, loadRooms]);

  useEffect(
    () => () => {
      loadSeqRef.current += 1;
      actionSeqRef.current += 1;
      pendingRef.current = false;
    },
    [],
  );

  const run = async (
    action: (isCurrent: () => boolean) => Promise<unknown>,
    fallback: string,
  ): Promise<void> => {
    // The state flag updates on the next render, so a rapid double-click would
    // reach the RPC twice; this synchronous guard blocks the second submission.
    if (pendingRef.current) {
      return;
    }
    pendingRef.current = true;
    const actionSeq = actionSeqRef.current + 1;
    actionSeqRef.current = actionSeq;
    setPending(true);
    setError(null);
    setFeedback(null);
    try {
      // `isCurrent` reports whether this action still owns the sequence, so a
      // callback that outlives a disconnect can skip its state updates instead
      // of writing stale feedback or clearing freshly typed form text.
      await action(() => actionSeqRef.current === actionSeq);
      if (actionSeqRef.current !== actionSeq) {
        return;
      }
      const loaded = await loadRooms();
      // The reload itself may have outlived a disconnect or a newer action;
      // only this sequence may clear the feedback.
      if (actionSeqRef.current !== actionSeq) {
        return;
      }
      if (!loaded) {
        setFeedback(null);
      }
    } catch (err) {
      if (actionSeqRef.current === actionSeq) {
        setError(safeErrorMessage(err, fallback));
      }
    } finally {
      if (actionSeqRef.current === actionSeq) {
        pendingRef.current = false;
        setPending(false);
      }
    }
  };

  const handleCreate = async (event: React.FormEvent<HTMLFormElement>): Promise<void> => {
    event.preventDefault();
    const trimmed = title.trim();
    if (locked || trimmed.length === 0) {
      return;
    }
    await run(async (isCurrent) => {
      const descriptionText = description.trim();
      await client.createLocalRoom(
        descriptionText ? { title: trimmed, description: descriptionText } : { title: trimmed },
      );
      // Never clear form text that the user typed after a reconnect.
      if (!isCurrent()) {
        return;
      }
      setTitle("");
      setDescription("");
    }, "Failed to create the room.");
  };

  const handleJoin = async (roomId: string, sessionId: string): Promise<void> => {
    if (locked || sessionId.length === 0) {
      return;
    }
    await run(async (isCurrent) => {
      await client.joinLocalRoom(roomId, sessionId);
      if (!isCurrent()) {
        return;
      }
      setSelectedByRoom((previous) => ({ ...previous, [roomId]: "" }));
    }, "Failed to add the session to the room.");
  };

  const handleLeave = async (roomId: string, sessionId: string): Promise<void> => {
    if (locked) {
      return;
    }
    await run(() => client.leaveLocalRoom(roomId, sessionId), "Failed to remove the session.");
  };

  const handleDelete = async (roomId: string): Promise<void> => {
    if (locked) {
      return;
    }
    const name = rooms.find((room) => room.id === roomId)?.title ?? "room";
    await run(async (isCurrent) => {
      const result = await client.deleteLocalRoom(roomId);
      // Never show delete feedback for a sequence a disconnect already
      // invalidated.
      if (!isCurrent()) {
        return;
      }
      setConfirmDeleteId(null);
      setFeedback(
        result.deleted
          ? `Deleted room ${name}.`
          : `Room ${name} was already removed; the list is up to date.`,
      );
    }, "Failed to delete the room.");
  };

  return (
    <section aria-labelledby={headingId}>
      <Card className="flex flex-col" surface="surface">
        <CardHeader className="space-y-2 border-b border-line-subtle pb-3">
          <div className="flex items-center justify-between gap-2">
            <CardTitle className="text-base" id={headingId}>
              Workspace rooms
            </CardTitle>
            <Button
              aria-label="Refresh workspace rooms"
              disabled={loading || !isConnected}
              leftIcon={
                <RefreshCw
                  aria-hidden="true"
                  className={`h-3.5 w-3.5 ${loading ? "animate-spin" : ""}`}
                />
              }
              onClick={() => void loadRooms()}
              size="sm"
              type="button"
              variant="secondary"
            >
              Refresh
            </Button>
          </div>
          <p className="m-0 text-xs text-content-muted">
            Rooms group related sessions on this machine. They are kept in your Hermes home and
            never leave it.
          </p>
        </CardHeader>

        <CardContent className="space-y-3 pt-4">
          {error ? (
            <Alert description={error} onDismiss={() => setError(null)} tone="danger" />
          ) : null}
          {feedback ? (
            <p className="m-0 text-xs text-status-ok-fg" role="status">
              {feedback}
            </p>
          ) : null}
          {!isConnected ? (
            <p className="m-0 text-xs text-content-muted">
              Connect to the gateway to manage workspace rooms.
            </p>
          ) : null}
          {isConnected && !loading && rooms.length === 0 ? (
            <p className="m-0 text-xs text-content-muted">No workspace rooms yet.</p>
          ) : null}

          <ul className="m-0 list-none space-y-2 p-0">
            {rooms.map((room) => {
              // Room IDs are plain slugs, so one may be spelled like a property
              // every object inherits; only an own entry is a selection.
              const selected = Object.hasOwn(selectedByRoom, room.id)
                ? (selectedByRoom[room.id] ?? "")
                : "";
              const addable = candidates.filter(
                (session) => !room.session_ids.includes(session.id),
              );
              const confirming = confirmDeleteId === room.id;
              return (
                <li className="rounded-lg border border-line-subtle bg-inset/60 p-3" key={room.id}>
                  <div className="flex items-start justify-between gap-2">
                    <div className="min-w-0">
                      <p className="m-0 truncate text-sm font-semibold text-content">
                        {room.title}
                      </p>
                      {room.description ? (
                        <p className="mt-1 mb-0 text-xs text-content-muted">{room.description}</p>
                      ) : null}
                    </div>
                    <Badge tone="neutral">
                      {room.member_count}/{MAX_ROOM_MEMBERS} sessions
                    </Badge>
                  </div>

                  {room.session_ids.length === 0 ? (
                    <p className="mt-2 mb-0 text-[11px] text-content-muted">No sessions yet.</p>
                  ) : (
                    <ul className="m-0 mt-2 flex flex-wrap gap-1.5 p-0">
                      {room.session_ids.map((sessionId) => {
                        const label = sessionLabel(sessionId, titles);
                        return (
                          <li key={sessionId}>
                            <span className="inline-flex items-center gap-1 rounded-full border border-line-subtle bg-surface px-2 py-0.5 text-[11px] text-content-secondary">
                              <span className="max-w-56 truncate">{label}</span>
                              <button
                                aria-label={`Remove ${label} from ${room.title}`}
                                className="inline-flex h-4 w-4 cursor-pointer items-center justify-center rounded-full border-0 bg-transparent text-content-muted hover:text-content"
                                disabled={locked}
                                onClick={() => void handleLeave(room.id, sessionId)}
                                type="button"
                              >
                                <X aria-hidden="true" className="h-3 w-3" />
                              </button>
                            </span>
                          </li>
                        );
                      })}
                    </ul>
                  )}

                  <div className="mt-2 flex flex-wrap items-center gap-1.5">
                    <label className="sr-only" htmlFor={`${titleId}-add-${room.id}`}>
                      Add a session to {room.title}
                    </label>
                    <select
                      className="rounded-md border border-line-control bg-inset px-2 py-1 text-[11px] text-content disabled:cursor-not-allowed disabled:opacity-60"
                      disabled={locked || addable.length === 0}
                      id={`${titleId}-add-${room.id}`}
                      onChange={(event) =>
                        setSelectedByRoom((previous) => ({
                          ...previous,
                          [room.id]: event.target.value,
                        }))
                      }
                      value={selected}
                    >
                      <option value="">
                        {addable.length === 0 ? "No further sessions" : "Add a session"}
                      </option>
                      {addable.map((session) => (
                        <option key={session.id} value={session.id}>
                          {session.title}
                        </option>
                      ))}
                    </select>
                    <Button
                      disabled={
                        locked || selected.length === 0 || room.member_count >= MAX_ROOM_MEMBERS
                      }
                      leftIcon={<Plus aria-hidden="true" className="h-3 w-3" />}
                      onClick={() => void handleJoin(room.id, selected)}
                      size="sm"
                      type="button"
                      variant="secondary"
                    >
                      Add
                    </Button>
                    {confirming ? (
                      <>
                        <Button
                          aria-label={`Confirm deleting room ${room.title}`}
                          disabled={locked}
                          onClick={() => void handleDelete(room.id)}
                          size="sm"
                          type="button"
                          variant="danger"
                        >
                          Confirm delete
                        </Button>
                        <Button
                          disabled={locked}
                          onClick={() => setConfirmDeleteId(null)}
                          size="sm"
                          type="button"
                          variant="secondary"
                        >
                          Cancel
                        </Button>
                      </>
                    ) : (
                      <Button
                        aria-label={`Delete room ${room.title}`}
                        disabled={locked}
                        leftIcon={<Trash2 aria-hidden="true" className="h-3 w-3" />}
                        onClick={() => setConfirmDeleteId(room.id)}
                        size="sm"
                        type="button"
                        variant="ghost"
                      >
                        Delete
                      </Button>
                    )}
                  </div>
                </li>
              );
            })}
          </ul>

          <form
            aria-label="Create a workspace room"
            className="space-y-2 border-t border-line-subtle pt-3"
            onSubmit={(event) => void handleCreate(event)}
          >
            <div>
              <label className="mb-1 block text-xs font-medium text-content" htmlFor={titleId}>
                Room title
              </label>
              <input
                className="w-full rounded-md border border-line-control bg-inset px-2.5 py-1.5 text-xs text-content placeholder:text-content-muted disabled:cursor-not-allowed disabled:opacity-60"
                disabled={locked}
                id={titleId}
                maxLength={MAX_ROOM_TEXT_CHARS}
                onChange={(event) => setTitle(event.target.value)}
                placeholder="For example: Release review"
                type="text"
                value={title}
              />
            </div>
            <div>
              <label
                className="mb-1 block text-xs font-medium text-content"
                htmlFor={descriptionId}
              >
                Description (optional)
              </label>
              <input
                className="w-full rounded-md border border-line-control bg-inset px-2.5 py-1.5 text-xs text-content placeholder:text-content-muted disabled:cursor-not-allowed disabled:opacity-60"
                disabled={locked}
                id={descriptionId}
                maxLength={MAX_ROOM_TEXT_CHARS}
                onChange={(event) => setDescription(event.target.value)}
                placeholder="What this room gathers"
                type="text"
                value={description}
              />
            </div>
            <div className="flex flex-wrap items-center gap-2">
              <Button
                disabled={locked || title.trim().length === 0 || rooms.length >= MAX_LOCAL_ROOMS}
                leftIcon={<Plus aria-hidden="true" className="h-3.5 w-3.5" />}
                size="sm"
                type="submit"
                variant="primary"
              >
                {pending ? "Working" : "Create room"}
              </Button>
              <span className="text-[11px] text-content-muted">
                {rooms.length}/{MAX_LOCAL_ROOMS} rooms used
              </span>
            </div>
          </form>
        </CardContent>
      </Card>
    </section>
  );
}
