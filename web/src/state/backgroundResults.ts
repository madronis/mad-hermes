import type { Message } from "@/api/types";

export interface BackgroundMessageStart {
  turn_id: string;
  text: string;
  display_kind?: string;
  display_text?: string;
}

export function isProducerNoticeKind(kind: string | undefined): boolean {
  return kind === "process_complete" || kind === "async_delegation_complete";
}

export function isBackgroundCompletion(message: Message): boolean {
  return isProducerNoticeKind(message.display_kind ?? undefined);
}

export function appendBackgroundMessageStart(
  messages: readonly Message[],
  start: BackgroundMessageStart,
  occurredAt: string,
): Message[] {
  if (!start.turn_id || !isProducerNoticeKind(start.display_kind)) {
    return messages.slice();
  }
  const alreadyPresent = messages.some(
    (message) => message.message_uid === start.turn_id && isBackgroundCompletion(message),
  );
  if (alreadyPresent) {
    return messages.slice();
  }
  return [
    ...messages,
    {
      role: "user",
      content: start.text,
      display_kind: start.display_kind,
      message_uid: start.turn_id,
      live_background: true,
      created_at: occurredAt,
    },
  ];
}

/**
 * Overlay live cards on hydrated history by turn identity only. A stored row
 * covers exactly the live card with the same UID; equal text proves nothing.
 */
export function mergeHydratedBackgroundMessages(
  stored: readonly Message[],
  live: readonly Message[],
): Message[] {
  const merged = stored.slice();
  const storedTurnIds = new Set(
    stored
      .filter((message) => isBackgroundCompletion(message) && message.message_uid)
      .map((message) => message.message_uid),
  );
  for (const message of live) {
    if (
      message.live_background !== true ||
      !isBackgroundCompletion(message) ||
      !message.message_uid ||
      storedTurnIds.has(message.message_uid)
    ) {
      continue;
    }
    storedTurnIds.add(message.message_uid);
    merged.push(message);
  }
  return merged;
}
