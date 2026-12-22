import type { AssistantProgressEvent } from '../api/client';

export function assistantProgressMessage(event: AssistantProgressEvent): string {
  if (event.completed !== undefined && event.total !== undefined) {
    return `${event.stage} (${event.completed} of ${event.total} proposals)`;
  }
  return event.stage;
}

export function assistantProgressHistory(events: AssistantProgressEvent[]): string[] {
  return events.map(assistantProgressMessage);
}
