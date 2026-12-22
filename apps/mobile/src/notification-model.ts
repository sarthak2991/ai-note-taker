export type NotificationSeverity = 'error' | 'warning' | 'success';
export type AppNotification = {
  id: string;
  severity: NotificationSeverity;
  title: string;
  message: string;
  action: string;
  createdAt: number;
  read: boolean;
  count: number;
  requestId?: string;
};

export type NotifyInput = Omit<AppNotification, 'id' | 'createdAt' | 'read' | 'count'>;

export const MAX_NOTIFICATIONS = 5;

export class PublicApiError extends Error {
  constructor(message: string, readonly code?: string, readonly requestId?: string, readonly status?: number) {
    super(message);
    this.name = 'PublicApiError';
  }
}

const actionMessages: Record<string, Partial<Record<string, Pick<NotifyInput, 'title' | 'message'>>>> = {
  'Save AI preferences': {
    invalid_request: { title: 'Check AI preferences', message: 'Some AI preferences are unavailable. Configure only models with saved credentials, then try again.' },
    validation_failed: { title: 'Check AI preferences', message: 'Some AI preferences are invalid. Review your model and OCR settings, then try again.' },
    conflict: { title: 'AI preferences changed', message: 'Your AI preferences changed in another session. Refresh them, then try again.' },
    internal_error: { title: 'We couldn’t save AI preferences', message: 'We’re having a temporary problem saving your AI preferences. No action is needed right now; we’re working on it.' },
  },
  'Save provider credential': {
    invalid_request: { title: 'Check provider credential', message: 'This credential could not be saved. Check the provider and key, then try again.' },
    validation_failed: { title: 'Check provider credential', message: 'This credential is invalid. Check the provider and key, then try again.' },
    internal_error: { title: 'We couldn’t save your credential', message: 'We’re having a temporary problem saving your credential. No action is needed right now; we’re working on it.' },
  },
  'Save LlamaParse credential': {
    invalid_request: { title: 'Check LlamaParse credential', message: 'This credential could not be saved. Check the key, then try again.' },
    validation_failed: { title: 'Check LlamaParse credential', message: 'This credential is invalid. Check the key, then try again.' },
    internal_error: { title: 'We couldn’t save your credential', message: 'We’re having a temporary problem saving your credential. No action is needed right now; we’re working on it.' },
  },
  'Assistant request': {
    no_matching_evidence: { title: 'No matching evidence', message: 'No matching indexed evidence was found. Re-index the source or select different sources.' },
    no_workspace_evidence: { title: 'No indexed evidence', message: 'No indexed workspace evidence was found. Index a note or select a source first.' },
    source_indexing: { title: 'Source still indexing', message: 'The selected source is still indexing. Wait for indexing to finish, then try again.' },
    assistant_context_too_large: { title: 'Too much evidence', message: 'The selected evidence is too large for this request. Select fewer sources or narrow the request.' },
    provider_capacity: { title: 'Request too large', message: 'The configured AI providers cannot fit this request. Select fewer sources or try again with a shorter request.' },
    unsupported_action: { title: 'Unsupported assistant action', message: 'That assistant action is not supported. Choose a supported action and try again.' },
  },
};

function featureName(action: string): string {
  const feature = action.replace(/^(Apply|Change|Check|Choose|Connect|Create|Delete|Dismiss|Load|Move|Open|Queue|Re-index|Remove|Restore|Run|Save|Sync|Update|Upload|Watch)\s+/i, '');
  return feature.charAt(0).toUpperCase() + feature.slice(1);
}

function lowerFirst(value: string): string {
  return value.charAt(0).toLowerCase() + value.slice(1);
}

function genericPublicMessage(code: string, action: string, status?: number): Pick<NotifyInput, 'title' | 'message'> {
  const feature = featureName(action);
  const actionText = lowerFirst(action);
  if (code === 'internal_error' && status === 500) {
    return { title: `We couldn’t ${actionText}`, message: `We’re having a temporary problem with ${lowerFirst(feature)}. No action is needed right now; we’re working on it.` };
  }
  if (code === 'invalid_request' || code === 'validation_failed') {
    return { title: `Check ${lowerFirst(feature)}`, message: `We couldn’t ${actionText}. Review ${lowerFirst(feature)} and try again.` };
  }
  if (code === 'no_matching_evidence') {
    return { title: 'No matching evidence', message: 'No matching indexed evidence was found. Re-index the source or select different sources.' };
  }
  if (code === 'no_workspace_evidence') {
    return { title: 'No indexed evidence', message: 'No indexed workspace evidence was found. Index a note or select a source first.' };
  }
  if (code === 'source_indexing') {
    return { title: 'Source still indexing', message: 'The selected source is still indexing. Wait for indexing to finish, then try again.' };
  }
  if (code === 'assistant_context_too_large') {
    return { title: 'Too much evidence', message: 'The selected evidence is too large for this request. Select fewer sources or narrow the request.' };
  }
  if (code === 'provider_capacity') {
    return { title: 'Request too large', message: 'The configured AI providers cannot fit this request. Select fewer sources or try again with a shorter request.' };
  }
  if (code === 'unsupported_action') {
    return { title: 'Unsupported assistant action', message: 'That assistant action is not supported. Choose a supported action and try again.' };
  }
  if (code === 'missing_supporting_citations') {
    return { title: 'Note not changed', message: 'The note was not changed because this update could not be verified. Retry the update.' };
  }
  if (code === 'sign_in_required') return { title: `Sign in required for ${lowerFirst(feature)}`, message: `Sign in again, then ${actionText}.` };
  if (code === 'access_denied') return { title: `Access denied for ${lowerFirst(feature)}`, message: `You don’t have permission to ${actionText}.` };
  if (code === 'not_found') return { title: `${feature} unavailable`, message: `The item needed to ${actionText} is no longer available. Refresh and try again.` };
  if (code === 'conflict') return { title: `${feature} changed`, message: `${feature} changed elsewhere. Refresh it before you ${actionText}.` };
  if (code === 'payload_too_large') return { title: `${feature} is too large`, message: `The file used to ${actionText} is too large. Choose a smaller file and try again.` };
  if (code === 'rate_limited') return { title: `${feature} is temporarily limited`, message: `Too many requests were sent while trying to ${actionText}. Wait a moment, then try again.` };
  if (code === 'upstream_unavailable') return { title: `${feature} unavailable`, message: `A connected service needed to ${actionText} is unavailable. No action is needed right now; we’re working on it.` };
  if (code === 'service_unavailable') return { title: `${feature} unavailable`, message: `AI Notes is temporarily unavailable while trying to ${actionText}. No action is needed right now; we’re working on it.` };
  return { title: `Couldn’t ${actionText}`, message: `We couldn’t ${actionText}. If this continues, share the support reference with us.` };
}

export function notificationForError(error: unknown, action: string): NotifyInput {
  if (error instanceof PublicApiError) {
    const code = error.code ?? 'internal_error';
    const actionCopy = code === 'internal_error' && error.status !== 500
      ? undefined
      : actionMessages[action]?.[code];
    const copy = code === 'source_indexing'
      ? { title: 'Selected source is being refreshed', message: error.message }
      : actionCopy?.title && actionCopy.message
      ? { title: actionCopy.title, message: actionCopy.message }
      : genericPublicMessage(code, action, error.status);
    return { severity: 'error', action, requestId: error.requestId, ...copy };
  }
  const message = error instanceof Error ? error.message : '';
  const actionText = lowerFirst(action);
  if (message.includes('timed out')) return { severity: 'error', action, title: `${featureName(action)} timed out`, message: `AI Notes took too long to respond while trying to ${actionText}. Check your connection and try again.` };
  if (message.includes('Network request failed') || message.includes('Failed to fetch')) return { severity: 'error', action, title: `Couldn’t ${actionText}`, message: `We couldn’t reach AI Notes while trying to ${actionText}. Check your connection and try again.` };
  return { severity: 'error', action, ...genericPublicMessage('unknown', action) };
}

export function upsertNotification(current: AppNotification[], input: NotifyInput, now: number, id = `${now}-${Math.random().toString(36).slice(2)}`): { notification: AppNotification; notifications: AppNotification[] } {
  const key = `${input.severity}:${input.title}:${input.message}:${input.action}`;
  const existing = current.find((item) => `${item.severity}:${item.title}:${item.message}:${item.action}` === key);
  const notification = existing ? { ...existing, count: existing.count + 1, createdAt: now, read: false } : { ...input, id, createdAt: now, read: false, count: 1 };
  return {
    notification,
    notifications: [notification, ...current.filter((item) => item.id !== notification.id)].slice(0, MAX_NOTIFICATIONS),
  };
}
