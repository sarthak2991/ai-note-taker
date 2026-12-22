import { describe, expect, it } from 'vitest';

import { MAX_NOTIFICATIONS, PublicApiError, notificationForError, type AppNotification, upsertNotification } from '../src/notification-model';

describe('notifications', () => {
  it('maps a safe public API error to approved user copy and preserves the support reference', () => {
    expect(notificationForError(new PublicApiError('server text', 'conflict', 'req-123', 409), 'Save note')).toEqual({
      severity: 'error',
      action: 'Save note',
      title: 'Note changed',
      message: 'Note changed elsewhere. Refresh it before you save note.',
      requestId: 'req-123',
    });
  });

  it('keeps a notification after a replacement toast and increments identical errors', () => {
    const input = { severity: 'error' as const, title: 'Connection problem', message: 'We couldn’t reach AI Notes. Check your connection and try again.', action: 'Check connection' };
    const first = upsertNotification([], input, 100, 'first');
    const second = upsertNotification(first.notifications, input, 200, 'second');

    expect(second.notification).toMatchObject({ id: 'first', count: 2, createdAt: 200, read: false });
    expect(second.notifications).toHaveLength(1);
  });

  it('supports success notifications for completed workspace actions', () => {
    const result = upsertNotification([], {
      severity: 'success',
      action: 'Save note',
      title: 'Note saved',
      message: 'Saved to Google Drive.',
    }, 300, 'success-1');

    expect(result.notification).toMatchObject({
      id: 'success-1',
      severity: 'success',
      title: 'Note saved',
      message: 'Saved to Google Drive.',
    });
  });

  it('keeps only the five newest unique notifications', () => {
    let notifications: AppNotification[] = [];
    for (let index = 0; index < MAX_NOTIFICATIONS + 2; index += 1) {
      notifications = upsertNotification(notifications, {
        severity: 'warning',
        title: `Notice ${index}`,
        message: `Message ${index}`,
        action: 'Test notification',
      }, index, `notice-${index}`).notifications;
    }

    expect(notifications).toHaveLength(MAX_NOTIFICATIONS);
    expect(notifications.map((item) => item.title)).toEqual(['Notice 6', 'Notice 5', 'Notice 4', 'Notice 3', 'Notice 2']);
  });

  it('identifies AI preference configuration errors and claims only confirmed internal failures', () => {
    expect(notificationForError(new PublicApiError('server text', 'validation_failed', 'req-456', 422), 'Save AI preferences')).toMatchObject({
      title: 'Check AI preferences',
      message: 'Some AI preferences are invalid. Review your model and OCR settings, then try again.',
    });
    expect(notificationForError(new PublicApiError('server text', 'internal_error', 'req-789', 500), 'Save AI preferences')).toMatchObject({
      title: 'We couldn’t save AI preferences',
      message: 'We’re having a temporary problem saving your AI preferences. No action is needed right now; we’re working on it.',
    });
  });

  it('names each feature and tells the user when a service failure needs no action', () => {
    expect(notificationForError(new PublicApiError('server text', 'service_unavailable', 'req-1', 503), 'Upload file')).toMatchObject({
      title: 'File unavailable',
      message: 'AI Notes is temporarily unavailable while trying to upload file. No action is needed right now; we’re working on it.',
    });
    expect(notificationForError(new Error('Network request failed'), 'Load workspace')).toMatchObject({
      title: 'Couldn’t load workspace',
      message: 'We couldn’t reach AI Notes while trying to load workspace. Check your connection and try again.',
    });
    expect(notificationForError(new PublicApiError('server text', 'no_matching_evidence', 'req-2', 422), 'Assistant request')).toMatchObject({
      title: 'No matching evidence',
      message: 'No matching indexed evidence was found. Re-index the source or select different sources.',
    });
  });

  it('explains that an unsupported update did not change the note and preserves the support reference', () => {
    expect(notificationForError(
      new PublicApiError('internal validator details', 'missing_supporting_citations', 'req-citations', 422),
      'Assistant request',
    )).toEqual({
      severity: 'error',
      action: 'Assistant request',
      title: 'Note not changed',
      message: 'The note was not changed because this update could not be verified. Retry the update.',
      requestId: 'req-citations',
    });
  });

  it('shows the safe source indexing message with queued names and retry guidance', () => {
    expect(notificationForError(
      new PublicApiError('Plan.md is being refreshed. Wait for indexing to finish, then retry this request.', 'source_indexing', 'req-indexing', 409),
      'Assistant request',
    )).toEqual({
      severity: 'error',
      action: 'Assistant request',
      title: 'Selected source is being refreshed',
      message: 'Plan.md is being refreshed. Wait for indexing to finish, then retry this request.',
      requestId: 'req-indexing',
    });
  });
});
