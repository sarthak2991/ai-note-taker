import { afterEach, describe, expect, it, vi } from 'vitest';

import {
  assignNoteTags,
  createNote,
  exchangeGoogleCode,
  getApiBaseUrl,
  getApiHealth,
  provisionDriveRoot,
  setNoteTrashed,
  type Fetcher,
} from '../src/api/client';

describe('API client', () => {
  afterEach(() => {
    delete process.env.EXPO_PUBLIC_API_URL;
  });

  it('normalizes the configured base URL', () => {
    process.env.EXPO_PUBLIC_API_URL = 'https://notes.example.test/';

    expect(getApiBaseUrl()).toBe('https://notes.example.test');
  });

  it('returns the typed health response', async () => {
    const fetcher = vi.fn<Fetcher>().mockResolvedValue(
      new Response(
        JSON.stringify({ status: 'ok', service: 'AI Notes API', environment: 'test' }),
        { status: 200 },
      ),
    );

    await expect(getApiHealth(fetcher)).resolves.toEqual({
      status: 'ok',
      service: 'AI Notes API',
      environment: 'test',
    });
    expect(fetcher).toHaveBeenCalledWith(
      'http://localhost:8000/api/v1/health',
      expect.objectContaining({ headers: { Accept: 'application/json' } }),
    );
  });

  it('surfaces a non-successful API response', async () => {
    const fetcher = vi.fn<Fetcher>().mockResolvedValue(new Response(null, { status: 503 }));

    await expect(getApiHealth(fetcher)).rejects.toThrow('The API returned status 503.');
  });

  it('exchanges the PKCE code without exposing tokens in the URL', async () => {
    const fetcher = vi.fn<Fetcher>().mockResolvedValue(
      new Response(
        JSON.stringify({
          session_token: 'app-session',
          token_type: 'bearer',
          user: { id: 'user-1', email: 'person@example.com', display_name: null },
          workspace: { id: 'workspace-1', name: 'Notes', operating_mode: 'manual' },
        }),
        { status: 200 },
      ),
    );

    await exchangeGoogleCode(
      {
        authorization_code: 'google-code',
        code_verifier: 'v'.repeat(64),
        redirect_uri: 'ai-notes://oauth/google',
        client_id: 'mobile-client',
      },
      fetcher,
    );

    expect(fetcher.mock.calls[0]?.[0]).toBe(
      'http://localhost:8000/api/v1/auth/google/exchange',
    );
    expect(fetcher.mock.calls[0]?.[1]?.body).toContain('google-code');
  });

  it('authenticates Drive root provisioning with the app session', async () => {
    const fetcher = vi.fn<Fetcher>().mockResolvedValue(
      new Response(
        JSON.stringify({ drive_file_id: 'drive-1', name: 'AI Notes', status: 'created' }),
        { status: 200 },
      ),
    );

    await provisionDriveRoot('app-session', fetcher);

    expect(fetcher).toHaveBeenCalledWith(
      'http://localhost:8000/api/v1/drive/root',
      expect.objectContaining({
        headers: expect.objectContaining({ Authorization: 'Bearer app-session' }),
      }),
    );
  });

  it('creates a Drive-backed note through the authenticated API', async () => {
    const fetcher = vi.fn<Fetcher>().mockResolvedValue(
      new Response(
        JSON.stringify({
          id: 'note-1',
          drive_file_id: 'drive-note-1',
          name: 'Plan.md',
          mime_type: 'text/markdown',
          parent_ids: ['root'],
          trashed: false,
          modified_at: null,
          revision_id: 'revision-1',
          content: '# Plan',
        }),
        { status: 201 },
      ),
    );

    await createNote('app-session', { name: 'Plan.md', content: '# Plan' }, fetcher);

    expect(fetcher).toHaveBeenCalledWith(
      'http://localhost:8000/api/v1/notes',
      expect.objectContaining({
        method: 'POST',
        headers: expect.objectContaining({ Authorization: 'Bearer app-session' }),
      }),
    );
  });

  it('uses Drive trash semantics instead of permanently deleting a note', async () => {
    const fetcher = vi.fn<Fetcher>().mockResolvedValue(
      new Response(JSON.stringify({ id: 'note-1', trashed: true }), { status: 200 }),
    );

    await setNoteTrashed('app-session', 'note-1', true, fetcher);

    expect(fetcher).toHaveBeenCalledWith(
      'http://localhost:8000/api/v1/notes/note-1',
      expect.objectContaining({ method: 'DELETE' }),
    );
  });

  it('replaces note tag assignments through the organization API', async () => {
    const fetcher = vi.fn<Fetcher>().mockResolvedValue(new Response(null, { status: 204 }));

    await assignNoteTags('app-session', 'note-1', ['tag-1', 'tag-2'], fetcher);

    expect(fetcher).toHaveBeenCalledWith(
      'http://localhost:8000/api/v1/notes/note-1/tags',
      expect.objectContaining({
        method: 'PUT',
        body: JSON.stringify({ ids: ['tag-1', 'tag-2'] }),
      }),
    );
  });
});
