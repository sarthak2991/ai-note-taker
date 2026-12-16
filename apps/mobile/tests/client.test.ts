import { afterEach, describe, expect, it, vi } from 'vitest';

import {
  createNote,
  extractFilePreview,
  decideApprovalGroup,
  retryInterruptedApproval,
  exchangeGoogleCode,
  getApiBaseUrl,
  getApiHealth,
  getAttachmentViewer,
  getGoogleOAuthPublicConfig,
  getWorkspaceAiSettings,
  getUserAiPreferences,
  getLlamaParseCredentialStatus,
  getIngestionDocument,
  listIngestionDocuments,
  listOperationalEvents,
  listNoteConversations,
  runDockerOperation,
  provisionDriveRoot,
  setNoteTrashed,
  suggestAttachmentNoteUpdate,
  submitAssistantRequest,
  submitAssistantRequestStream,
  submitSelectedNoteUpdates,
  submitSelectedNoteUpdatesStream,
  importDriveFile,
  uploadFile,
  updateWorkspaceAiSettings,
  updateUserAiPreferences,
  saveLlamaParseCredential,
  deleteLlamaParseCredential,
  deleteProviderCredential,
  getProviderCredentialStatus,
  saveProviderCredential,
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

  it('loads an attachment viewer response through the authorized attachment ID route', async () => {
    const viewerResponse = {
      id: 'attachment-1',
      drive_file_id: 'drive-file-1',
      name: 'Research brief.pdf',
      mime_type: 'application/pdf',
      trashed: false,
      modified_at: '2026-01-01T00:00:00Z',
      revision_id: 'revision-2',
      knowledge_scope: 'personal',
      scope_folder_id: null,
      extraction_status: 'indexed',
      extraction_error_code: null,
      content: '# Research brief\n\nCurrent extracted content.',
    };
    const fetcher = vi.fn<Fetcher>().mockResolvedValue(
      new Response(JSON.stringify(viewerResponse), { status: 200 }),
    );

    await expect(getAttachmentViewer('app-session', 'attachment-1', fetcher)).resolves.toEqual(
      viewerResponse,
    );
    expect(fetcher).toHaveBeenCalledWith(
      'http://localhost:8000/api/v1/notes/attachments/attachment-1',
      expect.objectContaining({
        method: 'GET',
        headers: {
          Accept: 'application/json',
          Authorization: 'Bearer app-session',
        },
      }),
    );
    expect(fetcher.mock.calls[0]?.[0]).not.toContain('drive-file-1');
  });

  it('extracts a temporary file preview from raw bytes without using a Drive upload route', async () => {
    const previewResponse = {
      name: 'meeting-notes.md',
      mime_type: 'text/markdown',
      content: '# Meeting notes\n\nExtracted text.',
    };
    const bytes = new Uint8Array([35, 32, 72, 105]).buffer;
    const fetcher = vi.fn<Fetcher>().mockResolvedValue(
      new Response(JSON.stringify(previewResponse), { status: 200 }),
    );

    await expect(extractFilePreview(
      'app-session',
      { name: 'meeting-notes.md', mimeType: 'text/markdown', content: bytes },
      fetcher,
    )).resolves.toEqual(previewResponse);

    expect(fetcher).toHaveBeenCalledWith(
      'http://localhost:8000/api/v1/notes/files/extract-preview',
      expect.objectContaining({
        method: 'POST',
        headers: {
          Accept: 'application/json',
          Authorization: 'Bearer app-session',
          'Content-Type': 'text/markdown',
          'X-File-Name': 'meeting-notes.md',
        },
        body: bytes,
      }),
    );
    expect(fetcher.mock.calls[0]?.[0]).not.toContain('/files/upload');
  });

  it('surfaces a non-successful API response', async () => {
    const fetcher = vi.fn<Fetcher>().mockResolvedValue(new Response(null, { status: 503 }));

    await expect(getApiHealth(fetcher)).rejects.toThrow('Something went wrong. Please try again shortly.');
  });

  it('manages the personal LlamaParse credential without returning its key', async () => {
    const fetcher = vi.fn<Fetcher>()
      .mockResolvedValueOnce(new Response(JSON.stringify({ configured: true }), { status: 200 }))
      .mockResolvedValueOnce(new Response(null, { status: 204 }))
      .mockResolvedValueOnce(new Response(null, { status: 204 }));

    await expect(getLlamaParseCredentialStatus('app-session', fetcher)).resolves.toEqual({
      configured: true,
    });
    await saveLlamaParseCredential('app-session', 'personal-llamaparse-key', fetcher);
    await deleteLlamaParseCredential('app-session', fetcher);

    expect(fetcher).toHaveBeenNthCalledWith(
      2,
      'http://localhost:8000/api/v1/assistant/credentials/llamaparse',
      expect.objectContaining({ method: 'PUT' }),
    );
    expect(fetcher).toHaveBeenLastCalledWith(
      'http://localhost:8000/api/v1/assistant/credentials/llamaparse',
      expect.objectContaining({ method: 'DELETE' }),
    );
  });

  it('manages Groq through the shared AI-provider credential interface', async () => {
    const fetcher = vi.fn<Fetcher>()
      .mockResolvedValueOnce(new Response(JSON.stringify({ configured: true }), { status: 200 }))
      .mockResolvedValueOnce(new Response(null, { status: 204 }))
      .mockResolvedValueOnce(new Response(null, { status: 204 }));

    await expect(getProviderCredentialStatus('app-session', 'groq', fetcher)).resolves.toEqual({
      configured: true,
    });
    await saveProviderCredential('app-session', 'groq', 'personal-groq-key', fetcher);
    await deleteProviderCredential('app-session', 'groq', fetcher);

    expect(fetcher).toHaveBeenNthCalledWith(
      2,
      'http://localhost:8000/api/v1/assistant/credentials/groq',
      expect.objectContaining({ method: 'PUT' }),
    );
    expect(fetcher).toHaveBeenLastCalledWith(
      'http://localhost:8000/api/v1/assistant/credentials/groq',
      expect.objectContaining({ method: 'DELETE' }),
    );
  });

  it('uses the API public message and ignores legacy diagnostic details', async () => {
    const fetcher = vi.fn<Fetcher>().mockResolvedValue(
      new Response(
        JSON.stringify({
          message: 'A connected service is unavailable. Try again shortly.',
          detail: 'configured provider unavailable',
        }),
        { status: 503 },
      ),
    );

    await expect(getApiHealth(fetcher)).rejects.toThrow(
      'A connected service is unavailable. Try again shortly.',
    );
  });

  it('loads the public OAuth configuration from the API', async () => {
    const fetcher = vi.fn<Fetcher>().mockResolvedValue(
      new Response(
        JSON.stringify({
          client_id: 'web-client.apps.googleusercontent.com',
          redirect_uri: 'http://localhost:8081/oauth/google',
        }),
        { status: 200 },
      ),
    );

    await expect(getGoogleOAuthPublicConfig('web', fetcher)).resolves.toEqual({
      client_id: 'web-client.apps.googleusercontent.com',
      redirect_uri: 'http://localhost:8081/oauth/google',
    });
    expect(fetcher).toHaveBeenCalledWith(
      'http://localhost:8000/api/v1/auth/google/config?platform=web',
      expect.objectContaining({ headers: { Accept: 'application/json' } }),
    );
  });

  it('exchanges the PKCE code without exposing tokens in the URL', async () => {
    const fetcher = vi.fn<Fetcher>().mockResolvedValue(
      new Response(
        JSON.stringify({
          session_token: 'app-session',
          token_type: 'bearer',
          user: { id: 'user-1', email: 'person@example.com', display_name: null },
          workspace: { id: 'workspace-1', name: 'Notes' },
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

  it('sends operational-log filters with the authenticated session', async () => {
    const fetcher = vi.fn<Fetcher>().mockResolvedValue(new Response(JSON.stringify([]), { status: 200 }));

    await listOperationalEvents('app-session', { service: 'api', status_min: 400 }, fetcher);

    expect(fetcher).toHaveBeenCalledWith(
      'http://localhost:8000/api/v1/internal/logs?service=api&status_min=400',
      expect.objectContaining({ headers: expect.objectContaining({ Authorization: 'Bearer app-session' }) }),
    );
  });

  it('sends operational-log pagination with the authenticated session', async () => {
    const fetcher = vi.fn<Fetcher>().mockResolvedValue(new Response(JSON.stringify([]), { status: 200 }));

    await listOperationalEvents('app-session', { limit: 10, offset: 100 }, fetcher);

    expect(fetcher).toHaveBeenCalledWith(
      'http://localhost:8000/api/v1/internal/logs?limit=10&offset=100',
      expect.objectContaining({ headers: expect.objectContaining({ Authorization: 'Bearer app-session' }) }),
    );
  });

  it('loads ingestion inspection data only through the internal API', async () => {
    const fetcher = vi.fn<Fetcher>()
      .mockResolvedValueOnce(new Response(JSON.stringify([]), { status: 200 }))
      .mockResolvedValueOnce(new Response(JSON.stringify({}), { status: 200 }));

    await listIngestionDocuments('app-session', { limit: 10, offset: 20 }, fetcher);
    await getIngestionDocument('app-session', 'attachment-1', { limit: 10, offset: 20 }, fetcher);

    expect(fetcher.mock.calls.map(([url]) => url)).toEqual([
      'http://localhost:8000/api/v1/internal/ingestion/documents?limit=10&offset=20',
      'http://localhost:8000/api/v1/internal/ingestion/jobs/attachment-1?chunk_limit=10&chunk_offset=20',
    ]);
    expect(fetcher.mock.calls[0]?.[1]?.headers).toEqual(expect.objectContaining({ Authorization: 'Bearer app-session' }));
  });

  it('sends a configured Docker action with the authenticated session', async () => {
    const fetcher = vi.fn<Fetcher>().mockResolvedValue(
      new Response(JSON.stringify({ service: 'api', action: 'restart' }), { status: 200 }),
    );

    await runDockerOperation('app-session', { service: 'api', action: 'restart' }, fetcher);

    expect(fetcher).toHaveBeenCalledWith(
      'http://localhost:8000/api/v1/internal/docker/operations',
      expect.objectContaining({
        method: 'POST',
        headers: expect.objectContaining({ Authorization: 'Bearer app-session' }),
        body: JSON.stringify({ service: 'api', action: 'restart' }),
      }),
    );
  });

  it('does not send a folder destination when uploading', async () => {
    const fetcher = vi.fn<Fetcher>().mockResolvedValue(
      new Response(
        JSON.stringify({
          drive_file_id: 'drive-file',
          name: 'brief.txt',
          mime_type: 'text/plain',
          parent_ids: ['folder-1'],
          trashed: false,
          modified_at: null,
        }),
        { status: 200 },
      ),
    );

    await uploadFile(
      'app-session',
      {
        name: 'brief.txt',
        mimeType: 'text/plain',
        content: new ArrayBuffer(2),
        knowledgeScope: 'personal',
      },
      fetcher,
    );

    expect(fetcher.mock.calls[0]?.[0]).toBe(
      'http://localhost:8000/api/v1/notes/files/upload?knowledge_scope=personal',
    );
  });

  it('registers a file selected from Google Drive for ingestion', async () => {
    const fetcher = vi.fn<Fetcher>().mockResolvedValue(
      new Response(
        JSON.stringify({
          id: 'attachment-1', drive_file_id: 'drive-file', name: 'brief.pdf',
          mime_type: 'application/pdf', trashed: false, modified_at: null,
          revision_id: 'revision-1', knowledge_scope: 'personal', scope_folder_id: 'personal-folder',
          extraction_status: 'pending', extraction_error_code: null,
        }),
        { status: 201 },
      ),
    );

    await importDriveFile(
      'app-session', { driveFileId: 'drive-file', knowledgeScope: 'personal' }, fetcher,
    );

    expect(fetcher).toHaveBeenCalledWith(
      'http://localhost:8000/api/v1/notes/files/import',
      expect.objectContaining({
        body: JSON.stringify({
          drive_file_id: 'drive-file', parent_id: undefined, knowledge_scope: 'personal',
        }),
      }),
    );
  });

  it('requests global candidates only after the explicit folder action', async () => {
    const fetcher = vi.fn<Fetcher>().mockResolvedValue(
      new Response(JSON.stringify({ match_found: false, results: [] }), { status: 200 }),
    );

    await suggestAttachmentNoteUpdate('app-session', 'attachment-1', true, fetcher);

    expect(fetcher.mock.calls[0]?.[0]).toBe(
      'http://localhost:8000/api/v1/assistant/attachments/attachment-1/suggest-note-update?include_global=true',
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

    await setNoteTrashed('app-session', 'note-1', fetcher);

    expect(fetcher).toHaveBeenCalledWith(
      'http://localhost:8000/api/v1/notes/note-1',
      expect.objectContaining({ method: 'DELETE' }),
    );
  });

  it('submits grounded assistant requests through the authenticated API', async () => {
    const fetcher = vi.fn<Fetcher>().mockResolvedValue(
      new Response(
        JSON.stringify({
          conversation_id: 'conversation-1',
          run_id: 'run-1',
          route: 'answer_from_notes',
          kind: 'answer',
          answer: 'Summary',
          citations: [],
          approval_id: null,
          proposal: null,
        }),
        { status: 200 },
      ),
    );

    await submitAssistantRequest(
      'app-session',
      {
        prompt: 'Summarize my selected notes.',
        note_ids: ['note-1'],
        source_note_ids: ['note-2'],
        response_mode: 'notes',
        grounding_scope: 'workspace',
      },
      'assistant-request-1',
      fetcher,
    );

    expect(fetcher).toHaveBeenCalledWith(
      'http://localhost:8000/api/v1/assistant/requests',
      expect.objectContaining({
        method: 'POST',
        headers: expect.objectContaining({ 'Idempotency-Key': 'assistant-request-1' }),
        body: JSON.stringify({
          prompt: 'Summarize my selected notes.',
          note_ids: ['note-1'],
          source_note_ids: ['note-2'],
          response_mode: 'notes',
          grounding_scope: 'workspace',
        }),
      }),
    );
  });

  it('parses split assistant progress and returns the terminal result', async () => {
    const encoder = new TextEncoder();
    const frames = [
      'event: progress\ndata: {"stage":"Drafting changes","completed":1,"total":2}\n\n',
      'event: result\ndata: {"results":[]}\n\n',
    ];
    const bytes = encoder.encode(frames.join(''));
    const body = new ReadableStream<Uint8Array>({
      start(controller) {
        controller.enqueue(bytes.slice(0, 19));
        controller.enqueue(bytes.slice(19));
        controller.close();
      },
    });
    const fetcher = vi.fn<Fetcher>().mockResolvedValue(new Response(body, { status: 200 }));
    const progress: unknown[] = [];

    await expect(submitSelectedNoteUpdatesStream(
      'app-session',
      { prompt: 'Update notes', note_ids: ['note-1', 'note-2'] },
      (event) => progress.push(event),
      fetcher,
    )).resolves.toEqual({ results: [] });

    expect(progress).toEqual([{ stage: 'Drafting changes', completed: 1, total: 2 }]);
    expect(fetcher).toHaveBeenCalledWith(
      'http://localhost:8000/api/v1/assistant/requests/updates/stream',
      expect.objectContaining({
        method: 'POST',
        headers: expect.objectContaining({
          Accept: 'text/event-stream',
          Authorization: 'Bearer app-session',
        }),
      }),
    );
  });

  it('rejects an assistant stream that ends before its result event', async () => {
    const body = new ReadableStream<Uint8Array>({
      start(controller) {
        controller.enqueue(new TextEncoder().encode(
          'event: progress\ndata: {"stage":"Finding relevant sources"}\n\n',
        ));
        controller.close();
      },
    });
    const fetcher = vi.fn<Fetcher>().mockResolvedValue(new Response(body, { status: 200 }));

    await expect(submitAssistantRequestStream(
      'app-session',
      { prompt: 'Summarize', note_ids: [] },
      'assistant-key',
      () => undefined,
      fetcher,
    )).rejects.toThrow('The assistant stream ended before a result arrived.');
  });

  it('surfaces safe stream errors and cancels the reader', async () => {
    const cancel = vi.fn();
    const body = new ReadableStream<Uint8Array>({
      start(controller) {
        controller.enqueue(new TextEncoder().encode(
          'event: error\ndata: {"code":"no_matching_evidence",'
          + '"message":"No matching evidence.","request_id":"request-42"}\n\n',
        ));
      },
      cancel,
    });
    const fetcher = vi.fn<Fetcher>().mockResolvedValue(new Response(body, { status: 200 }));

    await expect(submitAssistantRequestStream(
      'app-session',
      { prompt: 'Summarize', note_ids: [] },
      'assistant-key',
      () => undefined,
      fetcher,
    )).rejects.toMatchObject({
      name: 'PublicApiError',
      code: 'no_matching_evidence',
      requestId: 'request-42',
    });
    expect(cancel).toHaveBeenCalled();
  });

  it('reads and updates the workspace default create instruction', async () => {
    const fetcher = vi.fn<Fetcher>()
      .mockResolvedValueOnce(new Response(JSON.stringify({ default_create_instruction: null }), { status: 200 }))
      .mockResolvedValueOnce(new Response(JSON.stringify({ default_create_instruction: 'Create meeting notes.' }), { status: 200 }));

    await expect(getWorkspaceAiSettings('app-session', fetcher)).resolves.toEqual({
      default_create_instruction: null,
    });
    await expect(updateWorkspaceAiSettings('app-session', {
      default_create_instruction: 'Create meeting notes.',
    }, fetcher)).resolves.toEqual({ default_create_instruction: 'Create meeting notes.' });

    expect(fetcher).toHaveBeenLastCalledWith(
      'http://localhost:8000/api/v1/workspace/ai-settings',
      expect.objectContaining({
        method: 'PUT',
        body: JSON.stringify({ default_create_instruction: 'Create meeting notes.' }),
      }),
    );
  });

  it('reads and updates personal model and OCR preferences', async () => {
    const response = {
      schema_version: 1,
      revision: 1,
      llm: { enabled_models: { groq: ['openai/gpt-oss-20b'] } },
      ocr: { tier: 'fast' },
      available_models: [],
    };
    const fetcher = vi.fn<Fetcher>()
      .mockResolvedValueOnce(new Response(JSON.stringify(response), { status: 200 }))
      .mockResolvedValueOnce(new Response(JSON.stringify(response), { status: 200 }));

    await expect(getUserAiPreferences('app-session', fetcher)).resolves.toEqual(response);
    await updateUserAiPreferences('app-session', {
      schema_version: 1,
      revision: 1,
      llm: { enabled_models: { groq: ['openai/gpt-oss-20b'] } },
      ocr: { tier: 'fast' },
    }, fetcher);
    expect(fetcher).toHaveBeenLastCalledWith(
      'http://localhost:8000/api/v1/assistant/user/ai-preferences',
      expect.objectContaining({ method: 'PUT' }),
    );
  });

  it('submits one update request for each selected note', async () => {
    const fetcher = vi.fn<Fetcher>().mockResolvedValue(
      new Response(JSON.stringify({ results: [] }), { status: 200 }),
    );

    await submitSelectedNoteUpdates(
      'app-session',
      {
        prompt: 'Add the new deadline.',
        note_ids: ['note-1', 'note-2'],
        source_note_ids: ['note-3'],
        attachment_ids: ['attachment-1'],
      },
      fetcher,
    );

    expect(fetcher).toHaveBeenCalledWith(
      'http://localhost:8000/api/v1/assistant/requests/updates',
      expect.objectContaining({
        method: 'POST',
        body: JSON.stringify({
          prompt: 'Add the new deadline.',
          note_ids: ['note-1', 'note-2'],
          source_note_ids: ['note-3'],
          attachment_ids: ['attachment-1'],
        }),
      }),
    );
  });

  it('sends reviewed and selected group approval decisions', async () => {
    const fetcher = vi.fn<Fetcher>().mockResolvedValue(
      new Response(JSON.stringify({ id: 'approval-1', status: 'executed' }), { status: 200 }),
    );

    await decideApprovalGroup('app-session', ['approval-1', 'approval-2'], ['approval-1'], fetcher);

    expect(fetcher).toHaveBeenCalledWith(
      'http://localhost:8000/api/v1/assistant/approvals/group-decision',
      expect.objectContaining({
        method: 'POST',
        body: JSON.stringify({
          reviewed_approval_ids: ['approval-1', 'approval-2'],
          selected_approval_ids: ['approval-1'],
          decision: 'approve_selected_reject_unselected',
        }),
      }),
    );
  });

  it('sends an empty selection for an explicit reject-all group decision', async () => {
    const fetcher = vi.fn<Fetcher>().mockResolvedValue(
      new Response(JSON.stringify([]), { status: 200 }),
    );

    await decideApprovalGroup('app-session', ['approval-1', 'approval-2'], [], fetcher);

    expect(fetcher).toHaveBeenCalledWith(
      'http://localhost:8000/api/v1/assistant/approvals/group-decision',
      expect.objectContaining({
        method: 'POST',
        body: JSON.stringify({
          reviewed_approval_ids: ['approval-1', 'approval-2'],
          selected_approval_ids: [],
          decision: 'approve_selected_reject_unselected',
        }),
      }),
    );
  });

  it('requests reconciliation before retrying an interrupted approval', async () => {
    const fetcher = vi.fn<Fetcher>().mockResolvedValue(
      new Response(JSON.stringify([]), { status: 200 }),
    );

    await retryInterruptedApproval('app-session', 'approval-1', fetcher);

    expect(fetcher).toHaveBeenCalledWith(
      'http://localhost:8000/api/v1/assistant/approvals/approval-1/retry',
      expect.objectContaining({ method: 'POST' }),
    );
  });

  it('loads conversations linked to a note for the note viewer', async () => {
    const fetcher = vi.fn<Fetcher>().mockResolvedValue(
      new Response(JSON.stringify([{ id: 'conversation-1', title: 'Launch', created_at: 'now', updated_at: 'now', messages: [] }]), { status: 200 }),
    );

    await expect(listNoteConversations('app-session', 'note-1', fetcher)).resolves.toHaveLength(1);
    expect(fetcher).toHaveBeenCalledWith(
      'http://localhost:8000/api/v1/notes/note-1/conversations',
      expect.objectContaining({ headers: expect.objectContaining({ Authorization: 'Bearer app-session' }) }),
    );
  });
});
