import { PublicApiError } from '../notification-model';

const DEFAULT_API_URL = 'http://localhost:8000';
const REQUEST_TIMEOUT_MS = 6000;

export type ApiHealth = {
  status: 'ok';
  service: string;
  environment: string;
  mcp_url?: string | null;
};
export type DockerOperation = {
  id: string;
  service: string;
  action: 'build' | 'restart';
  status: 'queued' | 'running' | 'completed' | 'failed' | 'cancelled';
  message: string;
  created_at: string;
};
export type DockerOperationEvent = Pick<DockerOperation, 'status' | 'message'>;
export type AssistantProgressStage =
  | 'Finding relevant sources'
  | 'Generating answer'
  | 'Saving response'
  | 'Answer ready'
  | 'Preparing answer'
  | 'Checking selected documents'
  | 'Finding supporting content'
  | 'Drafting note'
  | 'Saving proposal'
  | 'Ready for review'
  | 'Finding matching notes'
  | 'Matching supporting content'
  | 'Drafting changes'
  | 'Saving proposals';
export type AssistantProgressEvent = {
  stage: AssistantProgressStage;
  completed?: number;
  total?: number;
};

export type GoogleOAuthPublicConfig = {
  client_id: string;
  redirect_uri: string;
};

export type Fetcher = (input: string, init?: RequestInit) => Promise<Response>;

export type SignInResult = {
  session_token: string;
  token_type: 'bearer';
  user: { id: string; email: string; display_name: string | null };
  workspace: { id: string; name: string };
};

export type DriveRootResult = {
  drive_file_id: string;
  name: string;
  status: 'created' | 'existing';
};

export type MeResult = Pick<SignInResult, 'user' | 'workspace'>;

export type Note = {
  id: string;
  drive_file_id: string;
  name: string;
  mime_type: string;
  parent_ids: string[];
  trashed: boolean;
  modified_at: string | null;
  revision_id: string | null;
  knowledge_scope: 'personal' | 'folder' | 'global';
  scope_folder_id: string | null;
  content: string | null;
  extraction_status: string | null;
  extraction_error_code: string | null;
};
export type NoteConversationMessage = {
  id: string;
  role: string;
  content: string;
  created_at: string;
};
export type NoteConversation = {
  id: string;
  title: string | null;
  created_at: string;
  updated_at: string;
  messages: NoteConversationMessage[];
};
export type Attachment = {
  id: string;
  drive_file_id: string;
  name: string;
  mime_type: string;
  trashed: boolean;
  modified_at: string | null;
  revision_id: string | null;
  knowledge_scope: 'personal' | 'folder' | 'global';
  scope_folder_id: string | null;
  extraction_status: string | null;
  extraction_error_code: string | null;
};
export type AttachmentViewer = Attachment & {
  content: string | null;
};

export type DriveFolder = {
  drive_file_id: string;
  name: string;
  mime_type: string;
  parent_ids: string[];
  trashed: boolean;
  modified_at: string | null;
};
export type NoteLink = {
  id: string;
  source_note_id: string;
  target_note_id: string;
  link_type: string;
  created_at: string;
};
export type WorkspaceAiSettings = { default_create_instruction: string | null };
export type OcrTier = 'fast' | 'cost_effective' | 'agentic' | 'agentic_plus';
export type AiAvailableModel = {
  provider: string;
  model: string;
  supports_vision: boolean;
  configured: boolean;
  enabled: boolean;
};
export type UserAiPreferences = {
  schema_version: number;
  revision: number;
  llm: { enabled_models: Record<string, string[]> };
  ocr: { tier: OcrTier };
  available_models: AiAvailableModel[];
};
export type UserAiPreferencesInput = Omit<UserAiPreferences, 'available_models'>;

export type UploadedFile = {
  drive_file_id: string;
  name: string;
  mime_type: string;
  parent_ids: string[];
  trashed: boolean;
  modified_at: string | null;
};

export type AssistantCitation = {
  source_ref: string;
  note_id: string | null;
  attachment_id: string | null;
  source_type: 'note' | 'attachment' | 'web';
  drive_file_id: string | null;
  name: string;
  revision_id: string | null;
  url: string | null;
  verification: 'verified' | 'unverified';
};

export type AssistantResult = {
  conversation_id: string;
  run_id: string;
  route: string;
  kind: 'answer' | 'proposal';
  answer: string | null;
  citations: AssistantCitation[];
  approval_id: string | null;
  proposal: Record<string, unknown> | null;
  response_mode: 'notes' | 'general' | 'combined';
};

export type AssistantBatchResult = {
  results: AssistantResult[];
};
export type UpdateCandidate = {
  chunk_id: string;
  note_id: string;
  name: string;
  section_path: string[];
  line_start: number | null;
  line_end: number | null;
  excerpt: string;
};

export type Approval = {
  id: string;
  status: string;
  operation: string;
  target_type: string;
  target_id: string;
  expected_drive_revision_id: string | null;
  proposal: Record<string, unknown>;
  edited_proposal?: Record<string, unknown> | null;
  edited_at?: string | null;
  created_at: string;
  decided_at: string | null;
  error_code: string | null;
  error_message: string | null;
  execution_id?: string | null;
};

export type ProviderCredentialStatus = { configured: boolean };
export type LlamaParseCredentialStatus = { configured: boolean };
export type OperationalEvent = {
  id: string;
  created_at: string;
  service: string;
  level: string;
  message: string;
  api_path: string;
  method: string;
  status_code: number;
  duration_ms: number;
  request_id: string;
  actor_email: string | null;
};
export type OperationalLogFilterOptions = {
  services: string[];
  api_paths: string[];
  actors: string[];
};
export type OperationalLogFilters = {
  service?: string;
  api_path?: string;
  level?: string;
  method?: string;
  status_min?: number;
  actor_email?: string;
  request_id?: string;
  search?: string;
  from_at?: string;
  limit?: number;
  offset?: number;
};
export type IngestionDocument = {
  job_id: string;
  attachment_id: string;
  drive_file_id: string;
  source_revision_id: string;
  source_key: string;
  mime_type: string;
  extractor_version: string;
  job_status: string;
  job_error_code: string | null;
  attempt_count: number;
  available_at: string;
  claimed_at: string | null;
  completed_at: string | null;
  created_at: string;
  updated_at: string;
  extraction_id: string | null;
  extraction_status: string | null;
  extraction_error_code: string | null;
  extracted_character_count: number | null;
  extraction_created_at: string | null;
  extraction_completed_at: string | null;
};
export type IngestionChunk = {
  id: string;
  ordinal: number;
  section_path: string[];
  page_start: number | null;
  page_end: number | null;
  line_start: number | null;
  line_end: number | null;
  character_start: number;
  character_end: number;
  character_count: number;
  text_preview: string;
  embedding: {
    status: string;
    error_code: string | null;
    model_name: string;
    model_revision: string;
    vector_dimensions: number | null;
  } | null;
};
export type IngestionDocumentDetail = IngestionDocument & {
  chunk_count: number;
  embedding_count: number;
  chunks: IngestionChunk[];
};
export type Pagination = { limit?: number; offset?: number };

function authorizedJson(method: string, sessionToken: string, body?: object): RequestInit {
  return {
    method,
    headers: {
      Authorization: `Bearer ${sessionToken}`,
      ...(body ? { 'Content-Type': 'application/json' } : {}),
    },
    ...(body ? { body: JSON.stringify(body) } : {}),
  };
}

export function getApiBaseUrl(): string {
  return (process.env.EXPO_PUBLIC_API_URL ?? DEFAULT_API_URL).replace(/\/$/, '');
}

export async function getApiHealth(fetcher: Fetcher = fetch): Promise<ApiHealth> {
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), REQUEST_TIMEOUT_MS);

  try {
    const response = await fetcher(`${getApiBaseUrl()}/api/v1/health`, {
      headers: { Accept: 'application/json' },
      signal: controller.signal,
    });

    if (!response.ok) {
      throw await publicApiError(response);
    }

    return (await response.json()) as ApiHealth;
  } catch (error) {
    if (error instanceof Error && error.name === 'AbortError') {
      throw new Error('The API check timed out. Confirm the server address and try again.');
    }
    throw error;
  } finally {
    clearTimeout(timeout);
  }
}

export function getGoogleOAuthPublicConfig(
  platform: 'ios' | 'android' | 'web',
  fetcher: Fetcher = fetch,
): Promise<GoogleOAuthPublicConfig> {
  return requestJson<GoogleOAuthPublicConfig>(
    `/api/v1/auth/google/config?platform=${encodeURIComponent(platform)}`,
    { headers: { Accept: 'application/json' } },
    fetcher,
  );
}

export async function exchangeGoogleCode(
  payload: {
    authorization_code: string;
    code_verifier: string;
    redirect_uri: string;
    client_id: string;
  },
  fetcher: Fetcher = fetch,
): Promise<SignInResult> {
  return requestJson<SignInResult>(
    '/api/v1/auth/google/exchange',
    {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    },
    fetcher,
  );
}

export async function provisionDriveRoot(
  sessionToken: string,
  fetcher: Fetcher = fetch,
): Promise<DriveRootResult> {
  return requestJson<DriveRootResult>(
    '/api/v1/drive/root',
    {
      method: 'POST',
      headers: { Authorization: `Bearer ${sessionToken}` },
    },
    fetcher,
  );
}

export async function getCurrentSession(
  sessionToken: string,
  fetcher: Fetcher = fetch,
): Promise<MeResult> {
  return requestJson<MeResult>(
    '/api/v1/auth/me',
    { headers: { Authorization: `Bearer ${sessionToken}` } },
    fetcher,
  );
}

export function listNotes(
  sessionToken: string,
  includeTrashed = false,
  fetcher: Fetcher = fetch,
): Promise<Note[]> {
  return requestJson<Note[]>(
    `/api/v1/notes?include_trashed=${includeTrashed}`,
    authorizedJson('GET', sessionToken),
    fetcher,
  );
}

export function getNote(
  sessionToken: string,
  noteId: string,
  fetcher: Fetcher = fetch,
): Promise<Note> {
  return requestJson<Note>(
    `/api/v1/notes/${noteId}`,
    authorizedJson('GET', sessionToken),
    fetcher,
  );
}

export function listAttachments(
  sessionToken: string,
  includeTrashed = false,
  fetcher: Fetcher = fetch,
): Promise<Attachment[]> {
  return requestJson<Attachment[]>(
    `/api/v1/notes/attachments?include_trashed=${includeTrashed}`,
    authorizedJson('GET', sessionToken),
    fetcher,
  );
}

export function getAttachmentViewer(
  sessionToken: string,
  attachmentId: string,
  fetcher: Fetcher = fetch,
): Promise<AttachmentViewer> {
  return requestJson<AttachmentViewer>(
    `/api/v1/notes/attachments/${attachmentId}`,
    authorizedJson('GET', sessionToken),
    fetcher,
  );
}

export function listOperationalEvents(
  sessionToken: string,
  filters: OperationalLogFilters = {},
  fetcher: Fetcher = fetch,
): Promise<OperationalEvent[]> {
  const query = new URLSearchParams();
  for (const [key, value] of Object.entries(filters)) {
    if (value !== undefined && value !== '') query.set(key, String(value));
  }
  const suffix = query.size ? `?${query.toString()}` : '';
  return requestJson<OperationalEvent[]>(
    `/api/v1/internal/logs${suffix}`,
    authorizedJson('GET', sessionToken),
    fetcher,
  );
}

export function getOperationalLogFilterOptions(
  sessionToken: string,
  fetcher: Fetcher = fetch,
): Promise<OperationalLogFilterOptions> {
  return requestJson<OperationalLogFilterOptions>(
    '/api/v1/internal/logs/filters',
    authorizedJson('GET', sessionToken),
    fetcher,
  );
}

export function listIngestionDocuments(
  sessionToken: string,
  pagination: Pagination = {},
  fetcher: Fetcher = fetch,
): Promise<IngestionDocument[]> {
  const query = new URLSearchParams();
  if (pagination.limit !== undefined) query.set('limit', String(pagination.limit));
  if (pagination.offset !== undefined) query.set('offset', String(pagination.offset));
  const suffix = query.size ? `?${query.toString()}` : '';
  return requestJson<IngestionDocument[]>(
    `/api/v1/internal/ingestion/documents${suffix}`,
    authorizedJson('GET', sessionToken),
    fetcher,
  );
}

export function getIngestionDocument(
  sessionToken: string,
  jobId: string,
  pagination: Pagination = {},
  fetcher: Fetcher = fetch,
): Promise<IngestionDocumentDetail> {
  const query = new URLSearchParams();
  if (pagination.limit !== undefined) query.set('chunk_limit', String(pagination.limit));
  if (pagination.offset !== undefined) query.set('chunk_offset', String(pagination.offset));
  const suffix = query.size ? `?${query.toString()}` : '';
  return requestJson<IngestionDocumentDetail>(
    `/api/v1/internal/ingestion/jobs/${encodeURIComponent(jobId)}${suffix}`,
    authorizedJson('GET', sessionToken),
    fetcher,
  );
}

export function listDockerServices(
  sessionToken: string,
  pagination: Pagination = {},
  fetcher: Fetcher = fetch,
): Promise<string[]> {
  const query = new URLSearchParams();
  if (pagination.limit !== undefined) query.set('limit', String(pagination.limit));
  if (pagination.offset !== undefined) query.set('offset', String(pagination.offset));
  const suffix = query.size ? `?${query.toString()}` : '';
  return requestJson<string[]>(
    `/api/v1/internal/docker/services${suffix}`,
    authorizedJson('GET', sessionToken),
    fetcher,
  );
}

export function runDockerOperation(
  sessionToken: string,
  payload: { service: string; action: 'build' | 'restart' },
  fetcher: Fetcher = fetch,
): Promise<DockerOperation> {
  return requestJson<DockerOperation>(
    '/api/v1/internal/docker/operations',
    authorizedJson('POST', sessionToken, payload),
    fetcher,
  );
}

/** Subscribe with the bearer header; no token is placed in the event-stream URL. */
export function watchDockerOperation(
  sessionToken: string,
  operationId: string,
  onEvent: (event: DockerOperationEvent) => void,
  onError: (error: Error) => void,
): () => void {
  const controller = new AbortController();
  void (async () => {
    try {
      const response = await fetch(`${getApiBaseUrl()}/api/v1/internal/docker/operations/${encodeURIComponent(operationId)}/events`, {
        headers: { Accept: 'text/event-stream', Authorization: `Bearer ${sessionToken}` },
        signal: controller.signal,
      });
      if (!response.ok) throw await publicApiError(response);
      const reader = response.body?.getReader();
      if (!reader) throw new Error('Live operation updates are unavailable on this device.');
      const decoder = new TextDecoder();
      let buffer = '';
      while (!controller.signal.aborted) {
        const next = await reader.read();
        if (next.done) break;
        buffer += decoder.decode(next.value, { stream: true });
        const frames = buffer.split('\n\n');
        buffer = frames.pop() ?? '';
        for (const frame of frames) {
          const data = frame.split('\n').find((line) => line.startsWith('data: '))?.slice(6);
          if (!data) continue;
          const event = JSON.parse(data) as DockerOperationEvent;
          onEvent(event);
        }
      }
    } catch (reason) {
      if (!controller.signal.aborted) onError(reason instanceof Error ? reason : new Error('Live operation updates ended.'));
    }
  })();
  return () => controller.abort();
}

export function createNote(
  sessionToken: string,
  payload: {
    name: string;
    content: string;
    knowledge_scope?: 'personal' | 'global';
  },
  fetcher: Fetcher = fetch,
): Promise<Note> {
  return requestJson<Note>(
    '/api/v1/notes',
    authorizedJson('POST', sessionToken, payload),
    fetcher,
  );
}

export type FileExtractPreview = {
  name: string;
  mime_type: string;
  content: string;
};

export function extractFilePreview(
  sessionToken: string,
  file: { name: string; mimeType: string; content: ArrayBuffer },
  fetcher: Fetcher = fetch,
): Promise<FileExtractPreview> {
  return requestJson<FileExtractPreview>(
    '/api/v1/notes/files/extract-preview',
    {
      method: 'POST',
      headers: {
        Authorization: `Bearer ${sessionToken}`,
        'Content-Type': file.mimeType,
        'X-File-Name': file.name,
      },
      body: file.content,
    },
    fetcher,
  );
}

export function updateNote(
  sessionToken: string,
  noteId: string,
  payload: { name?: string; content?: string },
  fetcher: Fetcher = fetch,
): Promise<Note> {
  return requestJson<Note>(
    `/api/v1/notes/${noteId}`,
    authorizedJson('PATCH', sessionToken, payload),
    fetcher,
  );
}

export function reindexNote(
  sessionToken: string,
  noteId: string,
  fetcher: Fetcher = fetch,
): Promise<Note> {
  return requestJson<Note>(
    `/api/v1/notes/${noteId}/reindex`,
    authorizedJson('POST', sessionToken),
    fetcher,
  );
}

export function listNoteConversations(
  sessionToken: string,
  noteId: string,
  fetcher: Fetcher = fetch,
): Promise<NoteConversation[]> {
  return requestJson<NoteConversation[]>(
    `/api/v1/notes/${noteId}/conversations`,
    authorizedJson('GET', sessionToken),
    fetcher,
  );
}

export function reindexAttachment(
  sessionToken: string,
  attachmentId: string,
  fetcher: Fetcher = fetch,
): Promise<Attachment> {
  return requestJson<Attachment>(
    `/api/v1/notes/attachments/${attachmentId}/reindex`,
    authorizedJson('POST', sessionToken),
    fetcher,
  );
}

export function setNoteTrashed(
  sessionToken: string,
  noteId: string,
  fetcher: Fetcher = fetch,
): Promise<Note> {
  return requestJson<Note>(
    `/api/v1/notes/${noteId}`,
    authorizedJson('DELETE', sessionToken),
    fetcher,
  );
}

export function synchronizeNotes(
  sessionToken: string,
  fetcher: Fetcher = fetch,
): Promise<{
  notes_added: number;
  attachments_added: number;
  notes_updated: number;
  attachments_updated: number;
  items_seen: number;
}> {
  return requestJson<{
    notes_added: number;
    attachments_added: number;
    notes_updated: number;
    attachments_updated: number;
    items_seen: number;
  }>(
    '/api/v1/notes/sync/manual',
    authorizedJson('POST', sessionToken),
    fetcher,
  );
}

export function uploadFile(
  sessionToken: string,
  file: {
    name: string;
    mimeType: string;
    content: ArrayBuffer;
    knowledgeScope?: 'personal' | 'global';
  },
  fetcher: Fetcher = fetch,
): Promise<UploadedFile> {
  const parameters = new URLSearchParams();
  if (file.knowledgeScope) parameters.set('knowledge_scope', file.knowledgeScope);
  const query = parameters.size ? `?${parameters.toString()}` : '';
  return requestJson<UploadedFile>(
    `/api/v1/notes/files/upload${query}`,
    {
      method: 'POST',
      headers: {
        Authorization: `Bearer ${sessionToken}`,
        'Content-Type': file.mimeType,
        'X-File-Name': file.name,
      },
      body: file.content,
    },
    fetcher,
  );
}

export function importDriveFile(
  sessionToken: string,
  file: {
    driveFileId: string;
    knowledgeScope?: 'personal' | 'global';
  },
  fetcher: Fetcher = fetch,
): Promise<Attachment> {
  return requestJson<Attachment>(
    '/api/v1/notes/files/import',
    authorizedJson('POST', sessionToken, {
      drive_file_id: file.driveFileId,
      knowledge_scope: file.knowledgeScope,
    }),
    fetcher,
  );
}

export function listNoteLinks(
  sessionToken: string,
  noteId: string,
  fetcher: Fetcher = fetch,
): Promise<NoteLink[]> {
  return requestJson<NoteLink[]>(
    `/api/v1/notes/${noteId}/links`,
    authorizedJson('GET', sessionToken),
    fetcher,
  );
}

export function createNoteLink(
  sessionToken: string,
  noteId: string,
  targetNoteId: string,
  linkType = 'related',
  fetcher: Fetcher = fetch,
): Promise<NoteLink> {
  return requestJson<NoteLink>(
    `/api/v1/notes/${noteId}/links`,
    authorizedJson('POST', sessionToken, {
      target_note_id: targetNoteId,
      link_type: linkType,
    }),
    fetcher,
  );
}

export function deleteNoteLink(
  sessionToken: string,
  linkId: string,
  fetcher: Fetcher = fetch,
): Promise<void> {
  return requestEmpty(
    `/api/v1/links/${linkId}`,
    authorizedJson('DELETE', sessionToken),
    fetcher,
  );
}

export function getWorkspaceAiSettings(
  sessionToken: string,
  fetcher: Fetcher = fetch,
): Promise<WorkspaceAiSettings> {
  return requestJson<WorkspaceAiSettings>(
    '/api/v1/workspace/ai-settings',
    authorizedJson('GET', sessionToken),
    fetcher,
  );
}

export function updateWorkspaceAiSettings(
  sessionToken: string,
  payload: WorkspaceAiSettings,
  fetcher: Fetcher = fetch,
): Promise<WorkspaceAiSettings> {
  return requestJson<WorkspaceAiSettings>(
    '/api/v1/workspace/ai-settings',
    authorizedJson('PUT', sessionToken, payload),
    fetcher,
  );
}

export function getUserAiPreferences(
  sessionToken: string,
  fetcher: Fetcher = fetch,
): Promise<UserAiPreferences> {
  return requestJson<UserAiPreferences>(
    '/api/v1/assistant/user/ai-preferences',
    authorizedJson('GET', sessionToken),
    fetcher,
  );
}

export function updateUserAiPreferences(
  sessionToken: string,
  payload: UserAiPreferencesInput,
  fetcher: Fetcher = fetch,
): Promise<UserAiPreferences> {
  return requestJson<UserAiPreferences>(
    '/api/v1/assistant/user/ai-preferences',
    authorizedJson('PUT', sessionToken, payload),
    fetcher,
  );
}

export function submitAssistantRequest(
  sessionToken: string,
  payload: {
    prompt: string;
    add_to_note_answer?: string;
    note_ids?: string[];
    source_note_ids?: string[];
    attachment_ids?: string[];
    selected_chunk_ids?: string[];
    knowledge_scope?: 'personal' | 'global';
    grounding_scope?: 'selected' | 'workspace';
    route?: string;
    response_mode?: 'notes' | 'general' | 'combined';
    conversation_id?: string;
    draft_approval_id?: string;
  },
  idempotencyKey: string,
  fetcher: Fetcher = fetch,
): Promise<AssistantResult> {
  const init = authorizedJson('POST', sessionToken, payload);
  return requestJson<AssistantResult>(
    '/api/v1/assistant/requests',
    { ...init, headers: { ...init.headers, 'Idempotency-Key': idempotencyKey } },
    fetcher,
  );
}

type AssistantRequestPayload = {
  prompt: string;
  add_to_note_answer?: string;
  note_ids?: string[];
  source_note_ids?: string[];
  attachment_ids?: string[];
  selected_chunk_ids?: string[];
  knowledge_scope?: 'personal' | 'global';
  grounding_scope?: 'selected' | 'workspace';
  route?: string;
  response_mode?: 'notes' | 'general' | 'combined';
  conversation_id?: string;
  draft_approval_id?: string;
};

export function submitAssistantRequestStream(
  sessionToken: string,
  payload: AssistantRequestPayload,
  idempotencyKey: string,
  onProgress: (event: AssistantProgressEvent) => void,
  fetcher: Fetcher = fetch,
): Promise<AssistantResult> {
  const init = authorizedJson('POST', sessionToken, payload);
  return requestAssistantEventStream<AssistantResult>(
    '/api/v1/assistant/requests/stream',
    { ...init, headers: { ...init.headers, 'Idempotency-Key': idempotencyKey } },
    onProgress,
    fetcher,
  );
}

export function submitSelectedNoteUpdates(
  sessionToken: string,
  payload: {
    prompt: string;
    note_ids: string[];
    source_note_ids?: string[];
    attachment_ids?: string[];
    selected_chunk_ids?: string[];
  },
  fetcher: Fetcher = fetch,
): Promise<AssistantBatchResult> {
  return requestJson<AssistantBatchResult>(
    '/api/v1/assistant/requests/updates',
    authorizedJson('POST', sessionToken, payload),
    fetcher,
  );
}

export function submitSelectedNoteUpdatesStream(
  sessionToken: string,
  payload: {
    prompt: string;
    note_ids: string[];
    source_note_ids?: string[];
    attachment_ids?: string[];
    selected_chunk_ids?: string[];
  },
  onProgress: (event: AssistantProgressEvent) => void,
  fetcher: Fetcher = fetch,
): Promise<AssistantBatchResult> {
  return requestAssistantEventStream<AssistantBatchResult>(
    '/api/v1/assistant/requests/updates/stream',
    authorizedJson('POST', sessionToken, payload),
    onProgress,
    fetcher,
  );
}

const assistantProgressStages = new Set<AssistantProgressStage>([
  'Finding relevant sources',
  'Generating answer',
  'Saving response',
  'Answer ready',
  'Preparing answer',
  'Checking selected documents',
  'Finding supporting content',
  'Drafting note',
  'Saving proposal',
  'Ready for review',
  'Finding matching notes',
  'Matching supporting content',
  'Drafting changes',
  'Saving proposals',
]);

async function requestAssistantEventStream<T>(
  path: string,
  init: RequestInit,
  onProgress: (event: AssistantProgressEvent) => void,
  fetcher: Fetcher,
): Promise<T> {
  const response = await fetcher(`${getApiBaseUrl()}${path}`, {
    ...init,
    headers: { Accept: 'text/event-stream', ...init.headers },
  });
  if (!response.ok) throw await publicApiError(response);
  const reader = response.body?.getReader();
  if (!reader) throw new Error('Live assistant updates are unavailable on this device.');
  const decoder = new TextDecoder();
  let buffer = '';
  let result: T | undefined;
  const consume = (frame: string) => {
    let eventName = 'message';
    const data: string[] = [];
    for (const line of frame.split(/\r?\n/)) {
      if (line.startsWith('event:')) eventName = line.slice(6).trim();
      else if (line.startsWith('data:')) data.push(line.slice(5).trimStart());
    }
    if (!data.length) return;
    const value = JSON.parse(data.join('\n')) as unknown;
    if (eventName === 'progress' && value && typeof value === 'object') {
      const candidate = value as { stage?: unknown; completed?: unknown; total?: unknown };
      if (
        typeof candidate.stage === 'string'
        && assistantProgressStages.has(candidate.stage as AssistantProgressStage)
      ) {
        const event: AssistantProgressEvent = { stage: candidate.stage as AssistantProgressStage };
        if (Number.isInteger(candidate.completed) && Number.isInteger(candidate.total)) {
          event.completed = candidate.completed as number;
          event.total = candidate.total as number;
        }
        onProgress(event);
      }
    } else if (eventName === 'result') {
      result = value as T;
    } else if (eventName === 'error') {
      const candidate = value && typeof value === 'object'
        ? value as { code?: unknown; message?: unknown; request_id?: unknown }
        : {};
      const message = typeof candidate.message === 'string'
        ? candidate.message
        : 'The assistant request could not be completed.';
      throw new PublicApiError(
        message,
        typeof candidate.code === 'string' ? candidate.code : undefined,
        typeof candidate.request_id === 'string' ? candidate.request_id : undefined,
      );
    }
  };
  try {
    while (true) {
      const next = await reader.read();
      buffer += decoder.decode(next.value, { stream: !next.done });
      const frames = buffer.split(/\r?\n\r?\n/);
      buffer = frames.pop() ?? '';
      for (const frame of frames) consume(frame);
      if (next.done) break;
    }
    if (buffer.trim()) consume(buffer);
    if (result === undefined) {
      throw new Error('The assistant stream ended before a result arrived.');
    }
    return result;
  } finally {
    await reader.cancel().catch(() => undefined);
  }
}

export function retrieveUpdateCandidates(
  sessionToken: string,
  prompt: string,
  fetcher: Fetcher = fetch,
): Promise<UpdateCandidate[]> {
  return requestJson<UpdateCandidate[]>(
    '/api/v1/assistant/requests/update-candidates',
    authorizedJson('POST', sessionToken, { prompt }),
    fetcher,
  );
}

// Retained while the attachment suggestion endpoint is rolled into update candidates.
export function suggestAttachmentNoteUpdate(
  sessionToken: string,
  attachmentId: string,
  includeGlobal: boolean,
  fetcher: Fetcher = fetch,
): Promise<{ match_found: boolean; results: unknown[] }> {
  return requestJson(
    `/api/v1/assistant/attachments/${attachmentId}/suggest-note-update?include_global=${includeGlobal}`,
    authorizedJson('POST', sessionToken),
    fetcher,
  );
}

export function listApprovals(
  sessionToken: string,
  fetcher: Fetcher = fetch,
): Promise<Approval[]> {
  return requestJson<Approval[]>(
    '/api/v1/assistant/approvals',
    authorizedJson('GET', sessionToken),
    fetcher,
  );
}

export function decideApprovalGroup(
  sessionToken: string,
  reviewedApprovalIds: string[],
  selectedApprovalIds: string[],
  fetcher: Fetcher = fetch,
): Promise<Approval[]> {
  return requestJson<Approval[]>(
    '/api/v1/assistant/approvals/group-decision',
    authorizedJson('POST', sessionToken, {
      reviewed_approval_ids: reviewedApprovalIds,
      selected_approval_ids: selectedApprovalIds,
      decision: 'approve_selected_reject_unselected',
    }),
    fetcher,
  );
}

/** @deprecated Use decideApprovalGroup with the complete reviewed group. */
export function decideApproval(
  sessionToken: string,
  approvalId: string,
  approve: boolean,
  fetcher: Fetcher = fetch,
): Promise<Approval[]> {
  if (!approve) {
    return Promise.reject(new Error('Individual rejection is no longer supported; review the proposal group.'));
  }
  return decideApprovalGroup(sessionToken, [approvalId], [approvalId], fetcher);
}

/** @deprecated Use decideApprovalGroup. */
export function decideNoteApprovals(
  sessionToken: string,
  approvalIds: string[],
  approve: boolean,
  fetcher: Fetcher = fetch,
): Promise<Approval[]> {
  if (!approve) {
    return Promise.reject(new Error('Individual rejection is no longer supported; review the proposal group.'));
  }
  return decideApprovalGroup(sessionToken, approvalIds, approvalIds, fetcher);
}

export function editApprovalProposal(
  sessionToken: string,
  approvalId: string,
  values: { content?: string; name?: string; section?: string },
  fetcher: Fetcher = fetch,
): Promise<Approval> {
  return requestJson<Approval>(
    `/api/v1/assistant/approvals/${approvalId}/proposal`,
    authorizedJson('PATCH', sessionToken, values),
    fetcher,
  );
}

export function dismissInterruptedApproval(
  sessionToken: string,
  approvalId: string,
  fetcher: Fetcher = fetch,
): Promise<Approval> {
  return requestJson<Approval>(
    `/api/v1/assistant/approvals/${approvalId}/dismiss-interrupted`,
    authorizedJson('POST', sessionToken),
    fetcher,
  );
}

export function retryInterruptedApproval(
  sessionToken: string,
  approvalId: string,
  fetcher: Fetcher = fetch,
): Promise<Approval[]> {
  return requestJson<Approval[]>(
    `/api/v1/assistant/approvals/${approvalId}/retry`,
    authorizedJson('POST', sessionToken),
    fetcher,
  );
}

export function getProviderCredentialStatus(
  sessionToken: string,
  provider: 'groq' | 'gemini' | 'nvidia_nim' | 'openrouter',
  fetcher: Fetcher = fetch,
): Promise<ProviderCredentialStatus> {
  return requestJson<ProviderCredentialStatus>(
    `/api/v1/assistant/credentials/${provider}`,
    authorizedJson('GET', sessionToken),
    fetcher,
  );
}

export function saveProviderCredential(
  sessionToken: string,
  provider: 'groq' | 'gemini' | 'nvidia_nim' | 'openrouter',
  apiKey: string,
  fetcher: Fetcher = fetch,
): Promise<void> {
  return requestEmpty(
    `/api/v1/assistant/credentials/${provider}`,
    authorizedJson('PUT', sessionToken, { api_key: apiKey }),
    fetcher,
  );
}

export function deleteProviderCredential(
  sessionToken: string,
  provider: 'groq' | 'gemini' | 'nvidia_nim' | 'openrouter',
  fetcher: Fetcher = fetch,
): Promise<void> {
  return requestEmpty(
    `/api/v1/assistant/credentials/${provider}`,
    authorizedJson('DELETE', sessionToken),
    fetcher,
  );
}

export function getLlamaParseCredentialStatus(
  sessionToken: string,
  fetcher: Fetcher = fetch,
): Promise<LlamaParseCredentialStatus> {
  return requestJson<LlamaParseCredentialStatus>(
    '/api/v1/assistant/credentials/llamaparse',
    authorizedJson('GET', sessionToken),
    fetcher,
  );
}

export function saveLlamaParseCredential(
  sessionToken: string,
  apiKey: string,
  fetcher: Fetcher = fetch,
): Promise<void> {
  return requestEmpty(
    '/api/v1/assistant/credentials/llamaparse',
    authorizedJson('PUT', sessionToken, { api_key: apiKey }),
    fetcher,
  );
}

export function deleteLlamaParseCredential(
  sessionToken: string,
  fetcher: Fetcher = fetch,
): Promise<void> {
  return requestEmpty(
    '/api/v1/assistant/credentials/llamaparse',
    authorizedJson('DELETE', sessionToken),
    fetcher,
  );
}

async function requestJson<T>(
  path: string,
  init: RequestInit,
  fetcher: Fetcher,
): Promise<T> {
  const response = await fetcher(`${getApiBaseUrl()}${path}`, {
    ...init,
    headers: { Accept: 'application/json', ...init.headers },
  });
  if (!response.ok) {
    throw await publicApiError(response);
  }
  return (await response.json()) as T;
}

async function requestEmpty(
  path: string,
  init: RequestInit,
  fetcher: Fetcher,
): Promise<void> {
  const response = await fetcher(`${getApiBaseUrl()}${path}`, {
    ...init,
    headers: { Accept: 'application/json', ...init.headers },
  });
  if (!response.ok) {
    throw await publicApiError(response);
  }
}

async function publicApiError(response: Response): Promise<PublicApiError> {
  const payload = (await response.json().catch(() => null)) as { code?: unknown; message?: unknown; request_id?: unknown } | null;
  return new PublicApiError(
    typeof payload?.message === 'string' ? payload.message : 'Something went wrong. Please try again shortly.',
    typeof payload?.code === 'string' ? payload.code : undefined,
    typeof payload?.request_id === 'string' ? payload.request_id : undefined,
    response.status,
  );
}
