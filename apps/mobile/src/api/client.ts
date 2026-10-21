const DEFAULT_API_URL = 'http://localhost:8000';
const REQUEST_TIMEOUT_MS = 6000;

export type ApiHealth = {
  status: 'ok';
  service: string;
  environment: string;
};

export type Fetcher = (input: string, init?: RequestInit) => Promise<Response>;

export type SignInResult = {
  session_token: string;
  token_type: 'bearer';
  user: { id: string; email: string; display_name: string | null };
  workspace: { id: string; name: string; operating_mode: string };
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
  content: string | null;
};

export type Topic = { id: string; name: string; parent_topic_id: string | null };
export type Tag = { id: string; name: string };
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
export type Rule = {
  id: string;
  scope_type: 'global' | 'topic' | 'note';
  scope_id: string | null;
  operation: string;
  effect: 'instruction' | 'allow' | 'deny';
  instruction: string;
  priority: number;
  enabled: boolean;
  version: number;
};

export type UploadedFile = {
  drive_file_id: string;
  name: string;
  mime_type: string;
  parent_ids: string[];
  trashed: boolean;
  modified_at: string | null;
};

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
      throw new Error(`The API returned status ${response.status}.`);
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

export function createNote(
  sessionToken: string,
  payload: { name: string; content: string; parent_id?: string },
  fetcher: Fetcher = fetch,
): Promise<Note> {
  return requestJson<Note>(
    '/api/v1/notes',
    authorizedJson('POST', sessionToken, payload),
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

export function updateNote(
  sessionToken: string,
  noteId: string,
  payload: { name?: string; content?: string; parent_id?: string },
  fetcher: Fetcher = fetch,
): Promise<Note> {
  return requestJson<Note>(
    `/api/v1/notes/${noteId}`,
    authorizedJson('PATCH', sessionToken, payload),
    fetcher,
  );
}

export function setNoteTrashed(
  sessionToken: string,
  noteId: string,
  trashed: boolean,
  fetcher: Fetcher = fetch,
): Promise<Note> {
  return requestJson<Note>(
    trashed ? `/api/v1/notes/${noteId}` : `/api/v1/notes/${noteId}/restore`,
    authorizedJson(trashed ? 'DELETE' : 'POST', sessionToken),
    fetcher,
  );
}

export function synchronizeNotes(
  sessionToken: string,
  fetcher: Fetcher = fetch,
): Promise<{ notes_added: number; attachments_added: number; items_seen: number }> {
  return requestJson<{ notes_added: number; attachments_added: number; items_seen: number }>(
    '/api/v1/notes/sync/manual',
    authorizedJson('POST', sessionToken),
    fetcher,
  );
}

export function uploadFile(
  sessionToken: string,
  file: { name: string; mimeType: string; content: ArrayBuffer },
  fetcher: Fetcher = fetch,
): Promise<UploadedFile> {
  return requestJson<UploadedFile>(
    '/api/v1/notes/files/upload',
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

export function listTopics(sessionToken: string, fetcher: Fetcher = fetch): Promise<Topic[]> {
  return requestJson<Topic[]>(
    '/api/v1/topics',
    authorizedJson('GET', sessionToken),
    fetcher,
  );
}

export function createTopic(
  sessionToken: string,
  name: string,
  fetcher: Fetcher = fetch,
): Promise<Topic> {
  return requestJson<Topic>(
    '/api/v1/topics',
    authorizedJson('POST', sessionToken, { name }),
    fetcher,
  );
}

export function listFolders(
  sessionToken: string,
  fetcher: Fetcher = fetch,
): Promise<DriveFolder[]> {
  return requestJson<DriveFolder[]>(
    '/api/v1/folders',
    authorizedJson('GET', sessionToken),
    fetcher,
  );
}

export function createFolder(
  sessionToken: string,
  payload: { name: string; parent_id?: string },
  fetcher: Fetcher = fetch,
): Promise<DriveFolder> {
  return requestJson<DriveFolder>(
    '/api/v1/folders',
    authorizedJson('POST', sessionToken, payload),
    fetcher,
  );
}

export function updateFolder(
  sessionToken: string,
  folderId: string,
  payload: { name?: string; parent_id?: string; trashed?: boolean },
  fetcher: Fetcher = fetch,
): Promise<DriveFolder> {
  return requestJson<DriveFolder>(
    `/api/v1/folders/${folderId}`,
    authorizedJson('PATCH', sessionToken, payload),
    fetcher,
  );
}

export function listTags(sessionToken: string, fetcher: Fetcher = fetch): Promise<Tag[]> {
  return requestJson<Tag[]>(
    '/api/v1/tags',
    authorizedJson('GET', sessionToken),
    fetcher,
  );
}

export function createTag(
  sessionToken: string,
  name: string,
  fetcher: Fetcher = fetch,
): Promise<Tag> {
  return requestJson<Tag>(
    '/api/v1/tags',
    authorizedJson('POST', sessionToken, { name }),
    fetcher,
  );
}

export function assignNoteTopics(
  sessionToken: string,
  noteId: string,
  ids: string[],
  fetcher: Fetcher = fetch,
): Promise<void> {
  return requestEmpty(
    `/api/v1/notes/${noteId}/topics`,
    authorizedJson('PUT', sessionToken, { ids }),
    fetcher,
  );
}

export function assignNoteTags(
  sessionToken: string,
  noteId: string,
  ids: string[],
  fetcher: Fetcher = fetch,
): Promise<void> {
  return requestEmpty(
    `/api/v1/notes/${noteId}/tags`,
    authorizedJson('PUT', sessionToken, { ids }),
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

export function listRules(sessionToken: string, fetcher: Fetcher = fetch): Promise<Rule[]> {
  return requestJson<Rule[]>(
    '/api/v1/rules',
    authorizedJson('GET', sessionToken),
    fetcher,
  );
}

export function createGlobalRule(
  sessionToken: string,
  instruction: string,
  fetcher: Fetcher = fetch,
): Promise<Rule> {
  return requestJson<Rule>(
    '/api/v1/rules',
    authorizedJson('POST', sessionToken, {
      scope_type: 'global',
      scope_id: null,
      operation: '*',
      effect: 'instruction',
      instruction,
      priority: 0,
    }),
    fetcher,
  );
}

export function updateRule(
  sessionToken: string,
  ruleId: string,
  payload: { instruction?: string; priority?: number; enabled?: boolean },
  fetcher: Fetcher = fetch,
): Promise<Rule> {
  return requestJson<Rule>(
    `/api/v1/rules/${ruleId}`,
    authorizedJson('PATCH', sessionToken, payload),
    fetcher,
  );
}

export function deleteRule(
  sessionToken: string,
  ruleId: string,
  fetcher: Fetcher = fetch,
): Promise<void> {
  return requestEmpty(
    `/api/v1/rules/${ruleId}`,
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
    const payload = (await response.json().catch(() => null)) as { detail?: string } | null;
    throw new Error(payload?.detail ?? `The API returned status ${response.status}.`);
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
    const payload = (await response.json().catch(() => null)) as { detail?: string } | null;
    throw new Error(payload?.detail ?? `The API returned status ${response.status}.`);
  }
}
