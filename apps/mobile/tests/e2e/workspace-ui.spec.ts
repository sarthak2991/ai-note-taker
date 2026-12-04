import { expect, test, type Page, type Route } from '@playwright/test';

const sessionToken = 'playwright-session-token';
const user = {
  id: 'user-1',
  email: 'playwright@example.test',
  display_name: 'Playwright User',
};
const workspace = { id: 'workspace-1', name: 'Playwright Workspace' };
const notes = [
  {
    id: 'note-1',
    drive_file_id: 'drive-note-1',
    name: 'Project plan',
    mime_type: 'text/markdown',
    parent_ids: [],
    trashed: false,
    modified_at: '2026-01-01T00:00:00Z',
    revision_id: 'revision-1',
    knowledge_scope: 'personal',
    scope_folder_id: null,
    content: '# Project plan',
    extraction_status: 'indexed',
    extraction_error_code: null,
  },
];
const attachments = [
  {
    id: 'attachment-1',
    drive_file_id: 'drive-attachment-1',
    name: 'Research brief.pdf',
    mime_type: 'application/pdf',
    trashed: false,
    modified_at: '2026-01-01T00:00:00Z',
    revision_id: 'revision-2',
    knowledge_scope: 'personal',
    scope_folder_id: null,
    extraction_status: 'indexed',
    extraction_error_code: null,
  },
];
const revisions = [
  {
    id: 'revision-history-1',
    modified_at: '2026-01-02T00:00:00Z',
    expected_revision_id: 'revision-1',
  },
];
const pendingApproval = {
  id: 'approval-1',
  status: 'pending',
  operation: 'update_note',
  target_type: 'note',
  target_id: 'note-1',
  expected_drive_revision_id: 'revision-1',
  proposal: {
    before: { name: 'Project plan', content: 'Current project plan' },
    patches: [{ operation: 'replace', section: 'Summary', content: 'Updated project plan' }],
    preview: 'Update the project summary.',
  },
  edited_proposal: null,
  edited_at: null,
  created_at: '2026-01-02T00:00:00Z',
  decided_at: null,
  error_code: null,
  error_message: null,
};

test.describe('workspace UI contract', () => {
  test.beforeEach(async ({ page }) => {
    await installApiFixture(page);
    await page.addInitScript((token) => {
      window.sessionStorage.setItem('ai-notes-session-token', token);
    }, sessionToken);
    await page.goto('/');
    await expect(page.getByText('Notes workspace')).toBeVisible();
  });

  test('opens the choose-note panel with notes and Select controls only', async ({ page }) => {
    await page.getByRole('button', { name: 'Add attachment' }).click();
    await page.getByRole('button', { name: 'Choose note' }).click();

    const panel = page.getByText('Choose a note to open it in the editor and use it as the assistant’s selected note.').locator('..');
    await expect(page.getByText('Notes', { exact: true })).toBeVisible();
    await expect(page.getByText('Project plan', { exact: true })).toBeVisible();
    await expect(panel.getByRole('button', { name: /Select/ })).toBeVisible();
    await expect(panel.getByRole('button', { name: /Re-index/ })).toHaveCount(0);
    await expect(page.getByRole('button', { name: 'Project plan' })).toHaveCount(0);
  });

  test('selects a note through Select without tapping the note row', async ({ page }) => {
    await page.getByRole('button', { name: 'Add attachment' }).click();
    await page.getByRole('button', { name: 'Choose note' }).click();

    await page.getByRole('button', { name: 'Select Project plan' }).click();
    await expect(page.getByText('Grounding requests in Project plan.')).toBeVisible();
    await expect(page.getByText('Notes', { exact: true })).toHaveCount(0);
  });

  test('keeps notes in the Show notes panel non-clickable', async ({ page }) => {
    await page.getByRole('button', { name: 'Show notes' }).click();

    await expect(page.getByRole('button', { name: 'Project plan' })).toHaveCount(0);
    await page.getByText('Project plan', { exact: true }).click();
    await expect(page.getByRole('textbox', { name: 'Note name' })).toHaveCount(0);
    await expect(page.getByText('Notes', { exact: true })).toBeVisible();
    await page.getByRole('button', { name: 'Open Project plan' }).click();
    await expect(page.getByRole('textbox', { name: 'Note name' })).toHaveValue('Project plan');
  });

  test('opens the indexed-document panel with Select controls only', async ({ page }) => {
    await page.getByRole('button', { name: 'Add attachment' }).click();
    await page.getByRole('button', { name: 'Attach indexed document' }).click();

    await expect(page.getByText('Documents', { exact: true })).toBeVisible();
    await expect(page.getByText('Research brief.pdf', { exact: true })).toBeVisible();
    await expect(page.getByRole('button', { name: 'Select Research brief.pdf' })).toBeVisible();
    await expect(page.getByRole('button', { name: /Re-index/ })).toHaveCount(0);
  });

  test('closes attachment, notes, and documents panels from an outside click', async ({ page }) => {
    await page.getByRole('button', { name: 'Add attachment' }).click();
    await expect(page.getByText('Add to assistant', { exact: true })).toBeVisible();
    await page.mouse.click(4, 4);
    await expect(page.getByText('Add to assistant', { exact: true })).toHaveCount(0);

    await page.getByRole('button', { name: 'Show notes' }).click();
    await expect(page.getByText('Notes', { exact: true })).toBeVisible();
    await page.mouse.click(4, 4);
    await expect(page.getByText('Notes', { exact: true })).toHaveCount(0);

    await page.getByRole('button', { name: 'Show documents' }).click();
    await expect(page.getByText('Documents', { exact: true })).toBeVisible();
    await page.mouse.click(4, 4);
    await expect(page.getByText('Documents', { exact: true })).toHaveCount(0);
  });

  test('closes the notification panel from an outside click', async ({ page }) => {
    await page.getByRole('button', { name: 'Sync Drive' }).click();
    await expect(page.getByText('Drive synced', { exact: true })).toBeVisible();

    await page.getByRole('button', { name: /Notifications/ }).click();
    const notificationPanel = page.getByRole('dialog');
    await expect(notificationPanel).toBeVisible();
    await expect(notificationPanel.getByText('Drive synced', { exact: true })).toBeVisible();

    await page.mouse.click(4, 4);
    await expect(notificationPanel).toHaveCount(0);
  });

  test('clears the assistant request after submitting with Enter', async ({ page }) => {
    await page.route('**/api/v1/assistant/requests', async (route) => {
      await json(route, {
        kind: 'answer',
        answer: 'The request was answered.',
        citations: [],
      });
    });

    const input = page.getByRole('textbox', { name: 'Assistant request' });
    await input.fill('What is in the project plan?');
    await input.press('Enter');

    await expect(page.getByText('Assistant response ready')).toBeVisible();
    await expect(input).toHaveValue('');
  });

  test('keeps attachment chips aligned with the assistant input text', async ({ page }) => {
    await page.getByRole('button', { name: 'Add attachment' }).click();
    await page.getByRole('button', { name: 'Attach indexed document' }).click();
    await page.getByRole('button', { name: 'Select Research brief.pdf' }).click();
    await page.getByRole('button', { name: 'Add attachment' }).click();

    const chips = page.getByLabel('Attached documents');
    const input = page.getByLabel('Assistant request');
    const chipBox = await chips.boundingBox();
    const inputBox = await input.boundingBox();
    expect(chipBox).not.toBeNull();
    expect(inputBox).not.toBeNull();
    expect(Math.abs((chipBox?.x ?? 0) - (inputBox?.x ?? 0))).toBeLessThanOrEqual(4);
    expect(Math.abs((chipBox?.y ?? 0) - (inputBox?.y ?? 0))).toBeLessThanOrEqual(4);
  });

  test('restores an authorized session across refresh without showing connect first', async ({ page }) => {
    let sessionRequestSeen = false;
    await page.route('**/api/v1/auth/me', async (route) => {
      sessionRequestSeen = true;
      await new Promise((resolve) => setTimeout(resolve, 300));
      await json(route, { user, workspace });
    });

    await page.reload();
    await expect.poll(() => sessionRequestSeen).toBe(true);
    await expect(page.getByRole('button', { name: 'Connect Google Drive' })).toHaveCount(0);
    await expect(page.getByText('Notes workspace')).toBeVisible();
  });

  test('shows the connect surface after an unauthorized session', async ({ page }) => {
    await page.route('**/api/v1/auth/me', async (route) => {
      await route.fulfill({ status: 401, contentType: 'application/json', body: JSON.stringify({ detail: 'Unauthorized' }) });
    });

    await page.reload();
    await expect(page.getByRole('button', { name: 'Connect Google Drive' })).toBeVisible();
  });

  test('keeps Configure keys available and renders conditional key states', async ({ page }) => {
    await page.getByRole('button', { name: 'Configure keys' }).click();
    await expect(page.getByText('Configure keys', { exact: true })).toBeVisible();
    await expect(page.getByText('groq: no credential configured', { exact: true })).toBeVisible();
    await expect(page.getByText('Credential required', { exact: true })).toBeVisible();
  });

  test('requires encrypted save confirmation before saving a LlamaParse key', async ({ page }) => {
    let saveCalled = false;
    await page.route('**/api/v1/assistant/credentials/llamaparse', async (route) => {
      if (route.request().method() === 'PUT') {
        saveCalled = true;
        await route.fulfill({ status: 204 });
        return;
      }
      await json(route, { configured: false });
    });

    await page.getByRole('button', { name: 'Configure keys' }).click();
    const llamaParseInput = page.getByRole('textbox', { name: 'Personal LlamaParse API key' });
    await llamaParseInput.fill('personal-llamaparse-key');
    await llamaParseInput.locator('..').getByRole('button', { name: 'Save key' }).click();

    await expect(page.getByText('Encrypt and save key?', { exact: true })).toBeVisible();
    await expect(page.getByText(/LlamaParse key will be encrypted before storage/)).toBeVisible();
    expect(saveCalled).toBe(false);

    await page.getByRole('button', { name: 'Save encrypted key' }).click();
    await expect.poll(() => saveCalled).toBe(true);
  });

  test('opens a note, edits it, and saves the changed content', async ({ page }) => {
    let savedPayload: { name?: string; content?: string } | null = null;
    await page.route('**/api/v1/notes/note-1', async (route) => {
      if (route.request().method() === 'PATCH') {
        savedPayload = JSON.parse(route.request().postData() ?? '{}') as { name?: string; content?: string };
        await json(route, { ...notes[0], name: savedPayload.name, content: savedPayload.content });
        return;
      }
      await json(route, { ...notes[0], content: 'Current project plan' });
    });

    await page.getByRole('button', { name: 'Show notes' }).click();
    await page.getByRole('button', { name: 'Open Project plan' }).click();
    await expect(page.getByRole('textbox', { name: 'Note name' })).toHaveValue('Project plan');
    await expect(page.getByRole('textbox', { name: 'Note content' })).toHaveValue('Current project plan');

    await page.getByRole('textbox', { name: 'Note name' }).fill('Updated project plan');
    await page.getByRole('textbox', { name: 'Note content' }).fill('Saved project plan content');
    await page.getByRole('button', { name: 'Save to Drive' }).click();

    await expect(page.getByText('Note saved', { exact: true })).toBeVisible();
    await expect.poll(() => savedPayload).toEqual({
      name: 'Updated project plan',
      content: 'Saved project plan content',
    });
  });

  test('synchronizes Drive and reports the refresh result', async ({ page }) => {
    let syncRequests = 0;
    await page.route('**/api/v1/notes/sync/manual', async (route) => {
      syncRequests += 1;
      await json(route, {
        notes_added: 1,
        attachments_added: 0,
        notes_updated: 2,
        attachments_updated: 0,
        items_seen: 4,
      });
    });

    await page.getByRole('button', { name: 'Sync Drive' }).click();
    await expect(page.getByText('Drive synced', { exact: true })).toBeVisible();
    await expect.poll(() => syncRequests).toBeGreaterThanOrEqual(2);
  });

  test('restores an earlier note revision', async ({ page }) => {
    let restored = false;
    await page.route('**/api/v1/notes/note-1', async (route) => {
      await json(route, { ...notes[0], content: restored ? 'Restored project plan' : 'Current project plan' });
    });
    await page.route('**/api/v1/notes/note-1/revisions', async (route) => {
      await json(route, revisions);
    });
    await page.route('**/api/v1/notes/note-1/revisions/revision-history-1/revert', async (route) => {
      restored = true;
      await json(route, { ...notes[0], revision_id: 'revision-restored', content: 'Restored project plan' });
    });

    await page.getByRole('button', { name: 'Show notes' }).click();
    await page.getByRole('button', { name: 'Open Project plan' }).click();
    await page.getByRole('button', { name: /Revert to/ }).click();

    await expect(page.getByText('Note restored', { exact: true })).toBeVisible();
    await expect(page.getByRole('textbox', { name: 'Note content' })).toHaveValue('Restored project plan');
  });

  test('submits Q&A without exposing an add-to-note action', async ({ page }) => {
    let requestPayload: Record<string, unknown> | null = null;
    await page.route('**/api/v1/assistant/requests', async (route) => {
      requestPayload = JSON.parse(route.request().postData() ?? '{}') as Record<string, unknown>;
      await json(route, {
        conversation_id: 'conversation-1',
        run_id: 'run-1',
        route: 'qa',
        kind: 'answer',
        answer: 'The project plan is ready.',
        citations: [],
        approval_id: null,
        proposal: null,
        response_mode: 'notes',
      });
    });

    const input = page.getByRole('textbox', { name: 'Assistant request' });
    await input.fill('Summarize the project plan.');
    await input.press('Enter');

    await expect(page.getByText('The project plan is ready.', { exact: true })).toBeVisible();
    await expect(page.getByRole('button', { name: 'Add to note' })).toHaveCount(0);
    await expect.poll(() => requestPayload).toMatchObject({
      prompt: 'Summarize the project plan.',
      grounding_scope: 'selected',
    });
  });

  test('renders assistant Markdown as readable text', async ({ page }) => {
    await page.route('**/api/v1/assistant/requests', async (route) => {
      await json(route, {
        kind: 'answer',
        answer: '# Project summary\n\n**Ready** for *review*.\n\n- First task\n- [Documentation](https://example.com)',
        citations: [],
      });
    });

    const input = page.getByRole('textbox', { name: 'Assistant request' });
    await input.fill('Summarize the project.');
    await input.press('Enter');

    await expect(page.getByText(/Project summary/)).toBeVisible();
    await expect(page.getByText(/Ready.*for.*review/)).toBeVisible();
    await expect(page.getByText(/First task/)).toBeVisible();
    await expect(page.getByText(/Documentation/)).toBeVisible();
    await expect(page.getByText(/\*\*Ready\*\*|# Project summary|\[Documentation\]\(/)).toHaveCount(0);
  });

  test('renders inline and display mathematics in assistant answers', async ({ page }) => {
    await page.route('**/api/v1/assistant/requests', async (route) => {
      await json(route, {
        kind: 'answer',
        answer: 'Energy is $E=mc^2$.\n\n$$\\frac{a}{b}$$',
        citations: [],
      });
    });
    const input = page.getByRole('textbox', { name: 'Assistant request' });
    await input.fill('Explain the formulas.');
    await input.press('Enter');

    const formulas = page.locator('math');
    await expect(formulas).toHaveCount(2);
    await expect(formulas.nth(0)).toContainText('E');
    await expect(formulas.nth(0).locator('msup')).toHaveCount(1);
    await expect(formulas.nth(1).locator('mfrac')).toHaveCount(1);
  });

  test('renders proposal mathematics and preserves its source in the editor', async ({ page }) => {
    const markdown = 'Result: $x^2$ and $$\\frac{a}{b}$$';
    await page.route('**/api/v1/assistant/approvals', async (route) => {
      await json(route, [{ ...pendingApproval, proposal: {
        ...pendingApproval.proposal,
        patches: [{ operation: 'replace', section: 'Summary', content: markdown }],
      } }]);
    });
    await page.reload();

    await expect(page.getByText('Changes for Project plan', { exact: true })).toBeVisible();
    await expect(page.locator('math msup')).toHaveCount(1);
    await expect(page.locator('math mfrac')).toHaveCount(1);
    await page.getByRole('button', { name: 'Edit' }).click();
    await expect(page.getByRole('textbox', { name: 'Proposed content' })).toHaveValue(markdown);
  });

  test('renders proposal comparisons while retaining Markdown in the editor', async ({ page }) => {
    const markdown = '## Updated summary\n\n**Ready** for review.';
    await page.route('**/api/v1/assistant/approvals', async (route) => {
      await json(route, [{
        ...pendingApproval,
        proposal: {
          ...pendingApproval.proposal,
          before: { name: 'Project plan', content: '**Current** plan' },
          patches: [{ operation: 'replace', section: 'Summary', content: markdown }],
          preview: '*Review* this change.',
        },
      }]);
    });
    await page.reload();

    await expect(page.getByText(/Current:.*Current.*plan/)).toBeVisible();
    await expect(page.getByText(/Updated summary/)).toBeVisible();
    await expect(page.getByText(/\*\*Current\*\*|## Updated summary|\*Review\*/)).toHaveCount(0);
    await page.getByRole('button', { name: 'Edit' }).click();
    await expect(page.getByRole('textbox', { name: 'Proposed content' })).toHaveValue(markdown);
  });

  test('does not expose an add-to-note action for a Q&A answer', async ({ page }) => {
    const requests: Record<string, unknown>[] = [];
    await page.route('**/api/v1/assistant/requests', async (route) => {
      const request = JSON.parse(route.request().postData() ?? '{}') as Record<string, unknown>;
      requests.push(request);
      await json(route, {
        conversation_id: `conversation-${requests.length}`,
        run_id: `run-${requests.length}`,
        route: request.route ?? 'qa',
        kind: 'answer',
        answer: requests.length === 1 ? 'The project plan is ready.' : 'The note was updated.',
        citations: [],
        approval_id: null,
        proposal: null,
        response_mode: 'notes',
      });
    });

    await page.getByRole('button', { name: 'Add attachment' }).click();
    await page.getByRole('button', { name: 'Choose note' }).click();
    await page.getByRole('button', { name: 'Select Project plan' }).click();
    const input = page.getByRole('textbox', { name: 'Assistant request' });
    await input.fill('Summarize the project plan.');
    await input.press('Enter');
    await expect(page.getByText('The project plan is ready.', { exact: true })).toBeVisible();

    await expect(page.getByRole('button', { name: 'Add to note' })).toHaveCount(0);
    expect(requests).toHaveLength(1);
    await expect(input).toHaveValue('');
    expect(requests[0]).toMatchObject({ prompt: 'Summarize the project plan.' });
  });

  test('submits Create and Update assistant actions with their selected context', async ({ page }) => {
    const requests: Record<string, unknown>[] = [];
    await page.route('**/api/v1/assistant/requests', async (route) => {
      requests.push(JSON.parse(route.request().postData() ?? '{}') as Record<string, unknown>);
      await json(route, {
        conversation_id: 'conversation-action',
        run_id: `run-${requests.length}`,
        route: requests.at(-1)?.route ?? '/create',
        kind: 'proposal',
        answer: null,
        citations: [],
        approval_id: 'approval-action',
        proposal: { preview: 'Proposal ready' },
        response_mode: 'notes',
      });
    });
    await page.route('**/api/v1/assistant/requests/update-candidates', async (route) => {
      await json(route, [{
        chunk_id: 'chunk-1',
        note_id: 'note-1',
        name: 'Project plan',
        section_path: ['Summary'],
        line_start: 1,
        line_end: 2,
        excerpt: 'Current project plan',
      }]);
    });

    await page.getByRole('button', { name: 'Create' }).click();
    await page.getByLabel('Assistant request').fill('Create a project brief.');
    await page.getByLabel('Assistant request').press('Enter');
    await expect.poll(() => requests.length).toBe(1);

    await page.getByRole('button', { name: 'Show notes' }).click();
    await page.getByRole('button', { name: 'Open Project plan' }).click();
    await page.getByRole('button', { name: 'Update' }).click();
    await page.getByLabel('Assistant request').fill('Update the summary.');
    await page.getByLabel('Assistant request').press('Enter');
    await expect.poll(() => requests.length).toBe(2);
    expect(requests[0]).toMatchObject({ route: '/create', prompt: 'Create a project brief.' });
    expect(requests[1]).toMatchObject({
      route: '/update',
      prompt: 'Update the summary.',
      note_ids: ['note-1'],
      selected_chunk_ids: ['chunk-1'],
    });
  });

  test('uploads an image and attaches the uploaded file to the assistant', async ({ page }) => {
    let uploaded = false;
    await page.route('**/api/v1/notes/files/upload**', async (route) => {
      uploaded = true;
      expect(route.request().method()).toBe('POST');
      expect(route.request().headers()['x-file-name']).toBe('favicon.png');
      await json(route, {
        drive_file_id: 'drive-uploaded-image',
        name: 'favicon.png',
        mime_type: 'image/png',
        parent_ids: [],
        trashed: false,
        modified_at: '2026-01-03T00:00:00Z',
      });
    });
    await page.route('**/api/v1/notes/attachments', async (route) => {
      await json(route, uploaded ? [...attachments, {
        ...attachments[0],
        id: 'attachment-uploaded-image',
        drive_file_id: 'drive-uploaded-image',
        name: 'favicon.png',
        mime_type: 'image/png',
      }] : attachments);
    });

    await page.getByRole('button', { name: 'Add attachment' }).click();
    const chooser = page.waitForEvent('filechooser');
    await page.getByRole('button', { name: 'Upload image' }).click();
    await (await chooser).setFiles('assets/favicon.png');

    await expect(page.getByText('Image added', { exact: true })).toBeVisible();
    await expect(page.getByText('favicon.png', { exact: true })).toBeVisible();
  });

  test('edits an approval proposal and approves the selected change', async ({ page }) => {
    let decisionMade = false;
    let editedPayload: Record<string, unknown> | null = null;
    await page.route('**/api/v1/assistant/approvals', async (route) => {
      await json(route, decisionMade ? [] : [pendingApproval]);
    });
    await page.route('**/api/v1/assistant/approvals/approval-1/proposal', async (route) => {
      editedPayload = JSON.parse(route.request().postData() ?? '{}') as Record<string, unknown>;
      await json(route, { ...pendingApproval, edited_proposal: { ...pendingApproval.proposal, content: editedPayload.content } });
    });
    await page.route('**/api/v1/assistant/approvals/group-decision', async (route) => {
      decisionMade = true;
      await json(route, []);
    });
    await page.reload();

    await expect(page.getByText('Changes for Project plan', { exact: true })).toBeVisible();
    await page.getByRole('button', { name: 'Edit' }).click();
    await page.getByRole('textbox', { name: 'Proposed content' }).fill('Approved project plan');
    await page.getByRole('button', { name: 'Save edit' }).click();
    await expect(page.getByText('Proposal edit saved', { exact: true })).toBeVisible();
    await expect.poll(() => editedPayload).toMatchObject({ content: 'Approved project plan' });

    await page.getByRole('checkbox', { name: 'Select proposal Summary' }).click();
    page.once('dialog', (dialog) => void dialog.accept());
    await page.getByRole('button', { name: 'Approve selected (1)' }).click();
    await expect(page.getByText('Proposal decision applied', { exact: true })).toBeVisible();
    await expect.poll(() => decisionMade).toBe(true);
  });
});

async function installApiFixture(page: Page): Promise<void> {
  await page.route('**/api/v1/**', async (route) => {
    const url = new URL(route.request().url());
    const path = url.pathname;
    if (path === '/api/v1/health') return json(route, { status: 'ok', service: 'AI Notes API', environment: 'test' });
    if (path === '/api/v1/auth/google/config') return json(route, { client_id: 'test-client', redirect_uri: 'http://127.0.0.1:8081/oauth/google' });
    if (path === '/api/v1/auth/me') return json(route, { user, workspace });
    if (path === '/api/v1/drive/root') return json(route, { drive_file_id: 'drive-root', name: 'AI Notes', status: 'existing' });
    if (path === '/api/v1/notes') return json(route, notes);
    if (path === '/api/v1/notes/note-1') return json(route, { ...notes[0], content: 'Current project plan' });
    if (path === '/api/v1/notes/note-1/revisions') return json(route, revisions);
    if (path === '/api/v1/notes/sync/manual') return json(route, {
      notes_added: 0,
      attachments_added: 0,
      notes_updated: 0,
      attachments_updated: 0,
      items_seen: 0,
    });
    if (path === '/api/v1/notes/attachments') return json(route, attachments);
    if (path === '/api/v1/assistant/approvals') return json(route, []);
    if (path === '/api/v1/assistant/requests/update-candidates') return json(route, []);
    if (path.startsWith('/api/v1/assistant/credentials/')) return json(route, { configured: false });
    if (path === '/api/v1/assistant/user/ai-preferences') {
      return json(route, {
        schema_version: 1,
        revision: 1,
        llm: { enabled_models: {} },
        ocr: { tier: 'fast' },
        available_models: [{ provider: 'groq', model: 'test-model', supports_vision: false, configured: false, enabled: false }],
      });
    }
    if (path === '/api/v1/internal/logs') return json(route, []);
    if (path === '/api/v1/internal/logs/filters') return json(route, { services: [], api_paths: [], actors: [] });
    return json(route, {});
  });
}

async function json(route: Route, body: unknown): Promise<void> {
  await route.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify(body) });
}
