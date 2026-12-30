import { expect, test, type Page, type Route } from '@playwright/test';

const sessionToken = 'playwright-session-token';
const user = {
  id: 'user-1',
  email: 'playwright@example.test',
  display_name: 'Playwright User',
};
const workspace = { id: 'workspace-1', name: 'Playwright Workspace' };
const groqModels = ['openai/gpt-oss-20b', 'openai/gpt-oss-120b', 'qwen/qwen3.8-27b'];
const geminiModels = ['gemini-3.1-flash-lite', 'gemini-3.5-flash-lite'];
const nvidiaModels = [
  'nvidia/nemotron-3.5-super-vl-120b-a12b',
  'nvidia/nemotron-3-ultra-550b-a55b',
  'nvidia/nemotron-3.5-lightning-30b-a3b',
];
const openrouterModels = ['nvidia/nemotron-3.5-super-vl:free'];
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
const addApproval = {
  ...pendingApproval,
  proposal: {
    before: { name: 'Project plan', content: '# Summary\nCurrent summary.\n\n# Timeline\nCurrent timeline.' },
    patches: [{ operation: 'add', section: 'New section', content: 'New proposal text.' }],
    preview: 'Add project plan content.',
  },
};

test.describe('workspace UI contract', () => {
  test.beforeEach(async ({ page }) => {
    await installApiFixture(page);
    await page.addInitScript((token) => {
      window.sessionStorage.setItem('ai-notes-session-token', token);
    }, sessionToken);
    await page.goto('/');
    await expect(page.getByText('Notes workspace')).toBeVisible({ timeout: 15_000 });
  });

  test('opens the choose-note panel with notes and Select controls only', async ({ page }) => {
    await page.getByRole('button', { name: 'Add attachment' }).click();
    await page.getByRole('button', { name: 'Choose note' }).click();

    const panel = page.getByText('Select one or more notes to ground assistant requests.', { exact: false }).locator('..');
    await expect(page.getByText('Notes', { exact: true })).toBeVisible();
    await expect(page.getByText('Project plan', { exact: true })).toBeVisible();
    await expect(panel.getByRole('button', { name: /Select/ })).toBeVisible();
    await expect(panel.getByRole('button', { name: /Re-index/ })).toHaveCount(0);
    await expect(page.getByRole('button', { name: 'Project plan', exact: true })).toHaveCount(0);
  });

  test('keeps the note picker open while selecting multiple notes', async ({ page }) => {
    const secondNote = {
      ...notes[0],
      id: 'note-2',
      drive_file_id: 'drive-note-2',
      name: 'Meeting notes',
      revision_id: 'revision-3',
    };
    await page.route('**/api/v1/notes', async (route) => json(route, [...notes, secondNote]));
    await page.getByRole('button', { name: 'Add attachment' }).click();
    await page.getByRole('button', { name: 'Choose note' }).click();

    const panel = page.getByText('Select one or more notes to ground assistant requests.', { exact: false }).locator('..');
    await panel.getByRole('button', { name: 'Select Project plan' }).click();
    await expect(panel.getByRole('button', { name: 'Remove Project plan' })).toBeVisible();
    await expect(page.getByText('Notes', { exact: true })).toBeVisible();

    await panel.getByRole('button', { name: 'Select Meeting notes' }).click();
    await expect(panel.getByRole('button', { name: 'Remove Project plan' })).toBeVisible();
    await expect(panel.getByRole('button', { name: 'Remove Meeting notes' })).toBeVisible();
    await panel.getByRole('button', { name: 'Remove Meeting notes' }).click();
    await expect(panel.getByRole('button', { name: 'Select Meeting notes' })).toBeVisible();
    await expect(page.getByText('Notes', { exact: true })).toBeVisible();
    await panel.getByRole('button', { name: 'Select Meeting notes' }).click();
    await expect(panel.getByRole('button', { name: 'Remove Meeting notes' })).toBeVisible();

    await panel.getByRole('button', { name: 'Close' }).click();
    await expect(page.getByText('Notes', { exact: true })).toHaveCount(0);

    let requestPayload: Record<string, unknown> | null = null;
    await page.route('**/api/v1/assistant/requests', async (route) => {
      requestPayload = JSON.parse(route.request().postData() ?? '{}') as Record<string, unknown>;
      await json(route, { kind: 'answer', answer: 'Notes selected.', citations: [] });
    });
    const input = page.getByRole('textbox', { name: 'Assistant request' });
    await input.fill('Summarize both selected notes.');
    await input.press('Enter');
    await expect.poll(() => requestPayload).toMatchObject({ note_ids: ['note-1', 'note-2'] });
  });

  test('caps combined note and document selection at ten while allowing removal', async ({ page }) => {
    const manyNotes = Array.from({ length: 10 }, (_, index) => ({
      ...notes[0],
      id: `note-${index + 1}`,
      drive_file_id: `drive-note-${index + 1}`,
      name: `Project note ${index + 1}`,
    }));
    const manyAttachments = Array.from({ length: 2 }, (_, index) => ({
      ...attachments[0],
      id: `attachment-${index + 1}`,
      drive_file_id: `drive-attachment-${index + 1}`,
      name: `Research brief ${index + 1}.pdf`,
    }));
    let imageUploaded = false;
    await page.route('**/api/v1/notes', async (route) => json(route, manyNotes));
    await page.route('**/api/v1/notes/attachments', async (route) => json(route, imageUploaded ? [
      ...manyAttachments,
      {
        ...manyAttachments[0],
        id: 'attachment-uploaded-image',
        drive_file_id: 'drive-uploaded-image',
        name: 'uploaded.png',
        mime_type: 'image/png',
      },
    ] : manyAttachments));
    await page.route('**/api/v1/notes/files/upload**', async (route) => {
      imageUploaded = true;
      await json(route, {
        drive_file_id: 'drive-uploaded-image',
        name: 'uploaded.png',
        mime_type: 'image/png',
        parent_ids: [],
        trashed: false,
        modified_at: '2026-01-03T00:00:00Z',
      });
    });

    await page.getByRole('button', { name: 'Add attachment' }).click();
    await page.getByRole('button', { name: 'Choose note' }).click();
    const notePanel = page.getByText(/Select notes to ground assistant requests\./).locator('..');
    for (let index = 1; index <= 9; index += 1) {
      await notePanel.getByRole('button', { name: `Select Project note ${index}` }).click();
    }
    await expect(notePanel.getByText('9 of 10 selected')).toBeVisible();
    await notePanel.getByRole('button', { name: 'Close' }).click();

    await page.getByRole('button', { name: 'Add attachment' }).click();
    await page.getByRole('button', { name: 'Attach indexed document' }).click();
    const documentPanel = page.getByText('Choose indexed documents to attach to your next assistant request.', { exact: false }).locator('..');
    await documentPanel.getByRole('button', { name: 'Select Research brief 1.pdf' }).click();
    await expect(documentPanel.getByText('10 of 10 selected')).toBeVisible();
    await expect(documentPanel.getByRole('button', { name: 'Select Research brief 2.pdf' })).toBeDisabled();

    await documentPanel.getByRole('button', { name: 'Remove Research brief 1.pdf' }).click();
    await expect(documentPanel.getByText('9 of 10 selected')).toBeVisible();
    await expect(documentPanel.getByRole('button', { name: 'Select Research brief 2.pdf' })).toBeEnabled();
    await documentPanel.getByRole('button', { name: 'Select Research brief 2.pdf' }).click();
    await documentPanel.getByRole('button', { name: 'Close' }).click();

    await page.getByRole('button', { name: 'Add attachment' }).click();
    const chooser = page.waitForEvent('filechooser');
    await page.getByRole('button', { name: 'Upload image' }).click();
    await (await chooser).setFiles('assets/favicon.png');
    await expect(page.getByText('Image uploaded', { exact: true })).toBeVisible();
    await expect(page.getByText('Selected sources: 10 of 10')).toBeVisible();
  });

  test('shows Re-index instead of Select from the Show notes panel', async ({ page }) => {
    let reindexRequested = false;
    await page.route('**/api/v1/notes/note-1/reindex', async (route) => {
      reindexRequested = true;
      await json(route, { ...notes[0], extraction_status: 'pending' });
    });

    await page.getByRole('button', { name: 'Show notes' }).click();

    await expect(page.getByRole('button', { name: 'Project plan', exact: true })).toHaveCount(0);
    await page.getByText('Project plan', { exact: true }).click();
    await expect(page.getByRole('textbox', { name: 'Note name' })).toHaveCount(0);
    await expect(page.getByText('Notes', { exact: true })).toBeVisible();
    await expect(page.getByRole('button', { name: 'Open Project plan' })).toHaveCount(0);
    await expect(page.getByRole('button', { name: 'Select Project plan' })).toHaveCount(0);
    await expect(page.getByRole('button', { name: 'Re-index' })).toBeVisible();
    await page.getByRole('button', { name: 'Re-index' }).click();
    await expect.poll(() => reindexRequested).toBe(true);
  });

  test('keeps the indexed-document picker open while selecting multiple documents', async ({ page }) => {
    const secondAttachment = {
      ...attachments[0],
      id: 'attachment-2',
      drive_file_id: 'drive-attachment-2',
      name: 'Planning notes.txt',
      revision_id: 'revision-4',
    };
    await page.route('**/api/v1/notes/attachments', async (route) => json(route, [...attachments, secondAttachment]));
    await page.getByRole('button', { name: 'Add attachment' }).click();
    await page.getByRole('button', { name: 'Attach indexed document' }).click();

    const panel = page.getByText('Choose indexed documents to attach to your next assistant request.').locator('..');
    await expect(page.getByText('Documents', { exact: true })).toBeVisible();
    await expect(page.getByText('Research brief.pdf', { exact: true })).toBeVisible();
    await expect(panel.getByRole('button', { name: 'Select Research brief.pdf' })).toBeVisible();
    await expect(panel.getByRole('button', { name: /Re-index/ })).toHaveCount(0);

    await panel.getByRole('button', { name: 'Select Research brief.pdf' }).click();
    await expect(page.getByText('Documents', { exact: true })).toBeVisible();
    await expect(panel.getByRole('button', { name: 'Remove Research brief.pdf' })).toBeVisible();
    await panel.getByRole('button', { name: 'Select Planning notes.txt' }).click();
    await expect(panel.getByRole('button', { name: 'Remove Research brief.pdf' })).toBeVisible();
    await expect(panel.getByRole('button', { name: 'Remove Planning notes.txt' })).toBeVisible();

    await panel.getByRole('button', { name: 'Close' }).click();
    await expect(page.getByText('Documents', { exact: true })).toHaveCount(0);
    await expect(page.getByLabel('Attached documents').getByText('Research brief.pdf')).toBeVisible();
    await expect(page.getByLabel('Attached documents').getByText('Planning notes.txt')).toBeVisible();
  });

  test('creates a note from pasted content only after explicit submit', async ({ page }) => {
    let createPayload: Record<string, unknown> | null = null;
    const createdNote = { ...notes[0], id: 'note-pasted', name: 'Meeting notes', content: 'Decisions from the meeting.' };
    await page.route('**/api/v1/notes', async (route) => {
      if (route.request().method() === 'POST') {
        createPayload = route.request().postDataJSON() as Record<string, unknown>;
        await json(route, createdNote);
        return;
      }
      await json(route, [...notes, ...(createPayload ? [createdNote] : [])]);
    });

    await page.getByRole('button', { name: 'Create manual note' }).click();
    const dialog = page.getByRole('dialog');
    await expect(dialog).toBeVisible();
    await dialog.getByRole('textbox', { name: 'Note title' }).fill('Meeting notes');
    await dialog.getByRole('textbox', { name: 'Note content' }).fill('Decisions from the meeting.');
    expect(createPayload).toBeNull();

    await dialog.getByRole('button', { name: 'Cancel' }).click();
    await expect(dialog).toHaveCount(0);
    expect(createPayload).toBeNull();

    await page.getByRole('button', { name: 'Create manual note' }).click();
    const reopenedDialog = page.getByRole('dialog');
    await reopenedDialog.getByRole('textbox', { name: 'Note title' }).fill('Meeting notes');
    await reopenedDialog.getByRole('textbox', { name: 'Note content' }).fill('Decisions from the meeting.');
    await reopenedDialog.getByRole('button', { name: 'Create note' }).click();

    await expect.poll(() => createPayload).toEqual({ name: 'Meeting notes', content: 'Decisions from the meeting.' });
    await expect(reopenedDialog).toHaveCount(0);
    await expect(page.getByText('Note created', { exact: true })).toBeVisible();
  });

  test('keeps the manual-note dialog open while editing title and content', async ({ page }) => {
    await page.getByRole('button', { name: 'Create manual note' }).click();
    const dialog = page.getByRole('dialog');
    const title = dialog.getByRole('textbox', { name: 'Note title' });
    const content = dialog.getByRole('textbox', { name: 'Note content' });

    await title.click();
    await expect(dialog).toBeVisible();
    await title.fill('Meeting notes');
    await expect(dialog).toBeVisible();
    await expect(title).toHaveValue('Meeting notes');

    await content.click();
    await expect(dialog).toBeVisible();
    await content.fill('Decisions from the meeting.');
    await expect(dialog).toBeVisible();
    await expect(content).toHaveValue('Decisions from the meeting.');
  });

  test('extracts an uploaded file into an editable draft without saving it to Drive', async ({ page }) => {
    const extractedText = '# Meeting notes\n\nDecisions from the meeting.';
    let previewRequest: { name: string; mimeType: string; bytes: Buffer } | null = null;
    let createPayload: Record<string, unknown> | null = null;
    let driveUploadRequested = false;
    const createdNote = { ...notes[0], id: 'note-uploaded-draft', name: 'Updated meeting title', content: 'Edited extracted content.' };

    await page.route('**/api/v1/notes/files/extract-preview', async (route) => {
      const request = route.request();
      previewRequest = {
        name: request.headers()['x-file-name'] ?? '',
        mimeType: request.headers()['content-type'] ?? '',
        bytes: request.postDataBuffer() ?? Buffer.alloc(0),
      };
      await json(route, { name: 'meeting-notes.md', mime_type: 'text/markdown', content: extractedText });
    });
    await page.route('**/api/v1/notes/files/upload**', async (route) => {
      driveUploadRequested = true;
      await route.abort();
    });
    await page.route('**/api/v1/notes', async (route) => {
      if (route.request().method() === 'POST') {
        createPayload = route.request().postDataJSON() as Record<string, unknown>;
        await json(route, createdNote);
        return;
      }
      await json(route, [...notes, ...(createPayload ? [createdNote] : [])]);
    });

    await page.getByRole('button', { name: 'Create manual note' }).click();
    const dialog = page.getByRole('dialog');
    const chooser = page.waitForEvent('filechooser');
    await dialog.getByRole('button', { name: 'Upload supported file' }).click();
    await (await chooser).setFiles({
      name: 'meeting-notes.md',
      mimeType: 'text/markdown',
      buffer: Buffer.from('# Meeting notes\n\nOriginal extraction input.'),
    });

    await expect.poll(() => previewRequest).not.toBeNull();
    expect(previewRequest).toMatchObject({ name: 'meeting-notes.md', mimeType: 'text/markdown' });
    expect((previewRequest as { name: string; mimeType: string; bytes: Buffer } | null)?.bytes.toString())
      .toBe('# Meeting notes\n\nOriginal extraction input.');
    await expect(dialog.getByRole('textbox', { name: 'Note title' })).toHaveValue('meeting-notes');
    await expect(dialog.getByRole('textbox', { name: 'Note content' })).toHaveValue(extractedText);
    expect(createPayload).toBeNull();
    expect(driveUploadRequested).toBe(false);

    await dialog.getByRole('textbox', { name: 'Note title' }).fill('Updated meeting title');
    await dialog.getByRole('textbox', { name: 'Note content' }).fill('Edited extracted content.');
    expect(createPayload).toBeNull();
    await dialog.getByRole('button', { name: 'Create note' }).click();

    await expect.poll(() => createPayload).toEqual({ name: 'Updated meeting title', content: 'Edited extracted content.' });
    expect(driveUploadRequested).toBe(false);
  });

  test('keeps an extraction error in the draft and does not create a note', async ({ page }) => {
    let createRequested = false;
    await page.route('**/api/v1/notes/files/extract-preview', async (route) => {
      await json(route, { detail: 'This file type does not support extraction.' }, 400);
    });
    await page.route('**/api/v1/notes', async (route) => {
      if (route.request().method() === 'POST') createRequested = true;
      await json(route, notes);
    });

    await page.getByRole('button', { name: 'Create manual note' }).click();
    const dialog = page.getByRole('dialog');
    const chooser = page.waitForEvent('filechooser');
    await dialog.getByRole('button', { name: 'Upload supported file' }).click();
    await (await chooser).setFiles({
      name: 'unsupported.bin',
      mimeType: 'application/octet-stream',
      buffer: Buffer.from('unsupported bytes'),
    });

    await expect(dialog.getByRole('alert')).toBeVisible();
    await expect(dialog.getByRole('alert')).toContainText('Something went wrong. Please try again shortly.');
    expect(createRequested).toBe(false);
    await expect(dialog.getByRole('button', { name: 'Cancel' })).toBeEnabled();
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
    const input = page.getByRole('textbox', { name: 'Assistant request' });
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

  test('redirects to Configure keys and keeps setup available before any provider is configured', async ({ page }) => {
    await page.getByRole('button', { name: 'Configure keys' }).click();
    await expect(page).toHaveURL(/\/keys$/);
    await expect(page.getByText('Configure keys', { exact: true }).last()).toBeVisible();
    await expect(page.getByRole('textbox', { name: 'groq API key' })).toHaveCount(0);
    await expect(page.getByText(/^groq:/, { exact: false })).toHaveCount(0);
    await expect(page.getByRole('textbox', { name: 'gemini API key' })).toBeVisible();
    await expect(page.getByRole('textbox', { name: 'nvidia_nim API key' })).toBeVisible();
    await expect(page.getByRole('textbox', { name: 'openrouter API key' })).toBeVisible();
    await expect(page.getByText('AI preferences', { exact: true })).toBeVisible();
    for (const model of [...groqModels, ...geminiModels, ...nvidiaModels, ...openrouterModels]) {
      await expect(page.getByText(new RegExp(`^(?:groq|gemini|nvidia_nim|openrouter): ${escapeRegExp(model)}$`))).toHaveCount(0);
    }
    await expect(page.getByText('Credential required', { exact: true })).toHaveCount(0);
    await expect(page.getByText('LlamaParse', { exact: true })).toBeVisible();
    await expect(page.getByText('Connect your notes to an AI assistant', { exact: true })).toHaveCount(0);
  });

  test('hides MCP token controls while keeping provider links available', async ({ page }) => {
    await page.getByRole('button', { name: 'Configure keys' }).click();
    await expect(page.getByText('MCP client connections', { exact: true })).toHaveCount(0);
    await expect(page.getByRole('textbox', { name: 'MCP connection label' })).toHaveCount(0);
    await expect(page.getByRole('textbox', { name: 'MCP token expiry in days' })).toHaveCount(0);
    await expect(page.getByRole('button', { name: 'Create MCP token' })).toHaveCount(0);
    for (const label of ['Get a LlamaParse API key', 'Get gemini API key', 'Get NVIDIA NIM API key', 'Get openrouter API key']) {
      await expect(page.getByRole('link', { name: new RegExp(label) })).toBeVisible();
    }
    await expect(page.getByRole('link', { name: /Get.*API key/ })).toHaveCount(4);
  });

  test('shows Claude and ChatGPT setup links with a copyable canonical MCP URL', async ({ page }) => {
    await page.route('**/api/v1/health', async (route) => {
      await json(route, {
        status: 'ok',
        service: 'AI Notes API',
        environment: 'test',
        mcp_url: 'https://notes.example.test/mcp',
      });
    });

    await page.reload();
    await expect(page.getByText('Assistant', { exact: true })).toBeVisible();
    const assistantOrder = await page.locator('body').evaluate((body) => {
      const nodes = Array.from(body.querySelectorAll('*'));
      const firstExactTextIndex = (value: string) => nodes.findIndex((node) => node.textContent?.trim() === value);
      return ['Q&A', 'Create', 'Update', 'AI CONNECTORS'].map(firstExactTextIndex);
    });
    expect(assistantOrder[0]).toBeLessThan(assistantOrder[1]);
    expect(assistantOrder[1]).toBeLessThan(assistantOrder[2]);
    expect(assistantOrder[2]).toBeLessThan(assistantOrder[3]);
    await expect(page.getByRole('link', { name: 'Set up in Claude ↗' })).toBeVisible();
    await expect(page.getByRole('link', { name: 'Open ChatGPT ↗' })).toBeVisible();
    await expect(page.getByLabel('MCP server URL https://notes.example.test/mcp')).toBeVisible();
    await page.getByRole('button', { name: 'Copy MCP URL' }).click();
    await expect(page.getByRole('button', { name: 'Copied MCP URL' })).toBeVisible();

    await page.getByRole('button', { name: 'Configure keys' }).click();
    await expect(page.getByText('Connect your notes to an AI assistant', { exact: true })).toHaveCount(0);
  });

  test('keeps OCR tier selection unavailable without a configured LlamaParse key', async ({ page }) => {
    let preferenceUpdates = 0;
    await page.route('**/api/v1/assistant/credentials/llamaparse', async (route) => {
      await json(route, { configured: false });
    });
    await page.route('**/api/v1/assistant/user/ai-preferences', async (route) => {
      if (route.request().method() === 'PUT') preferenceUpdates += 1;
      await json(route, {
        schema_version: 1,
        revision: 1,
        llm: { enabled_models: {} },
        ocr: { tier: 'fast' },
        available_models: [],
      });
    });

    await page.getByRole('button', { name: 'Configure keys' }).click();
    const tierButton = page.getByRole('button', { name: 'Cost-effective · 3 credits/page' });
    await expect(tierButton).toBeDisabled();
    expect(preferenceUpdates).toBe(0);
  });

  test('saves OCR tier immediately with current model preferences and adopts the confirmed response', async ({ page }) => {
    const preferenceUpdates: Array<Record<string, unknown>> = [];
    await page.route('**/api/v1/assistant/credentials/llamaparse', async (route) => {
      await json(route, { configured: true });
    });
    await page.route('**/api/v1/assistant/user/ai-preferences', async (route) => {
      if (route.request().method() === 'PUT') {
        const body = route.request().postDataJSON() as Record<string, unknown>;
        preferenceUpdates.push(body);
        await json(route, {
          schema_version: 1,
          revision: preferenceUpdates.length + 1,
          llm: { enabled_models: { gemini: [geminiModels[0]] } },
          ocr: { tier: preferenceUpdates.length === 1 ? 'agentic' : 'agentic' },
          available_models: [
            { provider: 'gemini', model: geminiModels[0], supports_vision: false, configured: true, enabled: true },
          ],
        });
        return;
      }
      await json(route, {
        schema_version: 1,
        revision: 1,
        llm: { enabled_models: { gemini: [geminiModels[0]] } },
        ocr: { tier: 'fast' },
        available_models: [
          { provider: 'gemini', model: geminiModels[0], supports_vision: false, configured: true, enabled: true },
        ],
      });
    });

    await page.getByRole('button', { name: 'Configure keys' }).click();
    await page.getByRole('button', { name: 'Cost-effective · 3 credits/page' }).click();
    await expect.poll(() => preferenceUpdates).toHaveLength(1);
    expect(preferenceUpdates[0]).toMatchObject({
      schema_version: 1,
      revision: 1,
      llm: { enabled_models: { gemini: [geminiModels[0]] } },
      ocr: { tier: 'cost_effective' },
    });
    await expect(page.getByText('AI preferences saved.', { exact: true })).toBeVisible();

    await page.getByRole('button', { name: `Disable gemini ${geminiModels[0]}` }).click();
    await expect.poll(() => preferenceUpdates).toHaveLength(2);
    expect(preferenceUpdates[1]).toMatchObject({ ocr: { tier: 'agentic' } });
  });

  test('shows only configured provider models and locks configured key inputs', async ({ page }) => {
    await page.route('**/api/v1/assistant/credentials/gemini', async (route) => {
      await json(route, { configured: true });
    });
    await page.route('**/api/v1/assistant/user/ai-preferences', async (route) => {
      await json(route, {
        schema_version: 1,
        revision: 1,
        llm: { enabled_models: {} },
        ocr: { tier: 'fast' },
        available_models: [
          ...groqModels.map((model) => ({ provider: 'groq', model, supports_vision: model === 'qwen/qwen3.8-27b', configured: false, enabled: false })),
          ...geminiModels.map((model) => ({ provider: 'gemini', model, supports_vision: false, configured: true, enabled: true })),
          ...nvidiaModels.map((model) => ({ provider: 'nvidia_nim', model, supports_vision: false, configured: false, enabled: false })),
          ...openrouterModels.map((model) => ({ provider: 'openrouter', model, supports_vision: false, configured: false, enabled: false })),
        ],
      });
    });

    await page.getByRole('button', { name: 'Configure keys' }).click();
    await expect(page.getByText('gemini: encrypted credential configured', { exact: true })).toBeVisible();
    await expect(page.getByRole('textbox', { name: 'gemini API key' })).toBeDisabled();
    await expect(page.getByRole('button', { name: 'Remove key' })).toBeVisible();
    for (const model of geminiModels) {
      await expect(page.getByText(`gemini: ${model}`, { exact: true })).toBeVisible();
    }
    for (const [provider, models] of Object.entries({ groq: groqModels, nvidia_nim: nvidiaModels, openrouter: openrouterModels })) {
      for (const model of models) {
        await expect(page.getByText(`${provider}: ${model}`, { exact: true })).toHaveCount(0);
      }
    }
    await expect(page.getByRole('textbox', { name: 'groq API key' })).toHaveCount(0);
  });

  test('locks a provider after encrypted save and refreshes its model preferences', async ({ page }) => {
    let configured = false;
    await page.route('**/api/v1/assistant/credentials/gemini', async (route) => {
      if (route.request().method() === 'PUT') {
        configured = true;
        await route.fulfill({ status: 204 });
        return;
      }
      await json(route, { configured });
    });
    await page.route('**/api/v1/assistant/user/ai-preferences', async (route) => {
      await json(route, {
        schema_version: 1,
        revision: configured ? 2 : 1,
        llm: { enabled_models: {} },
        ocr: { tier: 'fast' },
        available_models: [
          ...geminiModels.map((model) => ({ provider: 'gemini', model, supports_vision: false, configured, enabled: configured })),
        ],
      });
    });

    await page.getByRole('button', { name: 'Configure keys' }).click();
    const geminiInput = page.getByRole('textbox', { name: 'gemini API key' });
    await geminiInput.fill('personal-gemini-key');
    await geminiInput.locator('..').getByRole('button', { name: 'Save key' }).click();
    await page.getByRole('button', { name: 'Save encrypted key' }).click();

    await expect(page.getByText('gemini key saved as encrypted credential.', { exact: true })).toBeVisible();
    await expect(geminiInput).toBeDisabled();
    await expect(page.getByRole('button', { name: 'Remove key' })).toBeVisible();
    for (const model of geminiModels) {
      await expect(page.getByText(`gemini: ${model}`, { exact: true })).toBeVisible();
    }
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
    await expect.poll(() => syncRequests).toBe(1);
  });

  test('loads cached workspace records without synchronizing Drive', async ({ page }) => {
    let syncRequests = 0;
    await page.route('**/api/v1/notes/sync/manual', async (route) => {
      syncRequests += 1;
      await json(route, {
        notes_added: 0,
        attachments_added: 0,
        notes_updated: 0,
        attachments_updated: 0,
        items_seen: 0,
      });
    });

    await page.reload();

    await page.getByRole('button', { name: 'Show notes' }).click();
    await expect(page.getByText('Project plan', { exact: true })).toBeVisible();
    await expect.poll(() => syncRequests).toBe(0);
  });

  test('does not expose Drive revision history or revert actions', async ({ page }) => {
    let revisionRequests = 0;
    await page.route('**/api/v1/notes/note-1/revisions', async (route) => {
      revisionRequests += 1;
      await route.fulfill({ status: 410, contentType: 'application/json', body: JSON.stringify({ detail: 'Removed' }) });
    });
    await page.route('**/api/v1/notes/note-1', async (route) => {
      await json(route, { ...notes[0], content: 'Current project plan' });
    });
    await page.getByRole('button', { name: 'Add attachment' }).click();
    await page.getByRole('button', { name: 'Choose note' }).click();
    await page.getByRole('button', { name: 'Select Project plan' }).click();
    await page.getByText('Select one or more notes to ground assistant requests.', { exact: false }).locator('..').getByRole('button', { name: 'Close' }).click();

    await expect(page.getByText('Drive version history', { exact: true })).toHaveCount(0);
    await expect(page.getByRole('button', { name: /Revert to/ })).toHaveCount(0);
    expect(revisionRequests).toBe(0);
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

  test('opens a drive citation in the read-only viewer and preserves external links', async ({ page }) => {
    let releaseViewer: (() => void) | undefined;
    let viewerRequested = false;
    await page.route('**/api/v1/assistant/requests', async (route) => {
      await json(route, {
        conversation_id: 'conversation-citations',
        run_id: 'run-citations',
        route: 'qa',
        kind: 'answer',
        answer: 'The answer uses both sources.',
        citations: [
          {
            source_ref: 'chunk-attachment-1',
            note_id: null,
            attachment_id: 'attachment-1',
            source_type: 'attachment',
            drive_file_id: 'drive-attachment-1',
            name: 'Research brief.pdf',
            revision_id: 'revision-2',
            url: null,
            verification: 'verified',
          },
          {
            source_ref: 'web-1',
            note_id: null,
            attachment_id: null,
            source_type: 'web',
            drive_file_id: null,
            name: 'External source',
            revision_id: null,
            url: 'https://example.com/source',
            verification: 'unverified',
          },
        ],
        approval_id: null,
        proposal: null,
        response_mode: 'notes',
      });
    });
    await page.route('**/api/v1/notes/attachments/attachment-1', async (route) => {
      viewerRequested = true;
      await new Promise<void>((resolve) => { releaseViewer = resolve; });
      await json(route, {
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
        content: '# Current document\n\n**Verified content** from the current revision.',
      });
    });

    const input = page.getByRole('textbox', { name: 'Assistant request' });
    await input.fill('Summarize the research brief.');
    await input.press('Enter');
    await expect(page.getByText('The answer uses both sources.', { exact: true })).toBeVisible();
    await page.getByRole('button', { name: /Research brief\.pdf/ }).click();

    const viewer = page.getByRole('dialog');
    await expect(viewer).toBeVisible();
    await expect(viewer.getByText(/Loading/i)).toBeVisible();
    await expect.poll(() => viewerRequested).toBe(true);
    releaseViewer?.();
    await expect(viewer.getByText(/Current document/)).toBeVisible();
    await expect(viewer.getByText(/Verified content/)).toBeVisible();
    await expect(viewer.getByText(/\*\*Verified content\*\*/)).toHaveCount(0);

    const [externalPage] = await Promise.all([
      page.context().waitForEvent('page'),
      page.getByRole('button', { name: 'Open unverified source External source' }).click(),
    ]);
    await expect(externalPage).toHaveURL('https://example.com/source');
  });

  test('shows a safe error when a cited attachment cannot be loaded', async ({ page }) => {
    await page.route('**/api/v1/assistant/requests', async (route) => {
      await json(route, {
        conversation_id: 'conversation-citation-error',
        run_id: 'run-citation-error',
        route: 'qa',
        kind: 'answer',
        answer: 'See the attached source.',
        citations: [{
          source_ref: 'chunk-attachment-1',
          note_id: null,
          attachment_id: 'attachment-1',
          source_type: 'attachment',
          drive_file_id: 'drive-attachment-1',
          name: 'Research brief.pdf',
          revision_id: 'revision-2',
          url: null,
          verification: 'verified',
        }],
        approval_id: null,
        proposal: null,
        response_mode: 'notes',
      });
    });
    await page.route('**/api/v1/notes/attachments/attachment-1', async (route) => {
      await route.fulfill({ status: 403, contentType: 'application/json', body: '{}' });
    });

    const input = page.getByRole('textbox', { name: 'Assistant request' });
    await input.fill('Summarize the research brief.');
    await input.press('Enter');
    await page.getByRole('button', { name: /Research brief\.pdf/ }).click();

    const viewer = page.getByRole('dialog');
    await expect(viewer).toBeVisible();
    await expect(viewer.getByText(/unavailable|could not|failed/i)).toBeVisible();
    await expect(viewer.getByText('drive-attachment-1', { exact: true })).toHaveCount(0);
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

  test('reviews an update as a compact patch and retains Markdown in the editor', async ({ page }) => {
    const currentMarkdown = 'Full current note body that should not be shown in review';
    const markdown = '## Updated summary\n\n**Ready** for review.\n\n- Proposed item\n- Follow-up';
    await page.route('**/api/v1/assistant/approvals', async (route) => {
      await json(route, [{
        ...pendingApproval,
        proposal: {
          ...pendingApproval.proposal,
          before: { name: 'Project plan', content: currentMarkdown },
          patches: [{ operation: 'replace', section: 'Summary', content: markdown }],
          preview: '*Review* this change.',
        },
      }]);
    });
    await page.reload();

    await expect(page.getByRole('checkbox', { name: 'Select proposal Summary' })).toBeVisible();
    await expect(page.getByText('Proposed change', { exact: true })).toBeVisible();
    await expect(page.getByText('Updated summary', { exact: true })).toBeVisible();
    await expect(page.getByText('Ready', { exact: true })).toBeVisible();
    await expect(page.getByText(currentMarkdown, { exact: true })).toHaveCount(0);
    await expect(page.getByText('Current', { exact: true })).toHaveCount(0);
    await expect(page.getByText('Proposed', { exact: true })).toHaveCount(0);
    await expect(page.getByRole('button', { name: 'Edit' })).toBeVisible();

    await page.getByRole('button', { name: 'Edit' }).click();
    await expect(page.getByRole('textbox', { name: 'Proposed content' })).toHaveValue(markdown);
  });

  test('shows section-level add, replace, and remove results with action colors', async ({ page }) => {
    const currentContent = '# Project plan\n\n## Summary\nOld summary.\n### Details\nOld details.\n# Timeline\nOld timeline.';
    const makeUpdateApproval = (
      id: string,
      section: string,
      operation: 'add' | 'replace' | 'remove',
      content: string,
    ) => ({
      ...pendingApproval,
      id,
      proposal: {
        before: { name: 'Project plan', content: currentContent },
        patches: [{ section, operation, content }],
        preview: `Review ${operation} for ${section}.`,
      },
    });
    await page.route('**/api/v1/assistant/approvals', async (route) => {
      await json(route, [
        makeUpdateApproval('approval-add', 'Next steps', 'add', 'Draft the outline.'),
        makeUpdateApproval('approval-replace', 'Summary', 'replace', 'Revised summary.'),
        makeUpdateApproval('approval-remove', 'Timeline', 'remove', ''),
      ]);
    });
    await page.reload();

    const addRow = page.getByRole('checkbox', { name: 'Select proposal Next steps' }).locator('..');
    const replaceRow = page.getByRole('checkbox', { name: 'Select proposal Summary' }).locator('..');
    const removeRow = page.getByRole('checkbox', { name: 'Select proposal Timeline' }).locator('..');
    const addPill = addRow.getByTestId('proposal-action-pill');
    const replacePill = replaceRow.getByTestId('proposal-action-pill');
    const removePill = removeRow.getByTestId('proposal-action-pill');
    await expect(addPill).toHaveText('add');
    await expect(replacePill).toHaveText('replace');
    await expect(removePill).toHaveText('remove');
    await expect(addPill).toHaveCSS('background-color', 'rgb(231, 245, 232)');
    await expect(addPill).toHaveCSS('color', 'rgb(36, 107, 45)');
    await expect(removePill).toHaveCSS('background-color', 'rgb(251, 232, 229)');
    await expect(removePill).toHaveCSS('color', 'rgb(154, 51, 37)');
    await expect(replacePill).toHaveCSS('background-color', 'rgb(255, 240, 217)');
    await expect(replacePill).toHaveCSS('color', 'rgb(138, 83, 0)');

    await expect(addRow.getByText('Section does not exist yet.', { exact: true })).toBeVisible();
    await expect(addRow.getByTestId('proposal-resulting-section')).toContainText('Next steps');
    await expect(addRow.getByTestId('proposal-resulting-section')).toContainText('Draft the outline.');

    const currentSummary = replaceRow.getByTestId('proposal-current-section');
    const resultingSummary = replaceRow.getByTestId('proposal-resulting-section');
    await expect(currentSummary).toContainText('Summary');
    await expect(currentSummary).toContainText('Old summary.');
    await expect(currentSummary).toContainText('Details');
    await expect(currentSummary).toContainText('Old details.');
    await expect(currentSummary).not.toContainText('Old timeline.');
    await expect(resultingSummary).toContainText('Summary');
    await expect(resultingSummary).toContainText('Revised summary.');
    await expect(resultingSummary).not.toContainText('Old details.');
    const expectCompactHeadingBodyGap = async (preview: typeof currentSummary) => {
      const heading = preview.locator('.ai-notes-markdown > h2').first();
      const body = preview.locator('.ai-notes-markdown > p').first();
      const headingBox = await heading.boundingBox();
      const bodyBox = await body.boundingBox();
      expect(headingBox).not.toBeNull();
      expect(bodyBox).not.toBeNull();
      expect(bodyBox!.y - (headingBox!.y + headingBox!.height)).toBeLessThanOrEqual(8);
    };
    await expectCompactHeadingBodyGap(currentSummary);
    await expectCompactHeadingBodyGap(resultingSummary);
    const currentCard = replaceRow.getByText('Current section', { exact: true }).locator('..');
    const resultingCard = replaceRow.getByText('Resulting section', { exact: true }).locator('..');
    const currentCardBox = await currentCard.boundingBox();
    const resultingCardBox = await resultingCard.boundingBox();
    expect(currentCardBox).not.toBeNull();
    expect(resultingCardBox).not.toBeNull();
    expect(resultingCardBox!.y - (currentCardBox!.y + currentCardBox!.height)).toBeLessThanOrEqual(8);
    const markdownBlocks = replaceRow.locator(
      '[data-testid="proposal-current-section"] .ai-notes-markdown > h2, [data-testid="proposal-current-section"] .ai-notes-markdown > h3, [data-testid="proposal-current-section"] .ai-notes-markdown > p, [data-testid="proposal-resulting-section"] .ai-notes-markdown > h2, [data-testid="proposal-resulting-section"] .ai-notes-markdown > p',
    );
    const markdownMargins = await markdownBlocks.evaluateAll((blocks) => blocks.map((block) => {
      const style = window.getComputedStyle(block);
      return [Number.parseFloat(style.marginTop), Number.parseFloat(style.marginBottom)];
    }));
    expect(markdownMargins.length).toBeGreaterThan(0);
    expect(markdownMargins.flat().every((margin) => margin <= 6)).toBe(true);

    await expect(removeRow.getByTestId('proposal-current-section')).toContainText('Timeline');
    await expect(removeRow.getByTestId('proposal-current-section')).toContainText('Old timeline.');
    await expect(removeRow.getByTestId('proposal-resulting-section')).toHaveText('This section will be absent.');
  });

  test('shows flattened note text and replacement while warning that the patch cannot apply', async ({ page }) => {
    const flattenedContent = '## Arrays & Hashing ### 1. [Contains Duplicate](https://example.test) - [ ] **Status:** Unsolved';
    const patchContent = 'The proposed duplicate check uses a set.';
    await page.route('**/api/v1/assistant/approvals', async (route) => {
      await json(route, [{
        ...pendingApproval,
        proposal: {
          ...pendingApproval.proposal,
          before: { name: 'Problem notes', content: flattenedContent },
          patches: [{ operation: 'replace', section: 'Arrays & Hashing > Contains Duplicate', content: patchContent }],
        },
      }]);
    });
    await page.reload();

    const row = page.getByRole('checkbox', { name: /Contains Duplicate/ }).locator('..');
    await expect(row.getByText('Current note excerpt', { exact: true })).toBeVisible();
    await expect(row.getByTestId('proposal-current-section')).toContainText('Arrays & Hashing');
    await expect(row.getByTestId('proposal-current-section')).toContainText('Contains Duplicate');
    await expect(row.getByTestId('proposal-current-section')).toContainText('Status: Unsolved');
    await expect(row.getByText('Proposed replacement content', { exact: true })).toBeVisible();
    await expect(row.getByTestId('proposal-resulting-section')).toContainText(patchContent);
    await expect(row.getByTestId('proposal-cannot-apply-warning')).toHaveText(
      'This change cannot be applied because the section does not exist.',
    );
  });

  test('keeps Create proposal review free of a Current section and editable', async ({ page }) => {
    const createApproval = {
      ...pendingApproval,
      id: 'approval-create',
      operation: 'create_note',
      target_id: null,
      proposal: {
        name: 'Project brief',
        content: '## Brief\n\nA concise new note.',
        preview: 'Create a project brief.',
      },
    };
    await page.route('**/api/v1/assistant/approvals', async (route) => {
      await json(route, [createApproval]);
    });
    await page.reload();

    await expect(page.getByText('Create note proposal', { exact: true })).toBeVisible();
    await expect(page.getByRole('checkbox', { name: 'Select proposal Project brief' })).toBeVisible();
    await expect(page.getByText('Proposed note', { exact: true })).toBeVisible();
    await expect(page.getByText('Brief', { exact: true })).toBeVisible();
    await expect(page.getByText('Current', { exact: true })).toHaveCount(0);
    await expect(page.getByText('Project plan', { exact: true })).toHaveCount(0);
    await page.getByRole('button', { name: 'Edit' }).click();
    await expect(page.getByRole('textbox', { name: 'Proposed content' })).toHaveValue('## Brief\n\nA concise new note.');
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
    await page.getByText('Select one or more notes to ground assistant requests.', { exact: false }).locator('..').getByRole('button', { name: 'Close' }).click();
    const input = page.getByRole('textbox', { name: 'Assistant request' });
    await input.fill('Summarize the project plan.');
    await input.press('Enter');
    await expect(page.getByText('The project plan is ready.', { exact: true })).toBeVisible();

    await expect(page.getByRole('button', { name: 'Add to note' })).toHaveCount(0);
    expect(requests).toHaveLength(1);
    await expect(input).toHaveValue('');
    expect(requests[0]).toMatchObject({ prompt: 'Summarize the project plan.' });
  });

  test('submits Update with selected note and document context as a batch', async ({ page }) => {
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
    await page.route('**/api/v1/assistant/requests/updates', async (route) => {
      requests.push(JSON.parse(route.request().postData() ?? '{}') as Record<string, unknown>);
      await json(route, { results: [{
        conversation_id: 'conversation-update',
        run_id: 'run-update',
        route: '/update',
        kind: 'proposal',
        answer: null,
        citations: [],
        approval_id: 'approval-update',
        proposal: { preview: 'Proposal ready' },
        response_mode: 'notes',
      }] });
    });

    await page.getByRole('button', { name: 'Create' }).click();
    await page.getByRole('textbox', { name: 'Assistant request' }).fill('Create a project brief.');
    await page.getByRole('textbox', { name: 'Assistant request' }).press('Enter');
    await expect.poll(() => requests.length).toBe(1);

    await page.getByRole('button', { name: 'Add attachment' }).click();
    await page.getByRole('button', { name: 'Choose note' }).click();
    await page.getByRole('button', { name: 'Select Project plan' }).click();
    await page.getByText('Select one or more notes to ground assistant requests.', { exact: false }).locator('..').getByRole('button', { name: 'Close' }).click();
    await page.getByRole('button', { name: 'Add attachment' }).click();
    await page.getByRole('button', { name: 'Attach indexed document' }).click();
    const documentPanel = page.getByText('Choose indexed documents to attach to your next assistant request.').locator('..');
    await documentPanel.getByRole('button', { name: 'Select Research brief.pdf' }).click();
    await documentPanel.getByRole('button', { name: 'Close' }).click();
    await page.getByRole('button', { name: 'Update' }).click();
    await page.getByRole('textbox', { name: 'Assistant request' }).fill('Update the summary.');
    await page.getByRole('textbox', { name: 'Assistant request' }).press('Enter');
    await expect.poll(() => requests.length).toBe(2);
    expect(requests[0]).toMatchObject({ route: '/create', prompt: 'Create a project brief.' });
    expect(requests[1]).toMatchObject({
      prompt: 'Update the summary.',
      note_ids: ['note-1'],
      attachment_ids: ['attachment-1'],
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
    await expect(page.getByRole('alert')).toContainText('Image added favicon.png added to the assistant.');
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
    let decisionPayload: Record<string, unknown> | null = null;
    await page.route('**/api/v1/assistant/approvals/group-decision', async (route) => {
      decisionPayload = JSON.parse(route.request().postData() ?? '{}') as Record<string, unknown>;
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
    await page.getByRole('button', { name: 'Apply selected changes' }).click();
    await expect(page.getByText('Selected changes applied', { exact: true })).toBeVisible();
    await expect.poll(() => decisionMade).toBe(true);
    expect(decisionPayload).toMatchObject({
      reviewed_approval_ids: ['approval-1'],
      selected_approval_ids: ['approval-1'],
      decision: 'approve_selected_reject_unselected',
    });
  });

  test('lets add proposals target an existing section or enter a new heading', async ({ page }) => {
    let editedPayload: Record<string, unknown> | null = null;
    await page.route('**/api/v1/assistant/approvals', async (route) => {
      await json(route, [addApproval]);
    });
    await page.route('**/api/v1/assistant/approvals/approval-1/proposal', async (route) => {
      editedPayload = JSON.parse(route.request().postData() ?? '{}') as Record<string, unknown>;
      await json(route, { ...addApproval, edited_proposal: { ...addApproval.proposal, patches: [{ ...addApproval.proposal.patches[0], ...editedPayload }] } });
    });
    await page.reload();
    await page.getByRole('button', { name: 'Edit' }).click();
    await expect(page.getByRole('button', { name: 'Summary' })).toBeVisible();
    await page.getByRole('button', { name: 'Summary' }).click();
    await page.getByRole('textbox', { name: 'Proposed content' }).fill('Append under summary.');
    await page.getByRole('button', { name: 'Save edit' }).click();
    await expect.poll(() => editedPayload).toMatchObject({
      content: 'Append under summary.',
      section: 'Summary',
    });
  });

  test('applies only checked proposals and rejects unchecked proposals', async ({ page }) => {
    const secondApproval = {
      ...pendingApproval,
      id: 'approval-2',
      proposal: {
        ...pendingApproval.proposal,
        patches: [{ operation: 'replace', section: 'Timeline', content: 'Updated timeline' }],
      },
    };
    let decisionPayload: Record<string, unknown> | null = null;
    await page.route('**/api/v1/assistant/approvals', async (route) => {
      await json(route, [pendingApproval, secondApproval]);
    });
    await page.route('**/api/v1/assistant/approvals/group-decision', async (route) => {
      decisionPayload = JSON.parse(route.request().postData() ?? '{}') as Record<string, unknown>;
      await json(route, []);
    });
    await page.reload();

    await expect(page.getByRole('checkbox', { name: 'Select proposal Summary' })).toBeVisible();
    await expect(page.getByRole('checkbox', { name: 'Select proposal Timeline' })).toBeVisible();
    await page.getByRole('checkbox', { name: 'Select proposal Timeline' }).click();
    let confirmationMessage = '';
    page.once('dialog', (dialog) => {
      confirmationMessage = dialog.message();
      void dialog.accept();
    });
    await page.getByRole('button', { name: 'Apply selected changes' }).click();
    await expect.poll(() => confirmationMessage).toContain('1 unchecked change(s) will be rejected');
    await expect.poll(() => decisionPayload).toMatchObject({
      reviewed_approval_ids: ['approval-1', 'approval-2'],
      selected_approval_ids: ['approval-1'],
      decision: 'approve_selected_reject_unselected',
    });
  });

  test('Clear confirms rejection of the whole proposal group without a note write', async ({ page }) => {
    const secondApproval = {
      ...pendingApproval,
      id: 'approval-2',
      proposal: {
        ...pendingApproval.proposal,
        patches: [{ operation: 'replace', section: 'Timeline', content: 'Updated timeline' }],
      },
    };
    let decisionPayload: Record<string, unknown> | null = null;
    let decisionMade = false;
    const noteWrites: string[] = [];
    await page.route('**/api/v1/assistant/approvals', async (route) => {
      await json(route, decisionMade ? [] : [pendingApproval, secondApproval]);
    });
    await page.route('**/api/v1/assistant/approvals/group-decision', async (route) => {
      decisionPayload = JSON.parse(route.request().postData() ?? '{}') as Record<string, unknown>;
      decisionMade = true;
      await json(route, []);
    });
    await page.route('**/api/v1/notes/note-1', async (route) => {
      if (route.request().method() !== 'GET') noteWrites.push(route.request().method());
      await json(route, { ...notes[0], content: 'Current project plan' });
    });
    await page.reload();

    await expect(page.getByRole('button', { name: 'Select all' })).toBeVisible();
    let confirmationMessage = '';
    page.once('dialog', (dialog) => {
      confirmationMessage = dialog.message();
      void dialog.accept();
    });
    await page.getByRole('button', { name: /Clear( group)?/i }).click();

    await expect.poll(() => confirmationMessage).toMatch(/reject all/i);
    await expect.poll(() => decisionPayload).toMatchObject({
      reviewed_approval_ids: ['approval-1', 'approval-2'],
      selected_approval_ids: [],
      decision: 'approve_selected_reject_unselected',
    });
    expect(noteWrites).toEqual([]);
    await expect(page.getByRole('button', { name: 'Select all' })).toHaveCount(0);
  });

  test('refreshes a stale Clear group and asks the user to review before confirming again', async ({ page }) => {
    const secondApproval = {
      ...pendingApproval,
      id: 'approval-2',
      proposal: {
        ...pendingApproval.proposal,
        patches: [{ operation: 'replace', section: 'Timeline', content: 'Updated timeline' }],
      },
    };
    let approvalReads = 0;
    let decisionRequests = 0;
    await page.route('**/api/v1/assistant/approvals', async (route) => {
      approvalReads += 1;
      await json(route, approvalReads === 1 ? [pendingApproval, secondApproval] : [pendingApproval]);
    });
    await page.route('**/api/v1/assistant/approvals/group-decision', async (route) => {
      decisionRequests += 1;
      await json(route, { message: 'This item changed. Refresh and try again.' }, 409);
    });
    await page.reload();

    await expect(page.getByRole('button', { name: 'Select all' })).toBeVisible();
    page.once('dialog', (dialog) => void dialog.accept());
    await page.getByRole('button', { name: /Clear( group)?/i }).click();

    await expect(page.getByText('The proposal group changed. Review the refreshed proposals and confirm again.')).toBeVisible();
    await expect(page.getByRole('checkbox', { name: 'Select proposal Timeline' })).toHaveCount(0);
    await expect.poll(() => approvalReads).toBe(2);
    expect(decisionRequests).toBe(1);
  });

  test('shows note loading, ignores an older note response, and closes the reader', async ({ page }) => {
    const secondNote = {
      ...notes[0],
      id: 'note-2',
      drive_file_id: 'drive-note-2',
      name: 'Roadmap',
      content: '# Roadmap',
    };
    let releaseFirstNote: (() => void) | undefined;
    let noteListRequestSeen = false;
    await page.route(/\/api\/v1\/notes\?include_trashed=/, async (route) => {
      noteListRequestSeen = true;
      await json(route, [...notes, secondNote]);
    });
    await page.route('**/api/v1/notes/*/conversations', async (route) => {
      await json(route, []);
    });
    await page.route('**/api/v1/notes/note-1', async (route) => {
      await new Promise<void>((resolve) => { releaseFirstNote = resolve; });
      await json(route, { ...notes[0], content: '# Older note response' });
    });
    await page.route('**/api/v1/notes/note-2', async (route) => {
      await json(route, { ...secondNote, content: '# Latest roadmap' });
    });

    await page.reload();
    await expect.poll(() => noteListRequestSeen).toBe(true);
    await page.getByRole('button', { name: 'Show notes' }).click();
    await expect(page.getByText('Roadmap', { exact: true })).toBeVisible();
    await page.getByText('Project plan', { exact: true }).click();
    const reader = page.getByRole('dialog').last();
    const closeButton = reader.getByRole('button', { name: 'Close' });
    await expect(closeButton).toBeVisible();
    await expect(page.getByText(/loading note/i)).toBeVisible();
    const readerBounds = await reader.boundingBox();
    expect(readerBounds).not.toBeNull();
    expect(readerBounds!.height).toBeGreaterThanOrEqual((page.viewportSize()?.height ?? 0) * 0.9);
    await closeButton.click();

    await expect(page.getByRole('dialog')).toHaveCount(0);
    await expect(page.getByText('Notes', { exact: true })).toHaveCount(0);
    await expect(page.getByText('Notes workspace', { exact: true })).toBeVisible();

    await page.getByRole('button', { name: 'Show notes' }).click();
    await expect(page.getByText('Notes', { exact: true })).toBeVisible();
    await page.getByText('Roadmap', { exact: true }).click();
    await expect(page.getByText('Latest roadmap', { exact: true })).toBeVisible();
    releaseFirstNote?.();
    await expect(page.getByText('Latest roadmap', { exact: true })).toBeVisible();
    await expect(page.getByText('Older note response', { exact: true })).toHaveCount(0);
    await page.getByRole('dialog').last().getByRole('button', { name: 'Close' }).click();
    await expect(page.getByRole('dialog')).toHaveCount(0);
    await expect(page.getByText('Notes', { exact: true })).toHaveCount(0);
    await expect(page.getByText('Notes workspace', { exact: true })).toBeVisible();
    await expect(page.getByText('Latest roadmap', { exact: true })).toHaveCount(0);
    await page.getByRole('button', { name: 'Show notes' }).click();
    await expect(page.getByText('Notes', { exact: true })).toBeVisible();
    await expect(page.getByText('Roadmap', { exact: true })).toBeVisible();
  });

  test('opens note conversations in a right drawer and preserves the note when it closes', async ({ page }) => {
    await page.route('**/api/v1/notes/note-1', async (route) => {
      await json(route, { ...notes[0], content: '# Persistent project plan\n\nKeep this note visible.' });
    });
    await page.route('**/api/v1/notes/note-1/conversations', async (route) => {
      await json(route, [{
        id: 'conversation-linked',
        title: 'Planning discussion',
        created_at: '2026-01-02T00:00:00Z',
        updated_at: '2026-01-02T00:00:00Z',
        messages: [
          { id: 'message-user', role: 'user', content: 'Summarize the project plan.', created_at: '2026-01-02T00:00:00Z' },
          { id: 'message-assistant', role: 'assistant', content: 'The plan is ready for review.', created_at: '2026-01-02T00:00:01Z' },
        ],
      }]);
    });

    await page.getByRole('button', { name: 'Show notes' }).click();
    await page.getByText('Project plan', { exact: true }).click();
    const reader = page.getByRole('dialog').last();
    await expect(reader.getByText('Persistent project plan', { exact: false })).toBeVisible();

    const readerClose = reader.getByRole('button', { name: 'Close' });
    const openConversations = reader.getByRole('button', { name: 'Open conversations' });
    await expect(readerClose).toBeVisible();
    await expect(openConversations).toBeVisible();
    expect(await readerClose.evaluate(
      (button, openButton) => button.parentElement === openButton.parentElement,
      await openConversations.elementHandle(),
    )).toBe(true);
    await expect(reader.getByRole('button')).toHaveCount(2);

    await openConversations.click();
    const drawer = page.getByRole('dialog', { name: 'Conversations' });
    await expect(drawer).toBeVisible();
    await expect(drawer.getByText('Planning discussion', { exact: true })).toBeVisible();

    await drawer.getByRole('button', { name: /Planning discussion.*2 messages.*Open conversation/ }).click();
    await expect(drawer.getByText('Summarize the project plan.', { exact: true })).toBeVisible();
    await expect(drawer.getByText('The plan is ready for review.', { exact: true })).toBeVisible();
    await drawer.getByRole('button', { name: 'Close conversation' }).click();
    await expect(drawer.getByText('Summarize the project plan.', { exact: true })).toHaveCount(0);

    await drawer.getByRole('button', { name: 'Close conversations' }).click();
    await expect(page.getByText('Persistent project plan', { exact: false })).toBeVisible();
    await expect(reader.getByRole('button', { name: 'Open conversations' })).toBeVisible();
    await expect(page.getByText('Keep this note visible.', { exact: true })).toBeVisible();
  });

  test('keeps assistant request context visible while the API is pending', async ({ page }) => {
    let releaseRequest: (() => void) | undefined;
    await page.route('**/api/v1/assistant/requests', async (route) => {
      await new Promise<void>((resolve) => { releaseRequest = resolve; });
      await json(route, {
        conversation_id: 'conversation-pending',
        run_id: 'run-pending',
        route: 'qa',
        kind: 'answer',
        answer: 'The requested context is ready.',
        citations: [],
        approval_id: null,
        proposal: null,
        response_mode: 'notes',
      });
    });

    const input = page.getByRole('textbox', { name: 'Assistant request' });
    await input.fill('Summarize the selected workspace context.');
    await input.press('Enter');
    await expect(page.getByText(/Preparing your response/i)).toBeVisible();
    await expect(page.getByText('Sending assistant request…', { exact: true })).toBeVisible();
    await expect(input).toHaveValue('Summarize the selected workspace context.');
    await expect(page.getByRole('button', { name: 'Send assistant request' })).toBeDisabled();

    releaseRequest?.();
    await expect(page.getByText('The requested context is ready.', { exact: true })).toBeVisible();
  });

  test('submits Update without a selected note directly to the batch endpoint', async ({ page }) => {
    let assistantPayload: Record<string, unknown> | null = null;
    await page.route('**/api/v1/assistant/requests/updates', async (route) => {
      assistantPayload = JSON.parse(route.request().postData() ?? '{}') as Record<string, unknown>;
      await json(route, { results: [{
        conversation_id: 'conversation-update-pending',
        run_id: 'run-update-pending',
        route: 'update',
        kind: 'proposal',
        answer: null,
        citations: [],
        approval_id: 'approval-update-pending',
        proposal: { preview: 'The update is ready for review.' },
        response_mode: 'notes',
      }] });
    });

    await page.getByRole('button', { name: 'Add attachment' }).click();
    await page.getByRole('button', { name: 'Update', exact: true }).click();
    const input = page.getByRole('textbox', { name: 'Assistant request' });
    await input.fill('Update the project summary.');
    await input.press('Enter');

    await expect(page.getByText('1 update proposal ready', { exact: true })).toBeVisible();
    await expect.poll(() => assistantPayload).toMatchObject({
      note_ids: [],
      prompt: 'Update the project summary.',
    });
  });

  test('signing out clears the local application session token', async ({ page }) => {
    await page.getByRole('button', { name: /sign out|log out/i }).click();

    await expect(page.getByRole('button', { name: 'Connect Google Drive' })).toBeVisible();
    await expect.poll(() => page.evaluate(() =>
      window.sessionStorage.getItem('ai-notes-session-token'),
    )).toBeNull();
    await expect(page.getByText('Notes workspace', { exact: true })).toHaveCount(0);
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
    if (path === '/api/v1/mcp/connections') return json(route, []);
    if (path === '/api/v1/assistant/user/ai-preferences') {
      return json(route, {
        schema_version: 1,
        revision: 1,
        llm: { enabled_models: {} },
        ocr: { tier: 'fast' },
        available_models: [
          ...groqModels.map((model) => ({ provider: 'groq', model, supports_vision: model === 'qwen/qwen3.8-27b', configured: false, enabled: false })),
          ...geminiModels.map((model) => ({ provider: 'gemini', model, supports_vision: false, configured: false, enabled: false })),
          ...nvidiaModels.map((model) => ({ provider: 'nvidia_nim', model, supports_vision: false, configured: false, enabled: false })),
          ...openrouterModels.map((model) => ({ provider: 'openrouter', model, supports_vision: false, configured: false, enabled: false })),
        ],
      });
    }
    if (path === '/api/v1/internal/logs') return json(route, []);
    if (path === '/api/v1/internal/logs/filters') return json(route, { services: [], api_paths: [], actors: [] });
    return json(route, {});
  });
}

async function json(route: Route, body: unknown, status = 200): Promise<void> {
  await route.fulfill({ status, contentType: 'application/json', body: JSON.stringify(body) });
}

function escapeRegExp(value: string): string {
  return value.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
}
