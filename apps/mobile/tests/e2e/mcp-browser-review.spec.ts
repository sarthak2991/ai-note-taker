/// <reference types="node" />
import { execFileSync } from 'node:child_process';
import { readFileSync } from 'node:fs';
import path from 'node:path';
import { expect, test } from '@playwright/test';
import { CANONICAL_PROPOSAL_MARKDOWN } from '../proposal-markdown-fixture';

test('secure browser review renders headings and submits selected edits', async ({ page }) => {
  const root = path.resolve(process.cwd(), '../..');
  const html = execFileSync(path.join(root, '.venv/bin/python'), ['-c', `
import ast, pathlib, sys
tree = ast.parse(pathlib.Path(sys.argv[1]).read_text())
function = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == 'get_browser_review_page')
body = next(n for n in ast.walk(function) if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'body' for t in n.targets))
value = body.value
while isinstance(value, ast.Call):
    value = value.func.value
print(ast.literal_eval(value))
`, path.join(root, 'apps/api/src/ai_notes/api/routes/mcp_review.py')], { encoding: 'utf8' }).replace(
    '__PROPOSAL_MARKDOWN_CORE__',
    readFileSync(path.join(root, 'apps/api/src/ai_notes/static/proposal-markdown-core.js'), 'utf8'),
  ).replace(
    '__PROPOSAL_PRESENTATION_CORE__',
    readFileSync(path.join(root, 'apps/api/src/ai_notes/static/proposal-presentation-core.js'), 'utf8'),
  );
  const base = '/api/v1/mcp/reviews/capability';
  await page.goto('about:blank');
  await page.evaluate((canonicalPreview) => {
    (window as unknown as { submitted: Record<string, unknown>[] }).submitted = [];
    window.fetch = async (input, init) => {
      if (String(input).endsWith('/page-data')) return { ok: true, json: async () => ({
        csrf_token: 'csrf',
        approvals: [{ id: 'approval-1', status: 'pending', target_id: 'note-1', operation: 'add',
          proposal: { name: 'Note', preview: canonicalPreview, content: 'Original',
            before: { name: 'Note', content: '# Summary\n\nCurrent' },
            patches: [{ operation: 'add', section: 'Summary', content: 'Original' }] } }],
      }) } as Response;
      (window as unknown as { submitted: Record<string, unknown>[] }).submitted.push(JSON.parse(init?.body as string));
      return { ok: true, json: async () => ({ status: 'completed' }) } as Response;
    };
  }, CANONICAL_PROPOSAL_MARKDOWN);
  const harness = `<base href="http://review.test/">${html.replaceAll('__NONCE__', 'playwright-nonce').replace('__BASE__', JSON.stringify(`http://review.test${base}`))}`;
  await page.setContent(harness);

  await expect(page.locator('.helper h1')).toHaveText('Summary');
  await expect(page.locator('.helper strong')).toHaveText('Ready');
  await expect(page.locator('.helper')).toContainText('unsafe');
  await expect(page.locator('.helper')).toContainText('[Image: photo]');
  await expect(page.locator('.helper math msup')).toHaveCount(1);
  await expect(page.locator('.helper math mfrac')).toHaveCount(1);
  await expect(page.locator('.helper ul li')).toHaveCount(2);
  await expect(page.locator('.helper th.align-left')).toHaveText('Name');
  await expect(page.locator('.helper td.align-right')).toHaveText('ready');
  await expect(page.locator('.helper a[href^="javascript:"]')).toHaveCount(0);
  await expect(page.locator('.helper img')).toHaveCount(0);
  await page.getByRole('checkbox', { name: 'Select proposal Summary' }).check();
  await page.getByRole('button', { name: 'Edit' }).click();
  await page.getByRole('textbox', { name: 'Section heading' }).fill('Summary');
  await page.getByRole('textbox', { name: 'Proposed content' }).fill('Edited content');
  page.on('dialog', dialog => dialog.accept());
  await page.getByRole('button', { name: 'Apply selected changes' }).click();

  await expect(page.locator('#status')).toHaveText('Decision completed.');
  const posted = await page.evaluate(() => (window as unknown as { submitted: Record<string, unknown>[] }).submitted);
  expect(posted).toHaveLength(1);
  expect(posted[0]).toMatchObject({
    reviewed_approval_ids: ['approval-1'],
    selected_approval_ids: ['approval-1'],
    edits: [{ approval_id: 'approval-1', section: 'Summary', content: 'Edited content' }],
  });
});
