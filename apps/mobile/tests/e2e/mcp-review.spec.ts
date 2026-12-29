/// <reference types="node" />
import { execFileSync } from 'node:child_process';
import { readFileSync } from 'node:fs';
import path from 'node:path';
import { expect, test } from '@playwright/test';
import { CANONICAL_PROPOSAL_MARKDOWN } from '../proposal-markdown-fixture';

test('MCP proposal previews display readable Markdown while edits retain the source', async ({ page }) => {
  const root = path.resolve(process.cwd(), '../..');
  const html = execFileSync(path.join(root, '.venv/bin/python'), ['-c', `
import ast, pathlib, sys
tree = ast.parse(pathlib.Path(sys.argv[1]).read_text())
function = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == 'add_to_notes_review_app')
print(ast.literal_eval(next(n for n in function.body if isinstance(n, ast.Return)).value))
`, path.join(root, 'apps/api/src/ai_notes/mcp/server.py')], { encoding: 'utf8' }).replace(
    '__PROPOSAL_MARKDOWN_CORE__',
    readFileSync(path.join(root, 'apps/api/src/ai_notes/static/proposal-markdown-core.js'), 'utf8'),
  ).replace(
    '__PROPOSAL_PRESENTATION_CORE__',
    readFileSync(path.join(root, 'apps/api/src/ai_notes/static/proposal-presentation-core.js'), 'utf8'),
  );
  expect(html).not.toContain('innerHTML');

  await page.goto('about:blank');
  await page.evaluate((preview) => {
    (window as unknown as { openai: unknown }).openai = {
      toolOutput: { browser_url: 'https://notes.example.test/api/v1/mcp/reviews/capability/page', proposals: [{ approval_id: 'proposal-1', proposal: {
        preview,
        content: '## Draft\n\n**Original** content',
      } }] },
    };
  }, CANONICAL_PROPOSAL_MARKDOWN);
  await page.setContent(html);

  const preview = page.locator('article .preview');
  await expect(preview).toContainText('Summary');
  await expect(preview).toContainText('Ready for review.');
  await expect(preview.locator('del')).toHaveText('Draft');
  await expect(preview).toContainText('Guide');
  await expect(preview).not.toContainText('**');
  await expect(preview).not.toContainText('# Summary');
  await expect(preview).not.toContainText('[Guide]');
  await expect(preview.locator('a[href="https://example.com"]')).toHaveAttribute('rel', 'noopener noreferrer');
  await expect(preview.locator('a[href^="javascript:"]')).toHaveCount(0);
  await expect(preview).toContainText('[Image: Guide photo]');
  await expect(preview.locator('img')).toHaveCount(0);
  await expect(preview.locator('math msup')).toHaveCount(1);
  await expect(preview.locator('math mfrac')).toHaveCount(1);
  await expect(preview.locator('ul li')).toHaveCount(2);
  await expect(preview.locator('th.align-left')).toHaveText('Name');
  await expect(preview.locator('td.align-right')).toHaveText('ready');
  await expect(page.getByRole('link', { name: 'Open secure review' }))
    .toHaveAttribute('href', 'https://notes.example.test/api/v1/mcp/reviews/capability/page');
  await page.getByRole('button', { name: 'Edit' }).click();
  await expect(page.getByRole('textbox', { name: 'Proposed content' }))
    .toHaveValue('## Draft\n\n**Original** content');
});

test('MCP review renders mathematics and retains raw formulas in the editor', async ({ page }) => {
  const root = path.resolve(process.cwd(), '../..');
  const html = execFileSync(path.join(root, '.venv/bin/python'), ['-c', `
import ast, pathlib, sys
tree = ast.parse(pathlib.Path(sys.argv[1]).read_text())
function = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == 'add_to_notes_review_app')
print(ast.literal_eval(next(n for n in function.body if isinstance(n, ast.Return)).value))
`, path.join(root, 'apps/api/src/ai_notes/mcp/server.py')], { encoding: 'utf8' }).replace(
    '__PROPOSAL_MARKDOWN_CORE__',
    readFileSync(path.join(root, 'apps/api/src/ai_notes/static/proposal-markdown-core.js'), 'utf8'),
  );
  const content = 'Result: $x^2$ and $$\\frac{a}{b}$$';
  await page.goto('about:blank');
  await page.evaluate((value) => {
    (window as unknown as { openai: unknown }).openai = {
      toolOutput: { proposals: [{ approval_id: 'proposal-1', proposal: { preview: value, content: value } }] },
    };
  }, content);
  await page.setContent(html);

  await expect(page.locator('math msup')).toHaveCount(1);
  await expect(page.locator('math mfrac')).toHaveCount(1);
  await page.getByRole('button', { name: 'Edit' }).click();
  await expect(page.getByRole('textbox', { name: 'Proposed content' })).toHaveValue(content);
});

test('MCP App Edit saves selected proposal changes before confirmation', async ({ page }) => {
  const root = path.resolve(process.cwd(), '../..');
  const html = execFileSync(path.join(root, '.venv/bin/python'), ['-c', `
import ast, pathlib, sys
tree = ast.parse(pathlib.Path(sys.argv[1]).read_text())
function = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == 'add_to_notes_review_app')
print(ast.literal_eval(next(n for n in function.body if isinstance(n, ast.Return)).value))
`, path.join(root, 'apps/api/src/ai_notes/mcp/server.py')], { encoding: 'utf8' }).replace(
    '__PROPOSAL_MARKDOWN_CORE__',
    readFileSync(path.join(root, 'apps/api/src/ai_notes/static/proposal-markdown-core.js'), 'utf8'),
  );
  await page.goto('about:blank');
  await page.evaluate(() => {
    (window as unknown as { calls: Array<{ name: string; args: Record<string, unknown> }> }).calls = [];
    (window as unknown as { openai: unknown }).openai = {
      toolOutput: {
        session_id: 'session-1',
        browser_url: 'https://notes.example.test/api/v1/mcp/reviews/capability/page',
        proposals: [{ approval_id: 'proposal-1', proposal: {
          operation: 'update_note',
          preview: '## Summary\n\nOriginal preview',
          content: 'Original content',
          before: { name: 'Plan', content: '# Plan\n## Summary\nExisting summary.\n# Next\nKeep this.' },
          patches: [{ operation: 'add', section: 'Summary', content: 'Original content' }],
        } }],
      },
      callTool: async (name: string, args: Record<string, unknown>) => {
        (window as unknown as { calls: Array<{ name: string; args: Record<string, unknown> }> }).calls.push({ name, args });
        if (args.action === 'prepare_confirmation') return { confirmation_token: 'one-use' };
        if (args.action === 'edit') return { status: 'proposal_saved' };
        return { status: 'completed' };
      },
    };
  });
  await page.setContent(html);

  await expect(page.locator('article p')).toHaveText('Summary\n\nOriginal preview');
  await expect(page.locator('article')).toContainText('Current section');
  await expect(page.locator('article')).toContainText('Resulting section');
  await expect(page.locator('article .comparison')).toContainText('Existing summary.');
  await page.getByRole('checkbox').check();
  await page.getByRole('button', { name: 'Edit' }).click();
  await page.getByRole('textbox', { name: 'Proposed content' }).fill('Edited content');
  await page.getByRole('button', { name: 'Edit' }).click();
  expect(await page.evaluate(() => (window as unknown as { calls: unknown[] }).calls)).toHaveLength(0);
  page.on('dialog', dialog => dialog.accept());
  await page.getByRole('button', { name: 'Approve selected' }).click();
  await expect.poll(() => page.evaluate(() => (window as unknown as { calls: unknown[] }).calls.length)).toBe(3);
  const calls = await page.evaluate(() => (window as unknown as { calls: Array<{ name: string; args: Record<string, unknown> }> }).calls);
  expect(calls[0]).toMatchObject({
    name: 'review_add_to_notes',
    args: {
      session_id: 'session-1',
      action: 'edit',
      approval_id: 'proposal-1',
      content: 'Edited content',
      section: 'Summary',
    },
  });

  expect(calls.map(call => call.args.action)).toEqual(['edit', 'prepare_confirmation', undefined]);
});

test('MCP App does not prepare confirmation when saving an edit fails', async ({ page }) => {
  const root = path.resolve(process.cwd(), '../..');
  const html = execFileSync(path.join(root, '.venv/bin/python'), ['-c', `
import ast, pathlib, sys
tree = ast.parse(pathlib.Path(sys.argv[1]).read_text())
function = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == 'add_to_notes_review_app')
print(ast.literal_eval(next(n for n in function.body if isinstance(n, ast.Return)).value))
`, path.join(root, 'apps/api/src/ai_notes/mcp/server.py')], { encoding: 'utf8' });
  await page.goto('about:blank');
  await page.evaluate(() => {
    (window as unknown as { calls: Array<{ name: string; args: Record<string, unknown> }> }).calls = [];
    (window as unknown as { openai: unknown }).openai = {
      toolOutput: { session_id: 'session-1', proposals: [{ approval_id: 'proposal-1', proposal: {
        operation: 'create_note', name: 'Draft', preview: 'Draft', content: 'Original',
      } }] },
      callTool: async (name: string, args: Record<string, unknown>) => {
        (window as unknown as { calls: Array<{ name: string; args: Record<string, unknown> }> }).calls.push({ name, args });
        throw new Error('edit rejected');
      },
    };
  });
  await page.setContent(html);
  await page.getByRole('checkbox').check();
  await page.getByRole('button', { name: 'Edit' }).click();
  await page.getByRole('textbox', { name: 'Proposed content' }).fill('Changed');
  await page.getByRole('button', { name: 'Edit' }).click();
  page.on('dialog', dialog => dialog.accept());
  await page.getByRole('button', { name: 'Approve selected' }).click();
  await expect(page.locator('#status')).toContainText('edit rejected');
  const calls = await page.evaluate(() => (window as unknown as { calls: Array<{ name: string; args: Record<string, unknown> }> }).calls);
  expect(calls).toHaveLength(1);
  expect(calls[0].args.action).toBe('edit');
});
