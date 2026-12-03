/// <reference types="node" />
import { execFileSync } from 'node:child_process';
import path from 'node:path';
import { expect, test } from '@playwright/test';

test('MCP proposal previews display readable Markdown while edits retain the source', async ({ page }) => {
  const root = path.resolve(process.cwd(), '../..');
  const html = execFileSync(path.join(root, '.venv/bin/python'), ['-c', `
import ast, pathlib, sys
tree = ast.parse(pathlib.Path(sys.argv[1]).read_text())
function = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == 'add_to_notes_review_app')
print(ast.literal_eval(next(n for n in function.body if isinstance(n, ast.Return)).value))
`, path.join(root, 'apps/api/src/ai_notes/mcp/server.py')], { encoding: 'utf8' });

  await page.goto('/');
  await page.evaluate(() => {
    (window as unknown as { openai: unknown }).openai = {
      toolOutput: { proposals: [{ approval_id: 'proposal-1', proposal: {
        preview: '# Summary\n\n**Ready** for *review*.\n- [Guide](https://example.com)',
        content: '## Draft\n\n**Original** content',
      } }] },
    };
  });
  await page.setContent(html);

  const preview = page.locator('article p');
  await expect(preview).toContainText('Summary');
  await expect(preview).toContainText('Ready for review.');
  await expect(preview).toContainText('Guide');
  await expect(preview).not.toContainText('**');
  await expect(preview).not.toContainText('# Summary');
  await expect(preview).not.toContainText('[Guide]');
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
`, path.join(root, 'apps/api/src/ai_notes/mcp/server.py')], { encoding: 'utf8' });
  const content = 'Result: $x^2$ and $$\\frac{a}{b}$$';
  await page.goto('/');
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
