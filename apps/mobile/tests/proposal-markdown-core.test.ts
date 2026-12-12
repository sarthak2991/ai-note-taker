import { describe, expect, it } from 'vitest';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';

type InlineNode = { type: string; [key: string]: unknown };
type BlockNode = { type: string; [key: string]: unknown };
type ProposalMarkdownCore = {
  parse: (source: string) => BlockNode[];
  safeUrl: (value: string) => string | null;
};

// Vercel builds apps/mobile without sibling apps/api, so mobile bundles its
// own copy and verifies it remains byte-for-byte aligned with the API asset.
const markdown = require('../src/proposal-markdown/proposal-markdown-core.js') as ProposalMarkdownCore;
const mobileCorePath = fileURLToPath(new URL('../src/proposal-markdown/proposal-markdown-core.js', import.meta.url));
const apiCorePath = fileURLToPath(new URL('../../api/src/ai_notes/static/proposal-markdown-core.js', import.meta.url));

describe('shared proposal Markdown parser', () => {
  it('keeps the deployable mobile parser identical to the API review parser', () => {
    expect(readFileSync(mobileCorePath, 'utf8')).toBe(readFileSync(apiCorePath, 'utf8'));
  });

  it('parses the canonical proposal fixture into the supported shared node types', () => {
    const source = [
      '# Heading',
      '',
      'A **bold** and *italic* sentence with ~~removed~~, `code`, [docs](https://example.test/docs), and $x^2$.',
      '',
      '- first item',
      '- second item',
      '',
      '1. ordered item',
      '',
      '> quoted text',
      '',
      '```ts',
      'const ready = true;',
      '```',
      '',
      '$$',
      '\\frac{a}{b}',
      '$$',
      '',
      '| Name | Value |',
      '| --- | ---: |',
      '| status | ready |',
    ].join('\n');

    const blocks = markdown.parse(source);
    expect(blocks.map(block => block.type)).toEqual([
      'heading', 'paragraph', 'list', 'list', 'blockquote', 'codeBlock', 'mathBlock', 'table',
    ]);
    expect(blocks[0]).toMatchObject({ type: 'heading', depth: 1, children: [{ type: 'text', value: 'Heading' }] });

    const paragraph = blocks[1].children as InlineNode[];
    expect(paragraph.map(node => node.type)).toEqual([
      'text', 'strong', 'text', 'emphasis', 'text', 'delete', 'text', 'code', 'text', 'link', 'text', 'math', 'text',
    ]);
    expect(paragraph[9]).toMatchObject({
      type: 'link',
      url: 'https://example.test/docs',
      children: [{ type: 'text', value: 'docs' }],
    });
    expect(paragraph[11]).toEqual({ type: 'math', value: 'x^2', display: false });
    expect(blocks[2]).toMatchObject({ type: 'list', ordered: false, items: [{ type: 'listItem' }, { type: 'listItem' }] });
    expect(blocks[3]).toMatchObject({ type: 'list', ordered: true, start: 1 });
    expect(blocks[4]).toMatchObject({ type: 'blockquote', children: [{ type: 'paragraph' }] });
    expect(blocks[5]).toMatchObject({ type: 'codeBlock', language: 'ts', value: 'const ready = true;' });
    expect(blocks[6]).toEqual({ type: 'mathBlock', value: '\\frac{a}{b}' });
    expect(blocks[7]).toMatchObject({
      type: 'table',
      headers: [[{ type: 'text', value: 'Name' }], [{ type: 'text', value: 'Value' }]],
      align: [null, 'right'],
    });
  });

  it('keeps unsafe link targets inert while accepting safe relative and web URLs', () => {
    expect(markdown.safeUrl('https://example.test/path')).toBe('https://example.test/path');
    expect(markdown.safeUrl('/notes/one')).toBe('/notes/one');
    expect(markdown.safeUrl('mailto:help@example.test')).toBe('mailto:help@example.test');
    expect(markdown.safeUrl('javascript:alert(1)')).toBeNull();
    expect(markdown.safeUrl('data:text/html,<script>alert(1)</script>')).toBeNull();
    expect(markdown.safeUrl('//external.example.test/image.png')).toBeNull();
  });

  it('retains raw HTML as text and represents images as safe alt text nodes', () => {
    const [paragraph] = markdown.parse('<script>alert(1)</script> ![photo](https://images.example.test/p.png)');
    const children = paragraph.children as InlineNode[];
    expect(children[0]).toEqual({ type: 'text', value: '<script>alert(1)</script> ' });
    expect(children[1]).toMatchObject({ type: 'image', alt: 'photo', url: 'https://images.example.test/p.png' });
  });
});
