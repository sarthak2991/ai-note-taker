import { describe, expect, it } from 'vitest';
import { markdownText } from '../src/components/markdown-text';

describe('readable Markdown text', () => {
  it('converts headings, emphasis, lists, links, and task items', () => {
    expect(markdownText('# Summary\n\n**Ready** for *review*.\n- [Guide](https://example.com)\n- [x] Done'))
      .toBe('Summary\n\nReady for review.\n• Guide\n☑ Done');
  });

  it('preserves literal Markdown inside code and ordinary underscores', () => {
    expect(markdownText('`**literal**` and snake_case\n```js\n# literal\n```'))
      .toBe('**literal** and snake_case\n# literal');
  });

  it('makes formulas readable in the native fallback', () => {
    expect(markdownText('Energy is $E=mc^2$ and $$\\frac{a}{b}$$'))
      .toBe('Energy is E=mc² and a⁄b');
  });
});
