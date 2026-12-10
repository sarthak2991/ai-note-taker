import { describe, expect, it, vi } from 'vitest';

const { renderToStaticMarkup } = require('react-dom/server') as {
  renderToStaticMarkup: (element: React.ReactNode) => string;
};

vi.mock('react-native', () => ({
  Platform: { OS: 'web' },
  Text: () => null,
}));

import { MarkdownText } from '../src/components/MarkdownText';

describe('MarkdownText web block spacing', () => {
  it('renders the reported proposal content as adjacent compact blocks', () => {
    const value = '- [ ] **Status:** Unsolved - **Difficulty:** Medium\n\n### Solution hints\nPrefix sums modulo K.\n\n### Possible solutions\n- Prefix sum + hash map: Time `n`; Space `k`';
    const markup = renderToStaticMarkup(<MarkdownText value={value} style={{ fontSize: 12, lineHeight: 17 }} />);

    expect(markup).toContain('font-size:12px;line-height:17px');
    expect(markup).toContain('<ul style="margin:0 0 4px;padding-left:20px">');
    expect(markup).toContain('<h3 style="margin:0 0 4px">Solution hints</h3>');
    expect(markup).toContain('<p style="margin:0 0 4px">Prefix sums modulo K.</p>');
    expect(markup).toContain('<h3 style="margin:0 0 4px">Possible solutions</h3>');
    expect(markup).toContain('<code>n</code>');
  });
  it('keeps heading, paragraph, and list margins compact', () => {
    const markup = renderToStaticMarkup(
      <MarkdownText value={'## Summary\n\nA short paragraph.\n\n- First item\n- Second item'} />,
    );

    expect(markup).toContain('<h2 style="margin:0 0 4px">Summary</h2>');
    expect(markup).toContain('<p style="margin:0 0 4px">A short paragraph.</p>');
    expect(markup).toContain('<ul style="margin:0 0 4px;padding-left:20px">');
    expect(markup).toContain('<li>First item</li>');
    expect(markup).toContain('<li>Second item</li>');
  });

  it('removes the bottom margin after headings when compact spacing is requested', () => {
    const markup = renderToStaticMarkup(
      <MarkdownText value={'## Summary\n\nA short paragraph.'} compactHeadingSpacing />,
    );

    expect(markup).toContain('<h2 style="margin:0">Summary</h2>');
    expect(markup).toContain('<p style="margin:0 0 4px">A short paragraph.</p>');
  });
});
