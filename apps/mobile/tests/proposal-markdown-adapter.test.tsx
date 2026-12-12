import { describe, expect, it, vi } from 'vitest';

const { renderToStaticMarkup } = require('react-dom/server') as {
  renderToStaticMarkup: (element: React.ReactNode) => string;
};

vi.mock('react-native', () => ({ Platform: { OS: 'web' }, Text: () => null }));

import { ProposalMarkdown } from '../src/components/ProposalMarkdown';
import { CANONICAL_PROPOSAL_MARKDOWN } from './proposal-markdown-fixture';

describe('ProposalMarkdown web adapter', () => {
  it('renders canonical Markdown safely with links, image alt text, and math', () => {
    const markup = renderToStaticMarkup(<ProposalMarkdown value={CANONICAL_PROPOSAL_MARKDOWN} />);

    expect(markup).toContain('>Summary</h1>');
    expect(markup).toContain('<strong>Ready</strong>');
    expect(markup).toContain('<em>review</em>');
    expect(markup).toContain('<del>Draft</del>');
    expect(markup).toContain('<code>code</code>');
    expect(markup).toContain('<ul style="margin:0 0 4px;padding-left:20px"><li><p style="margin:0 0 4px">First item</p></li><li><p style="margin:0 0 4px">Second item</p></li></ul>');
    expect(markup).toContain('<a href="https://example.com" rel="noopener noreferrer" target="_blank">Guide</a>');
    expect(markup).toContain('<span>unsafe</span>');
    expect(markup).toContain('[Image: Guide photo]');
    expect(markup).not.toContain('<img');
    expect(markup).toContain('<math><msup><mi>x</mi><mi>2</mi></msup></math>');
    expect(markup).toContain('<math display="block"><mfrac><mi>a</mi><mi>b</mi></mfrac></math>');
    expect(markup).toContain('<th style="text-align:left">Name</th>');
    expect(markup).toContain('<td style="text-align:right">ready</td>');
    expect(markup).toContain('&lt;script&gt;alert(1)&lt;/script&gt;');
    expect(markup).not.toContain('<script>alert(1)</script>');
  });
});
