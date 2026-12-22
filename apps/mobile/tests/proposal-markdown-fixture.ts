/** Shared cross-surface fixture for the proposal Markdown renderer. */
export const CANONICAL_PROPOSAL_MARKDOWN = [
  '# Summary',
  '',
  '**Ready** for *review*. ~~Draft~~ `code` [Guide](https://example.com) [unsafe](javascript:alert) ![Guide photo](https://images.example.test/guide.png) $x^2$.',
  '',
  '- First item',
  '- Second item',
  '',
  '$$',
  '\\frac{a}{b}',
  '$$',
  '',
  '| Name | Value |',
  '| :--- | ---: |',
  '| State | ready |',
  '',
  '<script>alert(1)</script>',
].join('\n');
