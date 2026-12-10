import { describe, expect, it } from 'vitest';

import { buildProposalPreview } from '../src/components/proposal-preview';

describe('buildProposalPreview', () => {
  it('adds a top-level section when no matching heading exists', () => {
    const preview = buildProposalPreview({
      operation: 'add',
      section: '## New material',
      patchContent: '  First paragraph.  ',
      currentContent: '# Note\n\nExisting text.\n',
    });

    expect(preview).toEqual({
      applicable: true,
      currentContentAvailable: true,
      currentSection: null,
      resultingSection: '# New material\nFirst paragraph.',
    });
  });

  it('replaces a matched section through its nested headings and preserves the next H1 boundary', () => {
    const preview = buildProposalPreview({
      operation: 'replace',
      section: 'Summary',
      patchContent: '  Revised summary.  ',
      currentContent: '# Plan\n\n## Summary\nOld summary.\n### Details\nOld details.\n# Timeline\nKeep this section.',
    });

    expect(preview).toEqual({
      applicable: true,
      currentContentAvailable: true,
      currentSection: '## Summary\nOld summary.\n### Details\nOld details.',
      resultingSection: '## Summary\nRevised summary.',
    });
  });

  it('removes only the matched section and reports no resulting section', () => {
    const preview = buildProposalPreview({
      operation: 'remove',
      section: 'Summary',
      patchContent: '',
      currentContent: '# Plan\n\n## Summary\nOld summary.\n# Timeline\nKeep this section.',
    });

    expect(preview).toEqual({
      applicable: true,
      currentContentAvailable: true,
      currentSection: '## Summary\nOld summary.',
      resultingSection: null,
    });
  });

  it('rejects adding a duplicate and replacing or removing a missing heading', () => {
    const currentContent = '# Plan\n\n## Summary\nCurrent summary.';

    expect(buildProposalPreview({
      operation: 'add',
      section: 'Summary',
      patchContent: 'New summary.',
      currentContent,
    })).toEqual({
      applicable: false,
      currentContentAvailable: true,
      currentSection: '## Summary\nCurrent summary.',
      resultingSection: null,
    });

    for (const operation of ['replace', 'remove'] as const) {
      expect(buildProposalPreview({
        operation,
        section: 'summary',
        patchContent: 'Updated summary.',
        currentContent,
      })).toEqual({
        applicable: false,
        currentContentAvailable: true,
        currentSection: null,
        resultingSection: null,
      });
    }
  });

  it('does not claim an add is applicable when the current note content is unavailable', () => {
    expect(buildProposalPreview({
      operation: 'add',
      section: 'Next steps',
      patchContent: 'Draft the outline.',
      currentContent: null,
    })).toEqual({
      applicable: false,
      currentContentAvailable: false,
      currentSection: null,
      resultingSection: null,
    });
  });
});
