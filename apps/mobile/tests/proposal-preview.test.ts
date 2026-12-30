import { describe, expect, it } from 'vitest';

import { buildProposalPreview, markdownSectionHeadings } from '../src/components/proposal-preview';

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
      currentSummary: 'Section does not exist yet.',
      resultingSummary: null,
      currentExcerpt: null,
      proposedReplacement: null,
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
      currentSummary: '## Summary\nOld summary.\n### Details\nOld details.',
      resultingSummary: null,
      currentExcerpt: null,
      proposedReplacement: null,
    });
  });

  it('matches replace and remove proposals using case-insensitive nested heading paths', () => {
    const currentContent = '# Plan\n\n## Summary\nOld summary.\n### Details\nOld details.\n## Timeline\nOld timeline.';

    expect(buildProposalPreview({
      operation: 'replace',
      section: 'PLAN > summary > details',
      patchContent: 'Revised details.',
      currentContent,
    })).toMatchObject({
      applicable: true,
      currentSection: '### Details\nOld details.',
      resultingSection: '### Details\nRevised details.',
    });

    expect(buildProposalPreview({
      operation: 'remove',
      section: 'PLAN > SUMMARY',
      patchContent: '',
      currentContent,
    })).toMatchObject({
      applicable: true,
      currentSection: '## Summary\nOld summary.\n### Details\nOld details.',
      resultingSection: null,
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
      currentSummary: '## Summary\nOld summary.',
      resultingSummary: 'This section will be absent.',
      currentExcerpt: null,
      proposedReplacement: null,
    });
  });

  it('appends to existing headings and rejects replacing or removing a missing heading', () => {
    const currentContent = '# Plan\n\n## Summary\nCurrent summary.';

    expect(buildProposalPreview({
      operation: 'add',
      section: 'Summary',
      patchContent: 'New summary.',
      currentContent,
    })).toEqual({
      applicable: true,
      currentContentAvailable: true,
      currentSection: '## Summary\nCurrent summary.',
      resultingSection: '## Summary\nCurrent summary.\nNew summary.',
      currentSummary: '## Summary\nCurrent summary.',
      resultingSummary: null,
      currentExcerpt: null,
      proposedReplacement: null,
    });

    for (const operation of ['replace', 'remove'] as const) {
      expect(buildProposalPreview({
        operation,
        section: 'summary',
        patchContent: 'Updated summary.',
        currentContent,
      })).toMatchObject({
        applicable: true,
        currentContentAvailable: true,
        currentSection: '## Summary\nCurrent summary.',
      });
    }
  });

  it('offers only existing top-level sections as add destinations', () => {
    expect(markdownSectionHeadings('# Plan\n## Summary\n# Timeline\n# Plan')).toEqual(['Plan', 'Timeline']);
  });

  it('shows exact before and after text for a flat-note anchor without trimming content', () => {
    expect(buildProposalPreview({
      operation: 'replace',
      section: 'Status detail',
      patchContent: 'Approved.  ',
      textAnchor: 'Status: Pending',
      currentContent: '  Project status\nStatus: Pending\nKeep trailing text.  ',
    })).toMatchObject({
      applicable: true,
      currentSection: 'Status: Pending',
      resultingSection: 'Approved.  ',
      resultingSummary: null,
    });
  });

  it('does not preview ambiguous anchors or duplicate heading targets as applicable', () => {
    expect(buildProposalPreview({
      operation: 'replace',
      section: 'Status note',
      patchContent: 'Approved.',
      textAnchor: 'Status: Pending',
      currentContent: 'Status: Pending\nStatus: Pending',
    })).toMatchObject({ applicable: false, resultingSection: null });
    expect(buildProposalPreview({
      operation: 'remove',
      section: 'Status',
      patchContent: '',
      currentContent: '# Status\nOne\n# Status\nTwo',
    })).toMatchObject({ applicable: false, currentSection: null });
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
      currentSummary: 'Current note content is unavailable.',
      resultingSummary: 'Current note content is unavailable.',
      currentExcerpt: null,
      proposedReplacement: null,
    });
  });
});
