import { describe, expect, it } from 'vitest';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';

type PresentationCore = {
  buildSectionComparison(input: { operation: 'add' | 'remove' | 'replace'; section: string; patchContent: string | null; currentContent: string | null }): {
    applicable: boolean;
    currentContentAvailable: boolean;
    currentSection: string | null;
    resultingSection: string | null;
    currentSummary: string;
    resultingSummary: string | null;
  };
  sectionHeadings(content: string | null): string[];
  proposalSummary(input: { section?: string | null; name?: string | null; fallbackName?: string | null }): string;
};

const core = require('../src/proposal-markdown/proposal-presentation-core.js') as PresentationCore;
const mobilePath = fileURLToPath(new URL('../src/proposal-markdown/proposal-presentation-core.js', import.meta.url));
const apiPath = fileURLToPath(new URL('../../api/src/ai_notes/static/proposal-presentation-core.js', import.meta.url));

describe('shared proposal presentation core', () => {
  it('keeps deployable mobile and API assets byte-identical', () => {
    expect(readFileSync(mobilePath, 'utf8')).toBe(readFileSync(apiPath, 'utf8'));
  });

  it('compares nested sections through their child headings', () => {
    expect(core.buildSectionComparison({
      operation: 'replace',
      section: 'PLAN > summary > details',
      patchContent: ' Revised details. ',
      currentContent: '# Plan\n## Summary\nOld summary.\n### Details\nOld details.\n# Next\nKeep this.',
    })).toMatchObject({
      applicable: true,
      currentSection: '### Details\nOld details.',
      resultingSection: '### Details\nRevised details.',
      resultingSummary: null,
    });
  });

  it('returns consistent copy for missing and unavailable sections', () => {
    expect(core.buildSectionComparison({
      operation: 'remove', section: 'Missing', patchContent: '', currentContent: '# Note',
    })).toMatchObject({
      applicable: false,
      currentSummary: 'Section does not exist yet.',
      resultingSummary: 'This change cannot be applied to the current note.',
    });
    expect(core.buildSectionComparison({
      operation: 'add', section: 'Next steps', patchContent: 'Draft it.', currentContent: null,
    })).toMatchObject({
      applicable: false,
      currentContentAvailable: false,
      currentSummary: 'Current note content is unavailable.',
      resultingSummary: 'Current note content is unavailable.',
    });
  });

  it('shares top-level heading and title summaries', () => {
    expect(core.sectionHeadings('# Plan\n## Summary\n# Timeline\n# Plan')).toEqual(['Plan', 'Timeline']);
    expect(core.proposalSummary({ name: 'Roadmap', section: 'Timeline' })).toBe('Roadmap · Timeline');
  });
});
