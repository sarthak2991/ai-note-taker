export type SectionPatchOperation = 'add' | 'remove' | 'replace';

export type SectionProposalComparison = {
  applicable: boolean;
  currentContentAvailable: boolean;
  currentSection: string | null;
  resultingSection: string | null;
  currentSummary: string;
  resultingSummary: string | null;
  currentExcerpt: string | null;
  proposedReplacement: string | null;
};

export function buildSectionComparison(input: {
  operation: SectionPatchOperation;
  section: string;
  patchContent: string | null;
  currentContent: string | null;
  textAnchor?: string | null;
}): SectionProposalComparison;
export function sectionHeadings(content: string | null): string[];
export function proposalSummary(input: { section?: string | null; name?: string | null; fallbackName?: string | null }): string;
