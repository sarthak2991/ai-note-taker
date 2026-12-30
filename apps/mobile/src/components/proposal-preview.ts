import {
  buildSectionComparison,
  sectionHeadings,
  type SectionPatchOperation,
} from '../proposal-markdown/proposal-presentation-core.js';

export type { SectionPatchOperation };

export type SectionProposalPreview = {
  applicable: boolean;
  currentContentAvailable: boolean;
  currentSection: string | null;
  resultingSection: string | null;
  currentSummary: string;
  resultingSummary: string | null;
  currentExcerpt: string | null;
  proposedReplacement: string | null;
};

/** Keep the component-facing API while delegating comparison semantics to the shared core. */
export function buildProposalPreview(input: {
  operation: SectionPatchOperation;
  section: string;
  patchContent: string | null;
  currentContent: string | null;
  textAnchor?: string | null;
}): SectionProposalPreview {
  return buildSectionComparison(input);
}

export function markdownSectionHeadings(content: string | null): string[] {
  return sectionHeadings(content);
}
