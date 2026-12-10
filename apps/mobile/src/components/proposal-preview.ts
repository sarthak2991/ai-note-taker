export type SectionPatchOperation = 'add' | 'remove' | 'replace';

type BuildProposalPreviewInput = {
  operation: SectionPatchOperation;
  section: string;
  patchContent: string | null;
  currentContent: string | null;
};

export type SectionProposalPreview = {
  applicable: boolean;
  currentContentAvailable: boolean;
  currentSection: string | null;
  resultingSection: string | null;
};

/** Return the target section as it will look after the backend applies a patch. */
export function buildProposalPreview({
  operation,
  section,
  patchContent,
  currentContent,
}: BuildProposalPreviewInput): SectionProposalPreview {
  const title = section.trim().replace(/^#+/, '').trim();
  const escapedTitle = title.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
  const headingPattern = new RegExp(`^(#+[ \\t]+${escapedTitle}[ \\t]*)$`, 'gm');
  const headingMatch = currentContent === null ? null : headingPattern.exec(currentContent);
  const currentContentAvailable = currentContent !== null;
  let currentSection: string | null = null;

  if (headingMatch && currentContent !== null) {
    const nextHeading = /^#\s/gm;
    nextHeading.lastIndex = headingPattern.lastIndex;
    const boundaryMatch = nextHeading.exec(currentContent);
    currentSection = currentContent.slice(
      headingMatch.index,
      boundaryMatch?.index ?? currentContent.length,
    ).trimEnd();
  }

  if (operation === 'add') {
    return {
      applicable: currentContentAvailable && currentSection === null,
      currentContentAvailable,
      currentSection,
      resultingSection: currentContentAvailable && currentSection === null
        ? `# ${title}\n${patchContent?.trim() ?? ''}`
        : null,
    };
  }

  if (currentSection === null) {
    return { applicable: false, currentContentAvailable, currentSection: null, resultingSection: null };
  }
  if (operation === 'remove') {
    return { applicable: true, currentContentAvailable, currentSection, resultingSection: null };
  }

  const header = currentSection.split(/\r?\n/, 1)[0] ?? headingMatch?.[0] ?? '';
  return {
    applicable: true,
    currentContentAvailable,
    currentSection,
    resultingSection: `${header}\n${patchContent?.trim() ?? ''}`,
  };
}
