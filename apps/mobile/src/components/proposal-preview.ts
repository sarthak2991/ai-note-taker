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

type MarkdownHeading = {
  index: number;
  end: number;
  level: number;
  title: string;
  path: string[];
};

function markdownHeadings(content: string): MarkdownHeading[] {
  const headings: MarkdownHeading[] = [];
  const ancestors: { level: number; title: string }[] = [];
  const headingPattern = /^ {0,3}(#{1,6})[ \t]+(.+?)[ \t]*#*[ \t]*$/gm;
  let match: RegExpExecArray | null;
  while ((match = headingPattern.exec(content)) !== null) {
    const level = match[1].length;
    const title = match[2].trim();
    while (ancestors.length > 0 && ancestors[ancestors.length - 1].level >= level) ancestors.pop();
    const path = [...ancestors.map((ancestor) => ancestor.title), title];
    headings.push({ index: match.index, end: headingPattern.lastIndex, level, title, path });
    ancestors.push({ level, title });
  }
  return headings;
}

function findSection(content: string, section: string): { heading: MarkdownHeading; end: number } | null {
  const target = section
    .split('>')
    .map((part) => part.trim().replace(/^#+/, '').trim().toLocaleLowerCase())
    .filter(Boolean);
  if (target.length === 0) return null;

  const headings = markdownHeadings(content);
  const headingIndex = headings.findIndex((heading) => {
    const path = heading.path.map((part) => part.toLocaleLowerCase());
    return target.length === 1 ? path[path.length - 1] === target[0] : path.join('\u0000') === target.join('\u0000');
  });
  if (headingIndex < 0) return null;

  const heading = headings[headingIndex];
  const nextHeading = headings.slice(headingIndex + 1).find((candidate) => candidate.level <= heading.level);
  return { heading, end: nextHeading?.index ?? content.length };
}

export function markdownSectionHeadings(content: string | null): string[] {
  if (content === null) return [];
  const headings = new Set<string>();
  for (const line of content.split(/\r?\n/)) {
    const match = line.match(/^ {0,3}#[ \t]+(.+?)[ \t]*#*[ \t]*$/);
    const heading = match?.[1]?.trim();
    if (heading) headings.add(heading);
  }
  return [...headings];
}

/** Return the target section as it will look after the backend applies a patch. */
export function buildProposalPreview({
  operation,
  section,
  patchContent,
  currentContent,
}: BuildProposalPreviewInput): SectionProposalPreview {
  const title = section.trim().replace(/^#+/, '').trim();
  const currentContentAvailable = currentContent !== null;
  let currentSection: string | null = null;
  const sectionMatch = currentContent === null ? null : findSection(currentContent, section);

  if (sectionMatch && currentContent !== null) {
    currentSection = currentContent.slice(sectionMatch.heading.index, sectionMatch.end).trimEnd();
  }

  if (operation === 'add') {
    return {
      applicable: currentContentAvailable,
      currentContentAvailable,
      currentSection,
      resultingSection: !currentContentAvailable
        ? null
        : currentSection
          ? `${currentSection.trimEnd()}\n${patchContent?.trim() ?? ''}`
          : `# ${title}\n${patchContent?.trim() ?? ''}`,
    };
  }

  if (currentSection === null) {
    return { applicable: false, currentContentAvailable, currentSection: null, resultingSection: null };
  }
  if (operation === 'remove') {
    return { applicable: true, currentContentAvailable, currentSection, resultingSection: null };
  }

  const header = currentSection.split(/\r?\n/, 1)[0] ?? '';
  return {
    applicable: true,
    currentContentAvailable,
    currentSection,
    resultingSection: `${header}\n${patchContent?.trim() ?? ''}`,
  };
}
