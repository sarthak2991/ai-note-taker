/* Dependency-free proposal section comparison and presentation summaries. */
(function (root, factory) {
  const api = factory();
  if (typeof module === 'object' && module.exports) module.exports = api;
  if (root) root.AINotesProposalPresentation = api;
})(typeof globalThis === 'object' ? globalThis : this, function () {
  'use strict';

  function markdownHeadings(content) {
    const headings = [];
    const ancestors = [];
    const pattern = /^ {0,3}(#{1,6})[ \t]+(.+?)[ \t]*#*[ \t]*$/gm;
    let match;
    while ((match = pattern.exec(content)) !== null) {
      const level = match[1].length;
      const title = match[2].trim();
      while (ancestors.length && ancestors[ancestors.length - 1].level >= level) ancestors.pop();
      const path = [...ancestors.map((ancestor) => ancestor.title), title];
      headings.push({ index: match.index, end: pattern.lastIndex, level, title, path });
      ancestors.push({ level, title });
    }
    return headings;
  }

  function findSection(content, section) {
    const target = String(section || '').split('>')
      .map((part) => part.trim().replace(/^#+/, '').trim().toLocaleLowerCase())
      .filter(Boolean);
    if (!target.length) return null;
    const headings = markdownHeadings(content);
    const headingIndex = headings.findIndex((heading) => {
      const path = heading.path.map((part) => part.toLocaleLowerCase());
      return target.length === 1
        ? path[path.length - 1] === target[0]
        : path.join('\u0000') === target.join('\u0000');
    });
    if (headingIndex < 0) return null;
    const heading = headings[headingIndex];
    const nextHeading = headings.slice(headingIndex + 1).find((candidate) => candidate.level <= heading.level);
    return { heading, end: nextHeading ? nextHeading.index : content.length };
  }

  function sectionHeadings(content) {
    if (content === null || content === undefined) return [];
    const headings = new Set();
    for (const line of String(content).split(/\r?\n/)) {
      const match = line.match(/^ {0,3}#[ \t]+(.+?)[ \t]*#*[ \t]*$/);
      const title = match && match[1].trim();
      if (title) headings.add(title);
    }
    return [...headings];
  }

  function sectionComparisonSummary(operation, currentContentAvailable, currentSection) {
    const current = currentSection || (currentContentAvailable
      ? 'Section does not exist yet.'
      : 'Current note content is unavailable.');
    let result;
    if (operation === 'remove') {
      result = currentSection
        ? 'This section will be absent.'
        : currentContentAvailable
          ? 'This change cannot be applied to the current note.'
          : 'Current note content is unavailable.';
    } else if (operation === 'replace') {
      result = currentSection
        ? null
        : currentContentAvailable
          ? 'This change cannot be applied because the section does not exist.'
          : 'Current note content is unavailable.';
    } else {
      result = currentContentAvailable ? null : 'Current note content is unavailable.';
    }
    return { current, result };
  }

  function buildSectionComparison({ operation, section, patchContent, currentContent }) {
    const title = String(section || '').trim().replace(/^#+/, '').trim();
    const currentContentAvailable = currentContent !== null && currentContent !== undefined;
    const source = currentContentAvailable ? String(currentContent) : '';
    const match = currentContentAvailable ? findSection(source, section) : null;
    const currentSection = match ? source.slice(match.heading.index, match.end).trimEnd() : null;
    const content = patchContent == null ? '' : String(patchContent).trim();
    let resultingSection = null;
    let applicable = currentContentAvailable;

    if (operation === 'add') {
      if (currentContentAvailable) resultingSection = currentSection
        ? `${currentSection.trimEnd()}\n${content}`
        : `# ${title}\n${content}`;
    } else if (operation === 'remove') {
      applicable = currentSection !== null;
    } else if (operation === 'replace') {
      applicable = currentSection !== null;
      if (currentSection) resultingSection = `${currentSection.split(/\r?\n/, 1)[0] || ''}\n${content}`;
    } else {
      applicable = false;
    }

    const summary = sectionComparisonSummary(operation, currentContentAvailable, currentSection);
    return {
      applicable,
      currentContentAvailable,
      currentSection,
      resultingSection,
      currentSummary: summary.current,
      resultingSummary: resultingSection === null ? summary.result : null,
    };
  }

  function proposalSummary({ section, name, fallbackName }) {
    const currentName = name || fallbackName || 'Selected note';
    return section ? `${currentName} · ${section}` : currentName;
  }

  return { buildSectionComparison, sectionHeadings, proposalSummary };
});
