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
    const matchingHeadings = headings.filter((heading) => {
      const path = heading.path.map((part) => part.toLocaleLowerCase());
      return target.length === 1
        ? path[path.length - 1] === target[0]
        : path.join('\u0000') === target.join('\u0000');
    });
    if (matchingHeadings.length > 1) return { ambiguous: true };
    if (!matchingHeadings.length) return null;
    const headingIndex = headings.indexOf(matchingHeadings[0]);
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

  function unmatchedSectionExcerpt(content, section) {
    const limit = 2400;
    if (content.length <= limit) return content;
    const target = String(section || '').split('>').pop().trim().replace(/^#+/, '').trim();
    const foundAt = target ? content.toLocaleLowerCase().indexOf(target.toLocaleLowerCase()) : -1;
    const start = foundAt < 0 ? 0 : Math.max(0, foundAt - Math.floor(limit / 2));
    const end = Math.min(content.length, start + limit);
    return `${start > 0 ? '…' : ''}${content.slice(start, end)}${end < content.length ? '…' : ''}`;
  }

  function buildSectionComparison({ operation, section, patchContent, currentContent, textAnchor = null }) {
    const title = String(section || '').trim().replace(/^#+/, '').trim();
    const currentContentAvailable = currentContent !== null && currentContent !== undefined;
    const source = currentContentAvailable ? String(currentContent) : '';
    const anchor = typeof textAnchor === 'string' ? textAnchor : null;
    const anchorCount = anchor ? source.split(anchor).length - 1 : 0;
    const match = currentContentAvailable && !anchor ? findSection(source, section) : null;
    const currentSection = match && !match.ambiguous ? source.slice(match.heading.index, match.end).trimEnd() : null;
    const currentTarget = anchor && anchorCount === 1 ? anchor : currentSection;
    const content = patchContent == null
      ? ''
      : anchor ? String(patchContent) : String(patchContent).trim();
    let resultingSection = null;
    let currentExcerpt = null;
    let proposedReplacement = null;
    let applicable = currentContentAvailable
      && (!anchor || (anchor.length >= 8 && anchorCount === 1))
      && !(match && match.ambiguous);

    if (anchor) {
      if (applicable) {
        if (operation === 'add') resultingSection = `${anchor}${patchContent == null ? '' : String(patchContent)}`;
        else if (operation === 'replace') resultingSection = content;
        else if (operation === 'remove') resultingSection = null;
        else applicable = false;
      } else {
        currentExcerpt = currentContentAvailable ? unmatchedSectionExcerpt(source, anchor) : null;
        proposedReplacement = operation === 'remove' ? null : content;
      }
    } else if (operation === 'add') {
      if (applicable && currentContentAvailable) resultingSection = currentSection
        ? `${currentSection.trimEnd()}\n${content}`
        : `# ${title}\n${content}`;
    } else if (operation === 'remove') {
      applicable = currentSection !== null;
    } else if (operation === 'replace') {
      applicable = currentSection !== null;
      if (currentSection) {
        const heading = currentSection.split(/\r?\n/, 1)[0] || '';
        const [firstLine, ...rest] = content.split(/\r?\n/);
        const body = rest.length && firstLine.trim().toLocaleLowerCase() === heading.trim().toLocaleLowerCase()
          ? rest.join('\n').trim()
          : content;
        resultingSection = `${heading}\n${body}`;
      }
      else if (currentContentAvailable) {
        currentExcerpt = unmatchedSectionExcerpt(source, title);
        proposedReplacement = content;
      }
    } else {
      applicable = false;
    }

    const summary = sectionComparisonSummary(operation, currentContentAvailable, currentTarget);
    if (match && match.ambiguous) summary.result = 'This change cannot be applied because the heading path is ambiguous.';
    if (anchor && operation === 'remove' && applicable) summary.result = 'This text will be absent.';
    return {
      applicable,
      currentContentAvailable,
      currentSection: currentTarget,
      resultingSection,
      currentSummary: currentExcerpt
        ? `Target section “${title || 'selected section'}” was not found; showing the current note excerpt.`
        : summary.current,
      resultingSummary: resultingSection === null
        ? (!applicable && anchor ? 'This exact text anchor is missing, ambiguous, or too short.' : summary.result)
        : null,
      currentExcerpt,
      proposedReplacement,
    };
  }

  function proposalSummary({ section, name, fallbackName }) {
    const currentName = name || fallbackName || 'Selected note';
    return section ? `${currentName} · ${section}` : currentName;
  }

  return { buildSectionComparison, sectionHeadings, proposalSummary };
});
