/* Shared, dependency-free proposal Markdown parser and DOM adapter. */
(function (root, factory) {
  const api = factory();
  if (typeof module === 'object' && module.exports) module.exports = api;
  if (root) root.AINotesProposalMarkdown = api;
})(typeof globalThis === 'object' ? globalThis : this, function () {
  'use strict';

  const SAFE_SCHEME = /^(https?:|mailto:|tel:)/i;

  function safeUrl(value) {
    const url = String(value || '').trim();
    if (!url || /[\u0000-\u0020]/.test(url)) return null;
    if (SAFE_SCHEME.test(url)) return url;
    if (/^[a-z][a-z\d+.-]*:/i.test(url)) return null;
    if (url.startsWith('//')) return null;
    return url;
  }

  function inline(source) {
    const nodes = [];
    const pattern = /(!\[([^\]]*)\]\(([^\s)]+)(?:\s+"([^"]*)")?\))|(\[([^\]]+)\]\(([^\s)]+)(?:\s+"([^"]*)")?\))|(`+)([^`]+)\9|\*\*([^*]+)\*\*|__([^_]+)__|~~([^~]+)~~|\*([^*]+)\*|_([^_]+)_|\$\$([^$]+)\$\$|\$([^$\n]+)\$/g;
    let cursor = 0;
    let match;
    while ((match = pattern.exec(source)) !== null) {
      if (match.index > cursor) nodes.push({ type: 'text', value: source.slice(cursor, match.index) });
      if (match[1]) nodes.push({ type: 'image', alt: match[2], url: safeUrl(match[3]), title: match[4] || null });
      else if (match[5]) nodes.push({ type: 'link', children: inline(match[6]), url: safeUrl(match[7]), title: match[8] || null });
      else if (match[9]) nodes.push({ type: 'code', value: match[10] });
      else if (match[11] || match[12]) nodes.push({ type: 'strong', children: inline(match[11] || match[12]) });
      else if (match[13]) nodes.push({ type: 'delete', children: inline(match[13]) });
      else if (match[14] || match[15]) nodes.push({ type: 'emphasis', children: inline(match[14] || match[15]) });
      else if (match[16] || match[17]) nodes.push({ type: 'math', value: match[16] || match[17], display: Boolean(match[16]) });
      cursor = pattern.lastIndex;
    }
    if (cursor < source.length) nodes.push({ type: 'text', value: source.slice(cursor) });
    return nodes;
  }

  function isTableSeparator(line) {
    return /^\s*\|?\s*:?-{3,}:?\s*(?:\|\s*:?-{3,}:?\s*)+\|?\s*$/.test(line);
  }

  function tableCells(line) {
    return line.trim().replace(/^\|/, '').replace(/\|$/, '').split('|').map((cell) => cell.trim());
  }

  function parse(source) {
    const lines = String(source || '').replace(/\r\n?/g, '\n').split('\n');
    let index = 0;
    const blocks = [];
    const startsBlock = (line, next) => /^ {0,3}(#{1,6})\s+/.test(line)
      || /^\s*(```+|~~~+)/.test(line)
      || /^ {0,3}\$\$\s*$/.test(line)
      || /^ {0,3}>/.test(line)
      || /^ {0,3}(?:([-*_])\s*){3,}$/.test(line)
      || /^\s*(?:[-+*]|\d+[.)])\s+/.test(line)
      || (next !== undefined && line.includes('|') && isTableSeparator(next));

    while (index < lines.length) {
      const line = lines[index];
      if (!line.trim()) { index += 1; continue; }
      const fence = line.match(/^ {0,3}(```+|~~~+)(.*)$/);
      if (fence) {
        const marker = fence[1];
        const body = [];
        index += 1;
        while (index < lines.length && !new RegExp(`^ {0,3}${marker[0]}{${marker.length},}\\s*$`).test(lines[index])) body.push(lines[index++]);
        if (index < lines.length) index += 1;
        blocks.push({ type: 'codeBlock', value: body.join('\n'), language: fence[2].trim().split(/\s+/, 1)[0] || null });
        continue;
      }
      if (/^ {0,3}\$\$\s*$/.test(line)) {
        const body = [];
        index += 1;
        while (index < lines.length && !/^ {0,3}\$\$\s*$/.test(lines[index])) body.push(lines[index++]);
        if (index < lines.length) index += 1;
        blocks.push({ type: 'mathBlock', value: body.join('\n') });
        continue;
      }
      const heading = line.match(/^ {0,3}(#{1,6})\s+(.+?)\s*#*\s*$/);
      if (heading) { blocks.push({ type: 'heading', depth: heading[1].length, children: inline(heading[2]) }); index += 1; continue; }
      if (/^ {0,3}(?:([-*_])\s*){3,}$/.test(line)) { blocks.push({ type: 'thematicBreak' }); index += 1; continue; }
      if (/^ {0,3}>/.test(line)) {
        const quote = [];
        while (index < lines.length && /^ {0,3}>/.test(lines[index])) quote.push(lines[index++].replace(/^ {0,3}> ?/, ''));
        blocks.push({ type: 'blockquote', children: parse(quote.join('\n')) });
        continue;
      }
      const listStart = line.match(/^(\s*)([-+*]|\d+[.)])\s+(.*)$/);
      if (listStart) {
        const baseIndent = listStart[1].length;
        const ordered = /^\d/.test(listStart[2]);
        const items = [];
        while (index < lines.length) {
          const itemMatch = lines[index].match(/^(\s*)([-+*]|\d+[.)])\s+(.*)$/);
          if (!itemMatch || itemMatch[1].length !== baseIndent || /^\d/.test(itemMatch[2]) !== ordered) break;
          const itemLines = [itemMatch[3]];
          index += 1;
          while (index < lines.length) {
            const next = lines[index];
            if (!next.trim()) { if (lines[index + 1] && /^\s+\S/.test(lines[index + 1])) { itemLines.push(''); index += 1; continue; } break; }
            const nextItem = next.match(/^(\s*)([-+*]|\d+[.)])\s+(.*)$/);
            if (nextItem && nextItem[1].length === baseIndent) break;
            if (/^\s+/.test(next)) { itemLines.push(next.replace(/^\s{1,4}/, '')); index += 1; continue; }
            break;
          }
          items.push({ type: 'listItem', children: parse(itemLines.join('\n')) });
          if (index < lines.length && !lines[index].trim()) index += 1;
        }
        blocks.push({ type: 'list', ordered, start: ordered ? Number(listStart[2].match(/^\d+/)[0]) : null, items });
        continue;
      }
      if (line.includes('|') && lines[index + 1] && isTableSeparator(lines[index + 1])) {
        const headers = tableCells(line).map(inline);
        const align = tableCells(lines[index + 1]).map((cell) => cell.startsWith(':') && cell.endsWith(':') ? 'center' : cell.startsWith(':') ? 'left' : cell.endsWith(':') ? 'right' : null);
        index += 2;
        const rows = [];
        while (index < lines.length && lines[index].includes('|') && lines[index].trim()) { rows.push(tableCells(lines[index++]).map(inline)); }
        blocks.push({ type: 'table', headers, align, rows });
        continue;
      }
      const paragraph = [line];
      index += 1;
      while (index < lines.length && lines[index].trim() && !startsBlock(lines[index], lines[index + 1])) paragraph.push(lines[index++]);
      blocks.push({ type: 'paragraph', children: inline(paragraph.join('\n')) });
    }
    return blocks;
  }

  function mathFragment(document, source) {
    const math = document.createElementNS('http://www.w3.org/1998/Math/MathML', 'math');
    const structure = mathStructure(source);
    if (structure.type === 'mfrac' || structure.type === 'msup') {
      const node = document.createElementNS(math.namespaceURI, structure.type);
      for (const value of structure.values) { const mi = document.createElementNS(math.namespaceURI, 'mi'); mi.textContent = value; node.append(mi); }
      math.append(node);
    } else { const mi = document.createElementNS(math.namespaceURI, 'mi'); mi.textContent = structure.value; math.append(mi); }
    return math;
  }

  function mathStructure(source) {
    const fraction = source.match(/^\\frac\{([^{}]+)\}\{([^{}]+)\}$/);
    if (fraction) return { type: 'mfrac', values: fraction.slice(1) };
    const power = source.match(/^([A-Za-z0-9])\^\{?([^{}]+)\}?$/);
    if (power) return { type: 'msup', values: power.slice(1) };
    return { type: 'mi', value: source };
  }

  function appendInline(parent, nodes, document) {
    for (const node of nodes) {
      if (node.type === 'text') parent.append(document.createTextNode(node.value));
      else if (node.type === 'image') {
        const label = node.alt ? `[Image: ${node.alt}]` : '[Image]';
        if (!node.url) parent.append(document.createTextNode(label));
        else {
          const link = document.createElement('a');
          link.href = node.url;
          link.rel = 'noopener noreferrer';
          link.target = '_blank';
          link.textContent = label;
          parent.append(link);
        }
      }
      else if (node.type === 'math') {
        const math = mathFragment(document, node.value);
        if (node.display) math.setAttribute('display', 'block');
        parent.append(math);
      }
      else {
        const tag = ({ strong: 'strong', emphasis: 'em', delete: 'del', code: 'code', link: 'a' })[node.type];
        if (!tag) continue;
        if (node.type === 'link' && !node.url) { appendInline(parent, node.children, document); continue; }
        const element = document.createElement(tag);
        if (node.type === 'link') { element.href = node.url; element.rel = 'noopener noreferrer'; element.target = '_blank'; }
        if (node.type === 'code') element.textContent = node.value;
        else appendInline(element, node.children, document);
        parent.append(element);
      }
    }
  }

  function appendBlocks(parent, blocks, document) {
    for (const block of blocks) {
      let element;
      if (block.type === 'heading') element = document.createElement(`h${block.depth}`);
      else if (block.type === 'paragraph') element = document.createElement('p');
      else if (block.type === 'codeBlock') { element = document.createElement('pre'); const code = document.createElement('code'); if (block.language) code.dataset.language = block.language; code.textContent = block.value; element.append(code); }
      else if (block.type === 'mathBlock') { element = document.createElement('div'); element.append(mathFragment(document, block.value)); }
      else if (block.type === 'thematicBreak') element = document.createElement('hr');
      else if (block.type === 'blockquote') { element = document.createElement('blockquote'); appendBlocks(element, block.children, document); }
      else if (block.type === 'list') { element = document.createElement(block.ordered ? 'ol' : 'ul'); if (block.ordered && block.start > 1) element.start = block.start; for (const item of block.items) { const li = document.createElement('li'); appendBlocks(li, item.children, document); element.append(li); } }
      else if (block.type === 'table') { element = document.createElement('table'); const head = document.createElement('thead'), row = document.createElement('tr'); block.headers.forEach((cell, index) => { const th = document.createElement('th'); if (block.align[index]) th.className = `align-${block.align[index]}`; appendInline(th, cell, document); row.append(th); }); head.append(row); element.append(head); const body = document.createElement('tbody'); for (const sourceRow of block.rows) { const tr = document.createElement('tr'); sourceRow.forEach((cell, index) => { const td = document.createElement('td'); if (block.align[index]) td.className = `align-${block.align[index]}`; appendInline(td, cell, document); tr.append(td); }); body.append(tr); } element.append(body); }
      else continue;
      if (block.type === 'heading' || block.type === 'paragraph') appendInline(element, block.children, document);
      parent.append(element);
    }
  }

  function renderDOM(source, document) {
    const fragment = document.createDocumentFragment();
    appendBlocks(fragment, parse(source), document);
    return fragment;
  }

  return { parse, renderDOM, safeUrl, mathStructure };
});
