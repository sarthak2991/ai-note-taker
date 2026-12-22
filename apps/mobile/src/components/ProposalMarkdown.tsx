import React, { createElement, type ReactNode } from 'react';
import { Platform, type TextStyle } from 'react-native';

import {
  mathStructure,
  parse,
  safeUrl,
  type ProposalMarkdownBlock,
  type ProposalMarkdownInline,
} from '../proposal-markdown/proposal-markdown-core.js';
import { MarkdownText } from './MarkdownText';

type Props = { value: string; style?: TextStyle; compactHeadingSpacing?: boolean };

function renderMath(value: string, display: boolean, key: string): ReactNode {
  const structure = mathStructure(value);
  const children = structure.type === 'mi'
    ? createElement('mi', null, structure.value)
    : createElement(structure.type, null, ...structure.values.map((part, index) => createElement('mi', { key: `${key}-${index}` }, part)));
  return createElement('math', { key, display: display ? 'block' : undefined }, children);
}

function renderInline(node: ProposalMarkdownInline, index: number, keyPrefix: string): ReactNode {
  const key = `${keyPrefix}-${index}`;
  if (node.type === 'text') return node.value;
  if (node.type === 'image') {
    return node.alt ? `[Image: ${node.alt}]` : '[Image]';
  }
  if (node.type === 'code') return createElement('code', { key }, node.value);
  if (node.type === 'math') return renderMath(node.value, node.display, key);
  const tags = { strong: 'strong', emphasis: 'em', delete: 'del', link: 'a' } as const;
  const tag = tags[node.type];
  const children = node.children.map((child, childIndex) => renderInline(child, childIndex, key));
  if (node.type === 'link') {
    const url = node.url && safeUrl(node.url);
    return url
      ? createElement(tag, { key, href: url, rel: 'noopener noreferrer', target: '_blank' }, ...children)
      : createElement('span', { key }, ...children);
  }
  return createElement(tag, { key }, ...children);
}

function renderBlock(block: ProposalMarkdownBlock, index: number, keyPrefix: string, compactHeadingSpacing: boolean): ReactNode {
  const key = `${keyPrefix}-${index}`;
  if (block.type === 'heading' || block.type === 'paragraph') {
    const tag = block.type === 'heading' ? `h${block.depth}` : 'p';
    const style = block.type === 'heading'
      ? { margin: compactHeadingSpacing ? 0 : '0 0 4px', fontSize: 'inherit', lineHeight: 'inherit' }
      : { margin: '0 0 4px' };
    return createElement(tag, { key, style }, ...block.children.map((node, childIndex) => renderInline(node, childIndex, key)));
  }
  if (block.type === 'codeBlock') return createElement('pre', { key, style: { margin: '0 0 4px', whiteSpace: 'pre-wrap' } }, createElement('code', { 'data-language': block.language ?? undefined }, block.value));
  if (block.type === 'mathBlock') return renderMath(block.value, true, key);
  if (block.type === 'thematicBreak') return createElement('hr', { key });
  if (block.type === 'blockquote') return createElement('blockquote', { key, style: { margin: '0 0 4px 12px' } }, ...block.children.map((child, childIndex) => renderBlock(child, childIndex, key, compactHeadingSpacing)));
  if (block.type === 'list') {
    const items = block.items.map((item, itemIndex) => createElement(
      'li',
      { key: `${key}-item-${itemIndex}` },
      ...item.children.map((child, childIndex) => renderBlock(child, childIndex, `${key}-item-${itemIndex}`, compactHeadingSpacing)),
    ));
    return createElement(block.ordered ? 'ol' : 'ul', { key, start: block.ordered && block.start && block.start > 1 ? block.start : undefined, style: { margin: '0 0 4px', paddingLeft: 20 } }, ...items);
  }
  const header = createElement('thead', { key: `${key}-head` }, createElement(
    'tr',
    null,
    ...block.headers.map((cells, cellIndex) => createElement(
      'th',
      { key: `${key}-th-${cellIndex}`, style: { textAlign: block.align[cellIndex] ?? undefined } },
      ...cells.map((cell, childIndex) => renderInline(cell, childIndex, `${key}-th-${cellIndex}`)),
    )),
  ));
  const rows = block.rows.map((cells, rowIndex) => createElement(
    'tr',
    { key: `${key}-row-${rowIndex}` },
    ...cells.map((cell, cellIndex) => createElement(
      'td',
      { key: `${key}-td-${rowIndex}-${cellIndex}`, style: { textAlign: block.align[cellIndex] ?? undefined } },
      ...cell.map((node, childIndex) => renderInline(node, childIndex, `${key}-td-${rowIndex}-${cellIndex}`)),
    )),
  ));
  return createElement('table', { key, style: { margin: '0 0 4px', borderCollapse: 'collapse' } }, header, createElement('tbody', { key: `${key}-body` }, ...rows));
}

/** Render proposal Markdown from the same safe AST used by API review pages. */
export function ProposalMarkdown({ value, style, compactHeadingSpacing = false }: Props) {
  if (Platform.OS !== 'web') return <MarkdownText value={value} style={style} compactHeadingSpacing={compactHeadingSpacing} />;
  const webStyle = {
    ...style,
    lineHeight: typeof style?.lineHeight === 'number' ? `${style.lineHeight}px` : style?.lineHeight,
  } as React.CSSProperties;
  return (
    <div className="ai-notes-markdown proposal-markdown" style={webStyle}>
      {parse(value).map((block, index) => renderBlock(block, index, 'proposal', compactHeadingSpacing))}
    </div>
  );
}
