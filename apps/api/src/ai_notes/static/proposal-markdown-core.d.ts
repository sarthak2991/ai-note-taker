export type ProposalMarkdownInline =
  | { type: 'text'; value: string }
  | { type: 'image'; alt: string; url: string | null; title: string | null }
  | { type: 'link'; children: ProposalMarkdownInline[]; url: string | null; title: string | null }
  | { type: 'code'; value: string }
  | { type: 'strong' | 'emphasis' | 'delete'; children: ProposalMarkdownInline[] }
  | { type: 'math'; value: string; display: boolean };

export type ProposalMarkdownBlock =
  | { type: 'heading'; depth: number; children: ProposalMarkdownInline[] }
  | { type: 'paragraph'; children: ProposalMarkdownInline[] }
  | { type: 'codeBlock'; value: string; language: string | null }
  | { type: 'mathBlock'; value: string }
  | { type: 'thematicBreak' }
  | { type: 'blockquote'; children: ProposalMarkdownBlock[] }
  | { type: 'list'; ordered: boolean; start: number | null; items: Array<{ type: 'listItem'; children: ProposalMarkdownBlock[] }> }
  | { type: 'table'; headers: ProposalMarkdownInline[][]; align: Array<'left' | 'center' | 'right' | null>; rows: ProposalMarkdownInline[][][] };

export type ProposalMathStructure =
  | { type: 'mfrac' | 'msup'; values: [string, string] }
  | { type: 'mi'; value: string };

export function parse(source: string): ProposalMarkdownBlock[];
export function renderDOM(source: string, document: Document): DocumentFragment;
export function safeUrl(value: string): string | null;
export function mathStructure(source: string): ProposalMathStructure;
