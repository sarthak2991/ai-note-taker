/** Convert Markdown to readable plain text for non-editable content. */
function latexText(value: string): string {
  const superscript: Record<string, string> = { '0': '⁰', '1': '¹', '2': '²', '3': '³', '4': '⁴', '5': '⁵', '6': '⁶', '7': '⁷', '8': '⁸', '9': '⁹', '+': '⁺', '-': '⁻', '=': '⁼', '(': '⁽', ')': '⁾' };
  return value
    .replace(/\\frac\{([^{}]+)\}\{([^{}]+)\}/g, '$1⁄$2')
    .replace(/\^\{([^{}]+)\}/g, (_, exponent: string) => [...exponent].map((char) => superscript[char] ?? char).join(''))
    .replace(/\^([A-Za-z0-9])/g, (_, exponent: string) => superscript[exponent] ?? exponent)
    .replace(/\\([A-Za-z]+)/g, '$1');
}

export function markdownText(value: string): string {
  const code: string[] = [];
  const protect = (text: string) => {
    const index = code.push(text) - 1;
    return `\u0000${index}\u0000`;
  };

  return value
    .replace(/```[^\n]*\n([\s\S]*?)(?:\n```|$)|~~~[^\n]*\n([\s\S]*?)(?:\n~~~|$)/g, (_, backtick, tilde) => protect(backtick ?? tilde))
    .replace(/(`+)([^\n]*?)\1/g, (_, _marker, content: string) => protect(content))
    .replace(/^ {0,3}#{1,6}[ \t]+(.+?)[ \t]*#*[ \t]*$/gm, '$1')
    .replace(/^ {0,3}(?:=+|-{3,})[ \t]*$/gm, '')
    .replace(/^[ \t]*>[ \t]?/gm, '')
    .replace(/^([ \t]*)[-+*][ \t]+\[([ xX])\][ \t]+/gm, (_, indent: string, checked: string) => `${indent}${checked.toLowerCase() === 'x' ? '☑' : '☐'} `)
    .replace(/^([ \t]*)[-+*][ \t]+/gm, '$1• ')
    .replace(/!\[([^\]]*)\]\([^)]*\)/g, '$1')
    .replace(/\[([^\]]+)\]\([^)]*\)/g, '$1')
    .replace(/\[([^\]]+)\]\[[^\]]*\]/g, '$1')
    .replace(/^\s*\[[^\]]+\]:\s*\S+.*$/gm, '')
    .replace(/(\*\*|__|~~)(?=\S)([\s\S]*?\S)\1/g, '$2')
    .replace(/(^|[^\w])([*_])(?=\S)([^\n]*?\S)\2(?!\w)/g, '$1$3')
    .replace(/\\([\\`*{}\[\]()#+.!_>~-])/g, '$1')
    .replace(/\$\$([\s\S]+?)\$\$|\$([^$\n]+)\$/g, (_, display, inline) => latexText(display ?? inline))
    .replace(/\u0000(\d+)\u0000/g, (_, index: string) => code[Number(index)]);
}
