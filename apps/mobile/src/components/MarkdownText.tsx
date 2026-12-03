import { Platform, Text, type TextStyle } from 'react-native';
import ReactMarkdown from 'react-markdown';
import rehypeKatex from 'rehype-katex';
import remarkMath from 'remark-math';

import { markdownText } from './markdown-text';

type Props = { value: string; style?: TextStyle };

/** Render read-only Markdown with LaTeX on web; retain a native-safe text fallback. */
export function MarkdownText({ value, style }: Props) {
  if (Platform.OS !== 'web') return <Text style={style}>{markdownText(value)}</Text>;
  return (
    <span className="ai-notes-markdown" style={style as React.CSSProperties}>
      <ReactMarkdown remarkPlugins={[remarkMath]} rehypePlugins={[rehypeKatex]}>
        {value}
      </ReactMarkdown>
    </span>
  );
}
