import { Platform, Text, type TextStyle } from 'react-native';
import ReactMarkdown from 'react-markdown';
import rehypeKatex from 'rehype-katex';
import remarkMath from 'remark-math';

import { markdownText } from './markdown-text';

type Props = { value: string; style?: TextStyle; compactHeadingSpacing?: boolean };

/** Render read-only Markdown with LaTeX on web; retain a native-safe text fallback. */
export function MarkdownText({ value, style, compactHeadingSpacing = false }: Props) {
  if (Platform.OS !== 'web') return <Text style={style}>{markdownText(value)}</Text>;
  const headingStyle = { margin: compactHeadingSpacing ? '0' : '0 0 4px' };
  const webStyle = {
    ...style,
    lineHeight: typeof style?.lineHeight === 'number' ? `${style.lineHeight}px` : style?.lineHeight,
  } as React.CSSProperties;
  return (
    <div className="ai-notes-markdown" style={webStyle}>
      <ReactMarkdown
        remarkPlugins={[remarkMath]}
        rehypePlugins={[rehypeKatex]}
        components={{
          p: ({ children }) => <p style={{ margin: '0 0 4px' }}>{children}</p>,
          h1: ({ children }) => <h1 style={headingStyle}>{children}</h1>,
          h2: ({ children }) => <h2 style={headingStyle}>{children}</h2>,
          h3: ({ children }) => <h3 style={headingStyle}>{children}</h3>,
          h4: ({ children }) => <h4 style={headingStyle}>{children}</h4>,
          h5: ({ children }) => <h5 style={headingStyle}>{children}</h5>,
          h6: ({ children }) => <h6 style={headingStyle}>{children}</h6>,
          ul: ({ children }) => <ul style={{ margin: '0 0 4px', paddingLeft: 20 }}>{children}</ul>,
          ol: ({ children }) => <ol style={{ margin: '0 0 4px', paddingLeft: 20 }}>{children}</ol>,
          blockquote: ({ children }) => <blockquote style={{ margin: '0 0 4px 12px' }}>{children}</blockquote>,
          pre: ({ children }) => <pre style={{ margin: '0 0 4px', whiteSpace: 'pre-wrap' }}>{children}</pre>,
        }}
      >
        {value}
      </ReactMarkdown>
    </div>
  );
}
