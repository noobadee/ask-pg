import { type ReactNode, useMemo } from 'react';
import Markdown, { type Components } from 'react-markdown';
import type { Source } from '@/api/types';
import { CITATION_HREF_PREFIX, remarkCitations } from './remarkCitations';

export interface AnswerBodyProps {
  /** Markdown from the model, possibly still arriving. */
  text: string;
  /** Known only after the stream finishes. Markers without a source stay plain text. */
  sources?: Source[];
}

const REMARK_PLUGINS = [remarkCitations];

function isBlockCode(className: string | undefined, children: ReactNode) {
  return (
    Boolean(className?.startsWith('language-')) ||
    String(children ?? '').includes('\n')
  );
}

function createComponents(sources: Source[]): Components {
  const urlByNumber = new Map(
    sources.map((source) => [source.number, source.url]),
  );

  return {
    p: ({ children }) => (
      <p className="leading-7 [&:not(:first-child)]:mt-4">{children}</p>
    ),
    ul: ({ children }) => (
      <ul className="my-4 ml-6 list-disc space-y-2">{children}</ul>
    ),
    ol: ({ children }) => (
      <ol className="my-4 ml-6 list-decimal space-y-2">{children}</ol>
    ),
    li: ({ children }) => <li className="leading-7">{children}</li>,
    strong: ({ children }) => (
      <strong className="font-semibold">{children}</strong>
    ),
    h1: ({ children }) => (
      <h3 className="mt-6 text-lg font-semibold">{children}</h3>
    ),
    h2: ({ children }) => (
      <h3 className="mt-6 text-lg font-semibold">{children}</h3>
    ),
    h3: ({ children }) => <h4 className="mt-5 font-semibold">{children}</h4>,
    blockquote: ({ children }) => (
      <blockquote className="mt-4 border-l-2 border-border pl-4 text-muted-foreground">
        {children}
      </blockquote>
    ),
    pre: ({ children }) => (
      <pre className="my-4 overflow-x-auto rounded-lg border border-border bg-muted p-4 text-sm">
        {children}
      </pre>
    ),
    code: ({ className, children }) =>
      isBlockCode(className, children) ? (
        <code className="font-mono">{children}</code>
      ) : (
        <code className="rounded bg-muted px-1.5 py-0.5 font-mono text-[0.875em]">
          {children}
        </code>
      ),
    a: ({ href, children }) => {
      if (href?.startsWith(CITATION_HREF_PREFIX)) {
        const number = Number(href.slice(CITATION_HREF_PREFIX.length));
        const url = urlByNumber.get(number);
        if (url === undefined) {
          return <span className="text-muted-foreground">{children}</span>;
        }
        return (
          <a
            href={url}
            target="_blank"
            rel="noopener noreferrer"
            aria-label={`Source ${number}`}
            className="font-medium text-primary hover:underline"
          >
            {children}
          </a>
        );
      }
      return (
        <a
          href={href}
          target="_blank"
          rel="noopener noreferrer"
          className="text-primary underline underline-offset-4"
        >
          {children}
        </a>
      );
    },
  };
}

export function AnswerBody({ text, sources = [] }: AnswerBodyProps) {
  const components = useMemo(() => createComponents(sources), [sources]);

  return (
    <div className="text-base">
      <Markdown remarkPlugins={REMARK_PLUGINS} components={components}>
        {text}
      </Markdown>
    </div>
  );
}
