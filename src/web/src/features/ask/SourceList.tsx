import type { Source } from '@/api/types';

export interface SourceListProps {
  sources: Source[];
}

/** Shorten a documentation URL to host and path for display. */
export function formatSourceLabel(url: string): string {
  try {
    const parsed = new URL(url);
    const host = parsed.hostname.replace(/^www\./, '');
    return `${host}${parsed.pathname}`;
  } catch {
    return url;
  }
}

export function SourceList({ sources }: SourceListProps) {
  if (sources.length === 0) {
    return null;
  }

  return (
    <section aria-label="Sources" className="mt-6 border-t border-border pt-4">
      <h2 className="text-sm font-medium text-muted-foreground">Sources</h2>
      <ul className="mt-2 space-y-1">
        {sources.map((source) => (
          <li key={source.number} className="flex gap-2 text-sm">
            <span className="text-muted-foreground">[{source.number}]</span>
            <a
              href={source.url}
              target="_blank"
              rel="noopener noreferrer"
              className="break-all text-primary hover:underline"
            >
              {formatSourceLabel(source.url)}
            </a>
          </li>
        ))}
      </ul>
    </section>
  );
}
