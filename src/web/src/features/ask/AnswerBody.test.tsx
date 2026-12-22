import { render, screen } from '@testing-library/react';
import { describe, expect, it } from 'vitest';
import type { Source } from '@/api/types';
import { AnswerBody } from './AnswerBody';

const SOURCES: Source[] = [
  { number: 1, url: 'https://www.postgresql.org/docs/18/datatype-json.html' },
];

describe('AnswerBody', () => {
  it('turns a known citation marker into a link to its source', () => {
    render(<AnswerBody text="Use a GIN index [1]." sources={SOURCES} />);

    const link = screen.getByRole('link', { name: 'Source 1' });
    expect(link).toHaveAttribute('href', SOURCES[0]?.url);
    expect(link).toHaveAttribute('target', '_blank');
    expect(link).toHaveAttribute('rel', expect.stringContaining('noopener'));
    expect(link).toHaveTextContent('[1]');
  });

  it('keeps the marker as plain text while sources are not known yet', () => {
    render(<AnswerBody text="Streaming still [1]" />);

    expect(screen.queryByRole('link')).not.toBeInTheDocument();
    expect(screen.getByText('[1]')).toBeInTheDocument();
  });

  it('keeps a marker without a matching source as plain text', () => {
    render(<AnswerBody text="Claim [7]" sources={SOURCES} />);

    expect(screen.queryByRole('link')).not.toBeInTheDocument();
    expect(screen.getByText('[7]')).toBeInTheDocument();
  });

  it('renders a fenced code block without the fence characters and leaves brackets in code alone', () => {
    const { container } = render(
      <AnswerBody
        text={'Example:\n\n```sql\nSELECT a[1] FROM t;\n```\n'}
        sources={SOURCES}
      />,
    );

    const pre = container.querySelector('pre');
    expect(pre).not.toBeNull();
    expect(pre).toHaveTextContent('SELECT a[1] FROM t;');
    expect(pre).not.toHaveTextContent('```');
    expect(screen.queryByRole('link')).not.toBeInTheDocument();
  });

  it('renders lists, bold text and inline code', () => {
    const { container } = render(
      <AnswerBody
        text={'- **Default** class uses `jsonb_ops`\n- Other class'}
        sources={SOURCES}
      />,
    );

    expect(screen.getAllByRole('listitem')).toHaveLength(2);
    expect(container.querySelector('strong')).toHaveTextContent('Default');
    expect(container.querySelector('code')).toHaveTextContent('jsonb_ops');
    expect(container.querySelector('pre')).toBeNull();
  });

  it('does not render raw HTML from the model', () => {
    const { container } = render(
      <AnswerBody text={'Hello <script>alert(1)</script> <b>bold</b>'} />,
    );

    expect(container.querySelector('script')).toBeNull();
    expect(container.querySelector('b')).toBeNull();
  });

  it('does not turn a javascript: link into a clickable href', () => {
    render(<AnswerBody text="[click](javascript:alert(1))" />);

    const link = screen.queryByRole('link');
    expect(link?.getAttribute('href') ?? '').not.toContain('javascript:');
  });
});
