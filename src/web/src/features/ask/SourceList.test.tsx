import { render, screen } from '@testing-library/react';
import { describe, expect, it } from 'vitest';
import { formatSourceLabel, SourceList } from './SourceList';

describe('formatSourceLabel', () => {
  it('drops the scheme and www', () => {
    expect(
      formatSourceLabel('https://www.postgresql.org/docs/18/gin.html'),
    ).toBe('postgresql.org/docs/18/gin.html');
  });

  it('returns the input when it is not a URL', () => {
    expect(formatSourceLabel('not a url')).toBe('not a url');
  });
});

describe('SourceList', () => {
  it('lists each source as a numbered link', () => {
    render(
      <SourceList
        sources={[
          { number: 1, url: 'https://www.postgresql.org/docs/18/a.html' },
          { number: 3, url: 'https://www.postgresql.org/docs/18/b.html' },
        ]}
      />,
    );

    const links = screen.getAllByRole('link');
    expect(links).toHaveLength(2);
    expect(links[1]).toHaveAttribute(
      'href',
      'https://www.postgresql.org/docs/18/b.html',
    );
    expect(screen.getByText('[3]')).toBeInTheDocument();
  });

  it('renders nothing when there are no sources', () => {
    const { container } = render(<SourceList sources={[]} />);

    expect(container).toBeEmptyDOMElement();
  });
});
