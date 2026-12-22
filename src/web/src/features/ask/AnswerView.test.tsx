import { screen } from '@testing-library/react';
import { describe, expect, it, vi } from 'vitest';
import { ApiError } from '@/api/errors';
import { answer } from '@/test/fake-client';
import { renderWithUser } from '@/test/helpers';
import { AnswerView, EXAMPLE_QUESTIONS } from './AnswerView';
import type { AskState } from './askState';

function setup(state: AskState) {
  const onRetry = vi.fn();
  const onPickExample = vi.fn();
  const rendered = renderWithUser(
    <AnswerView
      state={state}
      onRetry={onRetry}
      onPickExample={onPickExample}
    />,
  );
  return { ...rendered, onRetry, onPickExample };
}

describe('AnswerView', () => {
  it('offers example questions when idle', async () => {
    const { user, onPickExample } = setup({ status: 'idle' });

    await user.click(
      screen.getByRole('button', { name: EXAMPLE_QUESTIONS[1] }),
    );

    expect(onPickExample).toHaveBeenCalledExactlyOnceWith(EXAMPLE_QUESTIONS[1]);
  });

  it('shows the question and a loading status before the first token', () => {
    setup({ status: 'loading', query: 'What is VACUUM?' });

    expect(screen.getByText('What is VACUUM?')).toBeInTheDocument();
    expect(screen.getByRole('status')).toHaveTextContent(
      'Searching the documentation',
    );
  });

  it('shows the text received so far while streaming', () => {
    setup({ status: 'streaming', query: 'q', text: 'VACUUM reclaims' });

    expect(screen.getByText('VACUUM reclaims')).toBeInTheDocument();
    expect(screen.getByRole('region', { name: 'Answer' })).toHaveAttribute(
      'aria-busy',
      'true',
    );
  });

  it('shows the final answer with linked citations and a source list', () => {
    setup({
      status: 'done',
      query: 'q',
      response: answer('GIN works [1].', {
        sources: [
          { number: 1, url: 'https://www.postgresql.org/docs/18/gin.html' },
        ],
      }),
    });

    expect(screen.getByRole('region', { name: 'Answer' })).toHaveAttribute(
      'aria-busy',
      'false',
    );
    expect(screen.getByRole('link', { name: 'Source 1' })).toHaveAttribute(
      'href',
      'https://www.postgresql.org/docs/18/gin.html',
    );
    expect(screen.getByRole('region', { name: 'Sources' })).toBeInTheDocument();
  });

  it('explains an unanswered question without a source list', () => {
    setup({
      status: 'done',
      query: 'q',
      response: answer(
        'The documentation passages I retrieved do not answer this question.',
        {
          answered: false,
        },
      ),
    });

    expect(screen.getByRole('status')).toHaveTextContent(
      'No answer in the documentation',
    );
    expect(screen.getByRole('status')).toHaveTextContent(
      'do not answer this question',
    );
    expect(
      screen.queryByRole('region', { name: 'Sources' }),
    ).not.toBeInTheDocument();
  });

  it('shows a retryable error with the partial text and retries the same question', async () => {
    const { user, onRetry } = setup({
      status: 'error',
      query: 'What is VACUUM?',
      error: new ApiError('network', 'dropped'),
      partialText: 'VACUUM reclaims',
    });

    expect(screen.getByText('VACUUM reclaims')).toBeInTheDocument();
    expect(screen.getByRole('alert')).toHaveTextContent('Connection problem');

    await user.click(screen.getByRole('button', { name: 'Try again' }));

    expect(onRetry).toHaveBeenCalledExactlyOnceWith('What is VACUUM?');
  });

  it('shows the rate limit with the reset time and no retry button', () => {
    setup({
      status: 'error',
      query: 'q',
      error: new ApiError('rate_limited', 'x', {
        status: 429,
        retryAfterSeconds: 7200,
      }),
      partialText: '',
    });

    expect(screen.getByRole('alert')).toHaveTextContent('It resets in 2 hours');
    expect(
      screen.queryByRole('button', { name: 'Try again' }),
    ).not.toBeInTheDocument();
  });
});
