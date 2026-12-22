import { screen, waitFor } from '@testing-library/react';
import { describe, expect, it } from 'vitest';
import type { AskRequest } from '@/api/types';
import { answer, fakeClient, gate, untilAborted } from '@/test/fake-client';
import { renderWithUser } from '@/test/helpers';
import { EXAMPLE_QUESTIONS } from './AnswerView';
import { AskPage } from './AskPage';

const SOURCE_URL = 'https://www.postgresql.org/docs/18/gin.html';

describe('AskPage', () => {
  it('streams an answer and then shows citations and sources', async () => {
    const release = gate();
    const requests: AskRequest[] = [];
    const client = fakeClient(async function* (request) {
      requests.push(request);
      await release.promise;
      yield { type: 'delta', text: 'GIN works [1].' };
      yield {
        type: 'done',
        response: answer('GIN works [1].', {
          sources: [{ number: 1, url: SOURCE_URL }],
        }),
      };
    });
    const { user } = renderWithUser(<AskPage client={client} />);
    const box = screen.getByRole('textbox', { name: 'Your question' });

    await user.type(box, 'What is GIN?{Enter}');

    expect(requests).toEqual([{ query: 'What is GIN?' }]);
    expect(box).toHaveValue('');
    expect(screen.getByText('What is GIN?')).toBeInTheDocument();
    expect(screen.getByRole('status')).toHaveTextContent(
      'Searching the documentation',
    );
    expect(screen.getByRole('button', { name: 'Stop' })).toBeInTheDocument();

    release.open();

    const link = await screen.findByRole('link', { name: 'Source 1' });
    expect(link).toHaveAttribute('href', SOURCE_URL);
    expect(screen.getByRole('button', { name: 'Ask' })).toBeInTheDocument();
  });

  it('asks an example question when it is clicked', async () => {
    const requests: AskRequest[] = [];
    const client = fakeClient(async function* (request) {
      requests.push(request);
      yield { type: 'done', response: answer('Done.') };
    });
    const { user } = renderWithUser(<AskPage client={client} />);

    await user.click(
      screen.getByRole('button', { name: EXAMPLE_QUESTIONS[0] }),
    );

    await waitFor(() =>
      expect(requests).toEqual([{ query: EXAMPLE_QUESTIONS[0] }]),
    );
  });

  it('starts a new session: clears the answer, empties the box and focuses it', async () => {
    const client = fakeClient(async function* () {
      yield { type: 'done', response: answer('First answer.') };
    });
    const { user } = renderWithUser(<AskPage client={client} />);
    const newSession = screen.getByRole('button', { name: 'New session' });
    expect(newSession).toBeDisabled();

    await user.type(
      screen.getByRole('textbox', { name: 'Your question' }),
      'first{Enter}',
    );
    expect(await screen.findByText('First answer.')).toBeInTheDocument();
    await user.type(
      screen.getByRole('textbox', { name: 'Your question' }),
      'draft',
    );

    await user.click(newSession);

    expect(screen.queryByText('First answer.')).not.toBeInTheDocument();
    expect(
      screen.getByRole('button', { name: EXAMPLE_QUESTIONS[0] }),
    ).toBeInTheDocument();
    const box = screen.getByRole('textbox', { name: 'Your question' });
    expect(box).toHaveValue('');
    expect(box).toHaveFocus();
    expect(newSession).toBeDisabled();
  });

  it('stops a running answer and returns to the start screen', async () => {
    const client = fakeClient(async function* (_request, signal) {
      yield* [];
      await untilAborted(signal);
    });
    const { user } = renderWithUser(<AskPage client={client} />);

    await user.type(
      screen.getByRole('textbox', { name: 'Your question' }),
      'slow question{Enter}',
    );
    await user.click(await screen.findByRole('button', { name: 'Stop' }));

    expect(screen.queryByRole('alert')).not.toBeInTheDocument();
    expect(
      screen.getByRole('button', { name: EXAMPLE_QUESTIONS[0] }),
    ).toBeInTheDocument();
  });

  it('shows the header action', () => {
    const client = fakeClient(async function* () {
      yield* [];
    });

    renderWithUser(
      <AskPage client={client} headerAction={<span>Account menu</span>} />,
    );

    expect(screen.getByText('Account menu')).toBeInTheDocument();
  });
});
