import { screen, waitFor } from '@testing-library/react';
import { describe, expect, it, vi } from 'vitest';
import type { Session, SessionTurn } from '@/api/types';
import { answer, fakeClient } from '@/test/fake-client';
import { renderWithUser } from '@/test/helpers';
import { AskPage } from './AskPage';

function turn(question: string): SessionTurn {
  return { question, ...answer(`Answer to ${question}`) };
}

/** A client whose session lives in memory, like the server's. */
function sessionClient(turns: SessionTurn[], maxTurns = 10) {
  let saved = turns;
  const deleteSession = vi.fn(async () => {
    saved = [];
  });
  const client = fakeClient(
    async function* (request) {
      const next = turn(request.query);
      saved = [...saved, next];
      yield { type: 'done', response: next };
    },
    {
      getSession: async (): Promise<Session> => ({
        turns: saved,
        max_turns: maxTurns,
      }),
      deleteSession,
    },
  );
  return { client, deleteSession };
}

describe('AskPage session', () => {
  it('keeps earlier turns and shows each answer once', async () => {
    const { client } = sessionClient([turn('first')]);
    const { user } = renderWithUser(<AskPage client={client} />);
    expect(await screen.findByText('Answer to first')).toBeInTheDocument();

    await user.type(screen.getByRole('textbox'), 'second{Enter}');

    await waitFor(() =>
      expect(screen.getAllByText('Answer to second')).toHaveLength(1),
    );
    expect(screen.getByText('Answer to first')).toBeInTheDocument();
  });

  it('asks for a new session at the limit and deletes the old one', async () => {
    const { client, deleteSession } = sessionClient([turn('first')], 1);
    const { user } = renderWithUser(<AskPage client={client} />);
    const start = await screen.findByRole('button', {
      name: 'Start new session',
    });
    expect(screen.queryByRole('textbox')).not.toBeInTheDocument();

    await user.click(start);

    expect(await screen.findByRole('textbox')).toBeInTheDocument();
    expect(screen.queryByText('Answer to first')).not.toBeInTheDocument();
    expect(deleteSession).toHaveBeenCalledOnce();
  });

  it('keeps the conversation when deleting fails', async () => {
    const { client, deleteSession } = sessionClient([turn('first')]);
    deleteSession.mockRejectedValueOnce(new Error('down'));
    const { user } = renderWithUser(<AskPage client={client} />);
    await screen.findByText('Answer to first');

    await user.click(screen.getByRole('button', { name: 'New session' }));

    expect(await screen.findByRole('alert')).toHaveTextContent(
      'was not deleted',
    );
    expect(screen.getByText('Answer to first')).toBeInTheDocument();
  });
});
