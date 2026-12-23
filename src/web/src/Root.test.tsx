import { screen } from '@testing-library/react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { type FakeAuth, SIGNED_OUT, signedIn } from '@/test/clerk-mock';
import { renderWithUser } from '@/test/helpers';
import { Root } from './Root';

const auth = vi.hoisted(() => ({ current: undefined as unknown as FakeAuth }));

vi.mock('@clerk/react', async () => {
  const { createElement } = await import('react');
  return {
    useAuth: () => auth.current,
    SignInButton: ({ children }: { children: React.ReactNode }) => children,
    UserButton: () => createElement('button', null, 'Account menu'),
  };
});

function sseBody(...events: string[]): Response {
  const encoder = new TextEncoder();
  const stream = new ReadableStream<Uint8Array>({
    start(controller) {
      for (const event of events) {
        controller.enqueue(encoder.encode(event));
      }
      controller.close();
    },
  });
  return new Response(stream, {
    headers: { 'Content-Type': 'text/event-stream' },
  });
}

describe('Root', () => {
  beforeEach(() => {
    auth.current = SIGNED_OUT;
  });

  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it('does not call the API and shows sign-in when signed out', () => {
    const fetchMock = vi.fn();
    vi.stubGlobal('fetch', fetchMock);

    renderWithUser(<Root apiBaseUrl="https://api.test" />);

    expect(screen.getByRole('button', { name: 'Sign in' })).toBeInTheDocument();
    expect(fetchMock).not.toHaveBeenCalled();
  });

  it('sends the session token with each question and shows the account menu', async () => {
    auth.current = signedIn('session-token');
    const fetchMock = vi.fn(async (url: string, _init: RequestInit) =>
      url.endsWith('/session')
        ? Response.json({ turns: [], max_turns: 10 })
        : sseBody(
            'event: delta\ndata: {"text":"Answer."}\n\n',
            'event: done\ndata: {"answer":"Answer.","answered":true,"sources":[]}\n\n',
          ),
    );
    vi.stubGlobal('fetch', fetchMock);
    const { user } = renderWithUser(<Root apiBaseUrl="https://api.test" />);

    expect(
      screen.getByRole('button', { name: 'Account menu' }),
    ).toBeInTheDocument();
    await user.type(
      screen.getByRole('textbox', { name: 'Your question' }),
      'What is VACUUM?{Enter}',
    );

    expect(await screen.findByText('Answer.')).toBeInTheDocument();
    const asks = fetchMock.mock.calls.filter(([url]) =>
      url.endsWith('/ask/stream'),
    );
    expect(asks).toHaveLength(1);
    for (const [, init] of fetchMock.mock.calls) {
      expect(new Headers(init.headers).get('Authorization')).toBe(
        'Bearer session-token',
      );
    }
  });
});
