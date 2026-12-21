// @vitest-environment node
import { HttpResponse, http } from 'msw';
import { describe, expect, it } from 'vitest';
import { createApiClient } from '@/api/client';
import { ApiError } from '@/api/errors';
import type { AskResponse, StreamEvent } from '@/api/types';
import { server } from '@/test/server';
import { sseEvent, sseResponse } from '@/test/sse-response';

const BASE_URL = 'https://api.test';
const ANSWER: AskResponse = {
  answer: 'Use VACUUM [1].',
  answered: true,
  sources: [{ number: 1, url: 'https://example.org/vacuum' }],
};

async function collect(
  events: AsyncGenerator<StreamEvent>,
): Promise<StreamEvent[]> {
  const collected: StreamEvent[] = [];
  for await (const event of events) {
    collected.push(event);
  }
  return collected;
}

describe('createApiClient askStream', () => {
  it('posts the request with a Bearer token and yields the events', async () => {
    let receivedBody: unknown;
    let receivedAuthorization: string | null = null;
    server.use(
      http.post(`${BASE_URL}/ask/stream`, async ({ request }) => {
        receivedBody = await request.json();
        receivedAuthorization = request.headers.get('Authorization');
        return sseResponse(
          sseEvent('delta', { text: 'Use VACUUM [1].' }),
          sseEvent('done', ANSWER),
        );
      }),
    );
    const client = createApiClient({
      baseUrl: BASE_URL,
      getToken: async () => 'token-123',
    });

    const events = await collect(
      client.askStream({ query: 'How do I vacuum?' }),
    );

    expect(receivedBody).toEqual({ query: 'How do I vacuum?' });
    expect(receivedAuthorization).toBe('Bearer token-123');
    expect(events).toEqual([
      { type: 'delta', text: 'Use VACUUM [1].' },
      { type: 'done', response: ANSWER },
    ]);
  });

  it('omits Authorization when there is no token and tolerates a trailing slash', async () => {
    let receivedAuthorization: string | null = 'unset';
    server.use(
      http.post(`${BASE_URL}/ask/stream`, ({ request }) => {
        receivedAuthorization = request.headers.get('Authorization');
        return sseResponse(sseEvent('done', ANSWER));
      }),
    );
    const client = createApiClient({
      baseUrl: `${BASE_URL}/`,
      getToken: async () => null,
    });

    await collect(client.askStream({ query: 'q' }));

    expect(receivedAuthorization).toBeNull();
  });

  it('yields a server error event and stops', async () => {
    server.use(
      http.post(`${BASE_URL}/ask/stream`, () =>
        sseResponse(
          sseEvent('delta', { text: 'partial' }),
          sseEvent('error', { detail: 'answer generation failed' }),
        ),
      ),
    );
    const client = createApiClient({ baseUrl: BASE_URL });

    const events = await collect(client.askStream({ query: 'q' }));

    expect(events).toEqual([
      { type: 'delta', text: 'partial' },
      { type: 'error', detail: 'answer generation failed' },
    ]);
  });

  it('throws rate_limited with the detail and Retry-After for a 429', async () => {
    server.use(
      http.post(`${BASE_URL}/ask/stream`, () =>
        HttpResponse.json(
          {
            detail:
              'The daily request limit has been reached. Try again tomorrow.',
          },
          { status: 429, headers: { 'Retry-After': '120' } },
        ),
      ),
    );
    const client = createApiClient({ baseUrl: BASE_URL });

    await expect(
      collect(client.askStream({ query: 'q' })),
    ).rejects.toMatchObject({
      name: 'ApiError',
      kind: 'rate_limited',
      status: 429,
      retryAfterSeconds: 120,
      message: 'The daily request limit has been reached. Try again tomorrow.',
    });
  });

  it('throws unauthorized for a 401', async () => {
    server.use(
      http.post(`${BASE_URL}/ask/stream`, () =>
        HttpResponse.json({ detail: 'Invalid token' }, { status: 401 }),
      ),
    );
    const client = createApiClient({ baseUrl: BASE_URL });

    await expect(
      collect(client.askStream({ query: 'q' })),
    ).rejects.toMatchObject({
      kind: 'unauthorized',
    });
  });

  it('throws a network error when the request cannot be sent', async () => {
    server.use(http.post(`${BASE_URL}/ask/stream`, () => HttpResponse.error()));
    const client = createApiClient({ baseUrl: BASE_URL });

    await expect(
      collect(client.askStream({ query: 'q' })),
    ).rejects.toMatchObject({
      name: 'ApiError',
      kind: 'network',
    });
  });

  it('throws a network error when the stream ends before done', async () => {
    server.use(
      http.post(`${BASE_URL}/ask/stream`, () =>
        sseResponse(sseEvent('delta', { text: 'cut off' })),
      ),
    );
    const client = createApiClient({ baseUrl: BASE_URL });
    const received: StreamEvent[] = [];

    const run = async () => {
      for await (const event of client.askStream({ query: 'q' })) {
        received.push(event);
      }
    };

    await expect(run()).rejects.toBeInstanceOf(ApiError);
    expect(received).toEqual([{ type: 'delta', text: 'cut off' }]);
  });

  it('rethrows the AbortError when the request is aborted', async () => {
    server.use(
      http.post(`${BASE_URL}/ask/stream`, () =>
        sseResponse(sseEvent('done', ANSWER)),
      ),
    );
    const client = createApiClient({ baseUrl: BASE_URL });
    const controller = new AbortController();
    controller.abort();

    await expect(
      collect(client.askStream({ query: 'q' }, { signal: controller.signal })),
    ).rejects.toMatchObject({ name: 'AbortError' });
  });
});
