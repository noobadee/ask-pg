// @vitest-environment node
import { HttpResponse, http } from 'msw';
import { describe, expect, it } from 'vitest';
import { createApiClient } from '@/api/client';
import { server } from '@/test/server';

const client = createApiClient({
  baseUrl: 'http://api.test',
  getToken: async () => 'token',
});

describe('session requests', () => {
  it('loads the session with the bearer token', async () => {
    let authorization: string | null = null;
    server.use(
      http.get('http://api.test/session', ({ request }) => {
        authorization = request.headers.get('Authorization');
        return HttpResponse.json({ turns: [], max_turns: 10 });
      }),
    );

    await expect(client.getSession()).resolves.toEqual({
      turns: [],
      max_turns: 10,
    });
    expect(authorization).toBe('Bearer token');
  });

  it('deletes the session', async () => {
    server.use(
      http.delete(
        'http://api.test/session',
        () => new HttpResponse(null, { status: 204 }),
      ),
    );

    await expect(client.deleteSession()).resolves.toBeUndefined();
  });

  it('reports a full session', async () => {
    server.use(
      http.post('http://api.test/ask/stream', () =>
        HttpResponse.json({ detail: 'full' }, { status: 409 }),
      ),
    );

    const events = client.askStream({ query: 'q' });

    await expect(events.next()).rejects.toMatchObject({ kind: 'session_full' });
  });
});
