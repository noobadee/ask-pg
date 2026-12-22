import { describe, expect, it } from 'vitest';
import { ApiError, errorFromResponse } from '@/api/errors';

function jsonResponse(
  body: unknown,
  status: number,
  headers: Record<string, string> = {},
): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { 'Content-Type': 'application/json', ...headers },
  });
}

describe('errorFromResponse', () => {
  it('maps 429 to rate_limited and keeps the detail and Retry-After', async () => {
    const error = await errorFromResponse(
      jsonResponse(
        {
          detail:
            'The daily request limit has been reached. Try again tomorrow.',
        },
        429,
        { 'Retry-After': '3600' },
      ),
    );

    expect(error).toBeInstanceOf(ApiError);
    expect(error.kind).toBe('rate_limited');
    expect(error.status).toBe(429);
    expect(error.retryAfterSeconds).toBe(3600);
    expect(error.message).toBe(
      'The daily request limit has been reached. Try again tomorrow.',
    );
  });

  it.each([
    [401, 'unauthorized'],
    [403, 'unauthorized'],
    [422, 'invalid_request'],
    [502, 'upstream_failure'],
    [503, 'unavailable'],
    [500, 'unknown'],
  ])('maps status %i to %s', async (status, kind) => {
    const error = await errorFromResponse(
      jsonResponse({ detail: 'x' }, status),
    );

    expect(error.kind).toBe(kind);
  });

  it('falls back to a generic message when detail is not a string', async () => {
    const error = await errorFromResponse(
      jsonResponse({ detail: [{ msg: 'field required' }] }, 422),
    );

    expect(error.message).toBe('Request failed with status 422');
    expect(error.retryAfterSeconds).toBeNull();
  });

  it('copes with a response body that is not JSON', async () => {
    const error = await errorFromResponse(
      new Response('Bad Gateway', { status: 502 }),
    );

    expect(error.kind).toBe('upstream_failure');
    expect(error.message).toBe('Request failed with status 502');
  });
});
