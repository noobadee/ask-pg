import { act, renderHook, waitFor } from '@testing-library/react';
import { describe, expect, it } from 'vitest';
import type { ApiClient } from '@/api/client';
import { ApiError } from '@/api/errors';
import type { AskRequest, AskResponse, StreamEvent } from '@/api/types';
import { useAskStream } from './useAskStream';

type StreamFactory = (
  request: AskRequest,
  signal: AbortSignal | undefined,
) => AsyncGenerator<StreamEvent>;

function fakeClient(factory: StreamFactory): ApiClient {
  return {
    askStream: (request, options) => factory(request, options?.signal),
    getSession: async () => ({ turns: [], max_turns: 10 }),
    deleteSession: async () => undefined,
  };
}

function gate() {
  let open: () => void = () => undefined;
  const promise = new Promise<void>((resolve) => {
    open = resolve;
  });
  return { promise, open };
}

function answer(text: string): AskResponse {
  return { answer: text, answered: true, sources: [] };
}

describe('useAskStream', () => {
  it('goes through loading, streaming and done', async () => {
    const first = gate();
    const second = gate();
    const requests: AskRequest[] = [];
    const client = fakeClient(async function* (request) {
      requests.push(request);
      await first.promise;
      yield { type: 'delta', text: 'Use ' };
      await second.promise;
      yield { type: 'delta', text: 'VACUUM.' };
      yield { type: 'done', response: answer('Use VACUUM. [1]') };
    });
    const { result } = renderHook(() => useAskStream(client));

    act(() => {
      void result.current.ask('  How do I vacuum?  ');
    });
    expect(result.current.state).toEqual({
      status: 'loading',
      query: 'How do I vacuum?',
    });
    expect(requests).toEqual([{ query: 'How do I vacuum?' }]);

    await act(async () => {
      first.open();
    });
    await waitFor(() =>
      expect(result.current.state).toEqual({
        status: 'streaming',
        query: 'How do I vacuum?',
        text: 'Use ',
      }),
    );

    await act(async () => {
      second.open();
    });
    await waitFor(() =>
      expect(result.current.state).toEqual({
        status: 'done',
        query: 'How do I vacuum?',
        response: answer('Use VACUUM. [1]'),
      }),
    );
  });

  it('ignores a blank question', async () => {
    const requests: AskRequest[] = [];
    const client = fakeClient(async function* (request) {
      requests.push(request);
      yield { type: 'done', response: answer('x') };
    });
    const { result } = renderHook(() => useAskStream(client));

    await act(async () => {
      await result.current.ask('   ');
    });

    expect(result.current.state).toEqual({ status: 'idle' });
    expect(requests).toEqual([]);
  });

  it('shows a server error event as an upstream failure and keeps partial text', async () => {
    const client = fakeClient(async function* () {
      yield { type: 'delta', text: 'Partial' };
      yield { type: 'error', detail: 'answer generation failed' };
    });
    const { result } = renderHook(() => useAskStream(client));

    await act(async () => {
      await result.current.ask('q');
    });

    expect(result.current.state).toMatchObject({
      status: 'error',
      partialText: 'Partial',
      error: { kind: 'upstream_failure', message: 'answer generation failed' },
    });
  });

  it('shows an ApiError thrown before any text', async () => {
    const client = fakeClient(async function* () {
      yield* [] as StreamEvent[];
      throw new ApiError('rate_limited', 'limit reached', {
        status: 429,
        retryAfterSeconds: 60,
      });
    });
    const { result } = renderHook(() => useAskStream(client));

    await act(async () => {
      await result.current.ask('q');
    });

    expect(result.current.state).toMatchObject({
      status: 'error',
      partialText: '',
      error: { kind: 'rate_limited', retryAfterSeconds: 60 },
    });
  });

  it('wraps an unexpected error as an unknown ApiError', async () => {
    const client = fakeClient(async function* () {
      yield* [] as StreamEvent[];
      throw new TypeError('boom');
    });
    const { result } = renderHook(() => useAskStream(client));

    await act(async () => {
      await result.current.ask('q');
    });

    expect(result.current.state).toMatchObject({
      status: 'error',
      error: { name: 'ApiError', kind: 'unknown' },
    });
  });

  it('returns to idle without an error when reset aborts a running request', async () => {
    let sawAbort = false;
    const client = fakeClient(async function* (_request, signal) {
      yield* [] as StreamEvent[];
      await new Promise<never>((_resolve, reject) => {
        const abort = () => {
          sawAbort = true;
          reject(new DOMException('Aborted', 'AbortError'));
        };
        if (signal?.aborted) {
          abort();
        } else {
          signal?.addEventListener('abort', abort);
        }
      });
    });
    const { result } = renderHook(() => useAskStream(client));

    act(() => {
      void result.current.ask('q');
    });
    expect(result.current.state.status).toBe('loading');

    act(() => {
      result.current.reset();
    });

    await waitFor(() => expect(sawAbort).toBe(true));
    expect(result.current.state).toEqual({ status: 'idle' });
  });

  it('drops the events of a request that a newer question replaced', async () => {
    const release = gate();
    const client = fakeClient(async function* (request) {
      if (request.query === 'first') {
        await release.promise;
        yield { type: 'done', response: answer('stale answer') };
        return;
      }
      yield { type: 'done', response: answer('fresh answer') };
    });
    const { result } = renderHook(() => useAskStream(client));

    act(() => {
      void result.current.ask('first');
    });
    await act(async () => {
      await result.current.ask('second');
    });
    expect(result.current.state).toMatchObject({
      status: 'done',
      query: 'second',
    });

    await act(async () => {
      release.open();
    });

    expect(result.current.state).toEqual({
      status: 'done',
      query: 'second',
      response: answer('fresh answer'),
    });
  });
});
