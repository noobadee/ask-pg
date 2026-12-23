import { ApiError, errorFromResponse } from '@/api/errors';
import { parseEventStream } from '@/api/sse';
import type { AskRequest, Session, StreamEvent } from '@/api/types';

/** Returns the current session token, or null when nobody is signed in. */
export type GetToken = () => Promise<string | null>;

export interface ApiClientOptions {
  /** Origin of the API, for example https://52-65-95-21.sslip.io. */
  baseUrl: string;
  /** Supplies the Bearer token. The client calls it once per request. */
  getToken?: GetToken;
  /** Replaceable for tests. Defaults to the global fetch. */
  fetchImpl?: typeof fetch;
}

export interface AskStreamOptions {
  signal?: AbortSignal;
}

export interface ApiClient {
  /**
   * Ask a question and receive the answer as typed events.
   *
   * Yields `delta` events, then one `done` event. An `error` event from the
   * server is yielded as-is and ends the stream. Failures before the stream
   * starts, and streams that end early, throw an ApiError. Aborting through
   * the signal throws the browser's AbortError unchanged.
   */
  askStream(
    request: AskRequest,
    options?: AskStreamOptions,
  ): AsyncGenerator<StreamEvent>;
  /** Load the signed-in user's conversation. */
  getSession(options?: AskStreamOptions): Promise<Session>;
  /** Delete the conversation, so the next question starts a new one. */
  deleteSession(): Promise<void>;
}

function isAbortError(error: unknown): boolean {
  return error instanceof DOMException && error.name === 'AbortError';
}

function toNetworkError(cause: unknown): ApiError {
  return new ApiError('network', 'Could not reach the server', { cause });
}

export function createApiClient(options: ApiClientOptions): ApiClient {
  const baseUrl = options.baseUrl.replace(/\/+$/, '');
  const fetchImpl = options.fetchImpl ?? ((...args) => fetch(...args));

  /** Send one authorized request and turn failures into ApiError. */
  async function send(
    path: string,
    init: RequestInit,
    headers: Headers = new Headers(),
  ): Promise<Response> {
    const token = options.getToken ? await options.getToken() : null;
    if (token) {
      headers.set('Authorization', `Bearer ${token}`);
    }

    let response: Response;
    try {
      response = await fetchImpl(`${baseUrl}${path}`, { ...init, headers });
    } catch (error) {
      throw isAbortError(error) ? error : toNetworkError(error);
    }

    if (!response.ok) {
      throw await errorFromResponse(response);
    }
    return response;
  }

  async function openStream(
    request: AskRequest,
    signal: AbortSignal | undefined,
  ): Promise<ReadableStream<Uint8Array>> {
    const response = await send(
      '/ask/stream',
      { method: 'POST', body: JSON.stringify(request), signal },
      new Headers({
        'Content-Type': 'application/json',
        Accept: 'text/event-stream',
      }),
    );
    if (response.body === null) {
      throw new ApiError('unknown', 'The server sent an empty response');
    }
    return response.body;
  }

  async function* askStream(
    request: AskRequest,
    streamOptions: AskStreamOptions = {},
  ): AsyncGenerator<StreamEvent> {
    const body = await openStream(request, streamOptions.signal);

    try {
      for await (const event of parseEventStream(body)) {
        yield event;
        if (event.type === 'done' || event.type === 'error') {
          return;
        }
      }
    } catch (error) {
      if (error instanceof ApiError || isAbortError(error)) {
        throw error;
      }
      throw toNetworkError(error);
    }

    throw new ApiError(
      'network',
      'The connection closed before the answer was complete',
    );
  }

  async function getSession(
    sessionOptions: AskStreamOptions = {},
  ): Promise<Session> {
    const response = await send('/session', {
      method: 'GET',
      signal: sessionOptions.signal,
    });
    return (await response.json()) as Session;
  }

  async function deleteSession(): Promise<void> {
    await send('/session', { method: 'DELETE' });
  }

  return { askStream, getSession, deleteSession };
}
