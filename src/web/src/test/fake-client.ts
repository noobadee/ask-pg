import type { ApiClient } from '@/api/client';
import type { AskRequest, AskResponse, StreamEvent } from '@/api/types';

export type StreamFactory = (
  request: AskRequest,
  signal: AbortSignal | undefined,
) => AsyncGenerator<StreamEvent>;

/** An ApiClient whose streams come from a test-supplied async generator. */
export function fakeClient(factory: StreamFactory): ApiClient {
  return {
    askStream: (request, options) => factory(request, options?.signal),
  };
}

/** A promise that the test opens by hand, to hold a stream at a known point. */
export function gate() {
  let open: () => void = () => undefined;
  const promise = new Promise<void>((resolve) => {
    open = resolve;
  });
  return { promise, open };
}

/** Wait until the signal aborts, then reject the way fetch does. */
export function untilAborted(signal: AbortSignal | undefined): Promise<never> {
  return new Promise<never>((_resolve, reject) => {
    const abort = () => reject(new DOMException('Aborted', 'AbortError'));
    if (signal?.aborted) {
      abort();
    } else {
      signal?.addEventListener('abort', abort);
    }
  });
}

export function answer(
  text: string,
  overrides: Partial<AskResponse> = {},
): AskResponse {
  return { answer: text, answered: true, sources: [], ...overrides };
}
