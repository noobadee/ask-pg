import { useCallback, useEffect, useReducer, useRef } from 'react';
import type { ApiClient } from '@/api/client';
import { ApiError } from '@/api/errors';
import { type AskState, askReducer, IDLE_STATE } from './askState';

export interface UseAskStream {
  state: AskState;
  /** Ask a question. Blank input is ignored. A running request is cancelled first. */
  ask: (query: string) => Promise<void>;
  /** Cancel any running request and return to the idle state. */
  reset: () => void;
}

function isAbortError(error: unknown): boolean {
  return error instanceof DOMException && error.name === 'AbortError';
}

function toApiError(error: unknown): ApiError {
  if (error instanceof ApiError) {
    return error;
  }
  return new ApiError('unknown', 'Something went wrong', { cause: error });
}

export function useAskStream(client: ApiClient): UseAskStream {
  const [state, dispatch] = useReducer(askReducer, IDLE_STATE);
  const controllerRef = useRef<AbortController | null>(null);

  useEffect(() => {
    return () => {
      controllerRef.current?.abort();
    };
  }, []);

  const reset = useCallback(() => {
    controllerRef.current?.abort();
    controllerRef.current = null;
    dispatch({ type: 'reset' });
  }, []);

  const ask = useCallback(
    async (rawQuery: string) => {
      const query = rawQuery.trim();
      if (query === '') {
        return;
      }

      controllerRef.current?.abort();
      const controller = new AbortController();
      controllerRef.current = controller;
      dispatch({ type: 'started', query });

      try {
        for await (const event of client.askStream(
          { query },
          { signal: controller.signal },
        )) {
          // A newer question or a reset aborted this run: drop late events.
          if (controller.signal.aborted) {
            return;
          }
          if (event.type === 'delta') {
            dispatch({ type: 'delta', text: event.text });
          } else if (event.type === 'done') {
            dispatch({ type: 'completed', response: event.response });
          } else {
            dispatch({
              type: 'failed',
              error: new ApiError('upstream_failure', event.detail),
            });
          }
        }
      } catch (error) {
        if (controller.signal.aborted || isAbortError(error)) {
          return;
        }
        dispatch({ type: 'failed', error: toApiError(error) });
      } finally {
        if (controllerRef.current === controller) {
          controllerRef.current = null;
        }
      }
    },
    [client],
  );

  return { state, ask, reset };
}
