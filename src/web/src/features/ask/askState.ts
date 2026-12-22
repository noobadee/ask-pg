import type { ApiError } from '@/api/errors';
import type { AskResponse } from '@/api/types';

/** Everything the UI needs to render one question and its answer. */
export type AskState =
  | { status: 'idle' }
  | { status: 'loading'; query: string }
  | { status: 'streaming'; query: string; text: string }
  | { status: 'done'; query: string; response: AskResponse }
  | { status: 'error'; query: string; error: ApiError; partialText: string };

export type AskAction =
  | { type: 'started'; query: string }
  | { type: 'delta'; text: string }
  | { type: 'completed'; response: AskResponse }
  | { type: 'failed'; error: ApiError }
  | { type: 'reset' };

export const IDLE_STATE: AskState = { status: 'idle' };

export function askReducer(state: AskState, action: AskAction): AskState {
  switch (action.type) {
    case 'started':
      return { status: 'loading', query: action.query };

    case 'delta':
      if (state.status === 'loading') {
        return {
          status: 'streaming',
          query: state.query,
          text: action.text,
        };
      }
      if (state.status === 'streaming') {
        return { ...state, text: state.text + action.text };
      }
      return state;

    case 'completed':
      if (state.status === 'loading' || state.status === 'streaming') {
        return {
          status: 'done',
          query: state.query,
          response: action.response,
        };
      }
      return state;

    case 'failed':
      if (state.status === 'loading' || state.status === 'streaming') {
        return {
          status: 'error',
          query: state.query,
          error: action.error,
          partialText: state.status === 'streaming' ? state.text : '',
        };
      }
      return state;

    case 'reset':
      return IDLE_STATE;
  }
}
