import { describe, expect, it } from 'vitest';
import { ApiError } from '@/api/errors';
import type { AskResponse } from '@/api/types';
import { type AskState, askReducer, IDLE_STATE } from './askState';

const RESPONSE: AskResponse = {
  answer: 'Use VACUUM [1].',
  answered: true,
  sources: [{ number: 1, url: 'https://example.org/vacuum' }],
};

describe('askReducer', () => {
  it('moves from loading to streaming on the first delta and then appends', () => {
    let state: AskState = askReducer(IDLE_STATE, {
      type: 'started',
      query: 'q',
    });
    expect(state).toEqual({ status: 'loading', query: 'q' });

    state = askReducer(state, { type: 'delta', text: 'Use ' });
    state = askReducer(state, { type: 'delta', text: 'VACUUM' });

    expect(state).toEqual({
      status: 'streaming',
      query: 'q',
      text: 'Use VACUUM',
    });
  });

  it('replaces the streamed text with the final response', () => {
    const streaming: AskState = {
      status: 'streaming',
      query: 'q',
      text: ' Use',
    };

    const state = askReducer(streaming, {
      type: 'completed',
      response: RESPONSE,
    });

    expect(state).toEqual({ status: 'done', query: 'q', response: RESPONSE });
  });

  it('keeps the partial text when a stream fails', () => {
    const error = new ApiError('network', 'dropped');
    const streaming: AskState = {
      status: 'streaming',
      query: 'q',
      text: 'Use',
    };

    const state = askReducer(streaming, { type: 'failed', error });

    expect(state).toEqual({
      status: 'error',
      query: 'q',
      error,
      partialText: 'Use',
    });
  });

  it('has no partial text when the request fails before streaming', () => {
    const error = new ApiError('rate_limited', 'limit');
    const loading: AskState = { status: 'loading', query: 'q' };

    const state = askReducer(loading, { type: 'failed', error });

    expect(state).toMatchObject({ status: 'error', partialText: '' });
  });

  it('ignores events that arrive when nothing is running', () => {
    expect(askReducer(IDLE_STATE, { type: 'delta', text: 'late' })).toBe(
      IDLE_STATE,
    );
    expect(
      askReducer(IDLE_STATE, { type: 'completed', response: RESPONSE }),
    ).toBe(IDLE_STATE);
    expect(
      askReducer(IDLE_STATE, {
        type: 'failed',
        error: new ApiError('unknown', 'x'),
      }),
    ).toBe(IDLE_STATE);
  });

  it('returns to idle on reset', () => {
    const done: AskState = { status: 'done', query: 'q', response: RESPONSE };

    expect(askReducer(done, { type: 'reset' })).toEqual(IDLE_STATE);
  });
});
