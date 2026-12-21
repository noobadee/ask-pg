import { describe, expect, it } from 'vitest';
import { ApiError, type ApiErrorKind } from '@/api/errors';
import { describeError, formatRetryAfter } from './errorMessages';

describe('formatRetryAfter', () => {
  it.each([
    [10, 'less than a minute'],
    [60, '1 minute'],
    [150, '2 minutes'],
    [3599, '59 minutes'],
    [3600, '1 hour'],
    [18000, '5 hours'],
  ])('formats %i seconds as %s', (seconds, expected) => {
    expect(formatRetryAfter(seconds)).toBe(expected);
  });
});

describe('describeError', () => {
  it('explains the daily limit with the time until reset and does not offer a retry', () => {
    const error = new ApiError('rate_limited', 'server text', {
      retryAfterSeconds: 7200,
    });

    expect(describeError(error)).toEqual({
      title: 'Daily limit reached',
      description:
        'The daily request limit has been reached. It resets in 2 hours.',
      retryable: false,
    });
  });

  it('falls back to the server message when there is no Retry-After', () => {
    const error = new ApiError('rate_limited', 'Try again tomorrow.');

    expect(describeError(error).description).toBe('Try again tomorrow.');
  });

  it.each<[ApiErrorKind, boolean]>([
    ['rate_limited', false],
    ['unauthorized', false],
    ['invalid_request', false],
    ['upstream_failure', true],
    ['unavailable', true],
    ['network', true],
    ['unknown', true],
  ])('marks %s as retryable=%s', (kind, retryable) => {
    expect(describeError(new ApiError(kind, 'x')).retryable).toBe(retryable);
  });
});
