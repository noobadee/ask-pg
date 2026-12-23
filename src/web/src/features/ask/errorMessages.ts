import type { ApiError } from '@/api/errors';

export interface ErrorDescription {
  title: string;
  description: string;
  /** True when asking the same question again could succeed. */
  retryable: boolean;
}

/** Describe a wait in words, rounding down below an hour and to the nearest hour above it. */
export function formatRetryAfter(seconds: number): string {
  if (seconds < 60) {
    return 'less than a minute';
  }
  if (seconds < 3600) {
    const minutes = Math.floor(seconds / 60);
    return minutes === 1 ? '1 minute' : `${minutes} minutes`;
  }
  const hours = Math.round(seconds / 3600);
  return hours === 1 ? '1 hour' : `${hours} hours`;
}

export function describeError(error: ApiError): ErrorDescription {
  switch (error.kind) {
    case 'rate_limited':
      return {
        title: 'Daily limit reached',
        description:
          error.retryAfterSeconds === null
            ? error.message
            : `The daily request limit has been reached. It resets in ${formatRetryAfter(error.retryAfterSeconds)}.`,
        retryable: false,
      };
    case 'unauthorized':
      return {
        title: 'Please sign in again',
        description: 'Your session has expired or is not valid.',
        retryable: false,
      };
    case 'invalid_request':
      return {
        title: 'That question could not be processed',
        description: 'Try shortening or rephrasing it.',
        retryable: false,
      };
    case 'upstream_failure':
      return {
        title: 'The answer could not be generated',
        description: 'The assistant had a problem. Try asking again.',
        retryable: true,
      };
    case 'unavailable':
      return {
        title: 'Service temporarily unavailable',
        description:
          'The documentation search is not reachable right now. Try again shortly.',
        retryable: true,
      };
    case 'network':
      return {
        title: 'Connection problem',
        description:
          'Could not reach the server. Check your connection and try again.',
        retryable: true,
      };
    case 'unknown':
      return {
        title: 'Something went wrong',
        description: 'An unexpected error occurred. Try asking again.',
        retryable: true,
      };
    case 'session_full':
      return {
        title: 'Session limit reached',
        description: 'Start a new session to ask more questions.',
        retryable: false,
      };
  }
}
