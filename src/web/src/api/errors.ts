export type ApiErrorKind =
  | 'invalid_request'
  | 'unauthorized'
  | 'session_full'
  | 'rate_limited'
  | 'upstream_failure'
  | 'unavailable'
  | 'network'
  | 'unknown';

interface ApiErrorOptions {
  status?: number;
  retryAfterSeconds?: number;
  cause?: unknown;
}

export class ApiError extends Error {
  readonly kind: ApiErrorKind;
  readonly status: number | null;
  readonly retryAfterSeconds: number | null;

  constructor(
    kind: ApiErrorKind,
    message: string,
    options: ApiErrorOptions = {},
  ) {
    super(message, { cause: options.cause });
    this.name = 'ApiError';
    this.kind = kind;
    this.status = options.status ?? null;
    this.retryAfterSeconds = options.retryAfterSeconds ?? null;
  }
}

function kindForStatus(status: number): ApiErrorKind {
  if (status === 401 || status === 403) {
    return 'unauthorized';
  }
  if (status === 409) {
    return 'session_full';
  }
  if (status === 422) {
    return 'invalid_request';
  }
  if (status === 429) {
    return 'rate_limited';
  }
  if (status === 502) {
    return 'upstream_failure';
  }
  if (status === 503) {
    return 'unavailable';
  }
  return 'unknown';
}

async function readDetail(response: Response): Promise<string | null> {
  try {
    const body: unknown = await response.json();
    if (
      typeof body === 'object' &&
      body !== null &&
      'detail' in body &&
      typeof body.detail === 'string'
    ) {
      return body.detail;
    }
    return null;
  } catch {
    return null;
  }
}

function parseRetryAfter(value: string | null): number | undefined {
  if (value === null) {
    return undefined;
  }
  const seconds = Number.parseInt(value, 10);
  return Number.isFinite(seconds) && seconds >= 0 ? seconds : undefined;
}

/** Convert a non-2xx response into an ApiError. FastAPI 422 details are arrays, so only string details are kept. */
export async function errorFromResponse(response: Response): Promise<ApiError> {
  const detail = await readDetail(response);
  return new ApiError(
    kindForStatus(response.status),
    detail ?? `Request failed with status ${response.status}`,
    {
      status: response.status,
      retryAfterSeconds: parseRetryAfter(response.headers.get('Retry-After')),
    },
  );
}
