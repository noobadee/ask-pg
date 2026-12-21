/**
 * Validate the API origin from the build environment.
 *
 * Throws instead of falling back to a default, so a deploy with a missing
 * variable fails loudly rather than calling the wrong server.
 */
export function resolveApiBaseUrl(value: string | undefined): string {
  const trimmed = value?.trim();
  if (!trimmed) {
    throw new Error(
      'VITE_API_URL is not set. Copy .env.example to .env.local.',
    );
  }

  let url: URL;
  try {
    url = new URL(trimmed);
  } catch {
    throw new Error(`VITE_API_URL is not a valid URL: ${trimmed}`);
  }
  if (url.protocol !== 'https:' && url.protocol !== 'http:') {
    throw new Error(`VITE_API_URL must be an http(s) URL: ${trimmed}`);
  }

  return url.origin;
}

export function getApiBaseUrl(): string {
  return resolveApiBaseUrl(import.meta.env.VITE_API_URL);
}

/**
 * Validate the Clerk publishable key from the build environment.
 * Publishable keys start with pk_; a secret key (sk_) must never reach the browser.
 */
export function resolveClerkPublishableKey(value: string | undefined): string {
  const trimmed = value?.trim();
  if (!trimmed) {
    throw new Error(
      'VITE_CLERK_PUBLISHABLE_KEY is not set. Copy .env.example to .env.local.',
    );
  }
  if (!trimmed.startsWith('pk_')) {
    throw new Error(
      'VITE_CLERK_PUBLISHABLE_KEY must be a publishable key starting with pk_',
    );
  }
  return trimmed;
}

export function getClerkPublishableKey(): string {
  return resolveClerkPublishableKey(import.meta.env.VITE_CLERK_PUBLISHABLE_KEY);
}
