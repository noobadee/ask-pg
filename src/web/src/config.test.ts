import { describe, expect, it } from 'vitest';
import { resolveApiBaseUrl, resolveClerkPublishableKey } from '@/config';

describe('resolveApiBaseUrl', () => {
  it('returns the origin and drops a trailing slash or path', () => {
    expect(resolveApiBaseUrl('https://52-65-95-21.sslip.io/')).toBe(
      'https://52-65-95-21.sslip.io',
    );
    expect(resolveApiBaseUrl(' http://localhost:8000/api ')).toBe(
      'http://localhost:8000',
    );
  });

  it.each([undefined, '', '   '])('throws when the value is %j', (value) => {
    expect(() => resolveApiBaseUrl(value)).toThrow('VITE_API_URL is not set');
  });

  it('throws for a value that is not a URL', () => {
    expect(() => resolveApiBaseUrl('not a url')).toThrow('not a valid URL');
  });

  it('throws for a non-http protocol', () => {
    expect(() => resolveApiBaseUrl('ftp://example.org')).toThrow('http(s)');
  });
});

describe('resolveClerkPublishableKey', () => {
  it('returns a trimmed publishable key', () => {
    expect(resolveClerkPublishableKey('  pk_test_abc123  ')).toBe(
      'pk_test_abc123',
    );
  });

  it.each([undefined, '', '   '])('throws when the value is %j', (value) => {
    expect(() => resolveClerkPublishableKey(value)).toThrow(
      'VITE_CLERK_PUBLISHABLE_KEY is not set',
    );
  });

  it('rejects a secret key', () => {
    expect(() => resolveClerkPublishableKey('sk_test_abc123')).toThrow('pk_');
  });
});
