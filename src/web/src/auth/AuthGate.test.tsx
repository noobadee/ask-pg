import { screen } from '@testing-library/react';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import { type FakeAuth, SIGNED_OUT, signedIn } from '@/test/clerk-mock';
import { renderWithUser } from '@/test/helpers';
import { AuthGate } from './AuthGate';

const auth = vi.hoisted(() => ({ current: undefined as unknown as FakeAuth }));

vi.mock('@clerk/react', async () => {
  const { createElement } = await import('react');
  return {
    useAuth: () => auth.current,
    SignInButton: ({ children }: { children: React.ReactNode }) => children,
    UserButton: () => createElement('button', null, 'Account menu'),
  };
});

describe('AuthGate', () => {
  beforeEach(() => {
    auth.current = SIGNED_OUT;
  });

  it('shows a loading status until Clerk has loaded', () => {
    auth.current = {
      isLoaded: false,
      isSignedIn: undefined,
      getToken: async () => null,
    };

    renderWithUser(
      <AuthGate>
        <p>Secret content</p>
      </AuthGate>,
    );

    expect(screen.getByRole('status')).toHaveTextContent('Loading');
    expect(screen.queryByText('Secret content')).not.toBeInTheDocument();
  });

  it('shows the sign-in screen and hides the app when signed out', () => {
    renderWithUser(
      <AuthGate>
        <p>Secret content</p>
      </AuthGate>,
    );

    expect(screen.getByRole('button', { name: 'Sign in' })).toBeInTheDocument();
    expect(screen.queryByText('Secret content')).not.toBeInTheDocument();
  });

  it('shows the app when signed in', () => {
    auth.current = signedIn('token');

    renderWithUser(
      <AuthGate>
        <p>Secret content</p>
      </AuthGate>,
    );

    expect(screen.getByText('Secret content')).toBeInTheDocument();
    expect(
      screen.queryByRole('button', { name: 'Sign in' }),
    ).not.toBeInTheDocument();
  });
});
