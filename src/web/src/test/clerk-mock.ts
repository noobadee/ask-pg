/** Mutable stand-in for what Clerk's useAuth returns. Tests assign auth.current. */
export interface FakeAuth {
  isLoaded: boolean;
  isSignedIn: boolean | undefined;
  getToken: () => Promise<string | null>;
}

export const SIGNED_OUT: FakeAuth = {
  isLoaded: true,
  isSignedIn: false,
  getToken: async () => null,
};

export function signedIn(token: string): FakeAuth {
  return { isLoaded: true, isSignedIn: true, getToken: async () => token };
}
