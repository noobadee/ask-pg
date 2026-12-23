import { UserButton, useAuth } from '@clerk/react';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { useMemo, useState } from 'react';
import { createApiClient } from '@/api/client';
import { App } from './App';
import { AuthGate } from './auth/AuthGate';

export interface RootProps {
  /** Validated API origin. */
  apiBaseUrl: string;
}

function SignedInApp({ apiBaseUrl }: RootProps) {
  const { getToken } = useAuth();
  const client = useMemo(
    () => createApiClient({ baseUrl: apiBaseUrl, getToken: () => getToken() }),
    [apiBaseUrl, getToken],
  );
  // Created per sign-in, so one user's cached conversation never reaches another.
  const [queryClient] = useState(() => new QueryClient());

  return (
    <QueryClientProvider client={queryClient}>
      <App client={client} headerAction={<UserButton />} />
    </QueryClientProvider>
  );
}

export function Root({ apiBaseUrl }: RootProps) {
  return (
    <AuthGate>
      <SignedInApp apiBaseUrl={apiBaseUrl} />
    </AuthGate>
  );
}
