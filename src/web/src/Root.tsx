import { UserButton, useAuth } from '@clerk/react';
import { useMemo } from 'react';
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

  return <App client={client} headerAction={<UserButton />} />;
}

export function Root({ apiBaseUrl }: RootProps) {
  return (
    <AuthGate>
      <SignedInApp apiBaseUrl={apiBaseUrl} />
    </AuthGate>
  );
}
