import type { ReactNode } from 'react';
import type { ApiClient } from '@/api/client';
import { AskPage } from '@/features/ask/AskPage';

export interface AppProps {
  client: ApiClient;
  /** Account menu shown in the header. */
  headerAction?: ReactNode;
}

export function App({ client, headerAction }: AppProps) {
  return <AskPage client={client} headerAction={headerAction} />;
}
