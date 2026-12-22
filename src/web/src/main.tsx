import { ClerkProvider } from '@clerk/react';
import { StrictMode } from 'react';
import { createRoot } from 'react-dom/client';
import { getApiBaseUrl, getClerkPublishableKey } from './config';
import { Root } from './Root';
import './index.css';

const rootElement = document.getElementById('root');
if (!rootElement) {
  throw new Error('Root element #root was not found in index.html');
}

// Read and validate the build variables before rendering, so a bad deploy fails loudly.
const apiBaseUrl = getApiBaseUrl();
const publishableKey = getClerkPublishableKey();

createRoot(rootElement).render(
  <StrictMode>
    <ClerkProvider publishableKey={publishableKey} afterSignOutUrl="/">
      <Root apiBaseUrl={apiBaseUrl} />
    </ClerkProvider>
  </StrictMode>,
);
