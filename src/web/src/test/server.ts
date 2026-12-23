import { HttpResponse, http } from 'msw';
import { setupServer } from 'msw/node';

/**
 * Shared MSW server. Tests add their own handlers with server.use(...);
 * setup.ts resets them after every test and fails on unhandled requests.
 * By default the saved session is empty.
 */
export const server = setupServer(
  http.get('*/session', () => HttpResponse.json({ turns: [], max_turns: 10 })),
);
