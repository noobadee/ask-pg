import { setupServer } from 'msw/node';

/**
 * Shared MSW server. Tests add their own handlers with server.use(...);
 * setup.ts resets them after every test and fails on unhandled requests.
 */
export const server = setupServer();
