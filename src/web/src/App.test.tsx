import { screen } from '@testing-library/react';
import { describe, expect, it } from 'vitest';
import { fakeClient } from '@/test/fake-client';
import { renderWithUser } from '@/test/helpers';
import { App } from './App';

describe('App', () => {
  it('renders the app title and the question box', () => {
    renderWithUser(
      <App
        client={fakeClient(async function* () {
          yield* [];
        })}
      />,
    );

    expect(screen.getByRole('heading', { name: 'AskPG' })).toBeInTheDocument();
    expect(
      screen.getByRole('textbox', { name: 'Your question' }),
    ).toBeInTheDocument();
  });
});
