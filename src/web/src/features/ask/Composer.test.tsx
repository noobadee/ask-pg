import { screen } from '@testing-library/react';
import { describe, expect, it, vi } from 'vitest';
import { renderWithUser } from '@/test/helpers';
import { Composer } from './Composer';

function setup(busy = false) {
  const onSubmit = vi.fn();
  const onStop = vi.fn();
  const rendered = renderWithUser(
    <Composer busy={busy} onSubmit={onSubmit} onStop={onStop} />,
  );
  return {
    ...rendered,
    onSubmit,
    onStop,
    box: screen.getByRole('textbox', { name: 'Your question' }),
  };
}

describe('Composer', () => {
  it('focuses the question box on mount', () => {
    const { box } = setup();

    expect(box).toHaveFocus();
  });

  it('sends the trimmed question on Enter and clears the box', async () => {
    const { user, box, onSubmit } = setup();

    await user.type(box, '  What is VACUUM?  {Enter}');

    expect(onSubmit).toHaveBeenCalledExactlyOnceWith('What is VACUUM?');
    expect(box).toHaveValue('');
  });

  it('sends with the Ask button', async () => {
    const { user, box, onSubmit } = setup();

    await user.type(box, 'hello');
    await user.click(screen.getByRole('button', { name: 'Ask' }));

    expect(onSubmit).toHaveBeenCalledExactlyOnceWith('hello');
  });

  it('adds a new line on Shift+Enter without sending', async () => {
    const { user, box, onSubmit } = setup();

    await user.type(box, 'line one{Shift>}{Enter}{/Shift}line two');

    expect(onSubmit).not.toHaveBeenCalled();
    expect(box).toHaveValue('line one\nline two');
  });

  it('does not send a blank question', async () => {
    const { user, box, onSubmit } = setup();

    await user.type(box, '   {Enter}');

    expect(onSubmit).not.toHaveBeenCalled();
    expect(screen.getByRole('button', { name: 'Ask' })).toBeDisabled();
  });

  it('shows Stop instead of Ask while busy, and Enter does not send', async () => {
    const { user, box, onSubmit, onStop } = setup(true);

    await user.type(box, 'next question{Enter}');
    await user.click(screen.getByRole('button', { name: 'Stop' }));

    expect(
      screen.queryByRole('button', { name: 'Ask' }),
    ).not.toBeInTheDocument();
    expect(onSubmit).not.toHaveBeenCalled();
    expect(onStop).toHaveBeenCalledOnce();
  });

  it('shows a character counter near the limit and stops at the limit', async () => {
    const { user, box } = setup();

    await user.click(box);
    await user.paste('a'.repeat(2100));

    expect(box).toHaveValue('a'.repeat(2000));
    expect(screen.getByText('2000/2000')).toBeInTheDocument();
  });
});
