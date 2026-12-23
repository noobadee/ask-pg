import { type ReactNode, useEffect, useState } from 'react';
import type { ApiClient } from '@/api/client';
import { Alert, AlertDescription, AlertTitle } from '@/components/ui/alert';
import { Button } from '@/components/ui/button';
import { AnswerView } from './AnswerView';
import { Composer } from './Composer';
import { useAskStream } from './useAskStream';
import { useSession } from './useSession';
import { useStickToBottom } from './useStickToBottom';

export interface AskPageProps {
  client: ApiClient;
  /** Account menu or similar, shown at the right of the header. */
  headerAction?: ReactNode;
}

export function AskPage({ client, headerAction }: AskPageProps) {
  const { state, ask, reset } = useAskStream(client);
  const { turns, isFull, loadFailed, reload, refresh, startNew } =
    useSession(client);
  // Changing the key remounts the composer, which clears and refocuses it.
  const [composerKey, setComposerKey] = useState(0);

  // A finished or rejected question may have changed the saved session.
  useEffect(() => {
    if (state.status === 'done' || state.status === 'error') {
      void refresh();
    }
  }, [state.status, refresh]);

  // Once saved, the current answer is also the last turn: show it only once.
  const last = turns.at(-1);
  const isLastShown =
    state.status === 'done' &&
    last?.question === state.query &&
    last.answer === state.response.answer;
  const history = isLastShown ? turns.slice(0, -1) : turns;

  const scrollSignal =
    state.status === 'streaming'
      ? state.text.length
      : `${state.status}:${turns.length}`;
  const { containerRef, onScroll } =
    useStickToBottom<HTMLElement>(scrollSignal);

  const busy = state.status === 'loading' || state.status === 'streaming';

  function startNewSession() {
    reset();
    setComposerKey((key) => key + 1);
    startNew.mutate();
  }

  return (
    <div className="flex h-dvh flex-col bg-background text-foreground">
      <header className="flex shrink-0 items-center justify-between border-b border-border px-4 py-3">
        <h1 className="text-lg font-semibold">AskPG</h1>
        <div className="flex items-center gap-3">
          <Button
            variant="outline"
            disabled={
              startNew.isPending ||
              (turns.length === 0 && state.status === 'idle')
            }
            onClick={startNewSession}
          >
            New session
          </Button>
          {headerAction}
        </div>
      </header>

      <main
        ref={containerRef}
        onScroll={onScroll}
        className="flex-1 overflow-y-auto px-4 py-6"
      >
        <div className="mx-auto w-full max-w-3xl space-y-6">
          {loadFailed && (
            <Alert role="alert">
              <AlertTitle>Could not load your conversation</AlertTitle>
              <AlertDescription>
                <Button variant="outline" onClick={() => void reload()}>
                  Reload conversation
                </Button>
              </AlertDescription>
            </Alert>
          )}
          {startNew.isError && (
            <Alert role="alert" variant="destructive">
              <AlertTitle>Could not start a new session</AlertTitle>
              <AlertDescription>
                Your conversation was not deleted. Try again.
              </AlertDescription>
            </Alert>
          )}
          {history.map((turn, index) => (
            <AnswerView
              // Turns are only appended or cleared, so the position is stable.
              // biome-ignore lint/suspicious/noArrayIndexKey: see above
              key={index}
              state={{ status: 'done', query: turn.question, response: turn }}
              onRetry={(query) => void ask(query)}
              onPickExample={(query) => void ask(query)}
            />
          ))}
          {(state.status !== 'idle' || turns.length === 0) && (
            <AnswerView
              state={state}
              onRetry={(query) => void ask(query)}
              onPickExample={(query) => void ask(query)}
            />
          )}
        </div>
      </main>

      <footer className="shrink-0 px-4 pb-4 pt-2">
        <div className="mx-auto w-full max-w-3xl space-y-2">
          {isFull && !busy ? (
            <Alert role="status">
              <AlertTitle>Session limit reached</AlertTitle>
              <AlertDescription>
                Start a new session to ask more questions. This deletes the
                current conversation.
                <Button disabled={startNew.isPending} onClick={startNewSession}>
                  Start new session
                </Button>
              </AlertDescription>
            </Alert>
          ) : (
            <Composer
              key={composerKey}
              busy={busy}
              onSubmit={(query) => void ask(query)}
              onStop={reset}
            />
          )}
          <p className="text-center text-xs text-muted-foreground">
            Answers are generated from the PostgreSQL 18 documentation and can
            be wrong. Check the cited pages.
          </p>
        </div>
      </footer>
    </div>
  );
}
