import { type ReactNode, useState } from 'react';
import type { ApiClient } from '@/api/client';
import { Button } from '@/components/ui/button';
import { AnswerView } from './AnswerView';
import { Composer } from './Composer';
import { useAskStream } from './useAskStream';
import { useStickToBottom } from './useStickToBottom';

export interface AskPageProps {
  client: ApiClient;
  /** Account menu or similar, shown at the right of the header. */
  headerAction?: ReactNode;
}

export function AskPage({ client, headerAction }: AskPageProps) {
  const { state, ask, reset } = useAskStream(client);
  // Changing the key remounts the composer, which clears and refocuses it.
  const [composerKey, setComposerKey] = useState(0);

  const scrollSignal =
    state.status === 'streaming' ? state.text.length : state.status;
  const { containerRef, onScroll } =
    useStickToBottom<HTMLElement>(scrollSignal);

  const busy = state.status === 'loading' || state.status === 'streaming';

  function startNewSession() {
    reset();
    setComposerKey((key) => key + 1);
  }

  return (
    <div className="flex h-dvh flex-col bg-background text-foreground">
      <header className="flex shrink-0 items-center justify-between border-b border-border px-4 py-3">
        <h1 className="text-lg font-semibold">AskPG</h1>
        <div className="flex items-center gap-3">
          <Button
            variant="outline"
            disabled={state.status === 'idle'}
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
        <div className="mx-auto w-full max-w-3xl">
          <AnswerView
            state={state}
            onRetry={(query) => void ask(query)}
            onPickExample={(query) => void ask(query)}
          />
        </div>
      </main>

      <footer className="shrink-0 px-4 pb-4 pt-2">
        <div className="mx-auto w-full max-w-3xl space-y-2">
          <Composer
            key={composerKey}
            busy={busy}
            onSubmit={(query) => void ask(query)}
            onStop={reset}
          />
          <p className="text-center text-xs text-muted-foreground">
            Answers are generated from the PostgreSQL 18 documentation and can
            be wrong. Check the cited pages.
          </p>
        </div>
      </footer>
    </div>
  );
}
