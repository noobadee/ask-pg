import { type KeyboardEvent, useEffect, useRef, useState } from 'react';
import { Button } from '@/components/ui/button';
import { Textarea } from '@/components/ui/textarea';

/** The API rejects questions longer than this. */
export const MAX_QUERY_LENGTH = 2000;
const COUNTER_THRESHOLD = 1800;

export interface ComposerProps {
  /** True while a question is being answered. */
  busy: boolean;
  onSubmit: (query: string) => void;
  onStop: () => void;
}

export function Composer({ busy, onSubmit, onStop }: ComposerProps) {
  const [value, setValue] = useState('');
  const textareaRef = useRef<HTMLTextAreaElement>(null);

  useEffect(() => {
    textareaRef.current?.focus();
  }, []);

  const trimmed = value.trim();
  const canSubmit = trimmed !== '' && !busy;

  function submit() {
    if (!canSubmit) {
      return;
    }
    onSubmit(trimmed);
    setValue('');
  }

  function handleKeyDown(event: KeyboardEvent<HTMLTextAreaElement>) {
    // Enter sends, Shift+Enter adds a line. Enter that confirms an IME choice must not send.
    if (
      event.key === 'Enter' &&
      !event.shiftKey &&
      !event.nativeEvent.isComposing
    ) {
      event.preventDefault();
      submit();
    }
  }

  return (
    <form
      className="flex items-end gap-2 rounded-2xl border border-border bg-background p-2 shadow-sm"
      onSubmit={(event) => {
        event.preventDefault();
        submit();
      }}
    >
      <div className="min-w-0 flex-1">
        <Textarea
          ref={textareaRef}
          aria-label="Your question"
          placeholder="Ask about PostgreSQL 18"
          rows={1}
          maxLength={MAX_QUERY_LENGTH}
          value={value}
          onChange={(event) => setValue(event.target.value)}
          onKeyDown={handleKeyDown}
          className="max-h-48 min-h-10 resize-none border-0 bg-transparent shadow-none focus-visible:ring-0 dark:bg-transparent"
        />
        {value.length >= COUNTER_THRESHOLD && (
          <p className="px-3 pb-1 text-xs text-muted-foreground">
            {value.length}/{MAX_QUERY_LENGTH}
          </p>
        )}
      </div>
      {busy ? (
        <Button type="button" variant="outline" onClick={onStop}>
          Stop
        </Button>
      ) : (
        <Button type="submit" disabled={!canSubmit}>
          Ask
        </Button>
      )}
    </form>
  );
}
