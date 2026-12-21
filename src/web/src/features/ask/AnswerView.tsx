import { Alert, AlertDescription, AlertTitle } from '@/components/ui/alert';
import { Button } from '@/components/ui/button';
import { Skeleton } from '@/components/ui/skeleton';
import { AnswerBody } from './AnswerBody';
import type { AskState } from './askState';
import { describeError } from './errorMessages';
import { SourceList } from './SourceList';

export const EXAMPLE_QUESTIONS = [
  'How do I create an index on a JSONB column?',
  'What does VACUUM do?',
  'How does logical replication work?',
] as const;

export interface AnswerViewProps {
  state: AskState;
  /** Ask the same question again after a retryable error. */
  onRetry: (query: string) => void;
  /** Ask one of the example questions. */
  onPickExample: (query: string) => void;
}

function QuestionBubble({ query }: { query: string }) {
  return (
    <div className="flex justify-end">
      <p className="max-w-[85%] whitespace-pre-wrap break-words rounded-2xl bg-muted px-4 py-2.5">
        {query}
      </p>
    </div>
  );
}

function EmptyState({
  onPickExample,
}: {
  onPickExample: (query: string) => void;
}) {
  return (
    <div className="flex flex-col items-center gap-6 py-16 text-center">
      <div className="space-y-2">
        <h2 className="text-2xl font-semibold">Ask the PostgreSQL docs</h2>
        <p className="text-muted-foreground">
          Answers come from the PostgreSQL 18 documentation, with links to the
          pages they use.
        </p>
      </div>
      <div className="flex flex-wrap justify-center gap-2">
        {EXAMPLE_QUESTIONS.map((question) => (
          <Button
            key={question}
            variant="outline"
            onClick={() => onPickExample(question)}
          >
            {question}
          </Button>
        ))}
      </div>
    </div>
  );
}

function LoadingAnswer() {
  return (
    <div role="status" className="space-y-3">
      <span className="sr-only">Searching the documentation</span>
      <Skeleton className="h-4 w-full" />
      <Skeleton className="h-4 w-11/12" />
      <Skeleton className="h-4 w-2/3" />
    </div>
  );
}

export function AnswerView({ state, onRetry, onPickExample }: AnswerViewProps) {
  if (state.status === 'idle') {
    return <EmptyState onPickExample={onPickExample} />;
  }

  return (
    <div className="space-y-6">
      <QuestionBubble query={state.query} />
      <section
        aria-label="Answer"
        aria-busy={state.status === 'loading' || state.status === 'streaming'}
      >
        {state.status === 'loading' && <LoadingAnswer />}

        {state.status === 'streaming' && <AnswerBody text={state.text} />}

        {state.status === 'done' && state.response.answered && (
          <>
            <AnswerBody
              text={state.response.answer}
              sources={state.response.sources}
            />
            <SourceList sources={state.response.sources} />
          </>
        )}

        {state.status === 'done' && !state.response.answered && (
          <Alert role="status">
            <AlertTitle>No answer in the documentation</AlertTitle>
            <AlertDescription>
              {state.response.answer} Try rephrasing, or ask about a specific
              feature or command.
            </AlertDescription>
          </Alert>
        )}

        {state.status === 'error' && (
          <ErrorNotice state={state} onRetry={onRetry} />
        )}
      </section>
    </div>
  );
}

function ErrorNotice({
  state,
  onRetry,
}: {
  state: Extract<AskState, { status: 'error' }>;
  onRetry: (query: string) => void;
}) {
  const { title, description, retryable } = describeError(state.error);

  return (
    <div className="space-y-4">
      {state.partialText !== '' && <AnswerBody text={state.partialText} />}
      <Alert
        role="alert"
        variant={
          state.error.kind === 'rate_limited' ? 'default' : 'destructive'
        }
      >
        <AlertTitle>{title}</AlertTitle>
        <AlertDescription>{description}</AlertDescription>
      </Alert>
      {retryable && (
        <Button variant="outline" onClick={() => onRetry(state.query)}>
          Try again
        </Button>
      )}
    </div>
  );
}
