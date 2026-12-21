import { SignInButton } from '@clerk/react';
import { Button } from '@/components/ui/button';

export function SignInScreen() {
  return (
    <main className="flex h-dvh flex-col items-center justify-center gap-6 bg-background px-4 text-center text-foreground">
      <div className="space-y-2">
        <h1 className="text-2xl font-semibold">AskPG</h1>
        <p className="max-w-md text-muted-foreground">
          Sign in to ask questions about the PostgreSQL 18 documentation and get
          answers with links to the pages they come from.
        </p>
      </div>
      <SignInButton mode="modal">
        <Button>Sign in</Button>
      </SignInButton>
    </main>
  );
}
