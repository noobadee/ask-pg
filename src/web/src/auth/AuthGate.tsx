import { useAuth } from '@clerk/react';
import type { ReactNode } from 'react';
import { SignInScreen } from './SignInScreen';

export interface AuthGateProps {
  children: ReactNode;
}

/** Shows the app only to signed-in users. */
export function AuthGate({ children }: AuthGateProps) {
  const { isLoaded, isSignedIn } = useAuth();

  if (!isLoaded) {
    return (
      <div
        role="status"
        className="flex h-dvh items-center justify-center bg-background text-muted-foreground"
      >
        Loading
      </div>
    );
  }
  if (!isSignedIn) {
    return <SignInScreen />;
  }
  return children;
}
