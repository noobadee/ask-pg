/// <reference types="vite/client" />

interface ImportMetaEnv {
  /** Origin of the AskPG API, without a path. Set at build time. */
  readonly VITE_API_URL?: string;
  /** Clerk publishable key (starts with pk_). Safe to ship to the browser. */
  readonly VITE_CLERK_PUBLISHABLE_KEY?: string;
}

interface ImportMeta {
  readonly env: ImportMetaEnv;
}
