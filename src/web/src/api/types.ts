/** Request body for POST /ask and POST /ask/stream. Field names match the wire format. */
export interface AskRequest {
  query: string;
  top_k?: number;
  use_keywords?: boolean;
}

/** A documentation page cited in an answer. */
export interface Source {
  number: number;
  url: string;
}

/** Response of POST /ask and payload of the final `done` stream event. */
export interface AskResponse {
  answer: string;
  answered: boolean;
  sources: Source[];
}

/** One decoded server-sent event from POST /ask/stream. */
export type StreamEvent =
  | { type: 'delta'; text: string }
  | { type: 'done'; response: AskResponse }
  | { type: 'error'; detail: string };
