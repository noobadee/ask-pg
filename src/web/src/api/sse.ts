import { ApiError } from '@/api/errors';
import type { AskResponse, Source, StreamEvent } from '@/api/types';

interface RawEvent {
  event: string;
  data: string;
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null;
}

function isSource(value: unknown): value is Source {
  return (
    isRecord(value) &&
    typeof value.number === 'number' &&
    typeof value.url === 'string'
  );
}

function isAskResponse(value: unknown): value is AskResponse {
  return (
    isRecord(value) &&
    typeof value.answer === 'string' &&
    typeof value.answered === 'boolean' &&
    Array.isArray(value.sources) &&
    value.sources.every(isSource)
  );
}

function malformedEventError(): ApiError {
  return new ApiError('unknown', 'Received a malformed event from the server');
}

function parseRawEvent(block: string): RawEvent | null {
  let event = 'message';
  const dataLines: string[] = [];

  for (const line of block.split('\n')) {
    if (line === '' || line.startsWith(':')) {
      continue;
    }
    const separatorIndex = line.indexOf(':');
    const field = separatorIndex === -1 ? line : line.slice(0, separatorIndex);
    let value = separatorIndex === -1 ? '' : line.slice(separatorIndex + 1);
    if (value.startsWith(' ')) {
      value = value.slice(1);
    }
    if (field === 'event') {
      event = value;
    } else if (field === 'data') {
      dataLines.push(value);
    }
  }

  return dataLines.length === 0 ? null : { event, data: dataLines.join('\n') };
}

function toStreamEvent(raw: RawEvent): StreamEvent | null {
  if (raw.event !== 'delta' && raw.event !== 'done' && raw.event !== 'error') {
    return null;
  }

  let payload: unknown;
  try {
    payload = JSON.parse(raw.data);
  } catch (cause) {
    throw new ApiError(
      'unknown',
      'Received a malformed event from the server',
      {
        cause,
      },
    );
  }

  if (
    raw.event === 'delta' &&
    isRecord(payload) &&
    typeof payload.text === 'string'
  ) {
    return { type: 'delta', text: payload.text };
  }
  if (raw.event === 'done' && isAskResponse(payload)) {
    return { type: 'done', response: payload };
  }
  if (
    raw.event === 'error' &&
    isRecord(payload) &&
    typeof payload.detail === 'string'
  ) {
    return { type: 'error', detail: payload.detail };
  }
  throw malformedEventError();
}

function* decodeBlocks(blocks: string[]): Generator<StreamEvent> {
  for (const block of blocks) {
    const raw = parseRawEvent(block);
    const event = raw === null ? null : toStreamEvent(raw);
    if (event !== null) {
      yield event;
    }
  }
}

/** Split a buffer into complete event blocks (ended by a blank line) and the unfinished rest. */
function splitBlocks(buffer: string): { blocks: string[]; rest: string } {
  const parts = buffer.split('\n\n');
  const rest = parts.pop() ?? '';
  return { blocks: parts, rest };
}

/**
 * Decode a text/event-stream body into typed events.
 * Handles events split across chunks, multibyte characters split across chunks, and CRLF line endings.
 * Unknown event names and comment lines are ignored.
 */
export async function* parseEventStream(
  body: ReadableStream<Uint8Array>,
): AsyncGenerator<StreamEvent> {
  const reader = body.getReader();
  const decoder = new TextDecoder();
  let buffer = '';

  try {
    for (
      let chunk = await reader.read();
      !chunk.done;
      chunk = await reader.read()
    ) {
      buffer = (buffer + decoder.decode(chunk.value, { stream: true })).replace(
        /\r\n/g,
        '\n',
      );
      const { blocks, rest } = splitBlocks(buffer);
      buffer = rest;
      yield* decodeBlocks(blocks);
    }

    buffer = (buffer + decoder.decode()).replace(/\r\n/g, '\n');
    if (buffer.trim() !== '') {
      yield* decodeBlocks([buffer]);
    }
  } finally {
    await reader.cancel().catch(() => undefined);
  }
}
