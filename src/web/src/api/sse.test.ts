import { describe, expect, it } from 'vitest';
import { parseEventStream } from '@/api/sse';
import type { StreamEvent } from '@/api/types';

function streamOf(
  ...chunks: (string | Uint8Array)[]
): ReadableStream<Uint8Array> {
  const encoder = new TextEncoder();
  return new ReadableStream<Uint8Array>({
    start(controller) {
      for (const chunk of chunks) {
        controller.enqueue(
          typeof chunk === 'string' ? encoder.encode(chunk) : chunk,
        );
      }
      controller.close();
    },
  });
}

async function collect(
  stream: ReadableStream<Uint8Array>,
): Promise<StreamEvent[]> {
  const events: StreamEvent[] = [];
  for await (const event of parseEventStream(stream)) {
    events.push(event);
  }
  return events;
}

const DONE_PAYLOAD = {
  answer: 'Use VACUUM [1].',
  answered: true,
  sources: [{ number: 1, url: 'https://example.org/vacuum' }],
};

describe('parseEventStream', () => {
  it('decodes delta events followed by a done event', async () => {
    const events = await collect(
      streamOf(
        'event: delta\ndata: {"text":"Use "}\n\n',
        'event: delta\ndata: {"text":"VACUUM [1]."}\n\n',
        `event: done\ndata: ${JSON.stringify(DONE_PAYLOAD)}\n\n`,
      ),
    );

    expect(events).toEqual([
      { type: 'delta', text: 'Use ' },
      { type: 'delta', text: 'VACUUM [1].' },
      { type: 'done', response: DONE_PAYLOAD },
    ]);
  });

  it('reassembles an event split across chunks', async () => {
    const events = await collect(
      streamOf('event: del', 'ta\ndata: {"te', 'xt":"hi"}\n', '\n'),
    );

    expect(events).toEqual([{ type: 'delta', text: 'hi' }]);
  });

  it('keeps a multibyte character that is split across chunks', async () => {
    const bytes = new TextEncoder().encode(
      'event: delta\ndata: {"text":"caf\u00e9"}\n\n',
    );
    const splitAt = bytes.indexOf(0xc3) + 1;

    const events = await collect(
      streamOf(bytes.slice(0, splitAt), bytes.slice(splitAt)),
    );

    expect(events).toEqual([{ type: 'delta', text: 'caf\u00e9' }]);
  });

  it('accepts CRLF line endings, even when CR and LF arrive in separate chunks', async () => {
    const events = await collect(
      streamOf('event: delta\r', '\ndata: {"text":"a"}\r\n\r', '\n'),
    );

    expect(events).toEqual([{ type: 'delta', text: 'a' }]);
  });

  it('ignores comments and unknown event names', async () => {
    const events = await collect(
      streamOf(
        ': keep-alive\n\n',
        'event: ping\ndata: {}\n\n',
        'event: delta\ndata: {"text":"ok"}\n\n',
      ),
    );

    expect(events).toEqual([{ type: 'delta', text: 'ok' }]);
  });

  it('decodes an error event', async () => {
    const events = await collect(
      streamOf('event: error\ndata: {"detail":"answer generation failed"}\n\n'),
    );

    expect(events).toEqual([
      { type: 'error', detail: 'answer generation failed' },
    ]);
  });

  it('rejects invalid JSON with an ApiError', async () => {
    await expect(
      collect(streamOf('event: delta\ndata: not-json\n\n')),
    ).rejects.toMatchObject({ name: 'ApiError', kind: 'unknown' });
  });

  it('rejects a payload with the wrong shape with an ApiError', async () => {
    await expect(
      collect(streamOf('event: done\ndata: {"answer":"x"}\n\n')),
    ).rejects.toMatchObject({ name: 'ApiError', kind: 'unknown' });
  });
});
