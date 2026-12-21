import { useEffect, useRef } from 'react';

const NEAR_BOTTOM_PX = 80;

/**
 * Keep a scroll container pinned to its bottom while content grows, unless the
 * reader has scrolled up. Pass a value that changes whenever the content does.
 */
export function useStickToBottom<T extends HTMLElement>(
  contentSignal: unknown,
) {
  const containerRef = useRef<T>(null);
  const stuckRef = useRef(true);

  // biome-ignore lint/correctness/useExhaustiveDependencies: the signal is the trigger, it is not read
  useEffect(() => {
    const container = containerRef.current;
    if (container && stuckRef.current) {
      container.scrollTop = container.scrollHeight;
    }
  }, [contentSignal]);

  function onScroll() {
    const container = containerRef.current;
    if (container) {
      const distance =
        container.scrollHeight - container.scrollTop - container.clientHeight;
      stuckRef.current = distance < NEAR_BOTTOM_PX;
    }
  }

  return { containerRef, onScroll };
}
