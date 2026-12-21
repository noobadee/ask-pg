/** Minimal shape of a markdown syntax tree node. Only the fields this plugin touches. */
interface MarkdownNode {
  type: string;
  value?: string;
  url?: string;
  children?: MarkdownNode[];
}

/** Citations become links to `#cite-N`, which AnswerBody renders as source links. */
export const CITATION_HREF_PREFIX = '#cite-';

const CITATION_PATTERN = /\[(\d+)\]/g;

function splitCitations(value: string): MarkdownNode[] {
  const nodes: MarkdownNode[] = [];
  let lastIndex = 0;

  for (const match of value.matchAll(CITATION_PATTERN)) {
    const index = match.index ?? 0;
    if (index > lastIndex) {
      nodes.push({ type: 'text', value: value.slice(lastIndex, index) });
    }
    nodes.push({
      type: 'link',
      url: `${CITATION_HREF_PREFIX}${match[1]}`,
      children: [{ type: 'text', value: match[0] }],
    });
    lastIndex = index + match[0].length;
  }

  if (nodes.length === 0) {
    return [{ type: 'text', value }];
  }
  if (lastIndex < value.length) {
    nodes.push({ type: 'text', value: value.slice(lastIndex) });
  }
  return nodes;
}

function transform(node: MarkdownNode): void {
  // Text inside an existing link stays as written: no links inside links.
  if (!node.children || node.type === 'link') {
    return;
  }
  node.children = node.children.flatMap((child) =>
    child.type === 'text' && child.value
      ? splitCitations(child.value)
      : [child],
  );
  for (const child of node.children) {
    transform(child);
  }
}

/**
 * Remark plugin that turns `[N]` markers in prose into links.
 * Code spans and code blocks are separate node types, so `[1]` inside code is untouched.
 */
export function remarkCitations() {
  return (tree: MarkdownNode): void => {
    transform(tree);
  };
}
