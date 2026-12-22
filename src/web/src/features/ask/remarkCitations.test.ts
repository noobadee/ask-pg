import { describe, expect, it } from 'vitest';
import { remarkCitations } from './remarkCitations';

interface TestNode {
  type: string;
  value?: string;
  url?: string;
  children?: TestNode[];
}

function run(tree: TestNode): TestNode {
  remarkCitations()(tree);
  return tree;
}

describe('remarkCitations', () => {
  it('splits text around a marker into text and link nodes', () => {
    const tree = run({
      type: 'root',
      children: [
        {
          type: 'paragraph',
          children: [{ type: 'text', value: 'Use GIN [1] for jsonb.' }],
        },
      ],
    });

    expect(tree.children?.[0]?.children).toEqual([
      { type: 'text', value: 'Use GIN ' },
      {
        type: 'link',
        url: '#cite-1',
        children: [{ type: 'text', value: '[1]' }],
      },
      { type: 'text', value: ' for jsonb.' },
    ]);
  });

  it('handles adjacent markers and a marker at the start or end', () => {
    const tree = run({
      type: 'root',
      children: [
        { type: 'paragraph', children: [{ type: 'text', value: '[2][3]' }] },
      ],
    });

    expect(tree.children?.[0]?.children).toEqual([
      {
        type: 'link',
        url: '#cite-2',
        children: [{ type: 'text', value: '[2]' }],
      },
      {
        type: 'link',
        url: '#cite-3',
        children: [{ type: 'text', value: '[3]' }],
      },
    ]);
  });

  it('finds markers inside nested nodes such as list items and bold text', () => {
    const tree = run({
      type: 'root',
      children: [
        {
          type: 'list',
          children: [
            {
              type: 'listItem',
              children: [
                {
                  type: 'paragraph',
                  children: [
                    {
                      type: 'strong',
                      children: [{ type: 'text', value: 'Note [4]' }],
                    },
                  ],
                },
              ],
            },
          ],
        },
      ],
    });

    const strong =
      tree.children?.[0]?.children?.[0]?.children?.[0]?.children?.[0];
    expect(strong?.children?.map((child) => child.type)).toEqual([
      'text',
      'link',
    ]);
  });

  it('leaves inline code and code blocks alone', () => {
    const tree = run({
      type: 'root',
      children: [
        { type: 'inlineCode', value: 'arr[1]' },
        { type: 'code', value: 'SELECT a[1];' },
      ],
    });

    expect(tree.children).toEqual([
      { type: 'inlineCode', value: 'arr[1]' },
      { type: 'code', value: 'SELECT a[1];' },
    ]);
  });

  it('does not nest links inside existing links', () => {
    const link: TestNode = {
      type: 'link',
      url: 'https://example.org',
      children: [{ type: 'text', value: 'see [1]' }],
    };

    run({ type: 'root', children: [{ type: 'paragraph', children: [link] }] });

    expect(link.children).toEqual([{ type: 'text', value: 'see [1]' }]);
  });
});
