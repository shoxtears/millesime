// `src/millesime/api/diff.py` in the browser: the static copy has no server, and every pair of
// versions is too much to save. Its segments must equal Python's (see test/diff.test.mjs).

import type { components } from "../api/schema";

type Segment = components["schemas"]["Segment"];
type Amounts = readonly (readonly [number, number])[];
type Block = [a: number, b: number, size: number];

/** Both texts are words joined by one space. `before` and `after` place their amounts, in
 * characters, as Python counts them. */
export function diffWords(old: string, next: string, before: Amounts, after: Amounts): Segment[] {
  const a = old.split(" ");
  const b = next.split(" ");
  const oldSide = side(a, before);
  const newSide = side(b, after);
  const segments: Segment[] = [];
  let i = 0;
  let j = 0;
  // Between two matching blocks, what is in the old text was deleted and in the new inserted.
  for (const [k, m, size] of matchingBlocks(a, b)) {
    if (i < k) segments.push(oldSide("delete", i, k));
    if (j < m) segments.push(newSide("insert", j, m));
    i = k + size;
    j = m + size;
    if (size) segments.push(newSide("equal", m, j));
  }
  return segments;
}

/** The notice of `millesime.api.law` for the dates past the last day the corpus covers. */
export function horizonNotice(beyond: readonly string[], horizon: string): string {
  if (beyond.length === 0) return "";
  return (
    `The corpus ends on ${horizon}; this is the text enacted so far for ${beyond.join(" and ")}, ` +
    "and later laws may change it."
  );
}

function side(words: string[], amounts: Amounts) {
  const starts = [0];
  for (const word of words) starts.push(starts.at(-1)! + length(word) + 1);
  // An amount cut by a change is marked in each of its parts.
  return (kind: Segment["kind"], first: number, stop: number): Segment => {
    const start = starts[first]!;
    const end = starts[stop]! - 1;
    const spans = amounts
      .filter(([from, to]) => from < end && to > start)
      .map(([from, to]) => ({ start: Math.max(from, start) - start, end: Math.min(to, end) - start }));
    return { kind, text: words.slice(first, stop).join(" "), amounts: spans };
  };
}

/** Code points, not the UTF-16 units of `length`. */
function length(word: string): number {
  let count = 0;
  for (let i = 0; i < word.length; i++, count++) {
    if (word.codePointAt(i)! > 0xffff) i++;
  }
  return count;
}

/** `difflib.SequenceMatcher(autojunk=False).get_matching_blocks`, ties broken the same way. */
function matchingBlocks(a: string[], b: string[]): Block[] {
  const places = new Map<string, number[]>();
  b.forEach((word, j) => {
    const found = places.get(word);
    if (found) found.push(j);
    else places.set(word, [j]);
  });
  // Lengths of the matches ending at each place of b, for the previous and the current word of
  // a. Kept and cleared by hand: a new map per word is too slow for the longest articles.
  let lengths = new Int32Array(b.length + 1);
  let next = new Int32Array(b.length + 1);
  let used: number[] = [];
  let filled: number[] = [];

  function longest(alo: number, ahi: number, blo: number, bhi: number): Block {
    let best: Block = [alo, blo, 0];
    for (let i = alo; i < ahi; i++) {
      for (const j of places.get(a[i]!) ?? []) {
        if (j < blo) continue;
        if (j >= bhi) break;
        // Index j + 1 stands for place j, so that place 0 has a neighbour.
        const size = lengths[j]! + 1;
        next[j + 1] = size;
        filled.push(j + 1);
        if (size > best[2]) best = [i - size + 1, j - size + 1, size];
      }
      for (const at of used) lengths[at] = 0;
      [lengths, next] = [next, lengths];
      [used, filled] = [filled, used];
      filled.length = 0;
    }
    for (const at of used) lengths[at] = 0;
    used.length = 0;
    return best;
  }

  const queue: [number, number, number, number][] = [[0, a.length, 0, b.length]];
  const found: Block[] = [];
  while (queue.length) {
    const [alo, ahi, blo, bhi] = queue.pop()!;
    const block = longest(alo, ahi, blo, bhi);
    const [i, j, size] = block;
    if (!size) continue;
    found.push(block);
    if (alo < i && blo < j) queue.push([alo, i, blo, j]);
    if (i + size < ahi && j + size < bhi) queue.push([i + size, ahi, j + size, bhi]);
  }
  found.sort((x, y) => x[0] - y[0] || x[1] - y[1]);

  // Blocks that touch are one; a last empty block closes the texts.
  const blocks: Block[] = [];
  for (const [i, j, size] of found) {
    const last = blocks.at(-1);
    if (last && last[0] + last[2] === i && last[1] + last[2] === j) last[2] += size;
    else blocks.push([i, j, size]);
  }
  blocks.push([a.length, b.length, 0]);
  return blocks;
}
