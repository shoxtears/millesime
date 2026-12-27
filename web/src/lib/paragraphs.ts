// The corpus joins an article's text into one line. These breaks before the usual list markers
// are for reading only: every character stays, so offsets into the text still hold.
const MARKER = /(?<=[.:;] )(?=(?:[IVX]{1,5}(?: bis| ter)?\.|\d{1,2}°|\d{1,2}(?: bis| ter)?\.|[a-z]\)|[A-H]\.) )/g;

export function paragraphStarts(text: string): number[] {
  return [0, ...Array.from(text.matchAll(MARKER), (match) => match.index)];
}
