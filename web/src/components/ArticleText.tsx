"use client";

import { useEffect, useRef } from "react";
import type { ArticleView, Claim } from "@/api/client";
import { period } from "@/lib/format";
import { paragraphStarts } from "@/lib/paragraphs";

type Range = { start: number; end: number; strong: boolean };

export function ArticleText({
  version,
  claims,
  marked,
}: {
  version: ArticleView;
  claims: Claim[];
  marked: Claim | null;
}) {
  const box = useRef<HTMLDivElement>(null);
  const text = version.text;

  // The API counts characters, JavaScript counts UTF-16 units.
  const unit = (offset: number) => Array.from(text).slice(0, offset).join("").length;
  const ranges: Range[] = claims
    .filter((c) => c.version_id === version.version_id)
    .map((c) => ({ start: unit(c.quote_start), end: unit(c.quote_end), strong: c === marked }));

  useEffect(() => {
    const frame = box.current;
    const mark = frame?.querySelector("mark.strong") ?? frame?.querySelector("mark");
    if (!frame || !mark) return;
    const offset = mark.getBoundingClientRect().top - frame.getBoundingClientRect().top;
    frame.scrollTop += offset - frame.clientHeight / 3;
  }, [version.version_id, marked, claims.length]);

  const starts = paragraphStarts(text);

  return (
    <section className="article" aria-labelledby="article-heading">
      <h2 id="article-heading">Text in force {period(version)}</h2>
      {version.notice && <p className="warning">{version.notice}</p>}
      <div className="law text" lang="fr" ref={box} tabIndex={0} role="region" aria-label="Article text">
        {starts.map((start, i) => (
          <p key={start}>{pieces(text, start, starts[i + 1] ?? text.length, ranges)}</p>
        ))}
      </div>
    </section>
  );
}

/** The paragraph cut at the edges of the marked ranges. */
function pieces(text: string, from: number, to: number, ranges: Range[]) {
  const edges = new Set([from, to]);
  for (const r of ranges) {
    for (const edge of [r.start, r.end]) if (edge > from && edge < to) edges.add(edge);
  }
  const sorted = [...edges].sort((a, b) => a - b);
  return sorted.slice(0, -1).map((start, i) => {
    const slice = text.slice(start, sorted[i + 1]);
    const within = ranges.filter((r) => r.start <= start && start < r.end);
    if (within.length === 0) return slice;
    return (
      <mark key={start} className={within.some((r) => r.strong) ? "strong" : undefined}>
        {slice}
      </mark>
    );
  });
}
