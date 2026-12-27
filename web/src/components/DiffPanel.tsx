"use client";

import { useEffect, useState } from "react";
import { diffOf, type Diff, type Segment, type Timeline } from "@/api/client";
import { period } from "@/lib/format";

/** Unchanged runs longer than this are folded, so that the changes can be found. */
const FOLD = 40;
const KEEP = 12;

export function DiffPanel({ timeline, shownId }: { timeline: Timeline; shownId: string }) {
  const periods = timeline.periods;
  const [open, setOpen] = useState(false);
  const [chosen, setChosen] = useState<{ from: number; to: number } | null>(null);
  const [whole, setWhole] = useState(false);
  const [loaded, setLoaded] = useState<{ key: string; diff?: Diff; error?: string } | null>(null);

  // Until the reader picks: the version on screen against the latest, or the one before it.
  const shown = Math.max(periods.findIndex((p) => p.version_id === shownId), 0);
  const latest = periods.length - 1;
  const { from, to } = chosen ?? {
    from: shown === latest ? Math.max(latest - 1, 0) : shown,
    to: latest,
  };
  const first = periods[from]!.valid_from;
  const second = periods[to]!.valid_from;
  const key = `${first} ${second}`;

  useEffect(() => {
    if (!open) return;
    let stale = false;
    diffOf(timeline.cid, first, second)
      .then((diff) => {
        if (!stale) setLoaded({ key, diff });
      })
      .catch(() => {
        if (!stale) setLoaded({ key, error: "The difference could not be read. Try again." });
      });
    return () => {
      stale = true;
    };
  }, [open, timeline.cid, first, second, key]);

  if (periods.length < 2) return null;
  const result = loaded?.key === key ? loaded : null;
  const select = (label: string, value: number, change: (index: number) => void) => (
    <label>
      {label}
      <select value={value} onChange={(e) => change(Number(e.target.value))}>
        {periods.map((p, i) => (
          <option key={p.version_id + p.valid_from} value={i}>
            {period(p)}
          </option>
        ))}
      </select>
    </label>
  );

  return (
    <details className="diff" onToggle={(e) => setOpen(e.currentTarget.open)}>
      <summary>Compare two versions, word by word</summary>
      <div className="versions">
        {select("Old version", from, (i) => setChosen({ from: i, to }))}
        {select("New version", to, (i) => setChosen({ from, to: i }))}
      </div>
      <p className="hint">
        <del>Struck through</del> words were removed, <ins>underlined</ins> words were added.
        Amounts are in bold.
      </p>
      <label className="check">
        <input type="checkbox" checked={whole} onChange={(e) => setWhole(e.target.checked)} />
        Show all unchanged text
      </label>
      {!result && <p role="status">Comparing.</p>}
      {result?.error && <p role="alert">{result.error}</p>}
      {result?.diff?.notice && <p className="warning">{result.diff.notice}</p>}
      {result?.diff && (
        <div className="law text" lang="fr" tabIndex={0} role="region" aria-label="Differences">
          {result.diff.segments.every((s) => s.kind === "equal") ? (
            <p lang="en">The two versions hold the same words.</p>
          ) : (
            result.diff.segments.map((segment, i) => (
              <Part key={i} segment={segment} whole={whole} />
            ))
          )}
        </div>
      )}
    </details>
  );
}

function Part({ segment, whole }: { segment: Segment; whole: boolean }) {
  const words = segment.text.split(" ");
  if (segment.kind === "equal") {
    if (whole || words.length <= FOLD) return <span>{amounts(segment)} </span>;
    return (
      <span>
        {words.slice(0, KEEP).join(" ")}{" "}
        <span className="fold" lang="en">
          [{words.length - 2 * KEEP} unchanged words]
        </span>{" "}
        {words.slice(-KEEP).join(" ")}{" "}
      </span>
    );
  }
  const Tag = segment.kind === "delete" ? "del" : "ins";
  return (
    <>
      <Tag>{amounts(segment)}</Tag>{" "}
    </>
  );
}

function amounts({ text, amounts: spans }: Segment) {
  const characters = Array.from(text);
  const parts = [];
  let done = 0;
  for (const { start, end } of spans) {
    parts.push(characters.slice(done, start).join(""));
    parts.push(<strong key={start}>{characters.slice(start, end).join("")}</strong>);
    done = end;
  }
  parts.push(characters.slice(done).join(""));
  return parts;
}
