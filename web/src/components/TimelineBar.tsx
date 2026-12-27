import type { KeyboardEvent } from "react";
import type { Timeline } from "@/api/client";
import { covers, date, fromDay, period, toDay } from "@/lib/format";

/** One segment per version, as long as it applied, and a date to move along them. */
export function TimelineBar({
  timeline,
  on,
  corpusDate,
  recorded,
  onMove,
}: {
  timeline: Timeline;
  on: string;
  corpusDate: string;
  recorded: string[];
  onMove: (on: string) => void;
}) {
  const periods = timeline.periods;
  const first = toDay(periods[0]!.valid_from);
  const last = toDay(corpusDate);
  const at = (day: number) => `${(100 * (Math.min(day, last) - first)) / (last - first)}%`;
  const index = periods.findIndex((p) => covers(p, on));
  const current = periods[index];
  const previous = periods.findLast((p) => p.valid_from < (current?.valid_from ?? on));
  const next = periods.find((p) => p.valid_from > on && p.valid_from <= corpusDate);
  const described = current
    ? `version ${index + 1} of ${periods.length}, in force ${period(current)}`
    : "no version in the corpus";

  // A day at a time is useless over forty years: arrows go from one version to the next.
  function step(event: KeyboardEvent) {
    const target = {
      ArrowLeft: previous,
      ArrowDown: previous,
      ArrowRight: next,
      ArrowUp: next,
      Home: periods[0],
      End: periods.findLast((p) => p.valid_from <= corpusDate),
    }[event.key];
    if (!(event.key.startsWith("Arrow") || event.key === "Home" || event.key === "End")) return;
    event.preventDefault();
    if (target) onMove(target.valid_from);
  }

  return (
    <section className="timeline" aria-labelledby="timeline-heading">
      <h2 id="timeline-heading">
        Article {timeline.num}, {timeline.code}
      </h2>
      <p className="when">
        <output htmlFor="date">{date(on)}</output>: {described}.
      </p>
      {/* The bar stops where the corpus does, so later periods are announced here. */}
      {periods
        .filter((p) => p.beyond_corpus)
        .map((p) => (
          <p className="warning" key={p.version_id + p.valid_from}>
            Version from {date(p.valid_from)}. {p.notice}
          </p>
        ))}
      <div className="track">
        <div className="segments" aria-hidden="true">
          {periods.map((p, i) => (
            <span
              key={p.version_id + p.valid_from}
              className={i === index ? "segment on" : "segment"}
              style={{
                left: at(toDay(p.valid_from)),
                width: `calc(${at(p.valid_to ? toDay(p.valid_to) : last)} - ${at(toDay(p.valid_from))})`,
              }}
            />
          ))}
          {recorded.map((d) => (
            <span key={d} className="tick" style={{ left: at(toDay(d)) }} />
          ))}
        </div>
        <input
          id="date"
          type="range"
          aria-label="Date"
          aria-valuetext={`${date(on)}, ${described}`}
          min={first}
          max={last}
          value={toDay(on)}
          onChange={(e) => onMove(fromDay(Number(e.target.value)))}
          onKeyDown={step}
        />
      </div>
      <div className="scale" aria-hidden="true">
        <span>{periods[0]!.valid_from.slice(0, 4)}</span>
        <span>{corpusDate.slice(0, 4)}</span>
      </div>
      <p className="choices">
        <button type="button" disabled={!previous} onClick={() => previous && onMove(previous.valid_from)}>
          Previous version
        </button>
        <button type="button" disabled={!next} onClick={() => next && onMove(next.valid_from)}>
          Next version
        </button>
        {recorded.length > 0 && <span className="hint">Marks above the bar: recorded dates.</span>}
      </p>
    </section>
  );
}
