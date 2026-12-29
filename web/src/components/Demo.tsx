"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import * as api from "@/api/client";
import { STATIC } from "@/api/static";
import { covers, date, frenchDate, toDay } from "@/lib/format";
import { AnswerPanel } from "./AnswerPanel";
import { Ask } from "./Ask";
import { ArticleText } from "./ArticleText";
import { CurrentPanel } from "./CurrentPanel";
import { DiffPanel } from "./DiffPanel";
import { RunPanel } from "./RunPanel";
import { TimelineBar } from "./TimelineBar";

export type Run = {
  steps: api.StepEvent[];
  answer?: api.Answered;
  current?: api.Answered;
  error?: string;
  currentError?: string;
};

type Server = { health: api.Health; prepared: api.Prepared[] };
type Focus = { timeline: api.Timeline; on: string };

const UNREACHABLE = STATIC
  ? "The page could not load its saved data. Check the connection and try again."
  : "The API is not reachable. Start it with `make demo` or `make api`, then try again.";

const message = (error: unknown) =>
  error instanceof api.Refused ? error.message : error instanceof api.Unreachable ? UNREACHABLE
    : "The page could not read the server's reply. Reload and try again.";

export function Demo() {
  const [server, setServer] = useState<Server | null>(null);
  const [down, setDown] = useState<string | null>(null);
  const [draft, setDraft] = useState("");
  const [shown, setShown] = useState<string | null>(null);
  const [runs, setRuns] = useState<Record<string, Run>>({});
  const [focus, setFocus] = useState<Focus | null>(null);
  const [version, setVersion] = useState<api.ArticleView | null>(null);
  const [marked, setMarked] = useState<api.Claim | null>(null);
  const started = useRef(new Set<string>());
  // The latest question shown; a slower reply to an earlier one must not move the page.
  const latest = useRef<string | null>(null);

  const connect = useCallback(async () => {
    try {
      const [health, found] = await Promise.all([api.health(), api.questions()]);
      setServer({ health, prepared: found.questions });
      setDown(null);
    } catch (error) {
      setDown(message(error));
    }
  }, []);

  useEffect(() => {
    // eslint-disable-next-line react-hooks/set-state-in-effect -- state is set after the request
    void connect();
  }, [connect]);

  const update = useCallback((text: string, change: (run: Run) => Run) => {
    setRuns((all) => ({ ...all, [text]: change(all[text] ?? { steps: [] }) }));
  }, []);

  /** Ask once per question text; later visits show what came back. */
  const show = useCallback(
    (text: string) => {
      latest.current = text;
      setShown(text);
      setDraft(text);
      setMarked(null);
      if (started.current.has(text)) return;
      started.current.add(text);
      update(text, () => ({ steps: [] }));
      const failed = (key: "error" | "currentError") => (error: unknown) => {
        started.current.delete(text);
        update(text, (run) => ({ ...run, [key]: message(error) }));
      };
      api
        .ask(text, (step) => update(text, (run) => ({ ...run, steps: [...run.steps, step] })))
        .then((answer) => update(text, (run) => ({ ...run, answer })))
        .catch(failed("error"));
      api
        .currentText(text)
        .then((current) => update(text, (run) => ({ ...run, current })))
        .catch(failed("currentError"));
    },
    [update],
  );

  // A new question moves the timeline to the article and date of its first claim.
  const submit = useCallback(
    (text: string) => {
      setFocus(null);
      setVersion(null);
      show(text);
    },
    [show],
  );

  const run = shown === null ? undefined : runs[shown];
  const claim = run?.answer?.claims?.[0];

  useEffect(() => {
    if (!claim || focus) return;
    const text = latest.current;
    api
      .timelineOf(claim.cid)
      .then((timeline) => {
        if (latest.current === text) setFocus({ timeline, on: claim.on });
      })
      .catch((error: unknown) => setDown(message(error)));
  }, [claim, focus]);

  const period = focus?.timeline.periods.find((p) => covers(p, focus.on));
  const cid = focus?.timeline.cid;
  const periodStart = period?.valid_from;

  useEffect(() => {
    if (!cid || !periodStart) return;
    let stale = false;
    api
      .articleAt(cid, periodStart)
      .then((found) => {
        if (!stale) setVersion(found);
      })
      .catch((error: unknown) => setDown(message(error)));
    return () => {
      stale = true;
    };
  }, [cid, periodStart]);

  const prepared = server?.prepared.find((q) => q.dates.some((d) => d.text === shown));

  function moveTo(on: string) {
    if (!focus) return;
    setFocus({ ...focus, on });
    setMarked(null);
    const reached = focus.timeline.periods.find((p) => covers(p, on));
    const here = reached ? prepared?.dates.filter((d) => d.recorded && covers(reached, d.date)) : [];
    const nearest = here?.toSorted(
      (a, b) => Math.abs(toDay(a.date) - toDay(on)) - Math.abs(toDay(b.date) - toDay(on)),
    )[0];
    if (nearest) show(nearest.text);
  }

  /** Marking a claim of another version, as in a comparison, brings that version into view. */
  function mark(claimed: api.Claim | null) {
    setMarked(claimed);
    if (claimed && focus && claimed.cid === focus.timeline.cid && period) {
      if (!covers(period, claimed.on)) setFocus({ ...focus, on: claimed.on });
    }
  }

  // An answer speaks for the versions of the dates it was asked about, and for no other.
  const answersHere =
    !period || !run?.answer || run.answer.dates.length === 0
      ? true
      : run.answer.dates.some((d) => covers(period, d));

  const health = server?.health;
  const shownVersion = version && version.version_id === period?.version_id ? version : null;

  return (
    <>
      <header className="masthead">
        <h1>Millésime</h1>
        <p className="lede">
          French tax law as it stood on a date. The same question can have another right answer on
          another day.
        </p>
        {health && (
          <p className="provenance">
            The texts are the LEGI corpus, made on {date(health.corpus_date)}. A demonstration, not
            legal advice.{" "}
            {health.mode === "recorded"
              ? "Recorded mode: saved runs are replayed and no model is called."
              : "Live mode: each new question calls a model and costs money."}
          </p>
        )}
      </header>

      <main>
        {down && (
          <div className="notice" role="alert">
            <p>{down}</p>
            <button type="button" onClick={() => void connect()}>
              Try again
            </button>
          </div>
        )}
        {!server && !down && <p role="status">{STATIC ? "Loading." : "Connecting to the API."}</p>}

        {server && (
          <>
            <Ask
              draft={draft}
              onDraft={setDraft}
              onAsk={submit}
              prepared={server.prepared}
              shown={shown}
              mode={server.health.mode}
            />

            {focus && period && (
              <TimelineBar
                timeline={focus.timeline}
                on={focus.on}
                corpusDate={server.health.corpus_date}
                recorded={prepared?.dates.filter((d) => d.recorded).map((d) => d.date) ?? []}
                onMove={moveTo}
              />
            )}

            {run && (
              <div className="answers">
                <section aria-labelledby="answer-heading" className="dated">
                  <h2 id="answer-heading">
                    {run.answer?.dates.length === 1 && answersHere
                      ? `Answer for ${date(run.answer.dates[0]!)}`
                      : "Answer for the date asked"}
                  </h2>
                  {answersHere ? (
                    <AnswerPanel
                      run={run}
                      onDate={focus?.on}
                      marked={marked}
                      onMark={mark}
                    />
                  ) : (
                    <Elsewhere
                      on={focus!.on}
                      run={run}
                      prepared={prepared}
                      live={server.health.mode === "live"}
                      onShow={(text, on) => {
                        setFocus((f) => f && { ...f, on });
                        show(text);
                      }}
                      onBack={() => setFocus((f) => f && { ...f, on: run.answer!.dates[0]! })}
                    />
                  )}
                </section>
                <CurrentPanel run={run} comparable={answersHere} corpusDate={server.health.corpus_date} />
              </div>
            )}

            {shownVersion && <ArticleText version={shownVersion} marked={marked} claims={
              answersHere ? (run?.answer?.claims ?? []) : []
            } />}
            {focus && period && (
              <DiffPanel key={focus.timeline.cid} timeline={focus.timeline} shownId={period.version_id} />
            )}
            {run && <RunPanel run={run} />}
          </>
        )}
      </main>
    </>
  );
}

function Elsewhere({
  on,
  run,
  prepared,
  live,
  onShow,
  onBack,
}: {
  on: string;
  run: Run;
  prepared: api.Prepared | undefined;
  live: boolean;
  onShow: (text: string, on: string) => void;
  onBack: () => void;
}) {
  const recorded = prepared?.dates.filter((d) => d.recorded) ?? [];
  return (
    <div className="elsewhere" role="status">
      <p>
        The version in force on {date(on)} is another text than the one this answer was given for,
        and no answer for it is {live ? "loaded" : "recorded"}.
      </p>
      <p className="choices">
        {live && prepared && (
          <button
            type="button"
            className="primary"
            onClick={() => onShow(prepared.text.replace("{date}", frenchDate(on)), on)}
          >
            Ask for {date(on)}
          </button>
        )}
        {recorded.map((d) => (
          <button type="button" key={d.date} onClick={() => onShow(d.text, d.date)}>
            Go to {date(d.date)}
          </button>
        ))}
        {recorded.length === 0 && run.answer?.dates[0] && (
          <button type="button" onClick={onBack}>
            Go back to {date(run.answer.dates[0])}
          </button>
        )}
      </p>
    </div>
  );
}
