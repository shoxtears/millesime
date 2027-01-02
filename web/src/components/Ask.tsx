import { useState, type FormEvent } from "react";
import type { Health, Prepared } from "@/api/client";
import { STATIC } from "@/api/static";
import { date } from "@/lib/format";

/** The question the static copy answers below, with its other dates. */
export function InView({
  question,
  shown,
  onAsk,
}: {
  question: Prepared;
  shown: string;
  onAsk: (text: string) => void;
}) {
  return (
    <section className="in-view" aria-label="Question in view">
      <p lang="fr" className="law">
        {shown}
      </p>
      <p className="english">In English: {question.english}</p>
      {question.note && <p className="hint">{question.note}</p>}
      <p className="choices">
        {question.dates.map((d) => (
          <button
            type="button"
            key={d.date}
            aria-pressed={d.text === shown}
            onClick={() => onAsk(d.text)}
          >
            {date(d.date)}
          </button>
        ))}
      </p>
    </section>
  );
}

export function Ask({
  draft,
  onDraft,
  onAsk,
  prepared,
  shown,
  mode,
}: {
  draft: string;
  onDraft: (text: string) => void;
  onAsk: (text: string) => void;
  prepared: Prepared[];
  shown: string | null;
  mode: Health["mode"];
}) {
  // Open until a question is asked, then out of the way of the answer. The static copy opens
  // with one answered.
  const [open, setOpen] = useState(!STATIC);
  const note = prepared.find((q) => q.dates.some((d) => d.text === shown))?.note;
  const submit = (event: FormEvent) => {
    event.preventDefault();
    if (!draft.trim()) return;
    setOpen(false);
    onAsk(draft.trim());
  };

  return (
    <section className="ask" aria-label="Question">
      {STATIC ? (
        <p>
          This hosted copy holds the prepared questions only. To ask your own,{" "}
          <a href="https://github.com/shoxtears/millesime#try-it">run the project</a>.
        </p>
      ) : (
        <form onSubmit={submit}>
          <label htmlFor="question">Your question, in French, with its date</label>
          <div className="field">
            <textarea
              id="question"
              lang="fr"
              rows={3}
              maxLength={1000}
              value={draft}
              placeholder="Au 1er mars 2016, quel est le taux normal de l'impôt sur les sociétés ?"
              onChange={(e) => onDraft(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter" && !e.shiftKey) submit(e);
              }}
            />
            <button type="submit" className="primary">
              Ask
            </button>
          </div>
          {note && <p className="hint">{note}</p>}
        </form>
      )}

      {prepared.length > 0 && (
        <details
          className="prepared"
          open={open}
          onToggle={(e) => setOpen(e.currentTarget.open)}
        >
          <summary>Prepared questions ({prepared.length})</summary>
          <ul>
            {prepared.map((question) => (
              <li key={question.id} data-question={question.id}>
                <p lang="fr" className="law">
                  {question.text.replace("{date}", "[date]")}
                </p>
                <p className="english">In English: {question.english}</p>
                {question.note && <p className="hint">{question.note}</p>}
                <p className="choices">
                  {question.dates.map((d) => (
                    <button
                      type="button"
                      key={d.date}
                      aria-pressed={d.text === shown}
                      onClick={() => {
                        setOpen(false);
                        onAsk(d.text);
                      }}
                    >
                      {date(d.date)}
                      {mode === "recorded" && !d.recorded && ", not recorded"}
                    </button>
                  ))}
                </p>
              </li>
            ))}
          </ul>
        </details>
      )}
    </section>
  );
}
