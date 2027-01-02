import { amount, date, isWrong, judgement } from "@/lib/format";
import type { Run } from "./Demo";

/** What a system that only knows today's text says to the same question. */
export function CurrentPanel({
  run,
  comparable,
  corpusDate,
}: {
  run: Run;
  comparable: boolean;
  corpusDate: string;
}) {
  const current = run.current;
  const dated = run.answer;
  const claims = current?.claims ?? [];
  const said =
    comparable && current?.action === "answer"
      ? judgement(claims, dated?.action === "answer" ? dated.claims : [])
      : null;
  const day = dated?.dates.length === 1 ? date(dated.dates[0]!) : "the date asked";

  return (
    <section aria-labelledby="current-heading" className="today">
      <h2 id="current-heading">With the current text only</h2>
      <p className="hint">
        An ordinary search over today&apos;s code. Nothing tells the model how old the text is.
      </p>
      {run.currentError && <p role="alert">{run.currentError}</p>}
      {!current && !run.currentError && <p role="status">Reading the text of {date(corpusDate)}.</p>}
      {current && (
        <>
          {current.action === "answer" ? (
            <ul className="claims">
              {claims.map((claim, index) => (
                <li key={index} className={comparable && isWrong(claim) ? "claim differs" : "claim"}>
                  <p className="amount">{amount(claim)}</p>
                  <p lang="fr" className="condition">
                    {[claim.subject, claim.condition].filter(Boolean).join(", ")}
                  </p>
                  <p className="source">
                    Article {claim.num}, {claim.code}, text of {date(corpusDate)}.
                  </p>
                </li>
              ))}
            </ul>
          ) : (
            <p lang={current.action === "not_recorded" ? "en" : "fr"}>
              {current.action === "not_recorded"
                ? "No answer of the current-text system is recorded for this question."
                : current.message}
            </p>
          )}
          {comparable && dated?.action === "answer" && current.action !== "answer" && (
            <p className="difference unstated" data-differs="true">
              {current.action === "not_recorded"
                ? "Nothing to compare."
                : `Gives no amount where the answer for ${day} does.`}
            </p>
          )}
          {said?.wrong && (
            <p className="difference" data-differs="true">
              {said.wrong}
            </p>
          )}
          {said?.other && (
            <p className="difference" data-differs="false">
              {said.other}
            </p>
          )}
        </>
      )}
    </section>
  );
}
