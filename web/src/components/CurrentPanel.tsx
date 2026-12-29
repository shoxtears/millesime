import { amount, amountKey, date, period } from "@/lib/format";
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
  const stated = new Set((dated?.claims ?? []).map(amountKey));
  const answered = dated?.action === "answer" && current?.action === "answer";
  const differs = (claim: (typeof claims)[number]) =>
    comparable && answered && !stated.has(amountKey(claim));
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
                <li key={index} className={differs(claim) ? "claim differs" : "claim"}>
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
          {comparable && answered && (
            <p className="difference" data-differs={claims.some(differs)}>
              {claims.some(differs)
                ? `Wrong for ${day}: ${claims
                    .filter(differs)
                    .map((c) => `${amount(c)} comes from the text in force ${period(c)}`)
                    .join(" and ")}; the answer for that date is ${(dated.claims ?? []).map(amount).join(" and ")}.`
                : `Same amount as for ${day}.`}
            </p>
          )}
        </>
      )}
    </section>
  );
}
