import type { Answered, Claim } from "@/api/client";
import { amount, date, period, seconds, usd } from "@/lib/format";
import type { Run } from "./Demo";

const HEADLINE: Record<Answered["action"], string> = {
  answer: "",
  ask: "The system asks back",
  refuse: "Refused",
  no_answer: "No answer",
  not_recorded: "Not recorded",
};

export function AnswerPanel({
  run,
  onDate,
  marked,
  onMark,
}: {
  run: Run;
  onDate: string | undefined;
  marked: Claim | null;
  onMark: (claim: Claim | null) => void;
}) {
  if (run.error) return <p role="alert">{run.error}</p>;
  const answer = run.answer;
  if (!answer) {
    return <p role="status">{run.steps.at(-1)?.summary ?? "Reading the question."}</p>;
  }

  return (
    <div aria-live="polite">
      {onDate && answer.dates.length === 1 && onDate !== answer.dates[0] && (
        <p className="hint">
          Given for {date(answer.dates[0]!)}. The same version of the text is in force on{" "}
          {date(onDate)}.
        </p>
      )}

      {answer.action === "answer" ? (
        <ul className="claims">
          {(answer.claims ?? []).map((claim, index) => (
            <li
              key={index}
              tabIndex={0}
              className={marked === claim ? "claim marked" : "claim"}
              aria-label={`${amount(claim)}. Focus marks the quoted words in the article.`}
              onMouseEnter={() => onMark(claim)}
              onFocus={() => onMark(claim)}
              onClick={() => onMark(claim)}
            >
              <p className="amount">{amount(claim)}</p>
              <p lang="fr" className="condition">
                {[claim.subject, claim.condition].filter(Boolean).join(", ")}
              </p>
              <p className="source">
                Article {claim.num}, {claim.code}, in force {period(claim)}
                {(answer.claims?.length ?? 0) > 1 && `, read on ${date(claim.on)}`}.
              </p>
              <blockquote lang="fr" className="law">
                « {claim.quote} »
              </blockquote>
            </li>
          ))}
        </ul>
      ) : (
        <div className="outcome" data-action={answer.action}>
          <h3>{HEADLINE[answer.action]}</h3>
          <p lang={answer.action === "not_recorded" ? "en" : "fr"}>{answer.message}</p>
        </div>
      )}

      {(answer.warnings ?? []).map((warning, index) => (
        <p className="warning" key={index}>
          Note attached to the article: <span lang="fr">{warning.nota}</span>
        </p>
      ))}

      {answer.action === "not_recorded" && <Passages passages={answer.passages ?? []} />}

      <p className="verdict">{verdict(answer)}</p>
      {answer.recorded && (
        <p className="cost">
          Recorded run: {usd(answer.cost_usd)}, {seconds(answer.latency_ms)} of model time.
        </p>
      )}
      {!answer.recorded && answer.action !== "not_recorded" && (
        <p className="cost">
          {answer.replayed
            ? `Stored replies of an earlier run, nothing paid now. That run: ${usd(answer.cost_usd)}, ${seconds(answer.latency_ms)}.`
            : `This run: ${usd(answer.cost_usd)}, ${seconds(answer.latency_ms)}.`}
        </p>
      )}
    </div>
  );
}

function verdict({ action, decision, violations = [] }: Answered): string {
  const codes = violations.map((v) => v.code).join(", ");
  const scored =
    decision.score === null || decision.threshold === null
      ? ""
      : ` Score ${decision.score.toFixed(2)}, threshold ${decision.threshold.toFixed(2)}.`;
  if (action === "not_recorded") return "Nothing was answered, so nothing was verified.";
  if (decision.shown) {
    return decision.gate
      ? `Verifier: passed. Safety layer: shown.${scored}`
      : "Verifier: passed. Safety layer: shown; no gate is fitted, the verifier alone decides.";
  }
  switch (decision.withheld_by) {
    case "verifier":
      return `Verifier: rejected (${codes}). Safety layer: nothing is shown.`;
    case "gate":
      return `Verifier: passed. Safety layer: withheld.${scored}`;
    case "limit":
      return "The run reached its limit of searches or cost before an answer.";
    case "failure":
      return "The model gave no usable reply.";
    default:
      return codes
        ? `Verifier: rejected (${codes}). The system refused instead.`
        : "The system stated no amount, so there was none to verify.";
  }
}

function Passages({ passages }: { passages: NonNullable<Answered["passages"]> }) {
  return (
    <ul className="passages">
      {passages.map((passage) => (
        <li key={passage.version_id + passage.on}>
          <details>
            <summary>
              Article {passage.num}, {passage.code}, in force {period(passage)}
            </summary>
            <p lang="fr" className="law">
              {passage.text}
            </p>
          </details>
        </li>
      ))}
    </ul>
  );
}
