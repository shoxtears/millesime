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

// The codes of `ViolationCode` in answer/verifier.py. The API sends them as plain strings, so
// one that is missing here is shown by its code.
const FAULTS: Record<string, string> = {
  unknown_version: "it cites a version of an article that does not exist",
  not_in_force: "it cites a version that was not in force on the date",
  date_not_asked: "it answers for a date that was not asked",
  quote_not_verbatim: "its quote is not word for word in the law",
  quote_too_short: "its quote is too short to prove anything",
  amount_not_in_quote: "the amount is not in the words it quotes",
  condition_not_in_text:
    "it states a condition with a date or number found neither in the article nor in the question",
  date_without_claim: "it gives no answer for one of the dates asked",
};

function verdict({ action, decision, violations = [] }: Answered): string {
  const faults = [...new Set(violations.map((v) => FAULTS[v.code] ?? v.code))].join("; ");
  const rejected = `A program checked the draft answer and found a fault: ${faults}. The draft is not shown.`;
  const scored =
    decision.score === null || decision.threshold === null
      ? ""
      : ` (score ${decision.score.toFixed(2)}, threshold ${decision.threshold.toFixed(2)})`;
  const checked = "Checked by program: version, date, quote and amount match the law.";
  if (action === "not_recorded") return "Nothing was answered, so nothing was verified.";
  if (decision.shown) {
    return decision.gate ? `${checked} The safety layer let it through${scored}.` : checked;
  }
  switch (decision.withheld_by) {
    case "verifier":
      return rejected;
    case "gate":
      return `The program's check passed, but the safety layer found the answer too risky to show${scored}.`;
    case "limit":
      return "The run reached its limit of searches or cost before an answer.";
    case "failure":
      return "The model gave no usable reply.";
    default:
      return faults ? rejected : "No amount was stated, so there was none to check.";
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
