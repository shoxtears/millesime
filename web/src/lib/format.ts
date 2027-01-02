import type { Claim, Period } from "@/api/client";

const DAY = 86_400_000;
const english = new Intl.DateTimeFormat("en-GB", { dateStyle: "long", timeZone: "UTC" });
const french = new Intl.DateTimeFormat("fr-FR", { dateStyle: "long", timeZone: "UTC" });

/** Days since 1970 of an ISO date. */
export const toDay = (iso: string) => Date.parse(`${iso}T00:00:00Z`) / DAY;
export const fromDay = (day: number) => new Date(day * DAY).toISOString().slice(0, 10);

export const date = (iso: string) => english.format(new Date(`${iso}T00:00:00Z`));

/** As the prepared questions write their dates. */
export const frenchDate = (iso: string) =>
  french.format(new Date(`${iso}T00:00:00Z`)).replace(/^1 /, "1er ");

/** `valid_to` is the first day the version no longer applies; readers expect the last day. */
export function period({ valid_from, valid_to }: Pick<Period, "valid_from" | "valid_to">): string {
  if (!valid_to) return `from ${date(valid_from)}, still in force`;
  return `from ${date(valid_from)} to ${date(fromDay(toDay(valid_to) - 1))}`;
}

export const covers = (p: Pick<Period, "valid_from" | "valid_to">, iso: string) =>
  p.valid_from <= iso && (!p.valid_to || iso < p.valid_to);

export const usd = (cost: number) => (cost === 0 ? "0 USD" : `${cost.toFixed(4)} USD`);
export const seconds = (ms: number) => `${(ms / 1000).toFixed(1)} s`;

// A value often carries its unit already, in the words of the text: "50 p. 100", "15 000 francs".
const HAS_UNIT = /%|€|p\.\s?(100|cent)|pour\s+(cent|100)|euros?\b|francs?\b|\d\s?F\b|\b(ans?|années?|mois|jours?|heures?)\b/i;

export function amount({ value, unit }: Pick<Claim, "value" | "unit">): string {
  return HAS_UNIT.test(value) ? value : `${value} ${unit}`;
}

type Judged = Pick<Claim, "value" | "unit" | "num" | "standing" | "valid_from" | "valid_to">;

/** Only when every date asked gave this result: in doubt, nothing is said. */
const all = (claim: Judged, result: Claim["standing"][number]["result"]) =>
  claim.standing.length > 0 && claim.standing.every((s) => s.result === result);

/** The article in force on no date asked states the amount. Nothing else is checked. */
export const isWrong = (claim: Judged) => all(claim, "not_stated");

const days = (claim: Judged) => claim.standing.map((s) => date(s.date)).join(" and ");
const thatDay = (claim: Judged) => (claim.standing.length > 1 ? "those days" : "that day");

/** One sentence for the claims that `key` puts together; each amount is named once. */
function sentences(
  claims: Judged[],
  key: (claim: Judged) => string,
  write: (first: Judged, amounts: string[]) => string,
): string[] {
  const groups = new Map<string, Judged[]>();
  for (const claim of claims) groups.set(key(claim), [...(groups.get(key(claim)) ?? []), claim]);
  return [...groups.values()].map((group) => write(group[0]!, [...new Set(group.map(amount))]));
}

/**
 * What is said under the current text, from what the article in force on the date asked states.
 * `ours` holds the claims of our answer, if it is one; it is named, never used to judge.
 */
export function judgement(claims: Judged[], ours: Pick<Claim, "value" | "unit">[] = []) {
  const article = (claim: Judged) => `${claim.num}|${days(claim)}`;

  const wrong = sentences(
    claims.filter(isWrong),
    (claim) => `${article(claim)}|${period(claim)}`,
    (claim, amounts) =>
      `Wrong for ${days(claim)}: article ${claim.num} in force on ${thatDay(claim)} does not ` +
      `state ${amounts.join(" or ")}, which ${amounts.length > 1 ? "come" : "comes"} from the ` +
      `text in force ${period(claim)}.`,
  );
  if (wrong.length && ours.length) {
    wrong.push(`Millésime gives ${[...new Set(ours.map(amount))].join(" and ")}.`);
  }

  const stated = claims.filter((claim) => all(claim, "stated"));
  const other = sentences(
    stated,
    article,
    (claim, amounts) =>
      `Article ${claim.num} in force on ${days(claim)} also states ${amounts.join(" and ")}.`,
  );
  if (stated.length) {
    const several = new Set(stated.map(amount)).size > 1;
    other.push(
      `This check does not prove that ${several ? "they answer" : "it answers"} the question.`,
    );
  }
  other.push(
    ...sentences(
      claims.filter((claim) => all(claim, "no_version")),
      article,
      (claim, amounts) =>
        `The corpus holds no version of article ${claim.num} for ${days(claim)}, so ` +
        `${amounts.length > 1 ? `${amounts.join(" and ")} were` : "this amount was"} not checked.`,
    ),
  );

  return { wrong: wrong.join(" "), other: other.join(" ") };
}
