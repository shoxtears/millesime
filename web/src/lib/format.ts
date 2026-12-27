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

/** Two writings of one amount compare equal: spaces of any width and unit spellings vary. */
export function amountKey(claim: Pick<Claim, "value" | "unit">): string {
  return amount(claim)
    .normalize("NFKC")
    .toLowerCase()
    .replace(/\s/g, "")
    .replace(/euros?/g, "€")
    .replace(/pourcent|pour100/g, "%");
}
