import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { expect, type Page } from "@playwright/test";

type Claim = { on: string; version_id: string; value: string };
type Entry = {
  id: string;
  question: string;
  shipped: { answer: { action: string; claims: Claim[] } | null; violations: unknown[] };
  current_text: { answer: { action: string; claims: Claim[] } | null };
};

/** Expected values come from the recording, so that another recording needs no other test. */
const file = process.env.E2E_RECORDINGS ?? resolve(import.meta.dirname, "../../.local/e2e/recorded.json");

export function recording() {
  const { entries } = JSON.parse(readFileSync(file, "utf8")) as { entries: Entry[] };
  return entries;
}

export type Dated = { id: string; date: string; question: string; claim: Claim; current: Claim[] };

/** A prepared question with recorded answers from two versions of its article. */
export function twoVersions(): [Dated, Dated] {
  const answered: Dated[] = recording().flatMap((e) => {
    const [id, date] = e.id.split("@");
    const claim = e.shipped.answer?.claims[0];
    if (!id || !date || !claim || e.shipped.violations.length > 0) return [];
    return [{ id, date, question: e.question, claim, current: e.current_text.answer?.claims ?? [] }];
  });
  for (const first of answered) {
    const second = answered.find(
      (other) => other.id === first.id && other.claim.version_id !== first.claim.version_id,
    );
    if (second) return [first, second];
  }
  throw new Error("no prepared question is answered from two versions");
}

export const english = (iso: string) =>
  new Intl.DateTimeFormat("en-GB", { dateStyle: "long", timeZone: "UTC" }).format(
    new Date(`${iso}T00:00:00Z`),
  );

export const day = (iso: string) => Date.parse(`${iso}T00:00:00Z`) / 86_400_000;

/** The static copy starts with the list of questions closed. */
export async function openPrepared(page: Page) {
  const list = page.locator("details.prepared");
  await expect(list).toBeVisible();
  if ((await list.getAttribute("open")) === null) await list.locator("summary").click();
}

export function preparedButton(page: Page, asked: Dated) {
  return page
    .locator(`[data-question="${asked.id}"]`)
    .getByRole("button", { name: english(asked.date) });
}

export const dated = (page: Page) => page.getByRole("region", { name: /^Answer for/ });
export const today = (page: Page) => page.getByRole("region", { name: "With the current text only" });

/** Choose a question, read the answer, move the date, see the other answer, open the diff. */
export async function sixtySeconds(page: Page, pause: (ms: number) => Promise<void> = async () => {}) {
  const [first, second] = twoVersions();
  // Relative: the static copy lives under a base path.
  await page.goto("./");
  await pause(3000);
  await openPrepared(page);
  await preparedButton(page, first).click();
  await expect(dated(page).locator(".amount").first()).toContainText(first.claim.value);
  for (const claim of first.current) {
    await expect(today(page).locator(".claims")).toContainText(claim.value);
  }
  await pause(5000);
  await dated(page).locator(".claim").first().hover();
  await expect(page.locator(".article mark").first()).toBeVisible();
  await page.locator(".article").scrollIntoViewIfNeeded();
  await pause(5000);

  await page.locator(".timeline").scrollIntoViewIfNeeded();
  await pause(2000);
  await page.getByRole("slider", { name: "Date" }).fill(String(day(second.date)));
  await expect(dated(page).locator(".amount").first()).toContainText(second.claim.value);
  await expect(page.getByRole("heading", { name: `Answer for ${english(second.date)}` })).toBeVisible();
  await pause(6000);

  await page.getByText("Compare two versions, word by word").click();
  const differences = page.getByRole("region", { name: "Differences" });
  await expect(differences.locator("ins, del").first()).toBeVisible();
  await differences.scrollIntoViewIfNeeded();
  await differences.locator("ins, del").first().scrollIntoViewIfNeeded();
  await pause(7000);
}
