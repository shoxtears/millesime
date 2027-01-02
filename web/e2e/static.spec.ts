import { expect, test } from "@playwright/test";
import { sixtySeconds, twoVersions, openPrepared, preparedButton, dated, today } from "./path";

/** Every request stays under the base path of one host, finds its file, and asks no API. */
function watch(page: import("@playwright/test").Page) {
  const wrong: string[] = [];
  page.on("request", (request) => {
    const url = new URL(request.url());
    if (url.protocol === "data:") return;
    if (url.host !== "localhost:3100" || !url.pathname.startsWith("/millesime/")) wrong.push(url.href);
    if (url.pathname.includes("/api/")) wrong.push(url.href);
  });
  page.on("response", (response) => {
    if (response.status() >= 400) wrong.push(`${response.status()} ${response.url()}`);
  });
  page.on("pageerror", (error) => wrong.push(error.message));
  return wrong;
}

test("shows both answers, moves the date and compares versions", async ({ page }) => {
  const wrong = watch(page);

  await sixtySeconds(page);
  await page.locator(".run summary").click();
  await expect(page.locator(".run tbody tr").first()).toBeVisible();
  await page.waitForLoadState("networkidle");

  expect(wrong).toEqual([]);
});

test("has no box to type in and says why", async ({ page }) => {
  const wrong = watch(page);
  const [first] = twoVersions();
  await page.goto("./");
  await openPrepared(page);
  await expect(page.getByText("This hosted copy holds the prepared questions only.")).toBeVisible();
  await expect(page.getByText("Recorded mode: saved runs are replayed")).toBeVisible();
  await preparedButton(page, first).click();
  await expect(dated(page).locator(".amount").first()).toBeVisible();
  await expect(today(page).locator(".difference")).toBeVisible();
  await expect(page.locator("textarea")).toHaveCount(0);
  await page.waitForLoadState("networkidle");

  expect(wrong).toEqual([]);
});

const inView = (page: import("@playwright/test").Page) =>
  page.getByRole("region", { name: "Question in view" });
const amounts = (page: import("@playwright/test").Page) =>
  [dated(page), today(page)].map((side) => side.locator(".amount").first());

test("opens answered, with the right and the wrong amount on the first screen", async ({ page }) => {
  const wrong = watch(page);
  await page.setViewportSize({ width: 1280, height: 800 });
  await page.goto("./");

  const [right, old] = amounts(page);
  await expect(right!).toHaveText(/101\s300 €/);
  await expect(old!).toHaveText(/127\s677 €/);
  await expect(right!).toBeInViewport({ ratio: 1 });
  await expect(old!).toBeInViewport({ ratio: 1 });
  await expect(inView(page)).toContainText("In English: Above what other income");
  await expect(inView(page).getByRole("button", { pressed: true })).toHaveText("1 January 2009");
  await expect(page.locator("details.prepared")).not.toHaveAttribute("open");
  await expect(page).toHaveURL(/#farm-deficits\/2009-01-01$/);
  expect(await page.evaluate(() => window.scrollY)).toBe(0);
  expect(wrong).toEqual([]);
});

test("calls wrong only what the article of that day does not state", async ({ page }) => {
  const wrong = watch(page);
  await page.goto("./#farm-deficits/2009-01-01");
  await expect(today(page).locator(".difference")).toHaveText(
    /^Wrong for 1 January 2009: article 156 in force on that day does not state 127\s677 €, which comes from the text in force from 21 February 2026, still in force\. Millésime gives 101\s300 €\.$/,
  );
  await expect(today(page).locator(".claim.differs")).toHaveCount(1);

  // Our answer gives 60 % alone, and the article of that day states 40 % too.
  await page.goto("./#corporate-donations/2021-03-01");
  await expect(inView(page)).toContainText("1er mars 2021");
  await expect(today(page).locator(".amount")).toHaveText([/60\s%/, /40\s%/]);
  await expect(dated(page).locator(".amount").first()).toBeVisible();
  await expect(today(page).locator(".difference")).toHaveText(
    /^Article 238 bis in force on 1 March 2021 also states 60\s% and 40\s%\. This check does not prove that they answer the question\.$/,
  );
  await expect(today(page).locator(".claim.differs")).toHaveCount(0);
  expect(wrong).toEqual([]);
});

test("opens what the address names, and the address follows the question", async ({ page }) => {
  const wrong = watch(page);
  await page.goto("./#farm-deficits/2000-12-31");
  await expect(amounts(page)[0]!).toContainText("350");
  await expect(inView(page)).toContainText("31 décembre 2000");

  await inView(page).getByRole("button", { name: "8 August 2024" }).click();
  await expect(page).toHaveURL(/#farm-deficits\/2024-08-08$/);
  await expect(amounts(page)[0]!).toContainText("125");

  await page.evaluate(() => (window.location.hash = "#micro-business/2012-03-01"));
  await expect(amounts(page)[0]!).toContainText("81");
  await expect(inView(page)).toContainText("micro-business scheme");

  await page.evaluate(() => (window.location.hash = "#no-such-question/2000-01-01"));
  await expect(page).toHaveURL(/#farm-deficits\/2009-01-01$/);
  await expect(amounts(page)[0]!).toContainText("101");

  await page.goto("./#farm-deficits/1234-01-01");
  await page.reload();
  await expect(page).toHaveURL(/#farm-deficits\/2009-01-01$/);
  await expect(amounts(page)[0]!).toContainText("101");
  expect(wrong).toEqual([]);
});

test("does not scroll sideways at 375 px", async ({ page }) => {
  await page.setViewportSize({ width: 375, height: 812 });
  await page.goto("./");
  await expect(amounts(page)[1]!).toBeVisible();
  await openPrepared(page);

  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(375);
});

test("gives the measured result and where the code is", async ({ page, request }) => {
  await page.goto("./");
  const saved = await (await request.get("snapshot/results.json")).json();
  const line = page.locator(".result");

  await expect(line).toContainText(
    `On ${saved.n} questions about amounts that changed, Millésime is right for ${saved.millesime}%, ` +
      `the same model on today's law for ${saved.current_text}%.`,
  );
  await expect(line.getByRole("link", { name: "Code and full results on GitHub" })).toHaveAttribute(
    "href",
    "https://github.com/shoxtears/millesime",
  );
});
