import { expect, test } from "@playwright/test";
import { sixtySeconds, twoVersions, preparedButton, dated, today } from "./path";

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
  await expect(page.getByText("This hosted copy holds the prepared questions only.")).toBeVisible();
  await expect(page.getByText("Recorded mode: saved runs are replayed")).toBeVisible();
  await preparedButton(page, first).click();
  await expect(dated(page).locator(".amount").first()).toBeVisible();
  await expect(today(page).locator(".difference")).toBeVisible();
  await expect(page.locator("textarea")).toHaveCount(0);
  await page.waitForLoadState("networkidle");

  expect(wrong).toEqual([]);
});
