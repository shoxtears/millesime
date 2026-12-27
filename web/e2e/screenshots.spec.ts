import { expect, test } from "@playwright/test";
import { dated, preparedButton, recording, today, twoVersions } from "./path";

const out = process.env.E2E_SCREENSHOTS ?? "test-results/screenshots";

// From a fixture: a recording need not hold a current text with another amount.
for (const width of [1280, 375]) {
  test(`screenshot of another amount at ${width} px`, async ({ page }) => {
    await page.setViewportSize({ width, height: 900 });
    await page.goto("/");
    const { question } = recording().find((e) => e.id === "fixture-differs")!;
    await page.getByLabel("Your question").fill(question);
    await page.getByRole("button", { name: "Ask" }).click();
    await expect(today(page).locator(".difference")).toBeVisible();
    await page.locator(".answers").screenshot({ path: `${out}/differs-${width}.png` });
  });
}

for (const width of [1280, 375]) {
  for (const scheme of ["light", "dark"] as const) {
    test(`screenshot at ${width} px, ${scheme}`, async ({ page }) => {
      await page.setViewportSize({ width, height: 900 });
      await page.emulateMedia({ colorScheme: scheme });
      const [first] = twoVersions();
      await page.goto("/");
      await preparedButton(page, first).click();
      await expect(dated(page).locator(".amount").first()).toBeVisible();
      await expect(today(page).locator(".difference")).toBeVisible();
      await dated(page).locator(".claim").first().hover();
      await expect(page.locator(".article mark").first()).toBeVisible();
      await page.locator(".diff summary").click();
      await expect(page.getByRole("region", { name: "Differences" })).toBeVisible();
      await page.screenshot({ path: `${out}/${width}-${scheme}.png`, fullPage: true });
    });
  }
}
