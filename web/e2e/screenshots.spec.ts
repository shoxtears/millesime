import { expect, test } from "@playwright/test";
import { dated, preparedButton, today, twoVersions } from "./path";

const out = process.env.E2E_SCREENSHOTS ?? "test-results/screenshots";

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
