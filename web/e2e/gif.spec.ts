import { test } from "@playwright/test";
import { sixtySeconds } from "./path";

test("record the path of the demo", async ({ page }) => {
  await sixtySeconds(page, (ms) => page.waitForTimeout(ms));
});
