import { expect, test } from "@playwright/test";
import {
  dated,
  english,
  preparedButton,
  recording,
  sixtySeconds,
  today,
  twoVersions,
} from "./path";

const question = (id: string) => recording().find((e) => e.id === id)!.question;

test("choose a question, move the date, see the other answer, open the diff", async ({ page }) => {
  const foreign: string[] = [];
  page.on("request", (request) => {
    if (!new URL(request.url()).host.startsWith("localhost")) foreign.push(request.url());
  });

  await sixtySeconds(page);

  expect(foreign).toEqual([]);
});

test("says whether the current text gives another amount", async ({ page }) => {
  const [first] = twoVersions();
  await page.goto("/");
  await expect(page.locator(`[data-question="${first.id}"] .english`)).toContainText("In English: ");
  await preparedButton(page, first).click();

  const difference = today(page).locator(".difference");

  // No amount at all is a difference too.
  const same =
    first.current.length > 0 && first.current.every((c) => c.value === first.claim.value);
  await expect(difference).toHaveAttribute("data-differs", String(!same));
  await expect(difference).toContainText(english(first.date));
});

test("says in one sentence why the amount of the current text is wrong", async ({ page }) => {
  const entry = recording().find((e) => e.id === "fixture-differs")!;
  const [was] = entry.shipped.answer!.claims;
  const [now] = entry.current_text.answer!.claims;
  await page.goto("/");
  await page.getByLabel("Your question").fill(entry.question);
  await page.getByRole("button", { name: "Ask" }).click();

  await expect(today(page)).toContainText("Nothing tells the model how old the text is.");
  const difference = today(page).locator(".difference");
  await expect(difference).toHaveAttribute("data-differs", "true");
  await expect(difference).toContainText("Wrong for");
  await expect(difference).toContainText(`${now!.value}`);
  await expect(difference).toContainText("in force on that day does not state");
  await expect(difference).toContainText("comes from the text in force from");
  await expect(difference).toContainText(`Millésime gives ${was!.value}`);
});

test("shows a refusal with its reason", async ({ page }) => {
  await page.goto("/");
  await page.getByLabel("Your question").fill(question("fixture-refuse"));
  await page.getByRole("button", { name: "Ask" }).click();

  const answer = page.locator(".dated");
  await expect(answer.getByRole("heading", { name: "Refused" })).toBeVisible();
  await expect(answer).toContainText("Aucun texte du corpus ne traite de cette taxe.");
});

test("asks back when the date is missing", async ({ page }) => {
  await page.goto("/");
  await page.getByLabel("Your question").fill(question("fixture-ask"));
  await page.getByLabel("Your question").press("Enter");

  const answer = page.locator(".dated");
  await expect(answer.getByRole("heading", { name: "The system asks back" })).toBeVisible();
  await expect(answer).toContainText("Pour quelle date");
});

test("without a recording, shows the law of the date and says so", async ({ page }) => {
  await page.goto("/");
  await page.getByLabel("Your question").fill("Quel était le taux de TVA sur les livres au 1er mars 2015 ?");
  await page.getByRole("button", { name: "Ask" }).click();

  const answer = page.locator(".dated");
  await expect(answer.getByRole("heading", { name: "Not recorded" })).toBeVisible();
  await expect(answer.locator(".passages summary").first()).toContainText("Article");
  await expect(answer).toContainText("nothing was verified");
});

test("says what to do when the API is not reachable", async ({ page }) => {
  await page.route("**/api/**", (route) => route.fulfill({ status: 502, json: {} }));
  await page.goto("/");

  await expect(page.getByRole("alert").filter({ hasText: "not reachable" })).toContainText("make demo");

  await page.unroute("**/api/**");
  await page.getByRole("button", { name: "Try again" }).click();
  await expect(page.getByText("Prepared questions")).toBeVisible();
});

test("works with the keyboard alone", async ({ page }) => {
  const [first, second] = twoVersions();
  await page.goto("/");
  await expect(preparedButton(page, first)).toBeVisible();

  const tabTo = async (target: ReturnType<typeof page.locator>) => {
    for (let i = 0; i < 60; i++) {
      await page.keyboard.press("Tab");
      if (await target.evaluate((element) => element === document.activeElement)) return;
    }
    throw new Error("Tab never reached the element");
  };

  await tabTo(preparedButton(page, first));
  await page.keyboard.press("Enter");
  await expect(dated(page).locator(".amount").first()).toContainText(first.claim.value);

  const slider = page.getByRole("slider", { name: "Date" });
  await expect(slider).toBeVisible();
  await tabTo(slider);
  // Arrows move from one version to the next.
  const before = await slider.getAttribute("aria-valuetext");
  await page.keyboard.press(first.date < second.date ? "ArrowRight" : "ArrowLeft");
  await expect(slider).not.toHaveAttribute("aria-valuetext", before!);

  await tabTo(page.locator(".diff summary"));
  await page.keyboard.press("Enter");
  await expect(page.getByRole("region", { name: "Differences" })).toBeVisible();
});

test("fits a 375 px screen", async ({ page }) => {
  await page.setViewportSize({ width: 375, height: 800 });
  await sixtySeconds(page);
  await page.locator(".run summary").click();

  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(375);
});

test("refuses a request another site makes the browser send", async ({ request }) => {
  const response = await request.post("/api/static-answer", {
    headers: { "sec-fetch-site": "cross-site" },
    data: { question: "Quel taux ?" },
  });

  expect(response.status()).toBe(403);
});

test("says when a live answer came from stored replies", async ({ page }) => {
  const answer = {
    action: "refuse",
    message: "Aucun texte du corpus ne traite de cette taxe.",
    dates: [],
    decision: { shown: false, withheld_by: null, gate: null, threshold: null, score: null },
    cost_usd: 0.01,
    latency_ms: 2000,
    recorded: false,
    replayed: true,
  };
  await page.route("**/api/ask", (route) =>
    route.fulfill({
      contentType: "text/event-stream",
      body: `event: answer\ndata: ${JSON.stringify(answer)}\n\n`,
    }),
  );
  await page.route("**/api/static-answer", (route) => route.fulfill({ json: answer }));
  await page.goto("/");
  await page.getByLabel("Your question").fill("Une question ?");
  await page.getByRole("button", { name: "Ask" }).click();

  await expect(page.getByText("Stored replies of an earlier run").first()).toBeVisible();
  await expect(page.getByText("This run:")).toHaveCount(0);
});
