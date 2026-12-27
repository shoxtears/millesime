import { resolve } from "node:path";
import { defineConfig, devices } from "@playwright/test";

/** Set to test a stack that is already running, such as the one of `make demo`. */
const external = process.env.E2E_BASE_URL;
const root = resolve(import.meta.dirname, "..");
const recordings = resolve(root, ".local/e2e/recorded.json");

export default defineConfig({
  testDir: "e2e",
  workers: 1,
  reporter: "list",
  use: { ...devices["Desktop Chrome"], baseURL: external ?? "http://localhost:3100" },
  projects: [
    { name: "page", testMatch: "demo.spec.ts" },
    { name: "screenshots", testMatch: "screenshots.spec.ts" },
    {
      name: "gif",
      testMatch: "gif.spec.ts",
      use: {
        viewport: { width: 1100, height: 720 },
        video: { mode: "on", size: { width: 1100, height: 720 } },
      },
    },
  ],
  // Needs the database of `make up ingest index`; the API runs in recorded mode.
  webServer: external
    ? undefined
    : [
        {
          command:
            "uv run python web/e2e/fixtures.py .local/e2e/recorded.json $E2E_COMMITTED && uv run python -m millesime.api",
          cwd: root,
          env: { MILLESIME_API_MODE: "recorded", MILLESIME_API_RECORDINGS: recordings },
          url: "http://127.0.0.1:8100/health",
          timeout: 120_000,
          reuseExistingServer: false,
        },
        {
          command: "pnpm run serve",
          env: { NEXT_TELEMETRY_DISABLED: "1" },
          url: "http://localhost:3100",
          timeout: 180_000,
          reuseExistingServer: false,
        },
      ],
});
