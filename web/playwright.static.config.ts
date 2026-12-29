import { resolve } from "node:path";
import { defineConfig, devices } from "@playwright/test";

// A config of its own: the servers of playwright.config.ts would take the port and need a
// database. This one needs web/out, built with BASE_PATH=/millesime.
process.env.E2E_RECORDINGS ??= resolve(import.meta.dirname, "../demo/recorded.json");
const url = "http://localhost:3100/millesime/";

export default defineConfig({
  testDir: "e2e",
  workers: 1,
  reporter: "list",
  projects: [
    { name: "static", testMatch: "static.spec.ts", use: { ...devices["Desktop Chrome"], baseURL: url } },
  ],
  webServer: {
    command: "python3 scripts/serve.py out /millesime",
    url,
    reuseExistingServer: false,
  },
});
