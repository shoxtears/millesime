import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { STATIC } from "@/api/static";
import { Demo, type Results } from "@/components/Demo";

/** Read at build time, so that the prerendered page holds the line. */
const results = (): Results | undefined =>
  STATIC
    ? (JSON.parse(readFileSync(resolve(process.cwd(), "snapshot/results.json"), "utf8")) as Results)
    : undefined;

export default function Page() {
  return <Demo results={results()} />;
}
