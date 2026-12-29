// The cases are real pairs of article versions, and `want` is what `diff_words` of
// src/millesime/api/diff.py gives for them: kind, number of words and amounts of each segment.

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import { diffWords, horizonNotice } from "../src/lib/diff.ts";

const cases = JSON.parse(readFileSync(new URL("diff-cases.json", import.meta.url), "utf8"));

for (const { name, old, new: next, a, b, want } of cases) {
  test(`diffs as Python does: ${name}`, () => {
    const started = performance.now();
    const segments = diffWords(old, next, a, b);
    assert.ok(performance.now() - started < 1000);

    const got = segments.map((s) => [s.kind, s.text.split(" ").length, s.amounts.map((x) => [x.start, x.end])]);
    assert.deepEqual(got, want);
    const side = (dropped) => segments.filter((s) => s.kind !== dropped).map((s) => s.text).join(" ");
    assert.equal(side("insert"), old);
    assert.equal(side("delete"), next);
  });
}

test("says what Python says about dates past the corpus", () => {
  assert.equal(horizonNotice([], "2026-08-05"), "");
  assert.equal(
    horizonNotice(["2027-01-01", "2028-01-01"], "2026-08-05"),
    "The corpus ends on 2026-08-05; this is the text enacted so far for 2027-01-01 and 2028-01-01, and later laws may change it.",
  );
});
