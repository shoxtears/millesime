import assert from "node:assert/strict";
import { test } from "node:test";
import { isWrong, judgement } from "../src/lib/format.ts";

const claim = (value, results, unit = "%", num = "238 bis") => ({
  value,
  unit,
  num,
  valid_from: "2026-02-21",
  valid_to: null,
  standing: results.map((result) => ({ date: "2021-03-01", result })),
});
const ours = [{ value: "60", unit: "%" }];

test("names a wrong amount once, with what was checked", () => {
  const twice = [claim("19", ["not_stated"]), claim("19", ["not_stated"])];

  assert.deepEqual(judgement(twice, ours), {
    wrong:
      "Wrong for 1 March 2021: article 238 bis in force on that day does not state 19 %, which comes " +
      "from the text in force from 21 February 2026, still in force. Millésime gives 60 %.",
    other: "",
  });
  assert.ok(!judgement(twice).wrong.includes("Millésime"));
});

test("says that stated amounts are not proven to answer", () => {
  const both = [claim("60", ["stated"]), claim("40", ["stated"])];

  assert.deepEqual(judgement(both, ours), {
    wrong: "",
    other:
      "Article 238 bis in force on 1 March 2021 also states 60 % and 40 %. " +
      "This check does not prove that they answer the question.",
  });
});

test("gives each amount of a mixed answer its own sentence", () => {
  const said = judgement([claim("60", ["stated"]), claim("19", ["not_stated"])], ours);

  assert.match(said.wrong, /does not state 19 %, .* Millésime gives 60 %\.$/);
  assert.match(said.other, /also states 60 %\. .* that it answers the question\.$/);
});

test("does not check an amount of an article without a version", () => {
  assert.equal(
    judgement([claim("3", ["no_version"])]).other,
    "The corpus holds no version of article 238 bis for 1 March 2021, so this amount was not checked.",
  );
});

test("says nothing in doubt", () => {
  const doubts = [[], ["unreadable"], ["not_stated", "stated"]].map((r) => claim("19", r));

  assert.deepEqual(judgement(doubts, ours), { wrong: "", other: "" });
  assert.ok(!doubts.some(isWrong));
});
