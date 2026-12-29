// The server's replies as `web/scripts/snapshot.py` saved them, read in place of /api.

import { diffWords, horizonNotice } from "../lib/diff";
import { covers } from "../lib/format";
import { Refused, Unreachable } from "./errors";
import type { components } from "./schema";

type Schemas = components["schemas"];
type Saved = Schemas["Article"] & { amounts: [number, number][] };
type Run = { steps: Schemas["StepEvent"][]; answer: Schemas["Answered"]; current: Schemas["Answered"] };

const ROOT = `${process.env.NEXT_PUBLIC_BASE_PATH ?? ""}/snapshot`;
const loaded = new Map<string, Promise<unknown>>();

/** One request per file; a failed one is tried again the next time. */
function read<T>(path: string): Promise<T> {
  let found = loaded.get(path);
  if (!found) {
    found = load(path);
    loaded.set(path, found);
    found.catch(() => loaded.delete(path));
  }
  return found as Promise<T>;
}

async function load(path: string): Promise<unknown> {
  let response: Response;
  try {
    response = await fetch(`${ROOT}/${path}.json`);
  } catch {
    throw new Unreachable();
  }
  if (!response.ok) throw new Refused("This copy could not load its saved data. Reload the page.");
  return response.json();
}

export const health = () => read<Schemas["Health"]>("health");
export const questions = () => read<Schemas["Questions"]>("questions");

export async function run(text: string): Promise<Run> {
  for (const question of (await questions()).questions) {
    const asked = question.dates.find((d) => d.text === text);
    if (asked) return read<Run>(`runs/${question.id}_${asked.date}`);
  }
  throw new Refused("This hosted copy holds the prepared questions only.");
}

const folder = (cid: string) => `articles/${encodeURIComponent(cid)}`;

export const timelineOf = (cid: string) => read<Schemas["Timeline"]>(`${folder(cid)}/timeline`);

export async function articleAt(cid: string, on: string): Promise<Saved> {
  const period = (await timelineOf(cid)).periods.find((p) => covers(p, on));
  if (!period) throw new Refused("This copy holds no version of the article for that date.");
  return read<Saved>(`${folder(cid)}/${period.valid_from}`);
}

export async function diffOf(cid: string, from: string, to: string): Promise<Schemas["Diff"]> {
  const [old, now, { corpus_date }] = await Promise.all([
    articleAt(cid, from),
    articleAt(cid, to),
    health(),
  ]);
  const beyond = [...new Set([old.beyond_corpus && from, now.beyond_corpus && to])].filter(
    (on): on is string => on !== false,
  );
  const notice = horizonNotice(beyond, corpus_date);
  return {
    cid,
    num: now.num,
    old_version_id: old.version_id,
    new_version_id: now.version_id,
    segments: diffWords(old.text, now.text, old.amounts, now.amounts),
    beyond_corpus: beyond.length > 0,
    notice,
  };
}
