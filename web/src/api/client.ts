import { Refused, Unreachable } from "./errors";
import type { components } from "./schema";
import * as saved from "./snapshot";
import { STATIC } from "./static";

export { Refused, Unreachable };

type Schemas = components["schemas"];

export type Answered = Schemas["Answered"];
export type ArticleView = Schemas["Article"];
export type Claim = Schemas["ClaimView"];
export type Diff = Schemas["Diff"];
export type Health = Schemas["Health"];
export type Period = Schemas["Period"];
export type Prepared = Schemas["Prepared"];
export type Questions = Schemas["Questions"];
export type Segment = Schemas["Segment"];
export type StepEvent = Schemas["StepEvent"];
export type Timeline = Schemas["Timeline"];

async function call(path: string, init?: RequestInit): Promise<Response> {
  let response: Response;
  try {
    response = await fetch(`/api/${path}`, init);
  } catch {
    throw new Unreachable();
  }
  if (response.status === 502) throw new Unreachable();
  if (response.ok) return response;
  const body: unknown = await response.json().catch(() => null);
  throw new Refused(reason(body) ?? `The request failed (${response.status}). Try again.`);
}

function reason(body: unknown): string | null {
  if (typeof body !== "object" || body === null) return null;
  if ("message" in body && typeof body.message === "string") return body.message;
  if ("detail" in body && typeof body.detail === "string") return body.detail;
  return null;
}

async function get<T>(path: string): Promise<T> {
  return (await (await call(path)).json()) as T;
}

export const health = () => (STATIC ? saved.health() : get<Health>("health"));
export const questions = () => (STATIC ? saved.questions() : get<Questions>("questions"));
async function post(path: string, body: object): Promise<Response> {
  return call(path, {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify(body),
  });
}

export const currentText = async (question: string) =>
  STATIC
    ? (await saved.run(question)).current
    : ((await (await post("static-answer", { question })).json()) as Answered);
export const articleAt = (cid: string, on: string) =>
  STATIC
    ? saved.articleAt(cid, on)
    : get<ArticleView>(`articles/${encodeURIComponent(cid)}?${new URLSearchParams({ as_of: on })}`);
export const timelineOf = (cid: string) =>
  STATIC ? saved.timelineOf(cid) : get<Timeline>(`articles/${encodeURIComponent(cid)}/timeline`);
export const diffOf = (cid: string, from: string, to: string) =>
  STATIC
    ? saved.diffOf(cid, from, to)
    : get<Diff>(`articles/${encodeURIComponent(cid)}/diff?${new URLSearchParams({ from, to })}`);

export async function ask(
  question: string,
  onStep: (step: StepEvent) => void,
): Promise<Answered> {
  if (STATIC) {
    const run = await saved.run(question);
    run.steps.forEach(onStep);
    return run.answer;
  }
  const response = await post("ask", { question });
  for await (const { name, data } of events(response)) {
    if (name === "step") onStep(JSON.parse(data) as StepEvent);
    else if (name === "answer") return JSON.parse(data) as Answered;
    else if (name === "error") throw new Refused((JSON.parse(data) as Schemas["ErrorEvent"]).message);
  }
  throw new Refused("The server closed the run without an answer. Ask again.");
}

async function* events(response: Response): AsyncGenerator<{ name: string; data: string }> {
  if (!response.body) return;
  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
  let buffer = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) return;
    buffer = (buffer + value).replaceAll("\r\n", "\n");
    let end: number;
    while ((end = buffer.indexOf("\n\n")) >= 0) {
      const lines = buffer.slice(0, end).split("\n");
      buffer = buffer.slice(end + 2);
      const field = (prefix: string) =>
        lines.filter((l) => l.startsWith(prefix)).map((l) => l.slice(prefix.length).trimStart());
      const data = field("data:").join("\n");
      if (data) yield { name: field("event:")[0] ?? "message", data };
    }
  }
}
