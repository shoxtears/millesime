import { seconds, usd } from "@/lib/format";
import type { Run } from "./Demo";

export function RunPanel({ run }: { run: Run }) {
  const { steps } = run;
  if (steps.length === 0) return null;
  const cost = steps.reduce((sum, s) => sum + s.cost_usd, 0);
  const time = steps.reduce((sum, s) => sum + s.latency_ms, 0);
  const sampled = steps.some((s) => s.run === "second_sample");

  return (
    <details className="run">
      <summary>
        The run: {steps.length} {steps.length === 1 ? "step" : "steps"}, {usd(cost)}, {seconds(time)}
      </summary>
      <div className="scroll">
        <table>
          <thead>
            <tr>
              <th scope="col">Step</th>
              <th scope="col">What it did</th>
              <th scope="col">Time</th>
              <th scope="col">Cost</th>
            </tr>
          </thead>
          <tbody>
            {steps.map((step, i) => (
              <tr key={i}>
                <th scope="row">
                  {step.node}
                  {sampled && step.run === "second_sample" && " (second sample)"}
                </th>
                <td>{step.summary}</td>
                <td>{seconds(step.latency_ms)}</td>
                <td>{usd(step.cost_usd)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </details>
  );
}
