"""Render the learned congestion forecaster accuracy and policy results."""
from itertools import product
from statistics import mean, median
import json

from learned_congestion_forecaster import CONDITIONS, HORIZONS, OUT, SIZES


def read(name):
    return json.loads((OUT / (name + ".json")).read_text())


def condition(stress):
    return "Slowdown" if stress else "Normal"


def pct(value):
    return f"{value:+.2%}"


def ci(stats, key):
    if stats is None:
        return "Undefined"
    low, high = stats[key + "_ci"]
    return f"{stats[key]:+.2%} [{low:+.2%}, {high:+.2%}]"


def main():
    gate = read("forecast_gate")
    manifest = read("training_manifest")
    lines = [
        "# Learned congestion forecaster", "",
        "This is a supervised public-state forecasting study, not end-to-end RL. It follows the "
        "failed dispatch and ROM PPO studies listed in the [preregistration](../../docs/experiments/PREREGISTRATION_LEARNED_CONGESTION_FORECASTER.md). "
        "Earlier results remain unchanged.", "",
        f"**Forecast accuracy gate: {'PASS' if gate['passed'] else 'FAIL'}.** "
        f"Training generated {manifest['episodes']} tuning-mine episodes and "
        f"{sum(m['examples'] for m in manifest['models']):,} window-level samples.", "",
        "## Accuracy gate", "",
        "MAE compares learned forecasts and deterministic public projections with realized event targets. "
        "The beyond-horizon columns give observed, learned, and deterministic shares at each horizon.", "",
        "| Task | Deterministic MAE | Forecaster MAE | Relative reduction | 95% interval | Gate |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for task, row in gate["pooled"].items():
        check = task + "_five_percent_reduction"
        low_check = task + "_lower_bound_above_zero"
        result = "PASS" if gate["checks"][check] and gate["checks"][low_check] else "FAIL"
        low, high = row["reduction_ci"]
        lines.append(f"| {task} | {row['projection_mae']:.2f} min | {row['forecaster_mae']:.2f} min | "
                     f"{row['relative_reduction']:+.2%} | [{low:+.2%}, {high:+.2%}] | {result} |")
    lines += ["", "### Accuracy by size and condition", "",
              "| Shovels | Condition | Queue MAE projection | Queue MAE learned | Route MAE projection | Route MAE learned |",
              "|---:|---|---:|---:|---:|---:|"]
    for row in gate["cells"]:
        lines.append(f"| {row['size']} | {condition(row['stress'])} | {row['queue_projection_mae']:.2f} | "
                     f"{row['queue_forecaster_mae']:.2f} | {row['route_projection_mae']:.2f} | "
                     f"{row['route_forecaster_mae']:.2f} |")
    lines += ["", "### ETA shares beyond each horizon", "",
              "| Shovels | Condition | Horizon | Queue observed | Queue learned | Queue projection | "
              "Route observed | Route learned | Route projection |",
              "|---:|---|---:|---:|---:|---:|---:|---:|---:|"]
    for row in gate["cells"]:
        for horizon in HORIZONS:
            shares = row["beyond"][str(horizon)]
            lines.append(f"| {row['size']} | {condition(row['stress'])} | {horizon} min | "
                         f"{shares['queue_observed']:.1%} | {shares['queue_forecast']:.1%} | "
                         f"{shares['queue_projection']:.1%} | {shares['route_observed']:.1%} | "
                         f"{shares['route_forecast']:.1%} | {shares['route_projection']:.1%} |")
    if not gate["passed"]:
        failed = ", ".join(k.replace("_", " ") for k, v in gate["checks"].items() if not v)
        lines += ["", f"The accuracy gate failed: {failed}. Policy integration was not run and final seeds were not opened.", ""]
    else:
        selection = read("selection")["selection"]
        lines += ["", "## Validation selection", "",
                  "| Shovels | Rule plus forecaster mean gain | Planner plus forecaster mean gain | Selected |",
                  "|---:|---:|---:|---|"]
        for size in SIZES:
            lines.append(f"| {size} | {selection['scores'][f'{size}:rule_forecast']:+,.0f} | "
                         f"{selection['scores'][f'{size}:planner_forecast']:+,.0f} | "
                         f"{selection['selected'][str(size)]} |")
        final = read("final")
        lines += ["", f"**Final policy gate: {'PASS' if final['passed'] else 'FAIL'}.** "
                  f"Passing sizes: {final['passing_sizes']}.", "",
                  "Each comparison is paired against the frozen best tuned rule for that size.", "",
                  "| Shovels | Condition | Candidate | Selected | Mean lift (95% CI) | Median lift (95% CI) | "
                  "Mines lost | Result | Failed checks |",
                  "|---:|---|---|---|---:|---:|---:|---|---|"]
        for row in final["comparisons"]:
            failed = ", ".join(k.replace("_", " ") for k, v in row["checks"].items() if not v) or "None"
            lines.append(f"| {row['size']} | {condition(row['stress'])} | {row['candidate']} | "
                         f"{'Yes' if row['selected'] else 'No'} | {ci(row['relative'], 'mean')} | "
                         f"{ci(row['relative'], 'median')} | {row['loss_share']:.1%} | "
                         f"{'PASS' if row['passed'] else 'FAIL'} | {failed} |")
        lines += ["", "### Final profit and latency", "",
                  "| Shovels | Condition | Policy | Mean profit | Median profit | 10% trimmed mean | Tonnes/h | Routing ms |",
                  "|---:|---|---|---:|---:|---:|---:|---:|"]
        policy_order = ("weighted", "rule", "planner", "rule_forecast", "planner_forecast")
        for size, stress in product(SIZES, CONDITIONS):
            for name in policy_order:
                rows = [r for r in final["rows"] if r["size"] == size and r["stress"] == stress
                        and r["policy"] == name]
                if not rows:
                    continue
                profits = sorted(r["profit"] for r in rows)
                trimmed = mean(profits[int(.1 * len(profits)):int(.9 * len(profits))])
                latency_calls = sum(r.get("routing_calls", 0) for r in rows)
                latency = sum(r.get("routing_ns", 0) for r in rows) / max(1, latency_calls) / 1e6
                lines.append(f"| {size} | {condition(stress)} | {name} | {mean(profits):,.0f} | "
                             f"{median(profits):,.0f} | {trimmed:,.0f} | "
                             f"{mean(r['tonnes_per_hour'] for r in rows):,.0f} | {latency:.3f} |")
        lines += ["", "### Five worst paired mines by cell and candidate", "",
                  "| Shovels | Condition | Candidate | Mine | Profit difference | Candidate profit | Reference profit |",
                  "|---:|---|---|---:|---:|---:|---:|"]
        for row in final["comparisons"]:
            for mine in row["worst"]:
                lines.append(f"| {row['size']} | {condition(row['stress'])} | {row['candidate']} | "
                             f"{mine['seed']} | {mine['delta']:+,.0f} | {mine['candidate']:,.0f} | "
                             f"{mine['reference']:,.0f} |")
    lines += ["", "[Preregistration](../../docs/experiments/PREREGISTRATION_LEARNED_CONGESTION_FORECASTER.md) · "
              "[Accuracy gate](forecast_gate.json) · [Final paired results](final.json)"]
    (OUT / "report.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
