"""Render the frozen ROM confirmation data as a Markdown report."""
import json
from statistics import mean

from dispatch_rom_confirm import OUT, CONDITIONS, SIZES, VARIANTS


def read(name):
    return json.loads((OUT / (name + ".json")).read_text())


def condition(stress):
    return "Slowdown" if stress else "Normal"


def comparison_lines(records):
    lines = ["| Condition | Controller | Shovels | Relative mean (95% CI) | Relative median (95% CI) | Failed checks |",
             "|---|---|---|---:|---:|---|"]
    for row in records:
        sizes = ", ".join(map(str, row["sizes"]))
        relative = row.get("relative", {})
        estimates = []
        for key in ("mean", "median"):
            if key in relative:
                low, high = relative[key + "_ci"]
                estimates.append(f"{relative[key]:+.2%} [{low:+.2%}, {high:+.2%}]")
            else:
                estimates.append("Undefined")
        failed = ", ".join(key.replace("_", " ") for key, passed in row["checks"].items()
                           if not passed) or "None"
        lines.append(f"| {condition(row['stress'])} | {row['policy']} | {sizes} | "
                     f"{estimates[0]} | {estimates[1]} | {failed} |")
        if row["nonpositive"]:
            lines.append(f"| | Nonpositive references | | {row['nonpositive']} | | |")
    return lines


def latency(group, action):
    calls = sum(r[action + "_calls"] for r in group)
    return sum(r[action + "_ns"] for r in group) / calls / 1000 if calls else 0


def main():
    data = read("confirmation")
    selected = read("selected")
    replay = read("information_replay")
    primary = [r for r in data["comparisons"] if r["policy"] == "planner"
               and tuple(r["sizes"]) == SIZES]
    lines = [
        "# ROM control confirmation", "",
        f"**Primary gate {'PASS' if data['gate'] else 'FAIL'}.** 40 fresh seeds at each of "
        "4, 6 and 8 shovels in each condition. Each pooled comparison includes 120 paired outcomes.", "",
        "Dispatch V3.2 previously failed its adaptive-versus-static opportunity condition at "
        "4, 6 and 8 shovels. Dispatch V1, V2 ROM, V3 and V3.1 reached only plausibility. "
        "The exploratory six-shovel ROM pilot passed its own gate. "
        "[Protocol history](../../docs/experiments/PREREGISTRATION_ROM_CONFIRM.md)", "",
        "## Public-information replay", "",
        "| Condition | Pilot reference | Mean lift | Below 3% | Exact planner profit parity |",
        "|---|---|---:|---|---|",
    ]
    for row in replay:
        lines.append(f"| {condition(row['stress'])} | {row['reference']} | {row['lift']:+.2%} | "
                     f"{'Yes' if row['under_3pct'] else 'No'} | "
                     f"{'Yes' if row['exact_parity'] else 'No'} |")
    lines += ["", "## Tuning selections", "",
              "Each adjustable family used 96 tuning episodes per size.", "",
              "| Shovels | Best rule | Forecast rule settings | Planner settings |",
              "|---:|---|---|---|"]
    for size, pick in selected.items():
        lines.append(f"| {size} | {pick['best']} | {pick['rule']} | {pick['planner']} |")
    lines += ["", "## Primary gate", "", *comparison_lines(primary),
              "", "## Size diagnostics and action ablations", "",
              "Threshold checks in this table are descriptive.", "",
              *comparison_lines([r for r in data["comparisons"] if r not in primary]), "",
              "## Profit, throughput, ROM and latency", "",
              "Decision times include the public-state copy and exclude truck assignment. "
              "Mean latencies weight by decision count. Parallel process scheduling can affect timings.", "",
              "| Condition | Shovels | Controller | Mean profit | Worst profit | Loss rate | Tonnes/h | "
              "ROM deposited t | ROM reclaimed t | Routing µs | Reclaim µs |",
              "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for stress in CONDITIONS:
        for size in SIZES:
            for policy in VARIANTS:
                group = [r for r in data["rows"] if r["stress"] == stress and r["policy"] == policy
                         and r["shovels"] == size]
                profits = [r["profit"] for r in group]
                averages = [mean(r[key] for r in group) for key in
                            ("tonnes_per_hour", "rom_deposited", "reclaimed_tonnes")]
                lines.append(f"| {condition(stress)} | {size} | {policy} | {mean(profits):,.0f} | "
                             f"{min(profits):,.0f} | {mean(p <= 0 for p in profits):.1%} | "
                             f"{averages[0]:,.0f} | {averages[1]:,.0f} | {averages[2]:,.0f} | "
                             f"{latency(group, 'routing'):.1f} | {latency(group, 'reclaim'):.1f} |")
    lines += ["", "## Conditional RL and final split", ""]
    if not data["gate"]:
        lines += ["The failed primary gate stopped the study before imitation, PPO and final evaluation. "
                  "ROM final seeds 6800 through 6839 and Dispatch V3.2 final seeds 5200 through 5279 stayed closed."]
    elif (OUT / "rl_final.json").exists():
        final = read("rl_final")
        lines += [f"**RL final {'PASS' if final['passed'] else 'FAIL'}.**", "",
                  "| Training seed | Condition | Mean difference (95% CI) | Median difference (95% CI) | Pass |",
                  "|---:|---|---:|---:|---|"]
        for row in final["comparisons"]:
            currency = row["currency"]
            intervals = [
                f"{currency[key]:+,.0f} [{currency[key + '_ci'][0]:+,.0f}, {currency[key + '_ci'][1]:+,.0f}]"
                for key in ("mean", "median")
            ]
            lines.append(f"| {row['seed']} | {condition(row['stress'])} | "
                         f"{intervals[0]} | {intervals[1]} | {row['passed']} |")
        lines += ["", "| Condition | Controller | Routing µs | Reclaim µs |",
                  "|---|---|---:|---:|"]
        for stress in CONDITIONS:
            for policy in ("planner", "rl0", "rl1", "rl2"):
                group = [row for row in final["rows"] if row["stress"] == stress
                         and row["policy"] == policy]
                lines.append(f"| {condition(stress)} | {policy} | {latency(group, 'routing'):.1f} | "
                             f"{latency(group, 'reclaim'):.1f} |")
    else:
        raise RuntimeError("The passing confirmation needs its registered RL final stage")
    lines += ["", "[Protocol](../../docs/experiments/PREREGISTRATION_ROM_CONFIRM.md) · "
              "[Confirmation rows and intervals](confirmation.json) · "
              "[Public replay](information_replay.json) · [Tuning selections](selected.json)"]
    (OUT / "report.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
