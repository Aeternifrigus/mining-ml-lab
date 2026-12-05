"""Render public joint-control comparisons and conditional final results."""
import json
from itertools import product
from statistics import mean, median

from dispatch_rom_joint_synthetic import CONDITIONS, OUT


def read(name):
    return json.loads((OUT / (name + ".json")).read_text())


def label(severe):
    return "Severe" if severe else "Mild"


def measures(relative):
    if relative is None:
        return ["Undefined", "Undefined"]
    return [f"{relative[k]:+.2%} [{relative[k + '_ci'][0]:+.2%}, {relative[k + '_ci'][1]:+.2%}]"
            for k in ("mean", "median")]


def failed(checks):
    return ", ".join(k.replace("_", " ") for k, v in checks.items() if not v) or "None"


def latency(rows, action):
    calls = sum(r[action + "_calls"] for r in rows)
    return sum(r[action + "_ns"] for r in rows) / calls / 1000 if calls else 0


def main():
    selected, gate = read("selected"), read("gate")
    rows = gate["rows"]
    lines = [
        "# Synthetic joint ROM control", "",
        "This exploratory mechanism study follows the failed Phase 6 replication. "
        "It uses a synthetic six-shovel world with persistent complementary ore shifts and "
        "delayed, noisy crusher capacity reports. Capacity, true grade and regime schedules "
        "are internal to the simulator.", "",
        f"**Development gate {'PASS' if gate['passed'] else 'FAIL'}.** 60 fresh paired mines in each "
        "condition. Tuning used eight different mines per condition and equal search sizes.", "",
        f"The strongest tuning rule was **{selected['best']}**. The forecast rule used "
        f"{selected['settings']['rule']} minutes (lookahead, reserve), and the planner used "
        f"{selected['settings']['joint']} minutes (horizon, forecast reserve). "
        "Joint and routing-only planners used the same routing computation.", "",
        "| Condition | Joint planner vs. | Relative mean (95% CI) | Relative median (95% CI) | "
        "Mines lost | Result | Failed checks |",
        "|---|---|---:|---:|---:|---|---|",
    ]
    for row in gate["comparisons"]:
        avg, med = measures(row["relative"])
        result = "PASS" if row["passed"] else "FAIL"
        lines.append(f"| {label(row['severe'])} | {row['reference']} | {avg} | {med} | "
                     f"{row['loss_share']:.1%} | {result} | {failed(row['checks'])} |")
        if row["zero_reference"]:
            lines.append(f"| | Zero-profit reference mines {row['zero_reference']} | | | | | |")
    lines += ["", "## Profit, throughput, ROM and latency", "",
              "Profit is in simulator currency. Timings include public-state transfer and "
              "controller execution under concurrent episode evaluation.", "",
              "| Condition | Policy | Mean profit | Median profit | 10% trimmed profit | Loss rate | "
              "Tonnes/h | ROM deposit t | ROM reclaim t | Routing µs | Reclaim µs |",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for severe, name in product(CONDITIONS, ("weighted", "rule", "joint", "routing")):
        group = [r for r in rows if r["stress"] == severe and r["policy"] == name]
        assert len(group) == 60
        profits = sorted(r["profit"] for r in group)
        aggregate = [mean(r[key] for r in group)
                     for key in ("tonnes_per_hour", "rom_deposited", "reclaimed_tonnes")]
        lines.append(f"| {label(severe)} | {name} | {mean(profits):,.0f} | {median(profits):,.0f} | "
                     f"{mean(profits[6:-6]):,.0f} | {mean(x <= 0 for x in profits):.1%} | "
                     f"{aggregate[0]:,.0f} | {aggregate[1]:,.0f} | {aggregate[2]:,.0f} | "
                     f"{latency(group, 'routing'):.1f} | {latency(group, 'reclaim'):.1f} |")
    lines += ["", "## Five worst paired differences per gate comparison", "",
              "| Condition | Reference | Mine | Joint profit | Reference profit | Difference |",
              "|---|---|---:|---:|---:|---:|"]
    for row in gate["comparisons"]:
        for pair in row["worst"]:
            lines.append(f"| {label(row['severe'])} | {row['reference']} | {pair['seed']} | "
                         f"{pair['planner']:,.0f} | {pair['reference']:,.0f} | {pair['delta']:+,.0f} |")
    lines += ["", "## Conditional PPO and history ablation", ""]
    if not gate["passed"]:
        lines += ["The failed opportunity gate kept PPO, the history ablation and the final splits closed."]
    elif (OUT / "rl_report.md").exists():
        lines += ["[Conditional PPO, memory ablation and final results](rl_report.md)"]
    else:
        raise RuntimeError("The qualifying gate requires its conditional PPO and final evaluation")
    lines += ["", "[Preregistration](../../docs/experiments/PREREGISTRATION_ROM_JOINT_SYNTHETIC.md) · "
              "[Paired mine data](gate.json) · [Frozen tuning selections](selected.json)"]
    (OUT / "report.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
