"""Render held-out eight-shovel rule-imitation PPO results."""
from itertools import product
from statistics import mean, median

from dispatch_rom_joint_rl8_v2 import CONDITIONS, OUT, SEEDS, read


def condition(severe):
    return "Severe" if severe else "Mild"


def interval(stats, key):
    if stats is None:
        return "Undefined"
    low, high = stats[key + "_ci"]
    return f"{stats[key]:+.2%} [{low:+.2%}, {high:+.2%}]"


def latency(rows, key):
    calls = sum(r[key + "_calls"] for r in rows)
    return sum(r[key + "_ns"] for r in rows) / calls / 1000 if calls else 0


def main():
    frozen, final = read("manifest"), read("final")
    rule = frozen["selected"]["strongest"]
    selected = frozen["selected"]["settings"]
    verdict = "PASS" if final["passed"] else "FAIL"
    lines = [
        "# Exploratory eight-shovel tuned-rule-imitation PPO", "",
        "This post-failure exploratory algorithm test followed the failed eight-shovel joint PPO. "
        "It uses the same synthetic persistent-regime world and frozen opponents, with the strongest "
        "tuned rule as the imitation teacher and a confidence-based tuned-rule fallback shield.", "",
        "The first invocation stopped during initial checkpoint validation because of a runner defect "
        "in the fallback shield. It opened no final seeds and saved no checkpoint. The defect and "
        "restart are recorded in the [execution amendment](../../docs/experiments/PREREGISTRATION_ROM_JOINT_RL8_V2_AMENDMENT.md). "
        "The corrected run restarted imitation and completed all 300 updates for each seed.", "",
        f"**Final result {verdict}.** Qualifying PPO seeds {final['winners']}. "
        "Every comparison uses 100 fresh paired mines in its condition.", "",
        "## Frozen opponents and checkpoint selection", "",
        f"The strongest tuning rule was **{rule}**. Forecast-rule settings were {selected['rule']} "
        f"(lookahead and reserve minutes). Both planner variants used {selected['joint']} "
        "(horizon and forecast reserve minutes).", "",
        "| PPO seed | Imitation examples | PPO updates | Selected update | Paired validation mean vs rule |",
        "|---:|---:|---:|---:|---:|",
    ]
    for p in frozen["policies"]:
        log = read(f"seed{p['seed']}_log")
        lines.append(f"| {p['seed']} | {log['demonstrations']:,} | {len(log['updates'])} | "
                     f"{p['update']} | {p['gain']:+,.0f} |")
    lines += ["", "Paired currency mean versus the tuned rule at each validation checkpoint.", "",
              "| Seed | Imitation | Update 100 | Update 200 | Update 300 |",
              "|---:|---:|---:|---:|---:|"]
    for seed in SEEDS:
        log = read(f"seed{seed}_log")
        means = " | ".join(f"{r['gain']:+,.0f}" for r in log["validation"])
        lines.append(f"| {seed} | {means} |")
    lines += ["", "## Final paired comparisons", "",
              "Each relative difference uses the absolute paired reference profit. The severe "
              "gate requires mean and median strictly above 2%, both 95% lower bounds above zero, "
              "and fewer than 40% of mines below reference. The mild gate requires a mean of at least −1%.", "",
              "| Seed | Condition | Reference | Relative mean (95% CI) | Relative median (95% CI) | "
              "Mines lost | Result | Failed checks |",
              "|---:|---|---|---:|---:|---:|---|---|"]
    for row in final["comparisons"]:
        stats = row["relative"]
        failed = ", ".join(k.replace("_", " ") for k, v in row["checks"].items() if not v) or "None"
        result = "PASS" if row["passed"] else "FAIL"
        lines.append(f"| {row['seed']} | {condition(row['severe'])} | {row['reference']} | "
                     f"{interval(stats, 'mean')} | {interval(stats, 'median')} | {row['loss_share']:.1%} | "
                     f"{result} | {failed} |")
        if row["zero_reference"]:
            lines.append(f"| | | Zero-profit reference mines {row['zero_reference']} | | | | | |")
    lines += ["", "## Profit, throughput, ROM and decision latency", "",
              "Timings include public-state transfer and controller execution during concurrent "
              "episode evaluation. Profit is in synthetic simulator currency.", "",
              "| Condition | Policy | Mean profit | Median profit | 10% trimmed mean | Loss rate | "
              "Tonnes/h | ROM deposit t | ROM reclaim t | Shield fallback | Routing µs | Reclaim µs |",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|:---:|---:|---:|"]
    for severe, name in product(CONDITIONS, ("weighted", "rule", "joint", "routing", *(f"ppo{s}" for s in SEEDS))):
        rows = [r for r in final["rows"] if r["stress"] == severe and r["policy"] == name]
        assert len(rows) == 100
        profits = sorted(r["profit"] for r in rows)
        tonnes, deposit, reclaim = [mean(r[k] for r in rows)
                                    for k in ("tonnes_per_hour", "rom_deposited", "reclaimed_tonnes")]
        shield = sum(r.get("shield_fallbacks", 0) for r in rows) / max(
            1, sum(r.get("shield_calls", 0) for r in rows))
        lines.append(f"| {condition(severe)} | {name} | {mean(profits):,.0f} | {median(profits):,.0f} | "
                     f"{mean(profits[10:-10]):,.0f} | {mean(x <= 0 for x in profits):.1%} | "
                     f"{tonnes:,.0f} | {deposit:,.0f} | {reclaim:,.0f} | {shield:.1%} | "
                     f"{latency(rows, 'routing'):.1f} | {latency(rows, 'reclaim'):.1f} |")
    lines += ["", "## Worst five paired differences per comparison", "",
              "| Seed | Condition | Reference | Mine | PPO profit | Reference profit | Difference |",
              "|---:|---|---|---:|---:|---:|---:|"]
    for row in final["comparisons"]:
        for pair in row["worst"]:
            lines.append(f"| {row['seed']} | {condition(row['severe'])} | {row['reference']} | {pair['seed']} | "
                         f"{pair['planner']:,.0f} | {pair['reference']:,.0f} | {pair['delta']:+,.0f} |")
    lines += ["", "[Preregistration](../../docs/experiments/PREREGISTRATION_ROM_JOINT_RL8_V2.md) · "
              "[Final paired results](final.json) · [Frozen manifest](manifest.json)"]
    (OUT / "report.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
