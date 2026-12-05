"""Generate the Phase 5 report and editable business illustration."""
import csv
import json
from itertools import product
from math import isfinite
from statistics import mean, median

from dispatch_rl_fair_test import CELLS, OUT, SEEDS, latency, read


def condition(stress):
    return "Slowdown" if stress else "Normal"


def stats(rows):
    profits = sorted(r["profit"] for r in rows)
    trim = len(profits) // 10
    return (mean(profits), median(profits), mean(profits[trim:len(profits) - trim]),
            mean(p <= 0 for p in profits), mean(r["tonnes_per_hour"] for r in rows))


def interval(value, key):
    if value is None:
        return "Undefined"
    low, high = value[key + "_ci"]
    return f"{value[key]:+.2%} [{low:+.2%}, {high:+.2%}]"


def failed(checks):
    return ", ".join(key.replace("_", " ") for key, passed in checks.items() if not passed) or "None"


def report():
    result, manifest = read("final"), read("manifest")
    assumption_path = OUT / "business_assumptions.json"
    if not assumption_path.exists():
        assumption_path.write_text(json.dumps({
            "operating_hours_per_year": 6000,
            "illustrative_currency_per_simulator_currency": 1,
        }, indent=2) + "\n")
    assumptions = read("business_assumptions")
    hours = float(assumptions["operating_hours_per_year"])
    factor = float(assumptions["illustrative_currency_per_simulator_currency"])
    if not all(isfinite(x) and x >= 0 for x in (hours, factor)):
        raise ValueError("Illustrative inputs require nonnegative finite numbers")
    lines = [
        "# Phase 5 exploratory RL fair test", "",
        "This study followed the earlier failed gates. The three seeds each completed 300 shielded PPO "
        "updates after planner imitation on tuning mines. Each update used four continuing mine "
        "trajectories and bootstrapped at 25-window cuts.", "",
        "## Validation decisions", "",
        "Each checkpoint was scored on 25 fresh mines per condition and size. The best paired mean "
        "had to exceed one standard error to deploy a learned checkpoint.", "",
        "| Shovels | Seed | Reference | Best candidate update | Paired mean | Standard error | Deployed |",
        "|---:|---:|---|---:|---:|---:|---|",
    ]
    for p, size in product(manifest["policies"], (4, 6)):
        c = p["sizes"][str(size)]
        baseline = manifest["selected"][str(size)]
        ref = baseline["name"] + (f" {baseline['setting']}" if baseline["setting"] else "")
        lines.append(f"| {size} | {p['seed']} | {ref} | {c['update']} | {c['gain']:+,.0f} | "
                     f"{c['se']:,.0f} | {'Tuned rule' if c['fallback'] else 'Learned checkpoint'} |")
    reference = {r["seed"]: r["profit"] for r in read("validation_rule")["rows"]}
    lines += ["", "Paired currency mean versus the tuned rule at each scheduled checkpoint.", "",
              "| Shovels | Seed | Imitation | Update 100 | Update 200 | Update 300 |",
              "|---:|---:|---:|---:|---:|---:|"]
    for seed, size in product(SEEDS, (4, 6)):
        log = read(f"seed{seed}_log")
        means = [mean(r["profit"] - reference[r["seed"]] for r in log["validation"][str(update)]
                      if r["shovels"] == size) for update in (0, 100, 200, 300)]
        lines.append(f"| {size} | {seed} | " + " | ".join(f"{value:+,.0f}" for value in means) + " |")
    lines += ["", "## Final tiers", "",
              "Each cell uses the same 100 final mines across all policies. The relative metric "
              "divides each paired difference by the absolute rule profit. Brackets give paired 95% intervals.", "",
              "| Size | Condition | Seed | Relative mean | Relative median | Paired losses | "
              "Planner gain captured | Latency vs planner | Tier A | Tier B |",
              "|---:|---|---:|---:|---:|---:|---:|---:|---|---|"]
    for row in result["records"]:
        lift = row["ratio"]
        fraction = f"{row['capture']:.1%}" if row["capture"] is not None else "Undefined"
        verdict = ["PASS" if row[tier] else "FAIL" for tier in ("tier_a", "tier_b")]
        lines.append(f"| {row['size']} | {condition(row['stress'])} | {row['seed']} | "
                     f"{interval(lift, 'mean')} | {interval(lift, 'median')} | {row['loss_share']:.1%} | "
                     f"{fraction} | {row['latency_ratio']:.1%} | {verdict[0]} | {verdict[1]} |")
    for size, tiers in result["success"].items():
        a = "PASS" if tiers["tier_a"] else "FAIL"
        b = "PASS" if tiers["tier_b"] else "FAIL"
        lines += ["", f"**{size} shovels. Tier A {a}. Tier B {b}.** "
                  f"Seeds passing both conditions by tier: {result['passing'][size]}."]
    lines += ["", "### Failed checks by cell", "",
              "| Size | Condition | Seed | Tier A | Tier B |",
              "|---:|---|---:|---|---|"]
    for row in result["records"]:
        lines.append(f"| {row['size']} | {condition(row['stress'])} | {row['seed']} | "
                     f"{failed(row['a_checks'])} | {failed(row['b_checks'])} |")
    lines += ["", "## Final profit, throughput and latency", "",
              "Loss rate is the share of mines with nonpositive profit. Routing latency includes "
              "public feature extraction and fallback, measured during concurrent episode execution.", "",
              "| Size | Condition | Policy | Mean profit | Median profit | 10% trimmed mean | "
              "Loss rate | Worst profit | Tonnes/h | Routing µs |",
              "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    business = []
    worst_realized = [
        "| Size | Condition | Policy | Five worst mines, seed and realized profit |",
        "|---:|---|---|---|",
    ]
    for size, stress in CELLS:
        def group(name):
            return [r for r in result["rows"] if r["shovels"] == size
                    and r["stress"] == stress and r["policy"] == name]

        baseline = stats(group("rule"))
        for name in ("rule", "planner", "ppo0", "ppo1", "ppo2"):
            rows = group(name)
            assert len(rows) == 100
            average, med, trimmed, loss, tonnes = stats(rows)
            worst = min(r["profit"] for r in rows)
            lines.append(f"| {size} | {condition(stress)} | {name} | {average:,.0f} | {med:,.0f} | "
                         f"{trimmed:,.0f} | {loss:.1%} | {worst:,.0f} | {tonnes:,.0f} | {latency(rows):.1f} |")
            delta_tonnes = tonnes - baseline[4]
            delta_profit = average - baseline[0]
            business.append(dict(shovels=size, condition=condition(stress), policy=name,
                                 measured_tonnes_per_hour_delta=delta_tonnes,
                                 measured_profit_per_50h_delta=delta_profit,
                                 illustrative_tonnes_per_year_delta=delta_tonnes * hours,
                                 illustrative_currency_per_year_delta=delta_profit / 50 * hours * factor))
            tail = sorted(rows, key=lambda r: (r["profit"], r["seed"]))[:5]
            mines = " · ".join(f"{r['seed']} ({r['profit']:,.0f})" for r in tail)
            worst_realized.append(f"| {size} | {condition(stress)} | {name} | {mines} |")
    lines += ["", "## Worst five realized profits per policy and cell", "", *worst_realized, "",
              "## Worst five paired differences per cell", "",
              "| Size | Condition | Seed | Mine | Deployed profit | Tuned rule profit | Difference |",
              "|---:|---|---:|---:|---:|---:|---:|"]
    for row in result["records"]:
        for pair in row["worst"]:
            lines.append(f"| {row['size']} | {condition(row['stress'])} | {row['seed']} | {pair['seed']} | "
                         f"{pair['planner']:,.0f} | {pair['reference']:,.0f} | {pair['delta']:+,.0f} |")
    lines += [
        "", "## Illustrative annual business values", "",
        f"These synthetic illustrations use {hours:,.0f} "
        f"operating hours/year and {factor:g} illustrative currency units per simulator currency unit. "
        "Edit the JSON assumptions and rerun the report generator to recalculate the table. "
        "[Editable assumptions](business_assumptions.json) · [Business data CSV](business_value.csv)", "",
        "| Size | Condition | Policy | Measured change t/h | Measured profit change per 50 h | "
        "Illustrative change t/year | Illustrative change currency/year |",
        "|---:|---|---|---:|---:|---:|---:|",
    ]
    for row in business:
        lines.append(f"| {row['shovels']} | {row['condition']} | {row['policy']} | "
                     f"{row['measured_tonnes_per_hour_delta']:+,.1f} | "
                     f"{row['measured_profit_per_50h_delta']:+,.0f} | "
                     f"{row['illustrative_tonnes_per_year_delta']:+,.0f} | "
                     f"{row['illustrative_currency_per_year_delta']:+,.0f} |")
    with (OUT / "business_value.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(business[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(business)
    lines += ["", "Regenerate with `python scripts/report_dispatch_rl_fair_test.py`.", "",
              "[Preregistration and chronology](../../docs/experiments/PREREGISTRATION_RL_FAIR_TEST.md) · "
              "[Final paired results](final.json) · [Frozen manifest](manifest.json)"]
    (OUT / "report.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    report()
