"""Render Phase 6 paired results, tails, routing latency and exploratory queue strata."""
from statistics import mean, median

from dispatch_phase6 import CONDITIONS, OUT, latency_ms, read
from dispatch_rom_routing_v2 import differences


def condition(stress):
    return "Slowdown" if stress else "Normal"


def percent(stats, key):
    if stats is None:
        return "Undefined"
    low, high = stats[key + "_ci"]
    return f"{stats[key]:+.2%} [{low:+.2%}, {high:+.2%}]"


def value(value):
    return f"{value:+.2%}" if value is not None else "Undefined"


def fail(checks):
    return ", ".join(k.replace("_", " ") for k, v in checks.items() if not v) or "None"


def report():
    replication, gate = read("replication"), read("gate")
    lines = [
        "# Phase 6 replication and eight-shovel gate", "",
        "The six-shovel replication was selected after the Phase 5 near-miss. "
        "It reused the policies frozen at 5612517 with their original observations, shield and timing. "
        "The separate eight-shovel gate followed the earlier planner failure.", "",
        "## Part A. Six-shovel replication", "",
        "Each condition contains 200 new paired mines. Seed 2 deployed the exact tuned-rule fallback. "
        "Only learned seeds 0 and 1 can qualify the replication.", "",
        "| Condition | Seed | Relative mean (95% CI) | Relative median (95% CI) | Mines lost | "
        "Planner lift captured | Routing ms | Planner ms | Latency vs planner | Tier A | Tier B |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    for row in replication["records"]:
        relative = row["relative"]
        fraction = value(row["capture"])
        tiers = ["PASS" if row[tier] else "FAIL" for tier in ("tier_a", "tier_b")]
        lines.append(f"| {condition(row['stress'])} | {row['seed']} | {percent(relative, 'mean')} | "
                     f"{percent(relative, 'median')} | {row['loss_share']:.1%} | {fraction} | "
                     f"{row['latency_ms']:.4f} | {row['planner_ms']:.4f} | {row['latency_ratio']:.1%} | "
                     f"{tiers[0]} | {tiers[1]} |")
    for tier, name in (("tier_a", "Tier A"), ("tier_b", "Tier B")):
        status = "PASS" if replication["success"][tier] else "FAIL"
        lines += ["", f"**{name} {status}.** Learned seeds clearing both conditions "
                  f"{replication['passing'][tier]}."]
    lines += ["", "### Failed checks", "",
              "| Condition | Seed | Tier A failed checks | Tier B failed checks |",
              "|---|---:|---|---|"]
    for row in replication["records"]:
        lines.append(f"| {condition(row['stress'])} | {row['seed']} | {fail(row['a_checks'])} | "
                     f"{fail(row['b_checks'])} |")
        if row["zero_reference"]:
            lines.append(f"| | | Zero-profit reference mines {row['zero_reference']} | |")
    lines += ["", "### Profit, routing latency and realized tails", "",
              "Routing timings include the original Phase 5 public-state copy and decision logic. "
              "Idle has zero routing calls. Nonpositive-profit rates include zero.", "",
              "| Condition | Policy | Mean profit | Median profit | 10% trimmed mean | Nonpositive profit | "
              "Below tuned rule | Routing ms | Latency vs planner |",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    tails = ["| Condition | Policy | Five worst realized mines (seed and profit) |", "|---|---|---|"]
    for stress in CONDITIONS:
        same = [r for r in replication["rows"] if r["stress"] == stress]
        planner_ms = latency_ms([r for r in same if r["policy"] == "planner"])
        for policy in ("rule", "weighted", "planner", "idle", "ppo0", "ppo1", "ppo2"):
            rows = [r for r in same if r["policy"] == policy]
            profit = sorted(r["profit"] for r in rows)
            trim = len(profit) // 10
            losses = mean(p["delta"] < 0 for p in differences(same, 6, stress, policy, "rule"))
            elapsed = latency_ms(rows)
            absolute = f"{elapsed:.4f}" if elapsed is not None else "n/a"
            relative = f"{elapsed / planner_ms:.1%}" if elapsed is not None else "n/a"
            lines.append(f"| {condition(stress)} | {policy} | {mean(profit):,.0f} | {median(profit):,.0f} | "
                         f"{mean(profit[trim:-trim]):,.0f} | {mean(p <= 0 for p in profit):.1%} | "
                         f"{losses:.1%} | {absolute} | {relative} |")
            worst = sorted(rows, key=lambda r: (r["profit"], r["seed"]))[:5]
            mined = " · ".join(f"{r['seed']} ({r['profit']:,.0f})" for r in worst)
            tails.append(f"| {condition(stress)} | {policy} | {mined} |")
    lines += ["", *tails, "", "### Worst five paired differences for each deployment", "",
              "| Condition | Seed | Mine | Deployed profit | Tuned rule profit | Difference |",
              "|---|---:|---:|---:|---:|---:|"]
    for row in replication["records"]:
        for pair in row["worst"]:
            lines.append(f"| {condition(row['stress'])} | {row['seed']} | {pair['seed']} | "
                         f"{pair['planner']:,.0f} | {pair['reference']:,.0f} | {pair['delta']:+,.0f} |")
    lines += ["", "### Exploratory queue-length tertiles", "",
              "Tertiles use the frozen tuned rule's mean shovel queue within each condition. All policy "
              "comparisons within a tertile use the same mines. These descriptive results do not qualify a tier.", "",
              "| Condition | Queue tertile | Reference queue range | Policy | Mines | Mean lift | "
              "Median lift | Mean currency difference | Mines lost |",
              "|---|---|---:|---|---:|---:|---:|---:|---:|"]
    for row in replication["strata"]:
        lines.append(f"| {condition(row['stress'])} | {row['difficulty']} | "
                     f"{row['rule_queue_min']:.3f} to {row['rule_queue_max']:.3f} | {row['policy']} | {row['mines']} | "
                     f"{value(row['relative_mean'])} | {value(row['relative_median'])} | "
                     f"{row['mean_currency']:+,.0f} | {row['loss_share']:.1%} |")
    verdict = "PASS" if gate["success"] else "FAIL"
    lines += ["", "## Part B. Eight-shovel gate", "",
              f"**Gate {verdict}.** The selected forecast settings were {gate['selected']['forecast']}. "
              f"The tuning-selected best rule was {gate['selected']['best']}. The fixed public planner "
              "used a 30-minute horizon. Each validation cell contains 100 new paired mines.", "",
              "| Condition | Candidate | Reference | Relative mean (95% CI) | Relative median (95% CI) | "
              "Mines lost | Result | Failed checks |",
              "|---|---|---|---:|---:|---:|---|---|"]
    for row in gate["comparisons"]:
        status = "PASS" if row["passed"] else "FAIL"
        lines.append(f"| {condition(row['stress'])} | {row['candidate']} | {row['reference']} | "
                     f"{percent(row['relative'], 'mean')} | {percent(row['relative'], 'median')} | "
                     f"{row['loss_share']:.1%} | {status} | {fail(row['checks'])} |")
    lines += ["", "Eight-shovel RL training, checkpoint validation and final seeds remained closed."
              if not gate["success"] else
              "The gate qualifies a conditional eight-shovel RL stage. See the separate stage report."]
    lines += ["", "[Preregistration and chronology](../../docs/experiments/PREREGISTRATION_PHASE6.md) · "
              "[Replication per-mine results](replication.json) · [Gate per-mine results](gate.json)"]
    (OUT / "report.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    report()
