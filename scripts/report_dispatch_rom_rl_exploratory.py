"""Render final paired outcomes for the exploratory ROM routing PPO study."""
from statistics import mean

from dispatch_rom_rl_exploratory import OUT, SIZES, read


def latency(rows):
    calls = sum(r.get("routing_calls", 0) for r in rows)
    return sum(r.get("routing_ns", 0) for r in rows) / calls / 1000 if calls else None


def formatted(value):
    return "n/a" if value is None else f"{value:.1f}"


def interval(stats, key):
    low, high = stats[key + "_ci"]
    return f"{stats[key]:+.2%} [{low:+.2%}, {high:+.2%}]"


def currency_interval(stats, key):
    low, high = stats[key + "_ci"]
    return f"{stats[key]:+,.0f} [{low:+,.0f}, {high:+,.0f}]"


def main():
    result = read("final")
    frozen = read("manifest")
    lines = [
        "# Post-closure exploratory ROM routing PPO", "",
        "The Dispatch planner gate failed in d0f8301 and Dispatch was closed. "
        "This exploratory attempt used normal conditions only at four and six shovels. "
        "All six PPO runs started at the weighted rule with zero deterministic residual and learned from "
        "simulator returns. Checkpoint selection used fresh validation mines only.", "",
        "## Frozen selection", "",
        "| Shovels | Training seed | Routing steps | Selected update | Validation mean profit | Best rule |",
        "|---:|---:|---:|---:|---:|---|",
    ]
    for row in frozen["policies"]:
        size = row["size"]
        pick = frozen["selected"][str(size)]
        baseline = pick["best"] + (f" {pick['setting']}" if pick["setting"] else "")
        lines.append(f"| {size} | {row['seed']} | {row['steps']:,} | {row['selected_update']} | "
                     f"{row['validation_profit']:,.0f} | {baseline} |")
    if all(row["selected_update"] == 0 for row in frozen["policies"]):
        lines += ["", "Validation selected update zero in all six runs. The frozen PPO policies "
                  "therefore use the original weighted routing decisions."]
    lines += ["", "## Final gate", "",
              "Each cell uses the same 60 final mines at its size. Percentages are paired per-mine "
              "profit lifts versus the best rule selected on tuning. Brackets show 95% bootstrap intervals.", "",
              "| Shovels | Training seed | Relative mean | Relative median | Mines lost | "
              "Lower mean bound vs idle | Result | Failed checks |",
              "|---:|---:|---:|---:|---:|---:|---|---|"]
    descriptions = {
        "positive_reference": "positive rule profit on every mine", "positive_profit": "positive PPO mean profit",
        "idle_mean_lower_above_zero": "positive mean lower bound versus idle",
        "mean_over_2pct": "mean exceeds 2%", "median_over_2pct": "median exceeds 2%",
        "mean_lower_above_zero": "positive mean lower bound",
        "median_lower_above_zero": "positive median lower bound",
    }
    for cell in result["cells"]:
        stats = cell.get("relative")
        values = [interval(stats, key) for key in ("mean", "median")] if stats else ["Undefined"] * 2
        failed = ", ".join(descriptions[key] for key, passed in cell["checks"].items() if not passed) or "None"
        lines.append(f"| {cell['size']} | {cell['seed']} | {values[0]} | {values[1]} | "
                     f"{cell['loss_share']:.1%} | {cell['idle']['mean_ci'][0]:+,.0f} | "
                     f"{'PASS' if cell['passed'] else 'FAIL'} | {failed} |")
        if cell["nonpositive"]:
            lines.append(f"| | Nonpositive rule mines | {cell['nonpositive']} | | | | | |")
    for size, success in result["success"].items():
        winners = result["winners"][size]
        lines += ["", f"**{size} shovels {'PASS' if success else 'FAIL'}.** "
                  f"Passing training seeds: {winners}."]
    lines += ["", "### Raw paired profit differences against the tuned rule", "",
              "The currency results include all final mines, including any nonpositive reference outcomes.", "",
              "| Shovels | Training seed | Mean difference (95% CI) | Median difference (95% CI) |",
              "|---:|---:|---:|---:|"]
    for cell in result["cells"]:
        average, middle = (currency_interval(cell["currency"], key) for key in ("mean", "median"))
        lines.append(f"| {cell['size']} | {cell['seed']} | {average} | {middle} |")
    lines += ["", "## Final profit and routing latency", "",
              "Decision timings include feature extraction and public state copying. "
              "Times are weighted by calls and reflect concurrent episode execution.", "",
              "| Shovels | Policy | Mean profit | Worst profit | Mean routing µs | Ratio to planner |",
              "|---:|---|---:|---:|---:|---:|"]
    for size in SIZES:
        groups = {name: [r for r in result["rows"] if r["shovels"] == size and r["policy"] == name]
                  for name in ("idle", "weighted", "best_rule", "planner", "rl0", "rl1", "rl2")}
        assert all(len(group) == 60 for group in groups.values())
        planner_time = latency(groups["planner"])
        for name, group in groups.items():
            profits = [r["profit"] for r in group]
            current = latency(group)
            ratio = current / planner_time if current is not None else None
            lines.append(f"| {size} | {name} | {mean(profits):,.0f} | {min(profits):,.0f} | "
                         f"{formatted(current)} | {f'{ratio:.2f}×' if ratio is not None else 'n/a'} |")
    lines += ["", "## Worst five paired differences per seed", "",
              "| Shovels | Training seed | Mine | PPO profit | Best rule profit | Difference |",
              "|---:|---:|---:|---:|---:|---:|"]
    for cell in result["cells"]:
        for row in cell["worst"]:
            lines.append(f"| {cell['size']} | {cell['seed']} | {row['seed']} | {row['planner']:,.0f} | "
                         f"{row['reference']:,.0f} | {row['delta']:+,.0f} |")
    lines += ["", "[Preregistration](../../docs/experiments/PREREGISTRATION_ROM_RL_EXPLORATORY.md) · "
              "[Final paired results](final.json) · [Frozen manifest](manifest.json) · [Tuning](tuning.json)"]
    (OUT / "report.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
