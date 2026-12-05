"""Report archived diagnostics, all six new gate cells, and conditional finals."""
import json
from itertools import product
from statistics import mean

from dispatch_rom_routing_v2 import CONDITIONS, OUT, SIZES, differences


def read(name):
    return json.loads((OUT / (name + ".json")).read_text())


def label(stress):
    return "Slowdown" if stress else "Normal"


def group(rows, name, size, stress):
    return [r for r in rows if r["policy"] == name and r["shovels"] == size and r["stress"] == stress]


def latency(rows):
    calls = sum(r["routing_calls"] for r in rows)
    return sum(r["routing_ns"] for r in rows) / calls / 1000


def fields(stat, percent):
    spec = "+.2%" if percent else "+,.0f"
    return [
        f"{stat[key]:{spec}} [{stat[key + '_ci'][0]:{spec}}, {stat[key + '_ci'][1]:{spec}}]"
        for key in ("mean", "median")
    ]


def failures(cell):
    descriptions = {
        "positive_reference": "positive reference on all mines",
        "mean_over_3pct": "mean exceeds 3%", "median_over_3pct": "median exceeds 3%",
        "mean_positive": "positive mean", "median_positive": "positive median",
        "mean_lower_above_zero": "mean lower bound above zero",
        "median_lower_above_zero": "median lower bound above zero",
    }
    return ", ".join(descriptions[key] for key, passed in cell["checks"].items() if not passed) or "None"


def worst_table(lines, cells, final=False):
    lines += ["| Size | Condition | Training seed | Mine | Policy profit | Reference profit | Difference |",
              "|---:|---|---:|---:|---:|---:|---:|"]
    for cell in cells:
        seed = cell["seed"] if final else "n/a"
        for row in cell["worst"]:
            lines.append(f"| {cell['size']} | {label(cell['stress'])} | {seed} | {row['seed']} | "
                         f"{row['planner']:,.0f} | {row['reference']:,.0f} | {row['delta']:+,.0f} |")


def main():
    diagnosis, picks, gate = [read(name) for name in ("diagnosis", "selected", "gate")]
    replay = diagnosis["rows"]
    lines = [
        "# Final ROM routing study", "",
        "This exploratory hypothesis followed the failed ROM confirmation.", "",
        "## Eight-shovel diagnosis", "",
        "All 240 archived profits replayed exactly. The archived search evaluated 20, 30, 40 and "
        "50 minute horizons, each with a 10 or 30 minute forecast reserve. It selected 20 and "
        "10 minutes at eight shovels. The rollout used at most four five-minute buckets per projection. "
        "Each routing decision used two baseline projections without the incoming load and two to four candidate "
        "projections, for four to six deterministic projections total. Full-planner reclaim compared "
        "two projections when space was available. There were zero stochastic rollouts and no hard "
        "ROM wall-clock deadline or early truncation based on runtime.",
        "",
        "| Condition | Controller | Loss share | Mean routing µs | Max per-mine p95 µs | "
        "Candidate ETAs at or beyond 20 min |",
        "|---|---|---:|---:|---:|---:|",
    ]
    accounting = [
        ("processed_tonnes", 75.0), ("grade_premium", 1.0), ("blend_penalty", -1.0),
        ("mining_cost", -1.0), ("haul_cost", -1.0), ("rom_rehandle_cost", -1.0),
    ]
    economics = [
        "| Condition | Controller | Throughput value | Grade premium | Blend penalty | Mining | Haul | ROM | Profit |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    losses = [
        "| Condition | Controller | Mine | Planner profit | Weighted profit | Difference |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for stress, name in product(CONDITIONS, ("planner", "routing_only")):
        rows = group(replay, name, 8, stress)
        reference = group(replay, "weighted", 8, stress)
        pairs = differences(replay, 8, stress, name, "weighted")
        fraction = sum(r["eta_at_or_beyond_horizon"] for r in rows) / (
            2 * sum(r["diagnostic_routing_calls"] for r in rows)
        )
        lines.append(f"| {label(stress)} | {name} | {mean(r['delta'] < 0 for r in pairs):.1%} | "
                     f"{latency(rows):.1f} | {max(r['routing_p95_ns'] for r in rows) / 1000:.1f} | {fraction:.1%} |")
        parts = [sign * (mean(r[key] for r in rows) - mean(r[key] for r in reference))
                 for key, sign in accounting]
        delta = mean(r["delta"] for r in pairs)
        assert abs(sum(parts) - delta) < 1e-4
        effects = " | ".join(f"{value:+,.0f}" for value in [*parts, delta])
        economics.append(f"| {label(stress)} | {name} | {effects} |")
        for r in pairs:
            if r["delta"] < 0:
                losses.append(f"| {label(stress)} | {name} | {r['seed']} | {r['planner']:,.0f} | "
                              f"{r['reference']:,.0f} | {r['delta']:+,.0f} |")
    lines += ["", "Mean profit components versus weighted, signed by contribution.", "", *economics, "",
              "Both planners processed more tonnes in both conditions. Additional blend penalties, "
              "followed by additional mining costs, outweighed the value of the extra tonnes. "
              "Roughly 15% of candidate direct-lane nominal ETAs reached or exceeded the selected horizon.", "",
              "The old forecast clipped overflow commitments, could admit arrivals outside a partial "
              "terminal bucket, and projected a different reserve from actual weighted reclaim. "
              "Loads beyond the horizon had zero projected processing value. The cost accounting "
              "identifies realized sources of loss. This replay leaves the causal contribution of each "
              "projection defect unresolved.", "", "### Every archived paired loss", "", *losses, "",
              "## Corrected projection and tuning", "",
              "The corrected projection carries overflow across buckets, excludes out-of-horizon arrivals "
              "and projects the common weighted reclaim threshold and rate. Each decision still evaluates "
              "four to six deterministic projections with no stochastic rollouts or hard deadline. "
              "The horizon grid, destination actions, physics and statistical thresholds follow the protocol.", "",
              "| Size | Selected rule | Forecast reserve/lookahead | Horizon min |",
              "|---:|---|---|---:|"]
    for size, pick in picks.items():
        lines.append(f"| {size} | {pick['best']} | {pick['settings']['rule']} | {pick['settings']['planner'][0]} |")
    lines += [
        "", "## Fresh gate", "",
        "Each cell has 60 fresh paired mines. A size requires both conditions to pass.", "",
        "| Size | Condition | Relative mean (95% CI) | Relative median (95% CI) | Loss share | "
        "Planner µs | Result | Failed checks |",
        "|---:|---|---:|---:|---:|---:|---|---|",
    ]
    for cell in gate["cells"]:
        size, stress = cell["size"], cell["stress"]
        stats = fields(cell["relative"], True) if "relative" in cell else ["Undefined"] * 2
        times = latency(group(gate["rows"], "planner", size, stress))
        lines.append(f"| {size} | {label(stress)} | {stats[0]} | {stats[1]} | {cell['loss_share']:.1%} | "
                     f"{times:.1f} | {'PASS' if cell['passed'] else 'FAIL'} | {failures(cell)} |")
        if cell["nonpositive"]:
            lines.append(f"| | Nonpositive references | {cell['nonpositive']} | | | | | |")
    for size in SIZES:
        verdict = "PASS" if size in gate["passing"] else "FAIL"
        lines += ["", f"**{size} shovels: {verdict}.**"]
    lines += ["", "### Worst five paired differences per gate cell", ""]
    worst_table(lines, gate["cells"])
    lines += ["", "## Conditional RL and one-time final test", ""]
    if not gate["passing"]:
        lines += ["Every size failed. RL training and final evaluation stayed closed. The Dispatch study is closed."]
    elif (OUT / "final.json").exists():
        final = read("final")
        lines += ["| Size | Training seed | Condition | Mean difference (95% CI) | Median difference (95% CI) | "
                  "Loss share | RL µs | Planner µs | Result | Failed checks |",
                  "|---:|---:|---|---:|---:|---:|---:|---:|---|---|"]
        for cell in final["cells"]:
            size, seed, stress = cell["size"], cell["seed"], cell["stress"]
            avg, med = fields(cell["currency"], False)
            times = [latency(group(final["rows"], name, size, stress))
                     for name in (f"rl{seed}", "planner")]
            lines.append(f"| {size} | {seed} | {label(stress)} | {avg} | {med} | {cell['loss_share']:.1%} | "
                         f"{times[0]:.1f} | {times[1]:.1f} | {'PASS' if cell['passed'] else 'FAIL'} | {failures(cell)} |")
        for size, success in final["success"].items():
            lines += ["", f"**{size} shovels final {'PASS' if success else 'FAIL'}.** "
                      f"Successful training seeds: {final['winners'][size]}."]
        lines += ["", "### Worst five final differences per cell", ""]
        worst_table(lines, final["cells"], final=True)
        lines += ["", "The Dispatch study is closed.", "",
                  "[Final per-mine results](final.json) · [Frozen checkpoint manifest](rl_manifest.json)"]
    else:
        raise RuntimeError("Passing sizes require the registered RL and final phases")
    lines += ["", "[Preregistration](../../docs/experiments/PREREGISTRATION_ROM_ROUTING_V2.md) · "
              "[Archived replay rows](diagnosis.json) · [Fresh per-mine rows](gate.json) · "
              "[Frozen tuning selections](selected.json)"]
    (OUT / "report.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
