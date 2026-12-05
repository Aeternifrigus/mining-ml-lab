"""Evaluate frozen V3.2 conventional opponents on validation seeds only."""
from hashlib import sha256
import json
from pathlib import Path
import sys
from statistics import mean, median

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from minerl.dispatch_v3 import CyclicDispatchRule, DispatchV3Sim, DispatchV3World, IdlePolicy, WORLD
from tune_dispatch_v3 import POLICIES, make_policy

OUT = ROOT / "results" / WORLD / "validation"
SIZES = (4, 6, 8)
POLICY_ORDER = (*POLICIES, "cyclic", "idle")
SEEDS = range(5100, 5140)
BOOTSTRAPS = 20000
BOOTSTRAP_SEED = 20261203


def atomic_json(path, data):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def selected_parameters(size, policy):
    path = ROOT / "results" / WORLD / "tuning" / f"{size}_shovels" / policy / "selected_policy.json"
    value = json.loads(path.read_text())
    if value["world"] != WORLD or value["policy"] != policy or value["size"] != size:
        raise ValueError(f"Selected policy metadata mismatch: {path}")
    return value["best"]["parameters"], value


def policy_for(size, name):
    if name in POLICIES:
        params, _ = selected_parameters(size, name)
        return make_policy(name, params)
    if name == "cyclic":
        return CyclicDispatchRule()
    if name == "idle":
        return IdlePolicy()
    raise ValueError(name)


def configuration():
    files = ("docs/experiments/PREREGISTRATION_DISPATCH_V3.md", "docs/experiments/PREREGISTRATION_DISPATCH_V3_AMENDMENT.md",
             "docs/experiments/PREREGISTRATION_DISPATCH_V3_AMENDMENT2.md", "docs/experiments/PREREGISTRATION_DISPATCH_V3_AMENDMENT3.md",
             "docs/experiments/DISPATCH_V3_SCENARIO.md", "src/minerl/dispatch_v3.py",
             "scripts/tune_dispatch_v3.py", "scripts/evaluate_dispatch_v3_validation.py")
    hashes = {name: sha256((ROOT / name).read_bytes()).hexdigest() for name in files}
    selected = {str(size): {name: selected_parameters(size, name)[1] for name in POLICIES}
                for size in SIZES}
    return dict(world=WORLD, sizes=list(SIZES), policies=list(POLICY_ORDER), seeds=list(SEEDS),
                bootstrap_resamples=BOOTSTRAPS, bootstrap_seed=BOOTSTRAP_SEED,
                files=hashes, selected_policies=selected)


def run_rows():
    OUT.mkdir(parents=True, exist_ok=True)
    config = configuration()
    config_id = sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    checkpoint_path = OUT / "validation_checkpoint.json"
    if checkpoint_path.exists():
        checkpoint = json.loads(checkpoint_path.read_text())
        if checkpoint["configuration_id"] != config_id:
            raise ValueError("Validation configuration changed; preserve it and use a new directory")
    else:
        checkpoint = dict(world=WORLD, stage="validation", configuration=config,
                          configuration_id=config_id, rows=[])
        atomic_json(checkpoint_path, checkpoint)
    order = [(size, name, seed) for size in SIZES for name in POLICY_ORDER for seed in SEEDS]
    completed = [(r["shovels"], r["policy"], r["seed"]) for r in checkpoint["rows"]]
    if completed != order[:len(completed)]:
        raise ValueError("Validation checkpoint is not a prefix of the registered run order")
    for size, name, seed in order[len(completed):]:
        policy = policy_for(size, name)
        row = DispatchV3Sim(DispatchV3World(seed, size)).run(policy)
        row["policy"] = name
        row["scenario_version"] = WORLD
        checkpoint["rows"].append(row)
        atomic_json(checkpoint_path, checkpoint)
        print(f"{WORLD} validation size={size} policy={name} seed={seed} "
              f"profit={row['profit']:,.0f}", flush=True)
    return checkpoint["rows"], config_id


def percentile_interval(values):
    return [float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))]


def paired_bootstrap(left, right, seed=BOOTSTRAP_SEED):
    left, right = np.asarray(left, dtype=float), np.asarray(right, dtype=float)
    differences = left - right
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(differences), size=(BOOTSTRAPS, len(differences)))
    mean_diff = differences[indices].mean(axis=1)
    median_diff = np.median(differences[indices], axis=1)
    return dict(mean_difference=float(differences.mean()),
                mean_interval=percentile_interval(mean_diff),
                median_difference=float(np.median(differences)),
                median_interval=percentile_interval(median_diff))


def summarize(values):
    x = np.sort(np.asarray(values, dtype=float))
    trim = int(np.floor(.10 * len(x)))
    return dict(mean=float(np.mean(x)), median=float(np.median(x)),
                trimmed_mean=float(np.mean(x[trim:len(x) - trim])),
                worst_profit=float(x[0]), loss_rate=float(np.mean(x <= 0)))


def evaluate_gate(rows):
    summary, gates = [], []
    for size in SIZES:
        group = [r for r in rows if r["shovels"] == size]
        by_policy = {name: sorted((r for r in group if r["policy"] == name), key=lambda r: r["seed"])
                     for name in POLICY_ORDER}
        outcomes = {name: summarize([r["profit"] for r in items]) for name, items in by_policy.items()}
        for name, stats in outcomes.items():
            summary.append(dict(world=WORLD, shovels=size, policy=name, **stats,
                                mean_tonnes_per_hour=float(np.mean([r["tonnes_per_hour"] for r in by_policy[name]])),
                                mean_dispatch_seconds=float(np.mean([r["mean_dispatch_seconds"] for r in by_policy[name]])),
                                max_dispatch_seconds=float(max(r["max_dispatch_seconds"] for r in by_policy[name])),
                                timeout_rate=float(np.mean([r["dispatch_timeout_rate"] for r in by_policy[name]]))))

        static_name = max(("nearest", "weighted"), key=lambda name: outcomes[name]["mean"])
        adaptive_name = max(("adaptive", "rolling"), key=lambda name: outcomes[name]["mean"])
        overall_name = max(POLICIES, key=lambda name: outcomes[name]["mean"])
        adaptive_vs_static = paired_bootstrap(
            [r["profit"] for r in by_policy[adaptive_name]],
            [r["profit"] for r in by_policy[static_name]])
        overall_vs_idle = paired_bootstrap(
            [r["profit"] for r in by_policy[overall_name]],
            [r["profit"] for r in by_policy["idle"]])
        excluded = [r["seed"] for r in by_policy[adaptive_name] if r["profit"] <= 0]
        static_mean = outcomes[static_name]["mean"]
        adaptive_threshold = .03 * static_mean if static_mean > 0 else float("inf")
        gate = dict(world=WORLD, shovels=size, best_static=static_name,
                    best_adaptive=adaptive_name, best_overall=overall_name,
                    adaptive_vs_static=adaptive_vs_static, overall_vs_idle=overall_vs_idle,
                    adaptive_nonpositive_seed_ids=excluded, adaptive_nonpositive_count=len(excluded),
                    adaptive_excluded_fraction=len(excluded) / len(SEEDS),
                    static_mean_profit=static_mean, adaptive_uplift_threshold=adaptive_threshold,
                    condition_1_positive_best_beats_idle=(outcomes[overall_name]["mean"] > 0 and
                        overall_vs_idle["mean_interval"][0] > 0),
                    condition_2_adaptive_beats_static=(adaptive_vs_static["mean_difference"] > adaptive_threshold and
                        adaptive_vs_static["median_difference"] > adaptive_threshold and
                        adaptive_vs_static["mean_interval"][0] > 0 and adaptive_vs_static["median_interval"][0] > 0),
                    condition_3_under_10pct_nonpositive=len(excluded) / len(SEEDS) < .10)
        gate["passes"] = all(gate[f"condition_{i}_" + suffix] for i, suffix in (
            (1, "positive_best_beats_idle"), (2, "adaptive_beats_static"),
            (3, "under_10pct_nonpositive")))
        gates.append(gate)
    return summary, gates


def write_report(summary, gates, config_id):
    OUT.mkdir(parents=True, exist_ok=True)
    atomic_json(OUT / "validation_summary.json", dict(world=WORLD, configuration_id=config_id,
                                                        summaries=summary, gates=gates))
    table = ["# Dispatch V3.2 validation and opportunity gate", "",
             "Validation seeds 5100-5139 only. Final seeds 5200-5279 remain unopened.", "",
             "| Shovels | Policy | Mean profit | Median | 10% trimmed | Worst | Loss rate | Tonnes/h | Dispatch ms |", 
             "|---:|---|---:|---:|---:|---:|---:|---:|---:|"]
    for row in summary:
        table.append(f"| {row['shovels']} | {row['policy']} | {row['mean']:,.0f} | {row['median']:,.0f} | "
                     f"{row['trimmed_mean']:,.0f} | {row['worst_profit']:,.0f} | {row['loss_rate']:.1%} | "
                     f"{row['mean_tonnes_per_hour']:,.0f} | {row['mean_dispatch_seconds'] * 1000:.2f} |")
    table += ["", "## Opportunity gate", ""]
    for gate in gates:
        table += [f"### {gate['shovels']} shovels: {'PASS' if gate['passes'] else 'FAIL'}", "",
                  f"Best static: {gate['best_static']}. Best adaptive or optimizer: {gate['best_adaptive']}. ",
                  f"Best overall: {gate['best_overall']}. Excluded nonpositive adaptive mines: "
                  f"{gate['adaptive_nonpositive_count']} of 40, seeds {gate['adaptive_nonpositive_seed_ids']}.", "",
                  f"Paired adaptive minus static mean: {gate['adaptive_vs_static']['mean_difference']:,.0f}, "
                  f"95% interval {gate['adaptive_vs_static']['mean_interval']}; median: "
                  f"{gate['adaptive_vs_static']['median_difference']:,.0f}, 95% interval "
                  f"{gate['adaptive_vs_static']['median_interval']}.", "",
                  f"Paired best overall minus idle mean: {gate['overall_vs_idle']['mean_difference']:,.0f}, "
                  f"95% interval {gate['overall_vs_idle']['mean_interval']}.", "",
                  "Conditions: " + "; ".join(f"{k}={gate[k]}" for k in (
                      "condition_1_positive_best_beats_idle", "condition_2_adaptive_beats_static",
                      "condition_3_under_10pct_nonpositive")) + ".", ""]
    table += ["Per-mine outcomes are in `validation_by_mine.csv`; complete configuration and paired gate "
              "statistics are in `validation_summary.json`.", ""]
    (OUT / "report.md").write_text("\n".join(table))


def main():
    rows, config_id = run_rows()
    summary, gates = evaluate_gate(rows)
    import csv
    with (OUT / "validation_by_mine.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write_report(summary, gates, config_id)
    for gate in gates:
        print(f"{WORLD} validation size={gate['shovels']} gate={'PASS' if gate['passes'] else 'FAIL'}",
              flush=True)


if __name__ == "__main__":
    main()
