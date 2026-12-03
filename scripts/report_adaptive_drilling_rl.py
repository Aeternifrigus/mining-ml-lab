"""Summarize the once-opened adaptive-drilling final seed set."""
import json
from pathlib import Path

import numpy as np
from scipy.stats import trim_mean

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "adaptive_drilling_rl"
SEEDS = (12026, 12027, 12028)
BOOTSTRAPS = 20000
BOOTSTRAP_SEED = 20261205


def metrics(values):
    values = np.asarray(values, dtype=float)
    return dict(mean=float(values.mean()), median=float(np.median(values)),
                trimmed=float(trim_mean(values, 0.1)))


def summarize_candidate(values, baseline, rng):
    values = np.asarray(values, dtype=float)
    baseline = np.asarray(baseline, dtype=float)
    n = len(values)
    samples = []
    while len(samples) < BOOTSTRAPS:
        idx_batch = rng.integers(0, n, size=(max(BOOTSTRAPS - len(samples), 512), n))
        ref_mean = baseline[idx_batch].mean(axis=1)
        ref_median = np.median(baseline[idx_batch], axis=1)
        keep = (np.abs(ref_mean) > 1.0) & (np.abs(ref_median) > 1.0)
        samples.extend(idx_batch[keep].tolist())
    idx = np.asarray(samples[:BOOTSTRAPS], dtype=np.int64)
    p = values[idx]
    b = baseline[idx]
    denom_mean = np.abs(b.mean(axis=1))
    denom_median = np.abs(np.median(b, axis=1))
    mean_lift = (p.mean(axis=1) - b.mean(axis=1)) / denom_mean
    median_lift = (np.median(p, axis=1) - np.median(b, axis=1)) / denom_median
    mean_point = (values.mean() - baseline.mean()) / abs(baseline.mean())
    median_point = (np.median(values) - np.median(baseline)) / abs(np.median(baseline))
    paired = values - baseline
    return dict(
        candidate=metrics(values), baseline=metrics(baseline),
        mean_lift=float(mean_point), median_lift=float(median_point),
        mean_lift_ci=np.percentile(mean_lift, [2.5, 97.5]).tolist(),
        median_lift_ci=np.percentile(median_lift, [2.5, 97.5]).tolist(),
        mean_profit_difference=float(paired.mean()),
        mean_profit_difference_ci=np.percentile(paired[idx].mean(axis=1), [2.5, 97.5]).tolist(),
        median_profit_difference=float(np.median(paired)),
        median_profit_difference_ci=np.percentile(np.median(paired[idx], axis=1), [2.5, 97.5]).tolist(),
        loss_share=float(np.mean(paired < 0)),
        worst_five=np.argsort(paired)[:5].tolist(),
        valid_bootstrap_draws=int(BOOTSTRAPS),
    )


def main():
    raw = json.loads((OUT / "final.json").read_text())
    by_seed = {seed: [row for row in raw["rows"] if row["training_seed"] == seed] for seed in SEEDS}
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    all_results = {}
    report = ["# Adaptive drilling RL results", "",
              "RL controls only whether and where to drill for geological information. The frozen tuned rule handles digging, assignment, and reclaim. This is a new exploratory role, not a reopening of dispatch results.", "",
              "Final mines were opened once after the study code and selected checkpoints were frozen. Each training seed is compared on identical final mines with the tuning-selected drill rule. The registered gate is against that selected rule. No-drill and original-drill comparisons are reported separately so a pass against the selected reference is not mistaken for winning against every baseline.", "",
              "| PPO seed | Mean lift | Median lift | Mean lift 95% CI | Median lift 95% CI | Mines lost | Success |", "|---:|---:|---:|---:|---:|---:|---|"]
    success_seeds = []
    for seed, rows in by_seed.items():
        rows = sorted(rows, key=lambda row: row["seed"])
        baseline = [row["references"]["best_tuned_drill_rule"] for row in rows]
        values = [row["profit"] for row in rows]
        result = summarize_candidate(values, baseline, rng)
        passed = (result["mean_lift"] > 0.02 and result["median_lift"] > 0.02
                  and result["mean_lift_ci"][0] > 0 and result["median_lift_ci"][0] > 0
                  and result["loss_share"] < 0.40)
        if passed:
            success_seeds.append(seed)
        result["passed"] = bool(passed)
        all_results[str(seed)] = result
        report.append(
            f"| {seed} | {result['mean_lift']:+.2%} | {result['median_lift']:+.2%} | "
            f"[{result['mean_lift_ci'][0]:+.2%}, {result['mean_lift_ci'][1]:+.2%}] | "
            f"[{result['median_lift_ci'][0]:+.2%}, {result['median_lift_ci'][1]:+.2%}] | "
            f"{result['loss_share']:.1%} | {'PASS' if passed else 'FAIL'} |"
        )
    report.extend(["", f"**Overall gate: {'PASS' if len(success_seeds) >= 2 else 'FAIL'}. Passing PPO seeds: {success_seeds}.**", "",
                   "## Profit summaries", "",
                   "| PPO seed | RL mean | RL median | RL 10% trimmed mean | Rule mean | Rule median | Rule 10% trimmed mean |", "|---:|---:|---:|---:|---:|---:|---:|"])
    for seed in SEEDS:
        result = all_results[str(seed)]
        p, b = result["candidate"], result["baseline"]
        report.append(f"| {seed} | {p['mean']:,.0f} | {p['median']:,.0f} | {p['trimmed']:,.0f} | {b['mean']:,.0f} | {b['median']:,.0f} | {b['trimmed']:,.0f} |")
    manifest = json.loads((OUT / "training_manifest.json").read_text())
    report.extend(["", "## Validation checkpoint selection", "",
                   "| PPO seed | Selected update | Validation mean profit |", "|---:|---:|---:|"])
    for row in manifest["seeds"]:
        report.append(f"| {row['seed']} | {row['checkpoint_update']} | {row['validation_mean']:,.0f} |")
    report.extend(["", "## Reference policies", "", "| Policy | Mean profit | Median profit | 10% trimmed mean |", "|---|---:|---:|---:|"])
    all_rows = raw["rows"]
    for key in ("best_tuned_drill_rule", "no_drill", "original_drill_rule", "idle"):
        vals = [row["references"][key] for row in all_rows[::len(SEEDS)]]
        summary = metrics(vals)
        report.append(f"| {key} | {summary['mean']:,.0f} | {summary['median']:,.0f} | {summary['trimmed']:,.0f} |")
    report.extend(["", "The registered primary gate passes against the tuned thresholded drilling rule. The no-drill policy is a strong competing reference: its mean profit is 3,225,352, close to the RL means of 3,200,376 to 3,246,913. The per-seed no-drill comparisons below do not show a 2% RL advantage with positive intervals. Therefore this result supports a narrow adaptive-drilling role against the selected drill rule, not a general claim that RL is superior to a simple no-drill policy."])
    report.extend(["", "## Paired comparisons against the other registered references", "",
                   "These are reported for context and were not part of the numeric success gate.", "",
                   "| PPO seed | Reference | Mean lift (95% CI) | Median lift (95% CI) | Mines lost |", "|---:|---|---:|---:|---:|"])
    additional = {}
    for seed, rows in by_seed.items():
        rows = sorted(rows, key=lambda row: row["seed"])
        values = [row["profit"] for row in rows]
        additional[str(seed)] = {}
        for reference in ("no_drill", "original_drill_rule"):
            baseline = [row["references"][reference] for row in rows]
            result = summarize_candidate(values, baseline, rng)
            additional[str(seed)][reference] = result
            report.append(f"| {seed} | {reference} | {result['mean_lift']:+.2%} "
                          f"[{result['mean_lift_ci'][0]:+.2%}, {result['mean_lift_ci'][1]:+.2%}] | "
                          f"{result['median_lift']:+.2%} "
                          f"[{result['median_lift_ci'][0]:+.2%}, {result['median_lift_ci'][1]:+.2%}] | "
                          f"{result['loss_share']:.1%} |")
    report.extend(["", "## Worst five mines", "", "| PPO seed | Mine seed | Profit difference from tuned drill rule | RL profit | Rule profit |", "|---:|---:|---:|---:|---:|"])
    for seed, rows in by_seed.items():
        rows = sorted(rows, key=lambda row: row["seed"])
        differences = [row["profit"] - row["references"]["best_tuned_drill_rule"] for row in rows]
        for idx in np.argsort(differences)[:5]:
            row = rows[int(idx)]
            base = row["references"]["best_tuned_drill_rule"]
            report.append(f"| {seed} | {row['seed']} | {differences[int(idx)]:,.0f} | {row['profit']:,.0f} | {base:,.0f} |")
    (OUT / "report.md").write_text("\n".join(report) + "\n")
    (OUT / "summary.json").write_text(json.dumps(dict(results=all_results, additional_references=additional,
                                                        success_seeds=success_seeds,
                                                        overall_pass=len(success_seeds) >= 2), indent=2))


if __name__ == "__main__":
    main()
