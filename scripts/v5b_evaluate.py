"""V5b evaluation: stronger conventional baseline comparison."""
import json, sys, csv
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from minerl import load_minelib_mine, make_scenario, MineSim
from minerl.config import v4_params
from minerl.planners import run_episode, RollingMILPLong
from minerl.rules import DrillRule, BayesianDrillRule


OUT = ROOT / "results/v5b"


def boot(d, n=10_000):
    rng = np.random.default_rng(0)
    return np.percentile(rng.choice(d, (n, len(d)), replace=True).mean(axis=1), [2.5, 97.5])


def load_rule(name, drilling):
    d = json.load(open(OUT / f"{name}.json"))
    if "bayesian" in name:
        return BayesianDrillRule(d["theta"], drilling)
    else:
        return DrillRule(d["theta"], drilling)


def evaluate_methods(method_names, rules, test_seeds, sigmas, p, mine, po):
    """Evaluate a list of methods and return rows."""
    rows = []
    for sigma in sigmas:
        for seed in test_seeds:
            sc = make_scenario(mine, p, seed, grade_sigma=sigma)
            
            for name in method_names:
                if name == "info_oracle_rule":
                    sim = MineSim(mine, sc, po)
                    profit = run_episode(rules[name], sim)
                    drilled = 0
                else:
                    sim = MineSim(mine, sc, p)
                    profit = run_episode(rules[name], sim)
                    drilled = sim.drill_total / p.drill_cost
                rows.append(dict(sigma=sigma, seed=seed, method=name, profit=profit, drilled=drilled))
    return rows


def main():
    p = v4_params()
    po = v4_params(drill=False, info_oracle=True)
    mine = load_minelib_mine(str(ROOT / "data/minelib/newman1/newman1.blocks"), p)

    # Load all rules
    rules = {}
    rules["drill_rule"] = load_rule("drill_rule", True)  # V4 baseline
    rules["bayesian_no_drill_rule"] = load_rule("bayesian_no_drill_rule", False)
    rules["bayesian_drill_rule"] = load_rule("bayesian_drill_rule", True)
    rules["info_oracle_rule"] = load_rule("info_oracle_rule", False)

    # FAST methods: rule-based (no MILP)
    fast_methods = ["drill_rule", "bayesian_no_drill_rule", "bayesian_drill_rule", "info_oracle_rule"]
    # SLOW method: MILP-based
    slow_methods = ["rolling_milp_long"]
    
    # Use 20 test seeds per sigma for fast methods
    fast_test_seeds = range(83000, 83020)
    # Use only 5 test seeds per sigma for slow MILP method
    slow_test_seeds = range(83000, 83005)
    sigmas = (0.5, 0.8)

    print("Evaluating fast methods...", flush=True)
    fast_rows = evaluate_methods(fast_methods, rules, fast_test_seeds, sigmas, p, mine, po)
    
    print("Evaluating slow methods...", flush=True)
    rules["rolling_milp_long"] = RollingMILPLong(horizon=15, time_limit=10.0, rel_gap=0.1)
    slow_rows = evaluate_methods(slow_methods, rules, slow_test_seeds, sigmas, p, mine, po)
    
    # Combine
    rows = fast_rows + slow_rows
    df = pd.DataFrame(rows)
    OUT.mkdir(exist_ok=True)
    df.to_csv(OUT / "test_profits.csv", index=False)

    # Summary table
    lines = ["| sigma | method | mean profit | s.e. | share with a loss | segments drilled per episode |", "|---|---|---|---|---|---|"]
    best, stats = {}, {}
    for sigma in (0.5, 0.8):
        d = df[df.sigma == sigma]
        mean = d.groupby("method").profit.mean()
        # Best non-oracle method
        methods_no_oracle = [m for m in mean.index if m != "info_oracle_rule"]
        best[sigma] = max(methods_no_oracle, key=lambda m: mean[m])

        for m in ["drill_rule", "bayesian_no_drill_rule", "bayesian_drill_rule", "rolling_milp_long", "info_oracle_rule"]:
            x = d[d.method == m]
            lines.append(f"| {sigma} | {m} | {x.profit.mean():,.0f} | {x.profit.std(ddof=1)/np.sqrt(len(x)):,.0f} | {(x.profit < 0).mean():.0%} | {x.drilled.mean():.1f} |")

        # Paired comparison: each new method vs drill_rule
        ref = d[d.method == "drill_rule"].set_index("seed").profit
        for m in ["bayesian_no_drill_rule", "bayesian_drill_rule", "rolling_milp_long"]:
            diff = (d[d.method == m].set_index("seed").profit - ref).to_numpy()
            lo, hi = boot(diff)
            pct = 100 * diff.mean() / ref.mean()
            stats[(sigma, m)] = dict(mean=float(diff.mean()), lo=float(lo), hi=float(hi), pct=float(pct))
            lines.append(f"| {sigma} | {m} vs drill | diff | {diff.mean():+,.0f} | [{lo:+,.0f}, {hi:+,.0f}] | {pct:+.1f}% |")

        # Info gap capture
        info_gap = d[d.method == "info_oracle_rule"].set_index("seed").profit - ref
        for m in ["bayesian_no_drill_rule", "bayesian_drill_rule", "rolling_milp_long"]:
            diff = (d[d.method == m].set_index("seed").profit - ref).to_numpy()
            capture = np.mean(diff / info_gap)
            lines.append(f"| {sigma} | {m} info capture | {100*capture:.1f}% |")

    # Gate checks
    lines += ["", "## Gate A (information matters):"]
    for sigma in (0.5, 0.8):
        d = df[df.sigma == sigma]
        m_drill = d[d.method == "drill_rule"].profit.mean()
        m_oracle = d[d.method == "info_oracle_rule"].profit.mean()
        gap = (m_oracle - m_drill) / m_drill
        lines.append(f"sigma={sigma}: info oracle beats drill_rule by {100*gap:.1f}% (need >= 8%): {'PASS' if gap >= 0.08 else 'FAIL'}")

    lines += ["", "## Gate B (best new method not saturating info value):"]
    for sigma in (0.5, 0.8):
        d = df[df.sigma == sigma]
        m_drill = d[d.method == "drill_rule"].profit.mean()
        m_oracle = d[d.method == "info_oracle_rule"].profit.mean()
        gap = m_oracle - m_drill
        best_new = max(
            d[d.method == "bayesian_no_drill_rule"].profit.mean(),
            d[d.method == "bayesian_drill_rule"].profit.mean(),
            d[d.method == "rolling_milp_long"].profit.mean()
        )
        capture = (best_new - m_drill) / gap if gap > 0 else 0
        lines.append(f"sigma={sigma}: best new captures {100*capture:.1f}% of info gap (need < 85%): {'PASS' if capture < 0.85 else 'FAIL'}")

    lines += ["", "## Test: paired comparison vs drill_rule"]
    lines += ["| sigma | method | mean diff | 95% CI | % of drill | pass? |", "|---|---|---|---|---|---|"]
    for sigma in (0.5, 0.8):
        for m in ["bayesian_no_drill_rule", "bayesian_drill_rule", "rolling_milp_long"]:
            t = stats[(sigma, m)]
            passed = t["lo"] > 0 and t["pct"] >= 3.0
            lines.append(f"| {sigma} | {m} | {t['mean']:+,.0f} | [{t['lo']:+,.0f}, {t['hi']:+,.0f}] | {t['pct']:+.1f}% | {'PASS' if passed else 'FAIL'} |")

    # Overall success - need ALL 3 new methods to pass at BOTH sigmas
    all_pass = all(
        stats[(sigma, m)]["lo"] > 0 and stats[(sigma, m)]["pct"] >= 3.0
        for sigma in (0.5, 0.8)
        for m in ["bayesian_no_drill_rule", "bayesian_drill_rule", "rolling_milp_long"]
    )

    lines += ["", f"## Overall: {'PHASE 5 JUSTIFIED' if all_pass else 'PHASE 5 NOT JUSTIFIED'}"]
    lines += ["Criteria: >3% improvement, CI lower bound > 0, at BOTH sigmas, for ALL three methods"]

    text = "\n".join(lines) + "\n"
    (OUT / "summary.md").write_text(text)
    print(text)

    # Save detailed results
    json.dump({
        "test_profits": df.to_dict("records"),
        "paired_stats": stats,
        "gates": {
            "gateA": {str(s): {"gap": float((df[df.sigma==s].query("method=='info_oracle_rule'").profit.mean() - df[df.sigma==s].query("method=='drill_rule'").profit.mean()) / df[df.sigma==s].query("method=='drill_rule'").profit.mean()), "pass": float((df[df.sigma==s].query("method=='info_oracle_rule'").profit.mean() - df[df.sigma==s].query("method=='drill_rule'").profit.mean()) / df[df.sigma==s].query("method=='drill_rule'").profit.mean()) >= 0.08} for s in (0.5, 0.8)},
            "gateB": {str(s): {"capture": float(max((df[df.sigma==s].query("method=='bayesian_no_drill_rule'").profit.mean(), df[df.sigma==s].query("method=='bayesian_drill_rule'").profit.mean(), df[df.sigma==s].query("method=='rolling_milp_long'").profit.mean()) - df[df.sigma==s].query("method=='drill_rule'").profit.mean()) / (df[df.sigma==s].query("method=='info_oracle_rule'").profit.mean() - df[df.sigma==s].query("method=='drill_rule'").profit.mean())), "pass": max((df[df.sigma==s].query("method=='bayesian_no_drill_rule'").profit.mean(), df[df.sigma==s].query("method=='bayesian_drill_rule'").profit.mean(), df[df.sigma==s].query("method=='rolling_milp_long'").profit.mean()) - df[df.sigma==s].query("method=='drill_rule'").profit.mean()) / (df[df.sigma==s].query("method=='info_oracle_rule'").profit.mean() - df[df.sigma==s].query("method=='drill_rule'").profit.mean()) < 0.85} for s in (0.5, 0.8)}
        },
        "success": all_pass
    }, open(OUT / "summary.json", "w"), indent=2)


if __name__ == "__main__":
    main()
