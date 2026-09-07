"""Pre-registered v4 evaluation: seeds 70000-70199 at uncertainty 0.5 and 0.8."""
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from minerl import load_minelib_mine, make_scenario, MineSim
from minerl.config import v4_params
from minerl.env import PPOPolicy
from minerl.planners import run_episode
from minerl.rules import DrillRule

OUT = ROOT / "results/v4"


def boot(d, n=10_000):
    rng = np.random.default_rng(0)
    return np.percentile(rng.choice(d, (n, len(d)), replace=True).mean(axis=1), [2.5, 97.5])


def main():
    from stable_baselines3 import PPO
    p = v4_params(); po = v4_params(drill=False, info_oracle=True)
    mine = load_minelib_mine(str(ROOT / "data/minelib/newman1/newman1.blocks"), p)
    def rule(name):
        d = json.load(open(OUT / f"{name}.json")); return DrillRule(d["theta"], d["drilling"])
    pols = {"no_drill_rule": rule("no_drill_rule"), "drill_rule": rule("drill_rule")}
    for s in range(3):
        pols[f"ppo_s{s}"] = PPOPolicy(PPO.load(str(OUT / f"ppo_s{s}/best_model.zip"), device="cpu"))
    orc = rule("info_oracle_rule")
    rows = []
    for sigma in (0.5, 0.8):
        for seed in range(70000, 70200):
            sc = make_scenario(mine, p, seed, grade_sigma=sigma)
            rows.append(dict(sigma=sigma, seed=seed, method="info_oracle_rule", profit=run_episode(orc, MineSim(mine, sc, po)), drilled=0))
            for name, pol in pols.items():
                sim = MineSim(mine, sc, p)
                rows.append(dict(sigma=sigma, seed=seed, method=name, profit=run_episode(pol, sim), drilled=sim.drill_total / p.drill_cost))
    df = pd.DataFrame(rows); df.to_csv(OUT / "test_profits.csv", index=False)
    lines = ["| sigma | method | mean profit | s.e. | share with a loss | segments drilled per episode |", "|---|---|---|---|---|---|"]
    best, stats = {}, {}
    for sigma in (0.5, 0.8):
        d = df[df.sigma == sigma]; mean = d.groupby("method").profit.mean()
        best[sigma] = max(["no_drill_rule", "drill_rule"], key=lambda m: mean[m])
        for m in ["no_drill_rule", "drill_rule", "ppo_s0", "ppo_s1", "ppo_s2", "info_oracle_rule"]:
            x = d[d.method == m]
            lines.append(f"| {sigma} | {m} | {x.profit.mean():,.0f} | {x.profit.std(ddof=1)/np.sqrt(len(x)):,.0f} | {(x.profit < 0).mean():.0%} | {x.drilled.mean():.1f} |")
        ref = d[d.method == best[sigma]].set_index("seed").profit
        for s in range(3):
            diff = (d[d.method == f"ppo_s{s}"].set_index("seed").profit - ref).to_numpy(); lo, hi = boot(diff)
            stats[(sigma, s)] = dict(mean=float(diff.mean()), lo=float(lo), hi=float(hi), pct=float(100 * diff.mean() / ref.mean()))
    lines += ["", "PPO minus the best non-RL rule (positive means PPO earns more):", "",
              "| sigma | best non-RL | seed | mean difference | 95% interval | % of that rule's mean profit |", "|---|---|---|---|---|---|"]
    for sigma in (0.5, 0.8):
        for s in range(3):
            t = stats[(sigma, s)]
            lines.append(f"| {sigma} | {best[sigma]} | {s} | {t['mean']:+,.0f} | [{t['lo']:+,.0f}, {t['hi']:+,.0f}] | {t['pct']:+.1f}% |")
    c1 = all(stats[(0.5, s)]["lo"] > 0 for s in range(3))
    c2 = all(stats[(0.5, s)]["pct"] >= 3.0 for s in range(3))
    c3 = sum(stats[(0.8, s)]["mean"] > 0 for s in range(3)) >= 2
    lines += ["", "## Pre-registered decision rule",
              f"1. Every seed's interval lower bound above 0 at uncertainty 0.5: **{'PASS' if c1 else 'FAIL'}**",
              f"2. Every seed gains at least 3% at uncertainty 0.5: **{'PASS' if c2 else 'FAIL'}**",
              f"3. At least 2 of 3 seeds positive at uncertainty 0.8: **{'PASS' if c3 else 'FAIL'}**",
              f"Overall: **{'RL necessary in this setting' if (c1 and c2 and c3) else 'RL NOT shown to be necessary in this setting'}**"]
    text = "\n".join(lines) + "\n"; (OUT / "summary.md").write_text(text); print(text)


if __name__ == "__main__":
    main()
