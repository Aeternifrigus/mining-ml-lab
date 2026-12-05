"""Pre-registered evaluation of the v2 experiment (see docs/experiments/EXPERIMENT_PLAN.md). Test seeds 0-199 per level."""
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
import sys; sys.path.insert(0, str(ROOT / "src"))
from minerl import load_minelib_mine, make_scenario, MineSim
from minerl.config import v2_params
from minerl.env import PPOPolicy, observe, decode_action
from minerl.planners import BlendAwareGreedy, run_episode
from minerl.rules import TunedRule

OUT = ROOT / "results/v2"
SIGMAS = (0.1, 0.3, 0.5)


class MaskedPPO(PPOPolicy):
    """Diagnostic: the same trained policy with the extra observation features set to zero."""
    name = "ppo_masked"

    def act(self, sim):
        o = observe(sim); o[-(sim.p.K + 2):] = 0.0
        u, _ = self.model.predict(o, deterministic=True)
        return decode_action(u, sim.p)


def boot_ci(d, n=10_000, seed=0):
    rng = np.random.default_rng(seed)
    means = rng.choice(d, (n, len(d)), replace=True).mean(axis=1)
    return np.percentile(means, [2.5, 97.5])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    a = ap.parse_args()
    from stable_baselines3 import PPO
    p = v2_params(); mine = load_minelib_mine(str(ROOT / "data/minelib/newman1/newman1.blocks"), p)
    theta = json.load(open(OUT / "tuned_rule.json"))["theta"]
    pols = {"blend_greedy": BlendAwareGreedy(), "tuned_rule": TunedRule(theta)}
    for s in a.seeds:
        model = PPO.load(str(OUT / f"ppo_s{s}/best_model.zip"), device="cpu")
        pols[f"ppo_s{s}"] = PPOPolicy(model)
        pols[f"ppo_s{s}_masked"] = MaskedPPO(model)
    rows = []
    for sigma in SIGMAS:
        for seed in range(a.n):
            sim = MineSim(mine, make_scenario(mine, p, seed, grade_sigma=sigma), p)
            for name, pol in pols.items():
                rows.append(dict(sigma=sigma, seed=seed, method=name, profit=run_episode(pol, sim)))
    df = pd.DataFrame(rows); df.to_csv(OUT / "test_profits.csv", index=False)

    lines = ["| sigma | method | mean profit | s.e. | share with a loss | minus tuned_rule | 95% interval | % of tuned_rule |", "|---|---|---|---|---|---|---|---|"]
    stats = {}
    for sigma in SIGMAS:
        base = df[(df.sigma == sigma) & (df.method == "tuned_rule")].set_index("seed").profit
        for name in pols:
            d = df[(df.sigma == sigma) & (df.method == name)].set_index("seed").profit
            diff = (d - base).to_numpy(); lo, hi = boot_ci(diff)
            stats[(sigma, name)] = (diff.mean(), lo, hi, base.mean())
            lines.append(f"| {sigma} | {name} | {d.mean():,.0f} | {d.std(ddof=1)/np.sqrt(len(d)):,.0f} | {(d<0).mean():.0%} | "
                         f"{diff.mean():+,.0f} | [{lo:+,.0f}, {hi:+,.0f}] | {100*diff.mean()/base.mean():+.1f}% |")
    verdict = ["", "## Pre-registered decision rule"]
    ok1 = all(stats[(0.3, f"ppo_s{s}")][1] > 0 for s in a.seeds)
    ok2 = all(stats[(0.3, f"ppo_s{s}")][0] >= 0.03 * stats[(0.3, f"ppo_s{s}")][3] for s in a.seeds)
    ok3 = all(sum(stats[(sg, f"ppo_s{s}")][0] > 0 for s in a.seeds) >= 2 for sg in (0.1, 0.5))
    verdict += [f"1. Every seed's interval lower bound above 0 at sigma 0.3: **{'PASS' if ok1 else 'FAIL'}**",
                f"2. Every seed gains at least 3% of tuned_rule at sigma 0.3: **{'PASS' if ok2 else 'FAIL'}**",
                f"3. Positive mean difference for at least 2 of 3 seeds at sigma 0.1 and 0.5: **{'PASS' if ok3 else 'FAIL'}**",
                f"Overall: **{'RL shown to be useful here' if (ok1 and ok2 and ok3) else 'RL NOT shown to be necessary in this setting'}**"]
    text = "\n".join(lines + verdict) + "\n"
    (OUT / "summary.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
