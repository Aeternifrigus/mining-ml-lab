"""Many scenarios, no MILP: compares the rules and PPO agents on raw profit (instant to run).

Because no hindsight solve is needed, n can be large, which is what the small MILP benchmark lacks.
Reports mean profit, share of scenarios with a loss, and paired differences against blend_greedy.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
import sys; sys.path.insert(0, str(ROOT / "src"))
from minerl import MineParams, load_minelib_mine, synthetic_mine, make_scenario, MineSim
from minerl.planners import RichestFirst, BlendAwareGreedy, run_episode
from minerl.env import PPOPolicy


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--blocks", default=str(ROOT / "data/minelib/newman1/newman1.blocks"))
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--sigmas", type=float, nargs="+", default=[0.1, 0.3, 0.5])
    ap.add_argument("--ppo", nargs="*", default=["ppo=results/ppo/best_model.zip"], help="label=path pairs")
    a = ap.parse_args()
    p = MineParams()
    mine = load_minelib_mine(a.blocks, p) if Path(a.blocks).exists() else synthetic_mine(0, p)
    pols = {"richest_first": RichestFirst(), "blend_greedy": BlendAwareGreedy()}
    from stable_baselines3 import PPO
    for item in a.ppo:
        label, path = item.split("=")
        if Path(path).exists():
            pols[label] = PPOPolicy(PPO.load(path, device="cpu"))
    rows = []
    for sigma in a.sigmas:
        for seed in range(a.n):
            sim = MineSim(mine, make_scenario(mine, p, seed, grade_sigma=sigma), p)
            for name, pol in pols.items():
                rows.append(dict(sigma=sigma, seed=seed, method=name, profit=run_episode(pol, sim)))
    df = pd.DataFrame(rows)
    out = ROOT / "results/cheap_benchmark.csv"; df.to_csv(out, index=False)
    lines = ["| sigma | method | n | mean profit | s.e. | share with a loss | mean minus blend_greedy (paired s.e.) |", "|---|---|---|---|---|---|---|"]
    for sigma in a.sigmas:
        base = df[(df.sigma == sigma) & (df.method == "blend_greedy")].set_index("seed").profit
        for name in pols:
            d = df[(df.sigma == sigma) & (df.method == name)].set_index("seed").profit
            diff = d - base
            lines.append(f"| {sigma} | {name} | {len(d)} | {d.mean():,.0f} | {d.std(ddof=1)/np.sqrt(len(d)):,.0f} | "
                         f"{(d < 0).mean():.0%} | {diff.mean():,.0f} ({diff.std(ddof=1)/np.sqrt(len(d)):,.0f}) |")
    (ROOT / "results/cheap_summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
