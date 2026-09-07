"""Run every method on the same unseen scenarios and report percent of the hindsight profit.

Results are appended to results/benchmark.csv after every scenario, so a long run can be stopped
and resumed. Test seeds are 0..n-1 and never overlap the PPO training (1000-1999) or validation
(2000-2009) seeds.

Hindsight = best MILP plan found with perfect knowledge of the scenario within --hind-time seconds.
Its proven upper bound is stored too, so the true optimum lies between 'hindsight' and 'bound'.
"""
import argparse, time
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
import sys; sys.path.insert(0, str(ROOT / "src"))
from minerl import MineParams, load_minelib_mine, synthetic_mine, make_scenario, MineSim
from minerl.planners import (RichestFirst, BlendAwareGreedy, RollingMILP, ReplayPolicy,
                             solve_hindsight, run_episode)
from minerl.env import PPOPolicy

CSV = ROOT / "results/benchmark.csv"


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["pct"] = 100.0 * df.profit / df.hindsight
    g = df.groupby(["sigma", "method"]).agg(n=("profit", "size"), profit=("profit", "mean"),
                                            pct=("pct", "mean"), pct_se=("pct", lambda x: x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else np.nan),
                                            bound_gap=("bound_gap_pct", "mean")).reset_index()
    return g


def plot(g: pd.DataFrame, path):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    order = [m for m in ["richest_first", "blend_greedy", "rolling_milp_bias", "ppo", "ppo_500k"] if m in set(g.method)]
    sig = sorted(g.sigma.unique())
    fig, ax = plt.subplots(figsize=(8, 4.2))
    w = 0.8 / max(len(order), 1)
    for i, m in enumerate(order):
        d = g[g.method == m].set_index("sigma").reindex(sig)
        ax.bar(np.arange(len(sig)) + i * w, d.pct, w, yerr=d.pct_se, label=m, capsize=2)
    ax.axhline(100, color="k", lw=0.8, ls="--")
    ax.set_xticks(np.arange(len(sig)) + w * (len(order) - 1) / 2); ax.set_xticklabels([f"sigma={s}" for s in sig])
    ax.set_ylabel("% of hindsight profit"); ax.set_title("Profit captured versus the hindsight MILP (mean, s.e.)")
    ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(path, dpi=130)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--blocks", default=str(ROOT / "data/minelib/newman1/newman1.blocks"))
    ap.add_argument("--n", type=int, default=3, help="scenarios per uncertainty level")
    ap.add_argument("--sigmas", type=float, nargs="+", default=[0.1, 0.3, 0.5])
    ap.add_argument("--hind-time", type=float, default=60.0)
    ap.add_argument("--rolling-h", type=int, default=8)
    ap.add_argument("--rolling-time", type=float, default=4.0)
    ap.add_argument("--ppo", default=str(ROOT / "results/ppo/best_model.zip"))
    ap.add_argument("--summarize-only", action="store_true")
    ap.add_argument("--rerun", nargs="*", default=None,
                    help="re-evaluate only these methods (richest_first blend_greedy ppo rolling_milp_bias), reusing stored hindsight")
    ap.add_argument("--ppo-label", default="ppo")
    a = ap.parse_args()

    if not a.summarize_only:
        p = MineParams()
        mine = load_minelib_mine(a.blocks, p) if Path(a.blocks).exists() else synthetic_mine(0, p)
        ppo = None
        if Path(a.ppo).exists():
            from stable_baselines3 import PPO
            ppo = PPOPolicy(PPO.load(a.ppo, device="cpu"))
        done = set()
        if CSV.exists():
            old = pd.read_csv(CSV); done = set(zip(old.sigma, old.seed))
        CSV.parent.mkdir(exist_ok=True)
        if a.rerun is not None:
            old = pd.read_csv(CSV)
            for sigma in a.sigmas:
                for seed in range(a.n):
                    h = old[(old.sigma == sigma) & (old.seed == seed) & (old.method == "hindsight")].iloc[0]
                    sim = MineSim(mine, make_scenario(mine, p, seed, grade_sigma=sigma), p)
                    pols = {"richest_first": RichestFirst(), "blend_greedy": BlendAwareGreedy(),
                            "rolling_milp_bias": RollingMILP(a.rolling_h, True, a.rolling_time)}
                    if ppo is not None:
                        pols[a.ppo_label] = ppo
                    for m in a.rerun:
                        label = a.ppo_label if m == "ppo" else m
                        v = run_episode(pols[label], sim)
                        old = old[~((old.sigma == sigma) & (old.seed == seed) & (old.method == label))]
                        old = pd.concat([old, pd.DataFrame([dict(sigma=sigma, seed=seed, method=label, profit=v,
                                                                 hindsight=h.hindsight, bound=h.bound,
                                                                 bound_gap_pct=h.bound_gap_pct, replay_check=h.replay_check)])])
            old.to_csv(CSV, index=False)
            done = {(s_, d_) for s_ in a.sigmas for d_ in range(a.n)}
        for sigma in a.sigmas:
            for seed in range(a.n):
                if (sigma, seed) in done:
                    continue
                t0 = time.time()
                sim = MineSim(mine, make_scenario(mine, p, seed, grade_sigma=sigma), p)
                plan = solve_hindsight(sim, a.hind_time)
                replay = run_episode(ReplayPolicy(plan), sim)
                rows = [("hindsight", plan.objective)]
                rows.append(("richest_first", run_episode(RichestFirst(), sim)))
                rows.append(("blend_greedy", run_episode(BlendAwareGreedy(), sim)))
                roll = RollingMILP(a.rolling_h, True, a.rolling_time)
                rows.append(("rolling_milp_bias", run_episode(roll, sim)))
                if ppo is not None:
                    rows.append(("ppo", run_episode(ppo, sim)))
                gap = 100 * (plan.bound - plan.objective) / abs(plan.objective)
                pd.DataFrame([dict(sigma=sigma, seed=seed, method=m, profit=v, hindsight=plan.objective,
                                   bound=plan.bound, bound_gap_pct=gap, replay_check=replay)
                              for m, v in rows]).to_csv(CSV, mode="a", header=not CSV.exists(), index=False)
                print(f"sigma={sigma} seed={seed}: hindsight {plan.objective:,.0f} (bound gap {gap:.1f}%), "
                      + ", ".join(f"{m} {100*v/plan.objective:.0f}%" for m, v in rows[1:])
                      + f" [{time.time()-t0:.0f}s]", flush=True)

    df = pd.read_csv(CSV)
    g = summarize(df[df.method != "hindsight"])
    g.to_csv(ROOT / "results/summary.csv", index=False)
    plot(g, ROOT / "results/benchmark.png")
    with open(ROOT / "results/summary.md", "w") as f:
        f.write("| sigma | method | n | mean profit | % of hindsight | s.e. |\n|---|---|---|---|---|---|\n")
        for r in g.itertuples():
            f.write(f"| {r.sigma} | {r.method} | {r.n} | {r.profit:,.0f} | {r.pct:.1f} | {r.pct_se:.1f} |\n")
    print(open(ROOT / "results/summary.md").read())


if __name__ == "__main__":
    main()
