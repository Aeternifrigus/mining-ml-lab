"""Rolling-horizon MILP (linear model) in the true v2 simulator, seeds 0-14 at sigma 0.3.
Slow (about a minute per scenario), so it is kept separate from eval_v2.py. Run eval_v2.py first."""
import time
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
import sys; sys.path.insert(0, str(ROOT / "src"))
from minerl import load_minelib_mine, make_scenario, MineSim
from minerl.config import v2_params
from minerl.planners import RollingMILP, run_episode

OUT = ROOT / "results/v2"


def main():
    p = v2_params(); mine = load_minelib_mine(str(ROOT / "data/minelib/newman1/newman1.blocks"), p)
    path = OUT / "rolling_profits.csv"
    rows = pd.read_csv(path).to_dict("records") if path.exists() else []
    done = {r["seed"] for r in rows}
    for seed in range(15):
        if seed in done:
            continue
        t0 = time.time()
        sim = MineSim(mine, make_scenario(mine, p, seed, grade_sigma=0.3), p)
        v = run_episode(RollingMILP(8, True, 3.0), sim)
        rows.append(dict(sigma=0.3, seed=seed, method="rolling_milp", profit=v))
        pd.DataFrame(rows).to_csv(path, index=False)
        print(f"seed {seed}: {v:,.0f} [{time.time()-t0:.0f}s]", flush=True)
    r = pd.DataFrame(rows).set_index("seed").profit
    tp = pd.read_csv(OUT / "test_profits.csv")
    tp = tp[(tp.sigma == 0.3) & (tp.seed < 15)]
    lines = ["| method (seeds 0-14, sigma 0.3) | mean profit | minus rolling_milp (paired s.e.) |", "|---|---|---|"]
    lines.append(f"| rolling_milp | {r.mean():,.0f} | 0 |")
    for m in sorted(set(tp.method) - {m for m in set(tp.method) if m.endswith("_masked")}):
        d = tp[tp.method == m].set_index("seed").profit
        diff = d - r
        lines.append(f"| {m} | {d.mean():,.0f} | {diff.mean():+,.0f} ({diff.std(ddof=1)/np.sqrt(len(diff)):,.0f}) |")
    (OUT / "rolling_summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
