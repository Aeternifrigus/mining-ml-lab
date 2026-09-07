"""Train PPO on random scenarios of one mine. Train, validation and test seeds never overlap.

Seeds: train 1000-1999 (cycled), validation 2000-2009, test seeds are 0-99 (see run_benchmark.py).
Grade uncertainty is randomised per episode over --sigmas and is NOT shown to the agent.
"""
import argparse, json, time
from pathlib import Path
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

ROOT = Path(__file__).resolve().parents[1]
import sys; sys.path.insert(0, str(ROOT / "src"))
from minerl import MineParams, load_minelib_mine, synthetic_mine
from minerl.env import MineEnv, REWARD_SCALE


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--blocks", default=str(ROOT / "data/minelib/newman1/newman1.blocks"))
    ap.add_argument("--steps", type=int, default=250_000)
    ap.add_argument("--sigmas", type=float, nargs="+", default=[0.1, 0.3, 0.5])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(ROOT / "results/ppo"))
    a = ap.parse_args()
    p = MineParams()
    mine = load_minelib_mine(a.blocks, p) if Path(a.blocks).exists() else synthetic_mine(0, p)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    train_env = DummyVecEnv([lambda: Monitor(MineEnv(mine, p, seeds=range(1000, 2000), sigmas=a.sigmas))])
    val_env = DummyVecEnv([lambda: Monitor(MineEnv(mine, p, seeds=range(2000, 2010), sigmas=(0.3,)))])
    model = PPO("MlpPolicy", train_env, learning_rate=3e-4, n_steps=2048, batch_size=256, gamma=0.995,
                gae_lambda=0.95, ent_coef=0.005, policy_kwargs=dict(net_arch=[128, 128]),
                seed=a.seed, verbose=0)
    cb = EvalCallback(val_env, best_model_save_path=str(out), log_path=str(out), eval_freq=20_000,
                      n_eval_episodes=10, deterministic=True, verbose=0)
    t0 = time.time()
    model.learn(a.steps, callback=cb)
    model.save(str(out / "final_model"))
    ev = np.load(out / "evaluations.npz")
    to_profit = lambda r: np.asarray(r) / REWARD_SCALE   # EvalCallback stores one return per episode
    hist = [(int(t), float(np.mean(to_profit(r)))) for t, r in zip(ev["timesteps"], ev["results"])]
    (out / "training_curve.json").write_text(json.dumps(
        dict(steps=a.steps, seconds=time.time() - t0, validation_profit_by_step=hist, sigmas=a.sigmas,
             params=p.to_dict()), indent=1))
    print("done in %.0fs; validation profit by step:" % (time.time() - t0))
    for t, v in hist:
        print("  %7d  %10.0f" % (t, v), flush=True)


if __name__ == "__main__":
    main()
