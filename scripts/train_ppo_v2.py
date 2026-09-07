"""PPO on the v2 mine (hidden hardness, nonlinear recovery). One run per seed; all seeds are reported."""
import argparse, json, time
from pathlib import Path
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

ROOT = Path(__file__).resolve().parents[1]
import sys; sys.path.insert(0, str(ROOT / "src"))
from minerl import load_minelib_mine
from minerl.config import v2_params
from minerl.env import MineEnv, REWARD_SCALE


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--blocks", default=str(ROOT / "data/minelib/newman1/newman1.blocks"))
    ap.add_argument("--steps", type=int, default=300_000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    p = v2_params(); mine = load_minelib_mine(a.blocks, p)
    out = ROOT / f"results/v2/ppo_s{a.seed}"; out.mkdir(parents=True, exist_ok=True)
    sig = (0.1, 0.3, 0.5)
    train_env = DummyVecEnv([lambda: Monitor(MineEnv(mine, p, seeds=range(1000, 2000), sigmas=sig))])
    val_env = DummyVecEnv([lambda: Monitor(MineEnv(mine, p, seeds=range(2000, 2030), sigmas=sig))])
    model = PPO("MlpPolicy", train_env, learning_rate=3e-4, n_steps=2048, batch_size=256, gamma=0.995,
                gae_lambda=0.95, ent_coef=0.005, policy_kwargs=dict(net_arch=[128, 128]), seed=a.seed, verbose=0)
    cb = EvalCallback(val_env, best_model_save_path=str(out), log_path=str(out), eval_freq=20_000,
                      n_eval_episodes=30, deterministic=True, verbose=0)
    t0 = time.time()
    model.learn(a.steps, callback=cb)
    model.save(str(out / "final_model"))
    ev = np.load(out / "evaluations.npz")
    hist = [(int(t), float(np.mean(r) / REWARD_SCALE)) for t, r in zip(ev["timesteps"], ev["results"])]
    json.dump(dict(steps=a.steps, seed=a.seed, seconds=time.time() - t0, validation_profit_by_step=hist),
              open(out / "training_curve.json", "w"), indent=1)
    print(f"seed {a.seed} done in {time.time()-t0:.0f}s", flush=True)
    for t, v in hist:
        print(f"  {t:7d} {v:10.0f}", flush=True)


if __name__ == "__main__":
    main()
