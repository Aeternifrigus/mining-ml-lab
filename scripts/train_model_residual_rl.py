"""Train Model-Residual RL agent that corrects Bayesian posterior and MILP parameters."""
import sys
import time
import json
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from minerl import load_minelib_mine, make_scenario, MineSim
from minerl.config import v4_params
from minerl.rules import BayesianDrillRule, theta_bayesian_from_unit
from minerl.rules_corrected import CorrectedBayesianDrillRule
from minerl.rl_model_residual import (
    ModelResidualRLAgent,
    ModelResidualConfig,
    run_model_residual_episode
)

OUT = ROOT / "results/v5b/rl_model_residual"
OUT.mkdir(parents=True, exist_ok=True)


def train_model_residual_rl(
    total_timesteps: int = 300000,
    num_envs: int = 8,
    eval_freq_episodes: int = 50,
    seed: int = 42
):
    """Train model-residual RL agent."""
    np.random.seed(seed)
    torch.manual_seed(seed)

    # Load params and mine
    p = v4_params()
    mine = load_minelib_mine(str(ROOT / "data/minelib/newman1/newman1.blocks"), p)

    # Load base BayesianDrillRule parameters
    theta = json.load(open(OUT.parent / "bayesian_drill_rule.json"))["theta"]
    base_rule = CorrectedBayesianDrillRule(theta, drilling=True, voi_mode="chance_constrained")

    # Config
    config = ModelResidualConfig(
        hidden_dim=512,
        num_layers=4,
        lr=3e-4,
        gamma=0.99,
        gae_lambda=0.95,
        clip_eps=0.2,
        entropy_coef=0.02,
        value_coef=0.5,
        max_grad_norm=0.5,
        ppo_epochs=10,
        batch_size=64,
        num_envs=num_envs,
        max_segments_per_face=10,
        use_lstm=False,
    )

    # Create agent
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    agent = ModelResidualRLAgent(base_rule, config, device)

    # Learning rate scheduler
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        agent.optimizer, T_max=total_timesteps // 60, eta_min=1e-5
    )

    # Training scenarios: alternating sigma 0.5/0.8
    train_seeds = list(range(10000, 10000 + 200))

    # Evaluation scenarios (validation seeds) - separate from test seeds 83000-83079
    eval_seeds = list(range(82000, 82040))

    step = 0
    episode = 0
    best_eval = -float('inf')

    print(f"Starting training for {total_timesteps} timesteps...")
    print(f"Base rule: CorrectedBayesianDrillRule with chance-constrained VOI")
    print(f"Training seeds: {len(train_seeds)} scenarios (alternating sigma)")
    print(f"Eval seeds: {len(eval_seeds)} validation scenarios")
    print(f"Evaluation every {eval_freq_episodes} episodes")

    while step < total_timesteps:
        # Sample training scenario
        seed_idx = np.random.randint(len(train_seeds))
        seed = train_seeds[seed_idx]
        sigma = 0.5 if seed_idx % 2 == 0 else 0.8

        sc = make_scenario(mine, p, seed, grade_sigma=sigma)
        sim = MineSim(mine, sc, p)

        # Run episode with model-residual RL
        episode_reward, ep_info = run_model_residual_episode(agent, sim, deterministic=False)

        # PPO update after each episode
        update_info = agent.update()
        if update_info:
            print(f"  PPO update: loss={update_info['loss']:.4f}, "
                  f"policy={update_info['policy_loss']:.4f}, "
                  f"value={update_info['value_loss']:.4f}, "
                  f"entropy={update_info['entropy']:.4f}")

        step += ep_info["steps"]
        episode += 1

        # Learning rate step
        scheduler.step()

        if episode % 10 == 0:
            print(f"Episode {episode}, Step {step}, Sigma={sigma:.1f}, "
                  f"Profit={episode_reward:,.0f}, Steps={ep_info['steps']}, "
                  f"Drills={ep_info['drill_count']}, LR={scheduler.get_last_lr()[0]:.2e}")

        # Evaluate periodically
        if episode >= eval_freq_episodes and episode % eval_freq_episodes == 0:
            eval_results = evaluate_agent(agent, p, mine, eval_seeds, num_eval=20)
            mean_profit = np.mean([r[0] for r in eval_results])
            print(f"\n=== EVALUATION at episode {episode} (step {step}) ===")
            print(f"Mean profit: {mean_profit:,.0f}")
            for sigma in [0.5, 0.8]:
                sigma_results = [r for r in eval_results if r[2] == sigma]
                if sigma_results:
                    print(f"  Sigma {sigma}: {np.mean([r[0] for r in sigma_results]):,.0f} "
                          f"(n={len(sigma_results)})")

            if mean_profit > best_eval:
                best_eval = mean_profit
                agent.save(str(OUT / "best_model.pt"))
                print(f"  New best! Saved model.")

    # Final evaluation
    print("\n=== FINAL EVALUATION ===")
    eval_results = evaluate_agent(agent, p, mine, eval_seeds, num_eval=40)
    for sigma in [0.5, 0.8]:
        sigma_results = [r for r in eval_results if r[2] == sigma]
        if sigma_results:
            profits = [r[0] for r in sigma_results]
            print(f"Sigma {sigma}: {np.mean(profits):,.0f} ± {np.std(profits):,.0f} (n={len(profits)})")

    agent.save(str(OUT / "final_model.pt"))
    print(f"\nTraining complete. Best eval: {best_eval:,.0f}")


def evaluate_agent(agent, p, mine, eval_seeds, num_eval=40):
    """Evaluate agent on validation seeds."""
    results = []
    for seed in eval_seeds[:num_eval]:
        sigma = 0.5 if (seed - 83000) % 2 == 0 else 0.8
        sc = make_scenario(mine, p, seed, grade_sigma=sigma)
        sim = MineSim(mine, sc, p)
        profit, info = run_model_residual_episode(agent, sim, deterministic=True)
        results.append((profit, info, sigma))
    return results


def quick_test():
    """Quick test with few episodes."""
    p = v4_params()
    mine = load_minelib_mine(str(ROOT / "data/minelib/newman1/newman1.blocks"), p)
    theta = json.load(open(OUT.parent / "bayesian_drill_rule.json"))["theta"]
    base_rule = CorrectedBayesianDrillRule(theta, drilling=True, voi_mode="chance_constrained")

    config = ModelResidualConfig()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    agent = ModelResidualRLAgent(base_rule, config, device)

    # Test on a few seeds
    for seed in [83000, 83001, 83002]:
        sigma = 0.5 if (seed - 83000) % 2 == 0 else 0.8
        sc = make_scenario(mine, p, seed, grade_sigma=sigma)
        sim = MineSim(mine, sc, p)
        profit, info = run_model_residual_episode(agent, sim, deterministic=True)
        print(f"Seed {seed} (sigma={sigma}): Profit={profit:,.0f}, Steps={info['steps']}, Drills={info['drill_count']}")

    print("Quick test passed!")


if __name__ == "__main__":
    # First do a quick test
    quick_test()

    # Then train
    train_model_residual_rl(total_timesteps=300000, num_envs=4, eval_freq_episodes=50)