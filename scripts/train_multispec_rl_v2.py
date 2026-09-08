#!/usr/bin/env python3
"""
Improved RL training for multi-spec blending with:
- Curriculum learning (easy -> hard)
- Learning rate scheduling
- Entropy scheduling
- Reward normalization
- Multiple evaluation seeds
- Longer training
"""
import numpy as np
import torch
import torch.nn as nn
import json
import os
from dataclasses import dataclass
from typing import List, Dict, Any

import sys
sys.path.insert(0, 'src')

from minerl.multispec_config import multispec_params, multispec_rl_hero, MultiSpecParams
from minerl.multispec import make_multispec_mine_and_scenario, MultiSpecSim
from minerl.multispec_rules import StockpileOptimizingRule, run_episode
from minerl.rl_multispec import MultiSpecRLAgent, MultiSpecRLConfig, run_rl_episode


@dataclass
class TrainingConfig:
    # Curriculum stages
    curriculum_stages: List[Dict[str, Any]] = None

    # Training
    total_episodes: int = 1000
    eval_every: int = 50
    eval_seeds: int = 20

    # Optimization
    lr_start: float = 3e-4
    lr_end: float = 3e-5
    entropy_start: float = 0.05
    entropy_end: float = 0.005
    entropy_schedule: str = "linear"  # linear, exponential

    # PPO
    ppo_epochs: int = 4
    batch_size: int = 256
    minibatch_size: int = 64
    clip_eps: float = 0.2
    value_coef: float = 0.5
    max_grad_norm: float = 0.5
    gamma: float = 0.99
    gae_lambda: float = 0.95

    # Network
    hidden_dim: int = 256
    num_layers: int = 3
    residual_scale: float = 0.3

    # Reward normalization
    reward_norm: bool = True
    reward_ema_alpha: float = 0.01

    # Early stopping
    patience: int = 100
    min_improvement: float = 1e5

    # Checkpointing
    save_dir: str = "checkpoints/multispec_rl"
    save_best: bool = True
    save_last: bool = True


def make_curriculum_configs() -> List[Dict[str, Any]]:
    """Create curriculum stages from easy to hard."""
    return [
        # Stage 0: Very easy - low uncertainty, few stockpiles
        {
            "name": "easy",
            "episodes": 150,
            "params": {
                "grade_sigma": 0.08,
                "hardness_sigma": 0.15,
                "n_stockpiles": 6,
                "n_trucks": 8,
                "band_lo": 58.0,
                "band_hi": 65.0,
                "band_penalty": 15.0,
                "sio2_penalty": 1.5,
                "al2o3_penalty": 2.0,
                "p_penalty": 10.0,
                "plant_unknown": False,
                "fb_noise": 0.02,
            }
        },
        # Stage 1: Easy-medium
        {
            "name": "easy_medium",
            "episodes": 200,
            "params": {
                "grade_sigma": 0.10,
                "hardness_sigma": 0.2,
                "n_stockpiles": 8,
                "n_trucks": 10,
                "band_lo": 59.0,
                "band_hi": 64.0,
                "band_penalty": 20.0,
                "sio2_penalty": 2.0,
                "al2o3_penalty": 2.5,
                "p_penalty": 15.0,
                "plant_unknown": False,
                "fb_noise": 0.03,
            }
        },
        # Stage 2: Medium
        {
            "name": "medium",
            "episodes": 250,
            "params": {
                "grade_sigma": 0.12,
                "hardness_sigma": 0.25,
                "n_stockpiles": 10,
                "n_trucks": 12,
                "band_lo": 60.0,
                "band_hi": 63.5,
                "band_penalty": 25.0,
                "sio2_penalty": 2.5,
                "al2o3_penalty": 3.0,
                "p_penalty": 18.0,
                "plant_unknown": True,
                "fb_noise": 0.04,
            }
        },
        # Stage 3: Hard (target scenario)
        {
            "name": "hard",
            "episodes": 400,
            "params": {
                "grade_sigma": 0.15,
                "hardness_sigma": 0.3,
                "n_stockpiles": 12,
                "n_trucks": 14,
                "band_lo": 60.0,
                "band_hi": 63.5,
                "band_penalty": 25.0,
                "sio2_penalty": 3.0,
                "al2o3_penalty": 3.5,
                "p_penalty": 20.0,
                "plant_unknown": True,
                "fb_noise": 0.05,
                "price_sigma": 0.03,
                "regime_sigma": 0.15,
                "equip_degradation": 0.002,
                "drill_cost": 12000.0,
            }
        },
    ]


class RewardNormalizer:
    """Exponential moving average reward normalization."""
    def __init__(self, alpha: float = 0.01):
        self.alpha = alpha
        self.mean = 0.0
        self.var = 1.0
        self.count = 0

    def update(self, reward: float):
        self.count += 1
        if self.count == 1:
            self.mean = reward
            self.var = 1.0
        else:
            delta = reward - self.mean
            self.mean += self.alpha * delta
            self.var += self.alpha * (delta * delta - self.var)

    def normalize(self, reward: float) -> float:
        std = np.sqrt(max(self.var, 1e-8))
        return (reward - self.mean) / std

    def state_dict(self):
        return {"mean": self.mean, "var": self.var, "count": self.count}

    def load_state_dict(self, state):
        self.mean = state["mean"]
        self.var = state["var"]
        self.count = state["count"]


def create_params(base_params: dict, overrides: dict) -> MultiSpecParams:
    """Create params with overrides."""
    merged = base_params.copy()
    # Remove computed fields that shouldn't be passed to constructor
    merged.pop('spec_sigmas', None)
    merged.pop('spec_corr', None)  # This is a numpy array, handled in __post_init__
    # Ensure list fields are tuples
    if 'phi_levels' in merged:
        merged['phi_levels'] = tuple(merged['phi_levels'])
    if 'stockpile_caps' in merged:
        merged['stockpile_caps'] = tuple(merged['stockpile_caps'])
    if 'spec_corr' in overrides:
        merged['spec_corr'] = np.array(overrides['spec_corr'])
    merged.update(overrides)
    return MultiSpecParams(**merged)


def evaluate_agent(agent: MultiSpecRLAgent, eval_seeds: List[int], p: MultiSpecParams,
                   baseline_rule: StockpileOptimizingRule, deterministic: bool = True) -> Dict[str, float]:
    """Evaluate agent on multiple seeds."""
    rl_profits = []
    baseline_profits = []

    for seed in eval_seeds:
        mine, scen = make_multispec_mine_and_scenario(seed, p)

        # Baseline
        sim = MultiSpecSim(mine, scen, p)
        baseline = run_episode(baseline_rule, sim)
        baseline_profits.append(baseline)

        # RL
        sim = MultiSpecSim(mine, scen, p)
        rl_profit = run_rl_episode(agent, sim, deterministic=deterministic, train=False)
        rl_profits.append(rl_profit)

    rl_arr = np.array(rl_profits)
    baseline_arr = np.array(baseline_profits)
    diff = rl_arr - baseline_arr

    return {
        "mean_rl": float(np.mean(rl_arr)),
        "mean_baseline": float(np.mean(baseline_arr)),
        "mean_diff": float(np.mean(diff)),
        "std_diff": float(np.std(diff)),
        "min_diff": float(np.min(diff)),
        "max_diff": float(np.max(diff)),
        "win_rate": float(np.mean(diff > 0)),
    }


def train(resume: bool = False):
    # Configuration
    train_config = TrainingConfig()
    train_config.curriculum_stages = make_curriculum_configs()

    # Base params
    base_params = multispec_params().to_dict()

    # Create save directory
    os.makedirs(train_config.save_dir, exist_ok=True)

    # Check for resume
    checkpoint_path = os.path.join(train_config.save_dir, "training_state.pt")
    if resume and os.path.exists(checkpoint_path):
        print(f"Resuming from checkpoint: {checkpoint_path}")
        state = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
        global_episode = state["global_episode"]
        stage_idx = state["stage_idx"]
        stage_episode = state["stage_episode"]
        best_eval_diff = state["best_eval_diff"]
        no_improve_count = state["no_improve_count"]
        print(f"Resumed: episode={global_episode}, stage={stage_idx}, stage_ep={stage_episode}, best_diff={best_eval_diff:,.0f}")
    else:
        global_episode = 0
        best_eval_diff = -float('inf')
        no_improve_count = 0
        stage_idx = 0
        stage_episode = 0

    # Initialize agent with current stage params
    current_stage_params = create_params(base_params, train_config.curriculum_stages[stage_idx]["params"])
    rl_config = MultiSpecRLConfig(
        hidden_dim=train_config.hidden_dim,
        num_layers=train_config.num_layers,
        lr=train_config.lr_start,
        gamma=train_config.gamma,
        gae_lambda=train_config.gae_lambda,
        clip_eps=train_config.clip_eps,
        value_coef=train_config.value_coef,
        entropy_coef=train_config.entropy_start,
        max_grad_norm=train_config.max_grad_norm,
        ppo_epochs=train_config.ppo_epochs,
        batch_size=train_config.batch_size,
        minibatch_size=train_config.minibatch_size,
        residual_scale=train_config.residual_scale,
    )

    baseline_rule = StockpileOptimizingRule(current_stage_params)
    agent = MultiSpecRLAgent(current_stage_params, config=rl_config, baseline_rule=baseline_rule)

    # Load model weights if resuming
    if resume and os.path.exists(os.path.join(train_config.save_dir, "last.pt")):
        # Load with weights_only=False for config compatibility
        checkpoint = torch.load(os.path.join(train_config.save_dir, "last.pt"), map_location=agent.device, weights_only=False)
        agent.net.load_state_dict(checkpoint['net'])
        agent.optimizer.load_state_dict(checkpoint['optimizer'])
        print("Loaded model weights from last.pt")

    # Reward normalizer
    reward_norm = RewardNormalizer(train_config.reward_ema_alpha) if train_config.reward_norm else None
    if resume and state.get("reward_norm"):
        reward_norm.load_state_dict(state["reward_norm"])
        print("Loaded reward normalizer state")

    # Evaluation seeds (fixed for consistent comparison)
    eval_seeds = list(range(100, 100 + train_config.eval_seeds))

    # Learning rate scheduler
    def get_lr(episode: int) -> float:
        progress = min(episode / train_config.total_episodes, 1.0)
        return train_config.lr_start * (train_config.lr_end / train_config.lr_start) ** progress

    def get_entropy(episode: int) -> float:
        progress = min(episode / train_config.total_episodes, 1.0)
        if train_config.entropy_schedule == "linear":
            return train_config.entropy_start + (train_config.entropy_end - train_config.entropy_start) * progress
        else:
            return train_config.entropy_start * (train_config.entropy_end / train_config.entropy_start) ** progress

    stage_total = train_config.curriculum_stages[stage_idx]["episodes"]

    print(f"Starting training with {len(train_config.curriculum_stages)} curriculum stages")
    print(f"Total episodes: {train_config.total_episodes}")
    print(f"Eval every: {train_config.eval_every} episodes on {train_config.eval_seeds} seeds")
    print(f"Save dir: {train_config.save_dir}")
    print()

    # Training loop
    while global_episode < train_config.total_episodes:
        # Check curriculum stage transition
        if stage_episode >= stage_total and stage_idx < len(train_config.curriculum_stages) - 1:
            stage_idx += 1
            stage_episode = 0
            stage_total = train_config.curriculum_stages[stage_idx]["episodes"]
            stage_name = train_config.curriculum_stages[stage_idx]["name"]
            print(f"\n{'='*60}")
            print(f"CURRICULUM: Transitioning to stage {stage_idx}: {stage_name}")
            print(f"{'='*60}\n")

            # Update params and baseline rule
            new_params = create_params(base_params, train_config.curriculum_stages[stage_idx]["params"])
            agent.p = new_params
            agent.baseline_rule = StockpileOptimizingRule(new_params)
            agent.n_stockpiles = new_params.n_stockpiles
            agent.n_faces = new_params.K
            agent.action_dim = new_params.n_stockpiles - 1

            # Recalculate obs_dim for new params
            agent.obs_dim = (agent.n_stockpiles * (agent.n_specs + 3) +
                             agent.n_faces * agent.n_specs +
                             4)

            # Recreate network with new action dim and obs_dim
            agent.net = agent.net.__class__(agent.obs_dim, agent.action_dim, agent.config).to(agent.device)
            agent.optimizer = torch.optim.Adam(agent.net.parameters(), lr=agent.config.lr)

        # Current stage params
        stage = train_config.curriculum_stages[stage_idx]
        current_params = create_params(base_params, stage["params"])

        # Update learning rate and entropy
        lr = get_lr(global_episode)
        entropy = get_entropy(global_episode)
        for param_group in agent.optimizer.param_groups:
            param_group['lr'] = lr
        agent.config.entropy_coef = entropy

        # Training episode
        mine, scen = make_multispec_mine_and_scenario(global_episode, current_params)
        sim = MultiSpecSim(mine, scen, current_params)

        profit = run_rl_episode(agent, sim, deterministic=False, train=True)

        # Normalize reward if enabled
        if reward_norm is not None:
            reward_norm.update(profit)

        global_episode += 1
        stage_episode += 1

        # Logging
        if global_episode % 10 == 0:
            stage_name = train_config.curriculum_stages[stage_idx]["name"]
            print(f"Episode {global_episode:4d} | Stage: {stage_name:12s} | Profit: {profit:>14,.0f} | LR: {lr:.2e} | Entropy: {entropy:.4f}")

        # Evaluation
        if global_episode % train_config.eval_every == 0:
            print(f"\n--- Evaluation at episode {global_episode} ---")
            eval_results = evaluate_agent(agent, eval_seeds, current_params, agent.baseline_rule)

            print(f"  RL Mean:      {eval_results['mean_rl']:>14,.0f}")
            print(f"  Baseline Mean: {eval_results['mean_baseline']:>14,.0f}")
            print(f"  Mean Diff:    {eval_results['mean_diff']:>14,.0f}")
            print(f"  Std Diff:     {eval_results['std_diff']:>14,.0f}")
            print(f"  Win Rate:     {eval_results['win_rate']*100:>13.1f}%")
            print(f"  Min/Max Diff: {eval_results['min_diff']:>14,.0f} / {eval_results['max_diff']:>14,.0f}")

            # Save best
            if eval_results['mean_diff'] > best_eval_diff + train_config.min_improvement:
                best_eval_diff = eval_results['mean_diff']
                no_improve_count = 0
                if train_config.save_best:
                    best_path = os.path.join(train_config.save_dir, "best.pt")
                    agent.save(best_path)
                    print(f"  >>> New best! Saved to {best_path} (diff={best_eval_diff:,.0f})")
            else:
                no_improve_count += 1

            # Save last
            if train_config.save_last:
                last_path = os.path.join(train_config.save_dir, "last.pt")
                agent.save(last_path)

            # Save training state
            state = {
                "global_episode": global_episode,
                "stage_idx": stage_idx,
                "stage_episode": stage_episode,
                "best_eval_diff": best_eval_diff,
                "no_improve_count": no_improve_count,
                "reward_norm": reward_norm.state_dict() if reward_norm else None,
                "eval_results": eval_results,
            }
            torch.save(state, os.path.join(train_config.save_dir, "training_state.pt"))

            # Early stopping
            if no_improve_count >= train_config.patience:
                print(f"\nEarly stopping: no improvement for {train_config.patience} evaluations")
                break

            print()

    print(f"\nTraining complete! Best eval diff: {best_eval_diff:,.0f}")

    # Final evaluation on target (hard) scenario
    print("\n=== FINAL EVALUATION ON TARGET SCENARIO ===")
    target_params = create_params(base_params, train_config.curriculum_stages[-1]["params"])
    final_eval_seeds = list(range(200, 200 + 40))

    # Load best model
    best_path = os.path.join(train_config.save_dir, "best.pt")
    if os.path.exists(best_path):
        agent.load(best_path)

    # Evaluate on target
    agent.p = target_params
    agent.baseline_rule = StockpileOptimizingRule(target_params)
    agent.n_stockpiles = target_params.n_stockpiles
    agent.action_dim = target_params.n_stockpiles - 1
    agent.net = agent.net.__class__(agent.obs_dim, agent.action_dim, agent.config).to(agent.device)
    agent.load(best_path)  # Load weights into new network

    final_results = evaluate_agent(agent, final_eval_seeds, target_params, agent.baseline_rule)

    print(f"Target Scenario Results (40 seeds):")
    print(f"  RL Mean:      {final_results['mean_rl']:>14,.0f}")
    print(f"  Baseline Mean: {final_results['mean_baseline']:>14,.0f}")
    print(f"  Mean Diff:    {final_results['mean_diff']:>14,.0f}")
    print(f"  Std Diff:     {final_results['std_diff']:>14,.0f}")
    print(f"  Win Rate:     {final_results['win_rate']*100:>13.1f}%")

    # Bootstrap CI
    diffs = []
    for seed in final_eval_seeds:
        mine, scen = make_multispec_mine_and_scenario(seed, target_params)
        sim = MultiSpecSim(mine, scen, target_params)
        baseline = run_episode(agent.baseline_rule, sim)
        sim = MultiSpecSim(mine, scen, target_params)
        rl_profit = run_rl_episode(agent, sim, deterministic=True, train=False)
        diffs.append(rl_profit - baseline)

    diffs = np.array(diffs)
    n_boot = 10000
    boot_means = []
    for _ in range(n_boot):
        idx = np.random.choice(len(diffs), len(diffs), replace=True)
        boot_means.append(np.mean(diffs[idx]))
    ci_low, ci_high = np.percentile(boot_means, [2.5, 97.5])

    print(f"  95% CI: [{ci_low:,.0f}, {ci_high:,.0f}]")
    print(f"  Significant: {ci_low > 0}")

    # Save final results
    final_results["ci_low"] = float(ci_low)
    final_results["ci_high"] = float(ci_high)
    final_results["significant"] = bool(ci_low > 0)

    with open(os.path.join(train_config.save_dir, "final_results.json"), "w") as f:
        json.dump(final_results, f, indent=2)


if __name__ == "__main__":
    train()