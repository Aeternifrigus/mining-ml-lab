"""Model-Residual RL for mine optimization.

Instead of correcting the policy output, this learns corrections to the
Bayesian posterior and MILP parameters BEFORE the planner runs:

1. Bias Correction Head: Predicts E[true_grade - posterior_mean | face, segment, history]
   per segment (seam-level dilution bias)

2. Stockpile Trajectory Head: Predicts future pile grade trajectory (layering lag)

3. Adaptive Buffer Head: Predicts per-face chance constraint epsilon (smarter safety buffers)

The conventional MILP/planner then uses these corrected beliefs/parameters.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Normal, Categorical
from dataclasses import dataclass
from typing import Optional, Tuple, List, Dict

from .sim import MineSim
from .config import MineParams
from .bayes import compute_posterior_all
from .rules import BayesianDrillRule
from .milp_enhanced import solve_plan_enhanced


@dataclass
class ModelResidualConfig:
    """Configuration for Model-Residual RL."""
    # Network architecture
    hidden_dim: int = 512
    num_layers: int = 4

    # Training
    lr: float = 3e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    entropy_coef: float = 0.02
    value_coef: float = 0.5
    max_grad_norm: float = 0.5

    # Reward scaling
    reward_scale: float = 1e-6

    # PPO
    ppo_epochs: int = 10
    batch_size: int = 64
    num_envs: int = 8

    # State/Action
    max_segments_per_face: int = 10
    use_lstm: bool = False

    # Output constraints
    max_bias_correction: float = 0.3  # Max log-grade bias correction (30% grade change)
    max_buffer_adjustment: float = 0.5  # Max adjustment to chance constraint epsilon
    max_pile_adjustment: float = 0.2  # Max adjustment to pile grade prediction


class ModelResidualStateEncoder(nn.Module):
    """Encodes Bayesian posterior + sim state into a fixed-size embedding."""

    def __init__(self, config: ModelResidualConfig, K: int = 4, N: int = 10):
        super().__init__()
        self.K = K
        self.N = N
        self.config = config
        self.max_seg = min(config.max_segments_per_face, N)

        # Per face: posterior mean, posterior std, is_ore, est_grade, seg_pos, dug,
        #            historical_bias, future_grades (3)
        per_face_dim = self.max_seg * 4 + 2 + 1 + 3

        # Global: pile_T, pile_M, pile_H, t, price, capacity, last_recovery, last_util
        #         pile_grade_trajectory (3), drill_history (K)
        global_dim = 8 + 3 + K
        input_dim = K * per_face_dim + global_dim

        layers = []
        dim = input_dim
        for i in range(config.num_layers):
            layers.append(nn.Linear(dim, config.hidden_dim))
            if i < config.num_layers - 1:
                layers.append(nn.LayerNorm(config.hidden_dim))
            layers.append(nn.ReLU())
            dim = config.hidden_dim
        self.encoder = nn.Sequential(*layers)

        # Initialize last layer to near-zero
        for module in reversed(self.encoder):
            if isinstance(module, nn.Linear):
                nn.init.zeros_(module.weight)
                nn.init.zeros_(module.bias)
                break

    def forward(self, sim: MineSim, posterior_mean: np.ndarray, posterior_std: np.ndarray) -> torch.Tensor:
        device = next(self.parameters()).device
        K, N = self.K, self.N
        max_seg = self.max_seg

        face_features = []
        for f in range(K):
            s0 = sim.seg[f]
            segs = list(range(s0, min(s0 + max_seg, N)))

            n_segs = len(segs)
            means = np.zeros(max_seg)
            stds = np.zeros(max_seg)
            is_ores = np.zeros(max_seg)
            grades = np.zeros(max_seg)

            for i, s in enumerate(segs):
                means[i] = posterior_mean[f, s]
                stds[i] = posterior_std[f, s]
                is_ores[i] = float(sim.ore[f, s])
                grades[i] = sim.mine.est_grade[f, s]

            seg_pos = np.array([s0 / N])
            dug = np.array([sim.dug[f] / sim.mine.tonn[f, s0] if s0 < N and sim.mine.tonn[f, s0] > 0 else 0.0])

            # Historical bias for this face
            rev_log = sim.rev_log[f]
            if rev_log:
                bias_vals = []
                for s, true_g in rev_log.items():
                    est = sim.mine.est_grade[f, s]
                    if est > 0.1:
                        bias_vals.append(np.log(true_g / est))
                bias = float(np.mean(bias_vals)) if bias_vals else 0.0
            else:
                bias = 0.0
            hist_bias = np.array([bias])

            # Future segment grades (up to 3 segments ahead)
            future_grades = np.zeros(3)
            for i in range(3):
                s_future = s0 + max_seg + i
                if s_future < N:
                    future_grades[i] = sim.mine.est_grade[f, s_future]

            hist_bias = np.nan_to_num(hist_bias, nan=0.0, posinf=1.0, neginf=-1.0)
            future_grades = np.nan_to_num(future_grades, nan=0.0, posinf=2.0, neginf=0.0)

            face_feat = np.concatenate([means, stds, is_ores, grades, seg_pos, dug, hist_bias, future_grades])
            face_features.append(face_feat)

        face_features = np.stack(face_features)

        # Global features
        pile_grade = sim.pile_M / max(sim.pile_T, 1e-6)

        pile_traj = np.zeros(3)
        if hasattr(sim, 'hist') and sim.hist:
            hist_grades = []
            for h in reversed(sim.hist[-3:]):
                if h[0] > 0:
                    hist_grades.append(h[1])
            for i, g in enumerate(hist_grades[:3]):
                pile_traj[i] = g / 2.0
        pile_traj = np.nan_to_num(pile_traj, nan=0.0, posinf=1.0, neginf=0.0)

        drill_hist = np.zeros(K)
        for f in range(K):
            if hasattr(sim, 'drill_history'):
                drill_hist[f] = sim.drill_history[f]
            else:
                revealed_undug = sum(1 for s in range(sim.seg[f]) if sim.revealed[f, s] and not sim.ore[f, s])
                drill_hist[f] = revealed_undug / 10.0
        drill_hist = np.nan_to_num(drill_hist, nan=0.0, posinf=1.0, neginf=0.0)

        global_feat = np.array([
            sim.pile_T / sim.p.pile_cap,
            pile_grade / 2.0,
            sim.pile_H / max(sim.pile_T, 1e-6),
            sim.t / sim.p.T,
            sim.price[sim.t] if sim.t < len(sim.price) else sim.price[-1],
            sim.capacity() / sim.p.haul_cap,
            sim.last_recovery if hasattr(sim, 'last_recovery') else 0.8,
            sim.last_util if hasattr(sim, 'last_util') else 0.8,
            *pile_traj,
            *drill_hist,
        ])

        state = np.concatenate([face_features.flatten(), global_feat])
        state = torch.tensor(state, dtype=torch.float32, device=device).unsqueeze(0)
        encoded = self.encoder(state)
        return encoded


class ModelResidualActor(nn.Module):
    """Actor network for model corrections (not policy corrections)."""

    def __init__(self, config: ModelResidualConfig, K: int = 4, N: int = 10):
        super().__init__()
        self.K = K
        self.N = N
        self.config = config
        self.hidden_dim = config.hidden_dim
        self.max_seg = min(config.max_segments_per_face, N)

        # Head 1: Bias correction per segment per face
        # Output: (K, max_seg) log-grade corrections in [-max_bias, +max_bias]
        self.bias_head = nn.Sequential(
            nn.Linear(config.hidden_dim, config.hidden_dim),
            nn.ReLU(),
            nn.Linear(config.hidden_dim, K * self.max_seg),
            nn.Tanh()  # Output in [-1, 1], scale by max_bias_correction
        )
        nn.init.zeros_(self.bias_head[-2].weight)
        nn.init.zeros_(self.bias_head[-2].bias)

        # Head 2: Stockpile grade trajectory prediction
        # Output: 3 future pile grades (normalized)
        self.pile_head = nn.Sequential(
            nn.Linear(config.hidden_dim, config.hidden_dim),
            nn.ReLU(),
            nn.Linear(config.hidden_dim, 3),
            nn.Tanh()  # Scale by max_pile_adjustment
        )
        nn.init.zeros_(self.pile_head[-2].weight)
        nn.init.zeros_(self.pile_head[-2].bias)

        # Head 3: Adaptive chance constraint buffer per face
        # Output: K values in [-max_buffer, +max_buffer] for epsilon adjustment
        self.buffer_head = nn.Sequential(
            nn.Linear(config.hidden_dim, config.hidden_dim),
            nn.ReLU(),
            nn.Linear(config.hidden_dim, K),
            nn.Tanh()  # Scale by max_buffer_adjustment
        )
        nn.init.zeros_(self.buffer_head[-2].weight)
        nn.init.zeros_(self.buffer_head[-2].bias)

        # Learnable weights for each correction type
        # Start with small weights so initial behavior is close to base
        self.bias_weight = nn.Parameter(torch.tensor(0.0))  # sigmoid(0) = 0.5
        self.pile_weight = nn.Parameter(torch.tensor(0.0))
        self.buffer_weight = nn.Parameter(torch.tensor(0.0))

    def forward(self, encoded: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Return model corrections."""
        # Bias corrections: (1, K * max_seg) -> (1, K, max_seg)
        bias_raw = self.bias_head(encoded).view(1, self.K, self.max_seg)
        bias_corr = bias_raw * self.config.max_bias_correction * torch.sigmoid(self.bias_weight)

        # Pile trajectory corrections: (1, 3)
        pile_raw = self.pile_head(encoded)
        pile_corr = pile_raw * self.config.max_pile_adjustment * torch.sigmoid(self.pile_weight)

        # Buffer corrections: (1, K)
        buffer_raw = self.buffer_head(encoded)
        buffer_corr = buffer_raw * self.config.max_buffer_adjustment * torch.sigmoid(self.buffer_weight)

        return {
            "bias_correction": bias_corr,      # (1, K, max_seg)
            "pile_correction": pile_corr,      # (1, 3)
            "buffer_correction": buffer_corr,  # (1, K)
            "bias_raw": bias_raw,
            "pile_raw": pile_raw,
            "buffer_raw": buffer_raw
        }

    def get_log_probs(self, corrections: Dict, actions: Dict, std: float = 0.1) -> torch.Tensor:
        """Compute log probs for continuous corrections."""
        # All corrections are continuous - use Gaussian
        bias_log_prob = -0.5 * torch.sum(
            ((actions["bias_action"] - corrections["bias_correction"]) / std) ** 2 +
            torch.log(torch.tensor(2 * np.pi * std ** 2, device=corrections["bias_correction"].device)),
            dim=-1
        ).squeeze()

        pile_log_prob = -0.5 * torch.sum(
            ((actions["pile_action"] - corrections["pile_correction"]) / std) ** 2 +
            torch.log(torch.tensor(2 * np.pi * std ** 2, device=corrections["pile_correction"].device)),
            dim=-1
        ).squeeze()

        buffer_log_prob = -0.5 * torch.sum(
            ((actions["buffer_action"] - corrections["buffer_correction"]) / std) ** 2 +
            torch.log(torch.tensor(2 * np.pi * std ** 2, device=corrections["buffer_correction"].device)),
            dim=-1
        ).squeeze()

        return bias_log_prob + pile_log_prob + buffer_log_prob

    def get_entropy(self, corrections: Dict, std: float = 0.1) -> torch.Tensor:
        """Entropy for continuous actions."""
        n_bias = corrections["bias_correction"].numel()
        n_pile = corrections["pile_correction"].numel()
        n_buffer = corrections["buffer_correction"].numel()
        total_dim = n_bias + n_pile + n_buffer
        entropy = 0.5 * total_dim * (1 + np.log(2 * np.pi * std ** 2))
        return torch.tensor(entropy, device=corrections["bias_correction"].device)


class ModelResidualCritic(nn.Module):
    """Critic network for value estimation."""

    def __init__(self, config: ModelResidualConfig):
        super().__init__()
        self.critic = nn.Sequential(
            nn.Linear(config.hidden_dim, config.hidden_dim),
            nn.ReLU(),
            nn.Linear(config.hidden_dim, config.hidden_dim),
            nn.ReLU(),
            nn.Linear(config.hidden_dim, 1)
        )

    def forward(self, encoded: torch.Tensor) -> torch.Tensor:
        return self.critic(encoded)


class ModelResidualRLAgent:
    """Model-Residual RL Agent that learns corrections to Bayesian posterior and MILP params."""

    def __init__(
        self,
        base_rule: BayesianDrillRule,
        config: ModelResidualConfig = None,
        device: str = "cpu"
    ):
        self.base_rule = base_rule
        self.config = config or ModelResidualConfig()
        self.device = torch.device(device)
        self.K = 4
        self.N = 10

        self.encoder = ModelResidualStateEncoder(self.config, K=4, N=10).to(self.device)
        self.actor = ModelResidualActor(self.config, K=4, N=10).to(self.device)
        self.critic = ModelResidualCritic(self.config).to(self.device)

        self.optimizer = optim.Adam(
            list(self.encoder.parameters()) +
            list(self.actor.parameters()) +
            list(self.critic.parameters()),
            lr=self.config.lr
        )

        # Storage for PPO
        self.states = []
        self.actions = []
        self.rewards = []
        self.dones = []
        self.log_probs = []
        self.values = []

        # For re-computing log probs
        self.bias_corrections_list = []
        self.pile_corrections_list = []
        self.buffer_corrections_list = []
        self.bias_actions = []
        self.pile_actions = []
        self.buffer_actions = []

        self.correction_std = 0.3  # Std for exploration (0.3 gives positive entropy)

    def get_model_corrections(
        self,
        sim: MineSim,
        posterior_mean: np.ndarray,
        posterior_std: np.ndarray,
        deterministic: bool = False
    ) -> Tuple[Dict, Dict]:
        """Get model corrections from the actor.

        Returns:
            corrections: Dict with bias_correction, pile_correction, buffer_correction (scaled)
            raw_outputs: Dict with raw network outputs (for log prob computation)
            info: Dict with value, encoded state, etc.
        """
        encoded = self.encoder(sim, posterior_mean, posterior_std)
        raw_outputs = self.actor(encoded)
        value = self.critic(encoded)

        # Apply learned weights to get final corrections
        corrections = {}
        corrections["bias_correction"] = raw_outputs["bias_raw"] * self.config.max_bias_correction * torch.sigmoid(self.actor.bias_weight)
        corrections["pile_correction"] = raw_outputs["pile_raw"] * self.config.max_pile_adjustment * torch.sigmoid(self.actor.pile_weight)
        corrections["buffer_correction"] = raw_outputs["buffer_raw"] * self.config.max_buffer_adjustment * torch.sigmoid(self.actor.buffer_weight)

        if deterministic:
            bias_action = corrections["bias_correction"].detach().cpu().numpy().squeeze(0)
            pile_action = corrections["pile_correction"].detach().cpu().numpy().squeeze(0)
            buffer_action = corrections["buffer_correction"].detach().cpu().numpy().squeeze(0)
        else:
            # Add exploration noise
            bias_action = corrections["bias_correction"].detach().cpu().numpy().squeeze(0) + \
                          np.random.randn(*corrections["bias_correction"].shape[1:]) * self.correction_std
            pile_action = corrections["pile_correction"].detach().cpu().numpy().squeeze(0) + \
                          np.random.randn(*corrections["pile_correction"].shape[1:]) * self.correction_std
            buffer_action = corrections["buffer_correction"].detach().cpu().numpy().squeeze(0) + \
                           np.random.randn(*corrections["buffer_correction"].shape[1:]) * self.correction_std

        # Compute log prob
        log_prob = 0.0
        log_prob += -0.5 * np.sum(((bias_action - corrections["bias_correction"].detach().cpu().numpy().squeeze(0)) / self.correction_std) ** 2 + np.log(2 * np.pi * self.correction_std ** 2))
        log_prob += -0.5 * np.sum(((pile_action - corrections["pile_correction"].detach().cpu().numpy().squeeze(0)) / self.correction_std) ** 2 + np.log(2 * np.pi * self.correction_std ** 2))
        log_prob += -0.5 * np.sum(((buffer_action - corrections["buffer_correction"].detach().cpu().numpy().squeeze(0)) / self.correction_std) ** 2 + np.log(2 * np.pi * self.correction_std ** 2))

        info = {
            "value": value.item(),
            "log_prob": log_prob,
            "encoded": encoded.detach(),
            "bias_mean": corrections["bias_correction"].detach().cpu().numpy().squeeze(0),
            "pile_mean": corrections["pile_correction"].detach().cpu().numpy().squeeze(0),
            "buffer_mean": corrections["buffer_correction"].detach().cpu().numpy().squeeze(0),
            "bias_action": bias_action,
            "pile_action": pile_action,
            "buffer_action": buffer_action,
        }

        return corrections, info

    def apply_corrections_to_beliefs(
        self,
        posterior_mean: np.ndarray,
        posterior_std: np.ndarray,
        bias_correction: np.ndarray,  # (K, max_seg)
        sim: MineSim
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Apply bias corrections to posterior mean.

        The bias correction is in log-grade space.
        """
        corrected_mean = posterior_mean.copy()
        max_seg = self.max_seg if hasattr(self, 'max_seg') else min(self.config.max_segments_per_face, self.N)

        for f in range(self.K):
            s0 = sim.seg[f]
            for i in range(max_seg):
                s = s0 + i
                if s < self.N:
                    # bias_correction is additive in log-space
                    log_correction = bias_correction[f, i]
                    corrected_mean[f, s] = posterior_mean[f, s] * np.exp(log_correction)

        return corrected_mean, posterior_std

    def apply_corrections_to_milp(
        self,
        sim: MineSim,
        pile_correction: np.ndarray,  # (3,)
        buffer_correction: np.ndarray,  # (K,)
        base_plan: dict
    ) -> dict:
        """Apply pile trajectory and buffer corrections to MILP parameters.

        This modifies the MILP specification before solving.
        """
        # For pile trajectory: we adjust the expected future pile grades
        # For buffer: we adjust the chance constraint epsilon per face

        # The MILP will be re-solved with corrected parameters
        # This is a placeholder - actual integration would modify the MILP spec
        return base_plan

    def store_transition(
        self,
        encoded: torch.Tensor,
        info: dict,
        reward: float,
        done: bool
    ):
        """Store transition for PPO update."""
        self.states.append(encoded.detach())
        self.actions.append(info)
        self.rewards.append(reward * self.config.reward_scale)
        self.dones.append(done)
        self.log_probs.append(info["log_prob"])
        self.values.append(info["value"])

        self.bias_corrections_list.append(info["bias_mean"])
        self.pile_corrections_list.append(info["pile_mean"])
        self.buffer_corrections_list.append(info["buffer_mean"])
        self.bias_actions.append(info["bias_action"])
        self.pile_actions.append(info["pile_action"])
        self.buffer_actions.append(info["buffer_action"])

    def compute_returns_and_advantages(self) -> Tuple[torch.Tensor, torch.Tensor]:
        rewards = torch.tensor(self.rewards, dtype=torch.float32, device=self.device)
        dones = torch.tensor(self.dones, dtype=torch.float32, device=self.device)
        values = torch.tensor(self.values, dtype=torch.float32, device=self.device)

        returns = torch.zeros_like(rewards)
        advantages = torch.zeros_like(rewards)

        gae = 0
        for t in reversed(range(len(rewards))):
            if t == len(rewards) - 1:
                next_value = 0
            else:
                next_value = values[t + 1]

            delta = rewards[t] + self.config.gamma * next_value * (1 - dones[t]) - values[t]
            gae = delta + self.config.gamma * self.config.gae_lambda * (1 - dones[t]) * gae
            advantages[t] = gae
            returns[t] = advantages[t] + values[t]

        return returns, advantages

    def update(self) -> dict:
        if len(self.states) == 0:
            return {}

        states = torch.cat(self.states, dim=0)
        returns, advantages = self.compute_returns_and_advantages()
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        old_log_probs = torch.tensor(self.log_probs, dtype=torch.float32, device=self.device)

        bias_corrections_np = np.array(self.bias_corrections_list)
        pile_corrections_np = np.array(self.pile_corrections_list)
        buffer_corrections_np = np.array(self.buffer_corrections_list)
        bias_actions_np = np.array(self.bias_actions)
        pile_actions_np = np.array(self.pile_actions)
        buffer_actions_np = np.array(self.buffer_actions)

        total_loss = 0
        policy_loss_total = 0
        value_loss_total = 0
        entropy_total = 0

        for _ in range(self.config.ppo_epochs):
            idx = torch.randperm(len(states))
            for start in range(0, len(states), self.config.batch_size):
                end = min(start + self.config.batch_size, len(states))
                batch_idx = idx[start:end]

                b_states = states[batch_idx]
                b_returns = returns[batch_idx]
                b_advantages = advantages[batch_idx]
                b_old_log_probs = old_log_probs[batch_idx]

                # Forward pass
                b_bias_corr = []
                b_pile_corr = []
                b_buffer_corr = []
                b_values = []
                for state in b_states:
                    raw = self.actor(state.unsqueeze(0))
                    value = self.critic(state.unsqueeze(0))
                    b_bias_corr.append(raw["bias_raw"] * self.config.max_bias_correction * torch.sigmoid(self.actor.bias_weight))
                    b_pile_corr.append(raw["pile_raw"] * self.config.max_pile_adjustment * torch.sigmoid(self.actor.pile_weight))
                    b_buffer_corr.append(raw["buffer_raw"] * self.config.max_buffer_adjustment * torch.sigmoid(self.actor.buffer_weight))
                    b_values.append(value)

                bias_corr = torch.cat(b_bias_corr, dim=0)
                pile_corr = torch.cat(b_pile_corr, dim=0)
                buffer_corr = torch.cat(b_buffer_corr, dim=0)
                values = torch.cat(b_values, dim=0).squeeze(-1)

                # Recompute log probs
                b_bias_actions = bias_actions_np[batch_idx.cpu().numpy()]
                b_pile_actions = pile_actions_np[batch_idx.cpu().numpy()]
                b_buffer_actions = buffer_actions_np[batch_idx.cpu().numpy()]

                new_log_probs = self._compute_log_probs_batch(
                    bias_corr, pile_corr, buffer_corr,
                    b_bias_actions, b_pile_actions, b_buffer_actions
                )

                ratio = torch.exp(new_log_probs - b_old_log_probs)
                surr1 = ratio * b_advantages
                surr2 = torch.clamp(ratio, 1 - self.config.clip_eps, 1 + self.config.clip_eps) * b_advantages
                policy_loss = -torch.min(surr1, surr2).mean()

                value_loss = (values - b_returns).pow(2).mean()

                entropy = self._compute_entropy_batch(bias_corr, pile_corr, buffer_corr).mean()

                loss = policy_loss + self.config.value_coef * value_loss - self.config.entropy_coef * entropy

                self.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    list(self.encoder.parameters()) +
                    list(self.actor.parameters()) +
                    list(self.critic.parameters()),
                    self.config.max_grad_norm
                )
                self.optimizer.step()

                total_loss += loss.item()
                policy_loss_total += policy_loss.item()
                value_loss_total += value_loss.item()
                entropy_total += entropy.item()

        # Clear storage
        self.states.clear()
        self.actions.clear()
        self.rewards.clear()
        self.dones.clear()
        self.log_probs.clear()
        self.values.clear()
        self.bias_corrections_list.clear()
        self.pile_corrections_list.clear()
        self.buffer_corrections_list.clear()
        self.bias_actions.clear()
        self.pile_actions.clear()
        self.buffer_actions.clear()

        return {
            "loss": total_loss / self.config.ppo_epochs,
            "policy_loss": policy_loss_total / self.config.ppo_epochs,
            "value_loss": value_loss_total / self.config.ppo_epochs,
            "entropy": entropy_total / self.config.ppo_epochs
        }

    def _compute_log_probs_batch(self, bias_corr, pile_corr, buffer_corr,
                                  bias_actions, pile_actions, buffer_actions) -> torch.Tensor:
        std = self.correction_std
        device = bias_corr.device

        # Bias: (B, K, max_seg)
        bias_diff = (torch.tensor(bias_actions, device=device) - bias_corr) / std
        bias_log_prob = -0.5 * torch.sum(
            bias_diff ** 2 + torch.log(torch.tensor(2 * np.pi * std ** 2, device=device)),
            dim=(1, 2)
        )

        # Pile: (B, 3)
        pile_diff = (torch.tensor(pile_actions, device=device) - pile_corr) / std
        pile_log_prob = -0.5 * torch.sum(
            pile_diff ** 2 + torch.log(torch.tensor(2 * np.pi * std ** 2, device=device)),
            dim=1
        )

        # Buffer: (B, K)
        buffer_diff = (torch.tensor(buffer_actions, device=device) - buffer_corr) / std
        buffer_log_prob = -0.5 * torch.sum(
            buffer_diff ** 2 + torch.log(torch.tensor(2 * np.pi * std ** 2, device=device)),
            dim=1
        )

        return bias_log_prob + pile_log_prob + buffer_log_prob

    def _compute_entropy_batch(self, bias_corr, pile_corr, buffer_corr) -> torch.Tensor:
        std = self.correction_std
        device = bias_corr.device

        n_bias = bias_corr.shape[1] * bias_corr.shape[2]
        n_pile = pile_corr.shape[1]
        n_buffer = buffer_corr.shape[1]
        total_dim = n_bias + n_pile + n_buffer

        entropy = 0.5 * total_dim * (1 + np.log(2 * np.pi * std ** 2))
        return torch.tensor(entropy, device=device).expand(bias_corr.shape[0])

    def save(self, path: str):
        torch.save({
            "encoder": self.encoder.state_dict(),
            "actor": self.actor.state_dict(),
            "critic": self.critic.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "config": self.config,
            "K": self.K
        }, path)

    def load(self, path: str):
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        self.encoder.load_state_dict(checkpoint["encoder"])
        self.actor.load_state_dict(checkpoint["actor"])
        self.critic.load_state_dict(checkpoint["critic"])
        self.optimizer.load_state_dict(checkpoint["optimizer"])
        self.K = checkpoint["K"]


def run_model_residual_episode(
    agent: ModelResidualRLAgent,
    sim: MineSim,
    deterministic: bool = False
) -> Tuple[float, dict]:
    """Run one episode with model-residual RL agent.

    The agent provides corrections to the Bayesian posterior and MILP parameters.
    The base rule/planner then uses these corrected beliefs.
    """
    from .bayes import compute_posterior_all
    from .rules import BayesianDrillRule

    sim.reset()
    done = False
    total_reward = 0
    step_info = {"steps": 0, "drill_count": 0}
    prev_profit = 0

    while not done:
        # Get Bayesian posterior
        posterior_mean, posterior_std = compute_posterior_all(sim)

        # Get model corrections from RL agent
        corrections, action_info = agent.get_model_corrections(
            sim, posterior_mean, posterior_std, deterministic
        )

        # Apply bias corrections to posterior mean
        corrected_mean, corrected_std = agent.apply_corrections_to_beliefs(
            posterior_mean, posterior_std,
            action_info["bias_action"],  # Use the actual action (with noise if not deterministic)
            sim
        )

        # Pass corrections to base rule
        if hasattr(agent.base_rule, 'set_corrections'):
            agent.base_rule.set_corrections(
                bias_correction=action_info["bias_action"],
                buffer_correction=action_info["buffer_action"],
                pile_correction=action_info["pile_action"]
            )

        # Get base action using CORRECTED beliefs
        base_frac, base_level, base_drill = agent.base_rule.act(sim)

        # For drilling, we could also use buffer corrections to adjust chance constraint
        # This would require modifying the base rule's VOI calculation

        # Step the simulation
        _, done = sim.step(base_frac, base_level, base_drill)

        # Per-step reward = profit delta
        step_reward = sim.profit - prev_profit
        prev_profit = sim.profit

        if not deterministic:
            agent.store_transition(
                action_info["encoded"],
                action_info,
                step_reward,
                done
            )

        step_info["steps"] += 1
        if base_drill is not None:
            step_info["drill_count"] += 1

    total_reward = sim.profit
    return total_reward, step_info