"""Residual RL for mine optimization.

Uses Bayesian posterior (mean, std per segment) as state to learn residual
corrections to the conventional BayesianDrillRule policy.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Normal, Categorical
from dataclasses import dataclass
from typing import Optional, Tuple, List

from .sim import MineSim
from .config import MineParams
from .bayes import compute_posterior_all
from .rules import BayesianDrillRule


@dataclass
class ResidualRLConfig:
    """Configuration for Residual RL."""
    # Network architecture
    hidden_dim: int = 256
    num_layers: int = 3

    # Training
    lr: float = 3e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    entropy_coef: float = 0.01
    value_coef: float = 0.5
    max_grad_norm: float = 0.5

    # Reward scaling (profit is in millions, scale down for stable training)
    reward_scale: float = 1e-6  # Scale rewards to ~1.0 range

    # Exploration noise (larger = more exploration, also affects entropy)
    dig_std: float = 0.3  # Std for dig fraction corrections (was 0.1)

    # PPO
    ppo_epochs: int = 10
    batch_size: int = 64
    num_envs: int = 8

    # State/Action
    max_segments_per_face: int = 10  # Max segments to include in state
    use_lstm: bool = False


class BayesianStateEncoder(nn.Module):
    """Encodes Bayesian posterior + sim state into a fixed-size embedding."""

    def __init__(self, config: ResidualRLConfig, K: int = 4, N: int = 10):
        super().__init__()
        self.K = K
        self.N = N
        self.config = config
        self.max_seg = min(config.max_segments_per_face, N)

        # Input dimensions:
        # - Per face: posterior mean (max_seg), posterior std (max_seg),
        #             is_ore (max_seg), est_grade (max_seg), seg_pos (1), dug (1)
        #             historical_bias (1), future_grades (3)  <- NEW
        # - Global: pile_T, pile_M, pile_H, t, price, capacity, last_recovery, last_util
        #             pile_grade_trajectory (3), drill_history (K)  <- NEW

        per_face_dim = self.max_seg * 4 + 2 + 1 + 3  # mean, std, is_ore, grade, seg, dug, bias, future
        global_dim = 8 + 3 + K  # trajectory, drill_history
        input_dim = K * per_face_dim + global_dim

        layers = []
        dim = input_dim
        for i in range(config.num_layers):
            layers.append(nn.Linear(dim, config.hidden_dim))
            if i < config.num_layers - 1:
                # No LayerNorm on last layer to allow near-zero output
                layers.append(nn.LayerNorm(config.hidden_dim))
            layers.append(nn.ReLU())
            dim = config.hidden_dim
        self.encoder = nn.Sequential(*layers)

        # Initialize last layer to produce near-zero outputs
        # Find the last Linear layer
        for module in reversed(self.encoder):
            if isinstance(module, nn.Linear):
                nn.init.zeros_(module.weight)
                nn.init.zeros_(module.bias)
                break

        if config.use_lstm:
            self.lstm = nn.LSTM(config.hidden_dim, config.hidden_dim, batch_first=True)

    def forward(self, sim: MineSim, posterior_mean: np.ndarray, posterior_std: np.ndarray) -> torch.Tensor:
        """Encode state from sim and Bayesian posterior."""
        device = next(self.parameters()).device
        K, N = self.K, self.N
        max_seg = self.max_seg

        # Per-face features
        face_features = []
        for f in range(K):
            s0 = sim.seg[f]
            segs = list(range(s0, min(s0 + max_seg, N)))

            # Pad to max_seg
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

            seg_pos = np.array([s0 / N])  # Normalized segment position
            dug = np.array([sim.dug[f] / sim.mine.tonn[f, s0] if s0 < N and sim.mine.tonn[f, s0] > 0 else 0.0])

            # NEW: Historical bias for this face (average revealed deviation from estimate)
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

            # NEW: Future segment grades (up to 3 segments ahead)
            future_grades = np.zeros(3)
            for i in range(3):
                s_future = s0 + max_seg + i
                if s_future < N:
                    future_grades[i] = sim.mine.est_grade[f, s_future]

            # Sanitize
            hist_bias = np.nan_to_num(hist_bias, nan=0.0, posinf=1.0, neginf=-1.0)
            future_grades = np.nan_to_num(future_grades, nan=0.0, posinf=2.0, neginf=0.0)

            face_feat = np.concatenate([means, stds, is_ores, grades, seg_pos, dug, hist_bias, future_grades])
            face_features.append(face_feat)

        face_features = np.stack(face_features)  # (K, per_face_dim)

        # Global features
        pile_grade = sim.pile_M / max(sim.pile_T, 1e-6)

        # NEW: Pile grade trajectory (last 3 shifts)
        # Use history if available
        pile_traj = np.zeros(3)
        if hasattr(sim, 'hist') and sim.hist:
            # Get last 3 pile grades from history
            hist_grades = []
            for h in reversed(sim.hist[-3:]):
                if h[0] > 0:  # Has pile tonnage
                    hist_grades.append(h[1])
            for i, g in enumerate(hist_grades[:3]):
                pile_traj[i] = g / 2.0  # Normalize

        # Sanitize pile_traj
        pile_traj = np.nan_to_num(pile_traj, nan=0.0, posinf=1.0, neginf=0.0)

        # NEW: Drill history per face
        drill_hist = np.zeros(K)
        for f in range(K):
            # Count how many times this face was drilled
            if hasattr(sim, 'drill_history'):
                drill_hist[f] = sim.drill_history[f]
            else:
                # Approximate from revealed segments that weren't dug
                revealed_undug = sum(1 for s in range(sim.seg[f]) if sim.revealed[f, s] and not sim.ore[f, s])
                drill_hist[f] = revealed_undug / 10.0  # Normalize

        # Sanitize drill_hist
        drill_hist = np.nan_to_num(drill_hist, nan=0.0, posinf=1.0, neginf=0.0)

        global_feat = np.array([
            sim.pile_T / sim.p.pile_cap,
            pile_grade / 2.0,  # Normalized grade
            sim.pile_H / max(sim.pile_T, 1e-6),
            sim.t / sim.p.T,
            sim.price[sim.t] if sim.t < len(sim.price) else sim.price[-1],
            sim.capacity() / sim.p.haul_cap,
            sim.last_recovery if hasattr(sim, 'last_recovery') else 0.8,
            sim.last_util if hasattr(sim, 'last_util') else 0.8,
            *pile_traj,  # 3 trajectory features
            *drill_hist,  # K drill history features
        ])

        # Concatenate
        state = np.concatenate([face_features.flatten(), global_feat])
        state = torch.tensor(state, dtype=torch.float32, device=device).unsqueeze(0)  # (1, dim)

        # Encode
        encoded = self.encoder(state)

        if self.config.use_lstm:
            # For sequence modeling (not used in single-step)
            encoded, _ = self.lstm(encoded.unsqueeze(1))
            encoded = encoded.squeeze(1)

        return encoded


class ResidualActor(nn.Module):
    """Actor network for residual corrections."""

    def __init__(self, config: ResidualRLConfig, K: int = 4, num_plant_levels: int = 6):
        super().__init__()
        self.K = K
        self.hidden_dim = config.hidden_dim
        self.num_plant_levels = num_plant_levels
        self.dig_std = config.dig_std

        # Separate residual weights for each action type (more expressive)
        # Initialize to larger values so RL starts with meaningful correction capacity
        # sigmoid(1.0) ≈ 0.73, sigmoid(2.0) ≈ 0.88
        self.residual_weight_dig = nn.Parameter(torch.tensor(1.5))  # Start with ~0.82 weight
        self.residual_weight_level = nn.Parameter(torch.tensor(1.5))
        self.residual_weight_drill = nn.Parameter(torch.tensor(1.5))

        # Uncertainty gate: small network that modulates residual weight based on posterior std
        # DISABLED for now - was preventing learning at low uncertainty
        # self.uncertainty_gate = nn.Sequential(
        #     nn.Linear(1, 16),
        #     nn.ReLU(),
        #     nn.Linear(16, 1),
        #     nn.Sigmoid()
        # )

        # Residual for dig fractions (K continuous actions in [0, 1])
        # We want initial output ~0.5 (no correction: scale=1.0)
        self.dig_head = nn.Sequential(
            nn.Linear(config.hidden_dim, config.hidden_dim),
            nn.ReLU(),
            nn.Linear(config.hidden_dim, K),
            nn.Sigmoid()  # Output in [0, 1] as multiplicative correction
        )
        # Initialize last layer to output ~0.5
        nn.init.zeros_(self.dig_head[-2].weight)
        nn.init.constant_(self.dig_head[-2].bias, 0.0)  # sigmoid(0) = 0.5

        # Residual for plant level: 3 options (decrease, keep, increase)
        self.level_head = nn.Sequential(
            nn.Linear(config.hidden_dim, config.hidden_dim),
            nn.ReLU(),
            nn.Linear(config.hidden_dim, 3)  # level offset: -1, 0, +1
        )
        # Initialize to prefer "keep" (index 1 = no change)
        nn.init.zeros_(self.level_head[-1].weight)
        nn.init.zeros_(self.level_head[-1].bias)
        # Set bias for "keep" to be higher
        with torch.no_grad():
            self.level_head[-1].bias[1] = 1.0

        # Residual for drilling: VOI threshold adjustment and drill-ahead adjustment
        # Output: [voi_threshold_adjustment, drill_ahead_adjustment]
        # voi_threshold_adjustment: additive adjustment to VOI threshold (can be negative)
        # drill_ahead_adjustment: in [-1, 1] mapped to [0, 2] additional segments
        self.drill_head = nn.Sequential(
            nn.Linear(config.hidden_dim, config.hidden_dim),
            nn.ReLU(),
            nn.Linear(config.hidden_dim, 2)
        )
        # Initialize to zero adjustments
        nn.init.zeros_(self.drill_head[-1].weight)
        nn.init.zeros_(self.drill_head[-1].bias)

    def forward(self, encoded: torch.Tensor, avg_posterior_std: float = 0.0) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (dig_correction, level_logits, drill_corrections).

        drill_corrections: [voi_thresh_adj, drill_ahead_adj] where:
        - voi_thresh_adj: scalar adjustment to VOI threshold (in $)
        - drill_ahead_adj: scalar in [-1, 1] for additional segments to look ahead

        avg_posterior_std: average posterior std across faces/segments (used for uncertainty gating)
        """
        dig_corr = self.dig_head(encoded)  # (1, K) in [0, 1]
        level_logits = self.level_head(encoded)  # (1, 3)
        drill_corr = self.drill_head(encoded)  # (1, 2)

        # Clamp to prevent NaN
        dig_corr = torch.clamp(dig_corr, 0.0, 1.0)
        level_logits = torch.clamp(level_logits, -10.0, 10.0)
        drill_corr = torch.clamp(drill_corr, -100.0, 100.0)

        # UNCERTAINTY GATE DISABLED - was preventing learning at low uncertainty (σ=0.5)
        # Use full weight for all uncertainty levels
        gate = 1.0

        # Separate weights for each action type
        weight_dig = torch.sigmoid(self.residual_weight_dig) * gate
        weight_level = torch.sigmoid(self.residual_weight_level) * gate
        weight_drill = torch.sigmoid(self.residual_weight_drill) * gate

        # For dig: interpolate between 0.5 (no correction) and network output
        dig_corr = 0.5 + (dig_corr - 0.5) * weight_dig
        # For level: interpolate logits towards uniform (no preference)
        level_logits = level_logits * weight_level
        # For drill: scale adjustments
        drill_corr = drill_corr * weight_drill

        return dig_corr, level_logits, drill_corr

    def get_log_probs(self, dig_corr: torch.Tensor, level_logits: torch.Tensor,
                      drill_corr: torch.Tensor,
                      dig_actions: np.ndarray, level_actions: np.ndarray,
                      drill_actions: np.ndarray,
                      dig_std: float = None) -> torch.Tensor:
        """Compute log probabilities for actions.

        drill_actions contains [voi_thresh_adj_action, drill_ahead_adj_action]
        """
        if dig_std is None:
            dig_std = self.dig_std

        batch_size = dig_corr.shape[0]

        # Dig: Gaussian around mean
        dig_mean = dig_corr
        dig_actions_t = torch.tensor(dig_actions, dtype=torch.float32, device=dig_corr.device)
        dig_log_prob = -0.5 * torch.sum(
            ((dig_actions_t - dig_mean) / dig_std) ** 2 +
            torch.log(torch.tensor(2 * np.pi * dig_std ** 2, device=dig_corr.device)),
            dim=-1
        )

        # Level: Categorical
        level_dist = Categorical(logits=level_logits)
        level_actions_t = torch.tensor(level_actions, dtype=torch.long, device=level_logits.device)
        level_log_prob = level_dist.log_prob(level_actions_t)

        # Drill: Gaussian for VOI threshold adjustment and drill-ahead adjustment
        drill_mean = drill_corr
        drill_actions_t = torch.tensor(drill_actions, dtype=torch.float32, device=drill_corr.device)
        drill_std = 0.5  # std for drill corrections
        drill_log_prob = -0.5 * torch.sum(
            ((drill_actions_t - drill_mean) / drill_std) ** 2 +
            torch.log(torch.tensor(2 * np.pi * drill_std ** 2, device=drill_corr.device)),
            dim=-1
        )

        return dig_log_prob + level_log_prob + drill_log_prob

    def get_entropy(self, dig_corr: torch.Tensor, level_logits: torch.Tensor,
                    drill_corr: torch.Tensor, dig_std: float = None) -> torch.Tensor:
        """Compute entropy for exploration bonus."""
        if dig_std is None:
            dig_std = self.dig_std

        # Dig entropy (Gaussian) - positive for dig_std > 0.24
        dig_entropy = 0.5 * dig_corr.shape[1] * (1 + np.log(2 * np.pi * dig_std ** 2))
        dig_entropy = torch.tensor(dig_entropy, device=dig_corr.device).expand(dig_corr.shape[0])

        # Level entropy
        level_dist = Categorical(logits=level_logits)
        level_entropy = level_dist.entropy()

        # Drill entropy (Gaussian)
        drill_std = 0.5
        drill_entropy = 0.5 * drill_corr.shape[1] * (1 + np.log(2 * np.pi * drill_std ** 2))
        drill_entropy = torch.tensor(drill_entropy, device=drill_corr.device).expand(drill_corr.shape[0])

        return dig_entropy + level_entropy + drill_entropy


class ResidualCritic(nn.Module):
    """Critic network for value estimation."""

    def __init__(self, config: ResidualRLConfig):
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


class ResidualRLAgent:
    """Residual RL Agent that learns corrections to BayesianDrillRule."""

    def __init__(
        self,
        base_rule: BayesianDrillRule,
        config: ResidualRLConfig = None,
        device: str = "cpu"
    ):
        self.base_rule = base_rule
        self.config = config or ResidualRLConfig()
        self.device = torch.device(device)

        K = base_rule.th.shape[0] if hasattr(base_rule, 'th') else 4
        from .config import MineParams
        p = MineParams()  # placeholder
        self.K = 4  # default

        # Get number of plant levels from base rule's sim params
        num_plant_levels = len(base_rule.th) if hasattr(base_rule, 'th') else 6
        # Actually get from sim params
        from .config import MineParams
        p = MineParams()
        num_plant_levels = len(p.phi_levels)

        self.encoder = BayesianStateEncoder(self.config, K=4, N=10).to(self.device)
        self.actor = ResidualActor(self.config, K=4, num_plant_levels=num_plant_levels).to(self.device)
        self.critic = ResidualCritic(self.config).to(self.device)

        self.optimizer = optim.Adam(
            list(self.encoder.parameters()) +
            list(self.actor.parameters()) +
            list(self.critic.parameters()),
            lr=self.config.lr
        )

        # Storage for PPO
        self.states = []           # Encoded states
        self.actions = []          # Dict with action info
        self.rewards = []          # Per-step rewards
        self.values = []           # Value estimates
        self.dones = []            # Done flags
        self.log_probs = []        # Old log probs
        self.dig_actions = []      # Actual dig actions taken
        self.level_actions = []    # Actual level actions taken
        self.drill_actions = []    # Actual drill actions taken
        self.dig_means = []        # Dig means for re-computing log probs
        self.level_logits_list = [] # Level logits
        self.drill_corrections_list = [] # Drill corrections [voi_adj, ahead_adj]
        self.avg_posterior_stds = []  # Avg posterior std for uncertainty gating
        self.dig_std = self.config.dig_std

    def set_K(self, K: int):
        """Update K (number of faces) and recreate networks if needed."""
        if K != self.K:
            self.K = K
            from .config import MineParams
            p = MineParams()
            num_plant_levels = len(p.phi_levels)
            self.encoder = BayesianStateEncoder(self.config, K=K, N=10).to(self.device)
            self.actor = ResidualActor(self.config, K=K, num_plant_levels=num_plant_levels).to(self.device)
            self.critic = ResidualCritic(self.config).to(self.device)
            self.optimizer = optim.Adam(
                list(self.encoder.parameters()) +
                list(self.actor.parameters()) +
                list(self.critic.parameters()),
                lr=self.config.lr
            )

    def get_base_action(self, sim: MineSim) -> Tuple[np.ndarray, int, Optional[int]]:
        """Get action from base BayesianDrillRule."""
        return self.base_rule.act(sim)

    def get_residual_action(
        self,
        sim: MineSim,
        posterior_mean: np.ndarray,
        posterior_std: np.ndarray,
        deterministic: bool = False
    ) -> Tuple[np.ndarray, int, Optional[int], dict]:
        """Get residual-corrected action.

        Returns:
            dig_correction: K values in [0, 1] for multiplicative correction
            level_offset: 0, 1, 2 mapping to -1, 0, +1 level change
            drill_correction: [voi_thresh_adj, drill_ahead_adj]
        """
        # Encode state
        encoded = self.encoder(sim, posterior_mean, posterior_std)

        # Compute average posterior std for uncertainty gating
        avg_std = float(np.mean(posterior_std[posterior_std > 0])) if np.any(posterior_std > 0) else 0.0

        # Get residual corrections
        dig_corr, level_logits, drill_corr = self.actor(encoded, avg_std)
        value = self.critic(encoded)

        if deterministic:
            # Use mean corrections
            dig_correction = dig_corr.detach().cpu().numpy().squeeze(0)
            level_offset = int(level_logits.argmax(dim=-1).item())  # 0, 1, 2 -> -1, 0, +1
            drill_correction = drill_corr.detach().cpu().numpy().squeeze(0)  # [voi_adj, ahead_adj]

            return dig_correction, level_offset, drill_correction, {
                "value": value.item(),
                "encoded": encoded.detach(),
                "dig_mean": dig_correction,
                "level_logits": level_logits.detach().cpu().numpy(),
                "drill_corrections": drill_correction,
                "dig_action": dig_correction,
                "level_action": level_offset,
                "drill_action": drill_correction,
                "avg_posterior_std": avg_std
            }

        # Sample stochastic corrections
        dig_mean = dig_corr.detach().cpu().numpy().squeeze(0)
        dig_correction = np.clip(dig_mean + np.random.randn(self.K) * self.dig_std, 0, 1)

        # Level: Categorical (3 options: -1, 0, +1)
        level_dist = Categorical(logits=level_logits)
        level_offset = int(level_dist.sample().item())  # 0, 1, 2

        # Drill: Gaussian corrections
        drill_mean = drill_corr.detach().cpu().numpy().squeeze(0)
        drill_std = 0.5
        drill_correction = drill_mean + np.random.randn(2) * drill_std

        # Compute log probs
        log_prob = 0.0
        dig_log_prob = -0.5 * np.sum(((dig_correction - dig_mean) / self.dig_std) ** 2 + np.log(2 * np.pi * self.dig_std ** 2))
        log_prob += dig_log_prob
        log_prob += level_dist.log_prob(torch.tensor(level_offset)).item()
        drill_log_prob = -0.5 * np.sum(((drill_correction - drill_mean) / drill_std) ** 2 + np.log(2 * np.pi * drill_std ** 2))
        log_prob += drill_log_prob

        return dig_correction, level_offset, drill_correction, {
            "value": value.item(),
            "log_prob": log_prob,
            "encoded": encoded.detach(),
            "dig_mean": dig_mean,
            "level_logits": level_logits.detach().cpu().numpy(),
            "drill_corrections": drill_mean,
            "dig_action": dig_correction,
            "level_action": level_offset,
            "drill_action": drill_correction,
            "avg_posterior_std": avg_std
        }

    def apply_residual(
        self,
        base_frac: np.ndarray,
        base_level: int,
        base_drill: Optional[int],
        dig_correction: np.ndarray,
        level_correction: int,
        drill_correction: np.ndarray  # [voi_thresh_adj, drill_ahead_adj]
    ) -> Tuple[np.ndarray, int, Optional[int], dict]:
        """Apply residual corrections to base action.

        Returns corrected action and the drilling parameter adjustments for the base rule.
        """
        # Dig fractions: multiplicative correction
        # dig_correction in [0, 1] -> scale in [0.3, 1.7] centered at 1.0 (wider range for more expressivity)
        scale = 0.3 + 1.4 * dig_correction  # [0.3, 1.7]
        corrected_frac = np.clip(base_frac * scale, 0, 1)

        # Level: residual adds/subtracts levels (level_correction in {0,1,2} -> {-1,0,1})
        from .config import MineParams
        p = MineParams()
        max_level = len(p.phi_levels) - 1
        corrected_level = np.clip(base_level + (level_correction - 1), 0, max_level)

        # Drill: return parameter adjustments instead of overriding decision
        # drill_correction = [voi_thresh_adj, drill_ahead_adj]
        voi_thresh_adj = float(drill_correction[0])  # Adjustment to VOI threshold ($)
        drill_ahead_adj = float(drill_correction[1])  # Adjustment to drill-ahead [-1, 1]

        # The base rule will use these adjustments when making drilling decision
        drill_params = {
            "voi_threshold_adj": voi_thresh_adj,
            "drill_ahead_adj": drill_ahead_adj
        }

        # For now, still return base_drill - the drilling decision will be made with adjusted params
        corrected_drill = base_drill

        return corrected_frac, corrected_level, corrected_drill, drill_params

    def store_transition(
        self,
        encoded: torch.Tensor,
        action_info: dict,
        reward: float,
        done: bool,
        avg_posterior_std: float = 0.0
    ):
        """Store transition for PPO update."""
        self.states.append(encoded.detach())
        self.actions.append(action_info)
        # Scale reward for stable training
        self.rewards.append(reward * self.config.reward_scale)
        self.dones.append(done)
        self.log_probs.append(action_info["log_prob"])
        self.dig_actions.append(action_info["dig_action"])
        self.level_actions.append(action_info["level_action"])
        self.drill_actions.append(action_info["drill_action"])
        self.dig_means.append(action_info["dig_mean"])
        self.level_logits_list.append(action_info["level_logits"])
        self.drill_corrections_list.append(action_info["drill_corrections"])
        self.avg_posterior_stds.append(avg_posterior_std)

    def compute_returns_and_advantages(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute GAE returns and advantages."""
        rewards = torch.tensor(self.rewards, dtype=torch.float32, device=self.device)
        dones = torch.tensor(self.dones, dtype=torch.float32, device=self.device)
        values = torch.tensor([a["value"] for a in self.actions], dtype=torch.float32, device=self.device)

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
        """PPO update with proper clipped surrogate objective."""
        if len(self.states) == 0:
            return {}

        states = torch.cat(self.states, dim=0)
        returns, advantages = self.compute_returns_and_advantages()

        # Normalize advantages
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        # Old log probs
        old_log_probs = torch.tensor(self.log_probs, dtype=torch.float32, device=self.device)

        # Actual actions taken
        dig_actions = np.array(self.dig_actions)
        level_actions = np.array(self.level_actions)
        drill_actions = np.array(self.drill_actions)
        dig_means = np.array(self.dig_means)
        level_logits_np = np.array(self.level_logits_list)
        drill_corrections_np = np.array(self.drill_corrections_list)
        avg_posterior_stds = np.array(self.avg_posterior_stds)

        # PPO epochs
        total_loss = 0
        policy_loss_total = 0
        value_loss_total = 0
        entropy_total = 0

        for _ in range(self.config.ppo_epochs):
            # Shuffle
            idx = torch.randperm(len(states))
            for start in range(0, len(states), self.config.batch_size):
                end = min(start + self.config.batch_size, len(states))
                batch_idx = idx[start:end]

                b_states = states[batch_idx]
                b_returns = returns[batch_idx]
                b_advantages = advantages[batch_idx]
                b_old_log_probs = old_log_probs[batch_idx]
                b_avg_stds = avg_posterior_stds[batch_idx.cpu().numpy()]

                # Forward pass - re-encode and get new action distributions
                # Since states are already encoded, we can use them directly with actor/critic
                # Need to pass avg_posterior_std for uncertainty gating
                b_dig_corr = []
                b_level_logits = []
                b_drill_corr = []
                b_values = []
                for i, (state, avg_std) in enumerate(zip(b_states, b_avg_stds)):
                    dig_corr, level_logits, drill_corr = self.actor(state.unsqueeze(0), avg_std)
                    value = self.critic(state.unsqueeze(0))
                    b_dig_corr.append(dig_corr)
                    b_level_logits.append(level_logits)
                    b_drill_corr.append(drill_corr)
                    b_values.append(value)

                dig_corr = torch.cat(b_dig_corr, dim=0)
                level_logits = torch.cat(b_level_logits, dim=0)
                drill_corr = torch.cat(b_drill_corr, dim=0)
                values = torch.cat(b_values, dim=0).squeeze(-1)

                # Recompute log probs for the actions we actually took
                b_dig_actions = dig_actions[batch_idx.cpu().numpy()]
                b_level_actions = level_actions[batch_idx.cpu().numpy()]
                b_drill_actions = drill_actions[batch_idx.cpu().numpy()]
                b_dig_means = dig_means[batch_idx.cpu().numpy()]
                b_level_logits = torch.tensor(level_logits_np[batch_idx.cpu().numpy()], device=self.device)
                b_drill_corrections = torch.tensor(drill_corrections_np[batch_idx.cpu().numpy()], device=self.device)

                # Properly compute new log probs using actual actions
                new_log_probs = self.actor.get_log_probs(
                    dig_corr, level_logits, drill_corr,
                    b_dig_actions,
                    b_level_actions,
                    b_drill_actions,
                    self.dig_std
                )

                # Ratio for clipped surrogate objective
                ratio = torch.exp(new_log_probs - b_old_log_probs)

                # Clipped surrogate objective
                surr1 = ratio * b_advantages
                surr2 = torch.clamp(ratio, 1 - self.config.clip_eps, 1 + self.config.clip_eps) * b_advantages
                policy_loss = -torch.min(surr1, surr2).mean()

                # Value loss
                value_loss = (values - b_returns).pow(2).mean()

                # Entropy bonus
                entropy = self.actor.get_entropy(dig_corr, level_logits, drill_corr, self.dig_std).mean()

                # Total loss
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
        self.dig_actions.clear()
        self.level_actions.clear()
        self.drill_actions.clear()
        self.dig_means.clear()
        self.level_logits_list.clear()
        self.drill_corrections_list.clear()
        self.avg_posterior_stds.clear()
        self.values.clear()
        self.dones.clear()
        self.log_probs.clear()
        self.dig_actions.clear()
        self.level_actions.clear()
        self.drill_actions.clear()
        self.dig_means.clear()
        self.level_logits_list.clear()
        self.drill_corrections_list.clear()

        return {
            "loss": total_loss / self.config.ppo_epochs,
            "policy_loss": policy_loss_total / self.config.ppo_epochs,
            "value_loss": value_loss_total / self.config.ppo_epochs,
            "entropy": entropy_total / self.config.ppo_epochs
        }

    def save(self, path: str):
        """Save model."""
        torch.save({
            "encoder": self.encoder.state_dict(),
            "actor": self.actor.state_dict(),
            "critic": self.critic.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "config": self.config,
            "K": self.K
        }, path)

    def load(self, path: str):
        """Load model."""
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        self.encoder.load_state_dict(checkpoint["encoder"])
        self.actor.load_state_dict(checkpoint["actor"])
        self.critic.load_state_dict(checkpoint["critic"])
        self.optimizer.load_state_dict(checkpoint["optimizer"])
        self.K = checkpoint["K"]


def _make_drill_decision(sim: MineSim, rule: 'BayesianDrillRule', voi_threshold_adj: float, drill_ahead_adj: float) -> Optional[int]:
    """Make drilling decision with adjusted parameters."""
    from .voi import select_drill_voi
    from .milp_enhanced import select_drill_chance_constrained

    p = sim.p
    if not (p.drill and sim.t < p.T - 3):
        return None

    # Apply adjustments to rule's parameters
    voi_threshold = max(rule.voi_threshold + voi_threshold_adj, p.drill_cost)

    # Safely get drill_ahead from rule parameters
    base_drill_ahead = rule.th[10] if len(rule.th) > 10 and not np.isnan(rule.th[10]) else 0.0
    drill_ahead = base_drill_ahead + drill_ahead_adj
    ahead = 1 + int(round(2 * drill_ahead))  # 1 to 3 segments ahead
    ahead = max(1, min(3, ahead))

    best_f, best_voi = None, max(voi_threshold, p.drill_cost)

    if rule.voi_mode == "chance_constrained":
        select_drill = select_drill_chance_constrained
    else:
        select_drill = select_drill_voi

    # We need to temporarily modify the rule's parameters for the drilling decision
    # Save original values
    orig_voi_thresh = rule.voi_threshold
    orig_drill_ahead = rule.th[10] if len(rule.th) > 10 else 0.0

    try:
        rule.voi_threshold = voi_threshold
        if len(rule.th) > 10:
            rule.th[10] = drill_ahead
        best_f = select_drill(sim, rule)
    finally:
        rule.voi_threshold = orig_voi_thresh
        if len(rule.th) > 10:
            rule.th[10] = orig_drill_ahead

    return best_f


def run_residual_episode(
    agent: ResidualRLAgent,
    sim: MineSim,
    deterministic: bool = False
) -> Tuple[float, dict]:
    """Run one episode with residual RL agent, collecting per-step rewards."""
    from .bayes import compute_posterior_all

    sim.reset()
    done = False
    total_reward = 0
    step_info = {"steps": 0, "drill_count": 0}
    prev_profit = 0

    while not done:
        # Get Bayesian posterior
        posterior_mean, posterior_std = compute_posterior_all(sim)

        # Get base action (digging only)
        base_frac, base_level, _ = agent.get_base_action(sim)

        # Get residual action
        dig_corr, level_corr, drill_corr, action_info = agent.get_residual_action(
            sim, posterior_mean, posterior_std, deterministic
        )

        # Apply residual to digging
        frac, level, _, drill_params = agent.apply_residual(
            base_frac, base_level, None,
            dig_corr, level_corr, drill_corr
        )

        # Make drilling decision with adjusted parameters
        if sim.p.drill and sim.t < sim.p.T - 3:
            drill = _make_drill_decision(sim, agent.base_rule,
                                         drill_params["voi_threshold_adj"],
                                         drill_params["drill_ahead_adj"])
        else:
            drill = None

        # Step
        _, done = sim.step(frac, level, drill)

        # Per-step reward = profit delta
        step_reward = sim.profit - prev_profit
        prev_profit = sim.profit

        # Store for PPO
        if not deterministic:
            agent.store_transition(
                action_info["encoded"],
                action_info,
                step_reward,
                done,
                action_info.get("avg_posterior_std", 0.0)
            )

        step_info["steps"] += 1
        if drill is not None:
            step_info["drill_count"] += 1

    total_reward = sim.profit
    return total_reward, step_info