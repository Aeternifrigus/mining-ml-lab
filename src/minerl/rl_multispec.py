"""Residual RL for multi-spec blending: learns to optimize per-stockpile phi (draw fractions)."""
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from dataclasses import dataclass
from typing import Optional, Tuple, Dict

from .multispec_config import MultiSpecParams, N_SPECS
from .multispec import MultiSpecSim
from .multispec_rules import StockpileOptimizingRule, MultiSpecRule


@dataclass
class MultiSpecRLConfig:
    """Configuration for multi-spec residual RL."""
    # Network
    hidden_dim: int = 128
    num_layers: int = 2
    
    # Training
    lr: float = 3e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    value_coef: float = 0.5
    entropy_coef: float = 0.01
    max_grad_norm: float = 0.5
    
    # PPO
    ppo_epochs: int = 4
    batch_size: int = 256
    minibatch_size: int = 64
    episodes_per_update: int = 1
    reward_scale: float = 1.0
    
    # Residual
    residual_scale: float = 1.0  # Scale of residual action
    start_at_baseline: bool = False
    initial_log_std: float = 0.0
    bounded_exploration: bool = False
    
    # Observation
    history_len: int = 8
    use_price_history: bool = True
    use_stockpile_layers: bool = True


class MultiSpecActorCritic(nn.Module):
    """Actor-Critic network for multi-spec phi optimization."""
    
    def __init__(self, obs_dim: int, action_dim: int, config: MultiSpecRLConfig):
        super().__init__()
        self.config = config
        self.action_dim = action_dim
        
        # Shared trunk
        layers = []
        in_dim = obs_dim
        for _ in range(config.num_layers):
            layers.append(nn.Linear(in_dim, config.hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.LayerNorm(config.hidden_dim))
            in_dim = config.hidden_dim
        self.trunk = nn.Sequential(*layers)
        
        # Actor head (residual phi adjustments)
        self.actor = nn.Sequential(
            nn.Linear(config.hidden_dim, config.hidden_dim),
            nn.ReLU(),
            nn.Linear(config.hidden_dim, action_dim),
            nn.Identity() if config.bounded_exploration else nn.Tanh()
        )
        
        # Critic head
        self.critic = nn.Sequential(
            nn.Linear(config.hidden_dim, config.hidden_dim),
            nn.ReLU(),
            nn.Linear(config.hidden_dim, 1)
        )
        
        # Log std for exploration
        self.log_std = nn.Parameter(torch.full((action_dim,), config.initial_log_std, dtype=torch.float32))
        if config.start_at_baseline:
            nn.init.zeros_(self.actor[2].weight)
            nn.init.zeros_(self.actor[2].bias)
    
    def forward(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        features = self.trunk(obs)
        action_mean = self.actor(features)
        if not self.config.bounded_exploration:
            action_mean = action_mean * self.config.residual_scale
        action_std = self.log_std.clamp(min=-6.0, max=2.0).exp()
        value = self.critic(features).squeeze(-1)
        return action_mean, action_std, value
    
    def act(self, obs: torch.Tensor, deterministic: bool = False) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        action_mean, action_std, value = self.forward(obs)
        if deterministic:
            action = action_mean
            log_prob = torch.zeros_like(action_mean)
        else:
            dist = torch.distributions.Normal(action_mean, action_std)
            action = dist.sample()
            log_prob = dist.log_prob(action).sum(-1)
        return action, log_prob, value


class MultiSpecRLAgent:
    """Residual RL agent for multi-spec phi optimization."""
    
    def __init__(self, p: MultiSpecParams, config: MultiSpecRLConfig = None,
                 baseline_rule: MultiSpecRule = None):
        self.p = p
        self.config = config or MultiSpecRLConfig()
        if self.config.episodes_per_update < 1 or self.config.reward_scale <= 0:
            raise ValueError("PPO episode count and reward scale must be positive")
        if self.config.residual_scale <= 0:
            raise ValueError("Residual scale must be positive")
        self.baseline_rule = baseline_rule or StockpileOptimizingRule(p)
        
        # Observation space: stockpile specs + tonnages + current face grades + price + time
        # For each stockpile: S specs + T + H + face_mix
        # For each face: S specs (current segment)
        # Plus: price, time, capacity
        self.n_stockpiles = p.n_stockpiles
        self.n_faces = p.K
        self.n_specs = N_SPECS
        
        # Calculate obs dim
        # Stockpile state: n_stockpiles * (S + 3) = specs + T + H + face_concentration
        # Face state: n_faces * S (current segment specs)
        # Global: price, time_remaining, capacity, avail
        self.obs_dim = (self.n_stockpiles * (self.n_specs + 3) + 
                        self.n_faces * self.n_specs + 
                        4)
        
        # Action: per-stockpile phi adjustment (residual)
        # Only for blending stockpiles (1 to n_stockpiles-1)
        self.action_dim = self.n_stockpiles - 1
        
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.net = MultiSpecActorCritic(self.obs_dim, self.action_dim, self.config).to(self.device)
        self.optimizer = optim.Adam(self.net.parameters(), lr=self.config.lr)
        
        # Storage for PPO
        self.storage = {
            'obs': [], 'actions': [], 'log_probs': [], 'values': [],
            'rewards': [], 'dones': []
        }
    
    def initialize_reclaim_offsets(self, offsets: np.ndarray) -> None:
        """Initialize the deterministic policy to fixed per-pile corrections."""
        if not self.config.start_at_baseline or not self.config.bounded_exploration:
            raise ValueError("Fixed offsets require bounded exploration and baseline initialization")
        offsets = np.asarray(offsets, dtype=np.float32)
        scale = self.config.residual_scale
        if offsets.shape != (self.action_dim,) or not np.all(np.abs(offsets) < scale):
            raise ValueError("Offsets are outside the actor's deterministic range")
        bias = np.arctanh(offsets / scale)
        with torch.no_grad():
            self.net.actor[2].bias.copy_(torch.as_tensor(bias, device=self.device))

    def _get_obs(self, sim: MultiSpecSim) -> np.ndarray:
        """Extract observation from simulator state."""
        p = self.p
        obs_parts = []
        
        # Stockpile state
        for sp in range(p.n_stockpiles):
            if sim.pile_T[sp] > 1.0:
                specs = sim.pile_specs[sp] / sim.pile_T[sp]
                # Normalize specs
                specs_norm = specs / np.array([65.0, 15.0, 10.0, 0.2, 0.1, 15.0])
            else:
                specs_norm = np.zeros(self.n_specs)
            
            T_norm = sim.pile_T[sp] / p.pile_cap
            H_norm = sim.pile_H[sp] / max(sim.pile_T[sp], 1.0)
            face_conc = sim.pile_face[sp] / max(sim.pile_T[sp], 1.0)
            face_conc_norm = face_conc / max(face_conc.sum(), 1.0)
            
            obs_parts.extend(specs_norm)
            obs_parts.extend([T_norm, H_norm, face_conc_norm.max()])
        
        # Current face specs
        for f in range(p.K):
            s = sim.seg[f]
            if s < p.N:
                specs = sim.scen.true_specs[f, s] if sim.revealed[f, s] else sim.mine.est_specs[f, s]
                specs_norm = specs / np.array([65.0, 15.0, 10.0, 0.2, 0.1, 15.0])
            else:
                specs_norm = np.zeros(self.n_specs)
            obs_parts.extend(specs_norm)
        
        # Global state
        t = min(sim.t, p.T - 1)
        price_norm = sim.scen.price[t] / 2.0  # Normalize around 1.0
        time_remain = (p.T - sim.t) / p.T
        cap_norm = sim.capacity(t) / p.haul_cap
        avail = sim.scen.avail[t]
        
        obs_parts.extend([price_norm, time_remain, cap_norm, avail])
        
        return np.array(obs_parts, dtype=np.float32)
    
    def act(self, sim: MultiSpecSim, deterministic: bool = False) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[int]]:
        """Act using baseline + residual."""
        # Get baseline action
        dig_frac, stockpile_assign, baseline_phi, drill = self.baseline_rule.act(sim)
        
        # Get baseline phi for blending stockpiles
        if np.isscalar(baseline_phi):
            baseline_phi_array = np.full(self.p.n_stockpiles, float(baseline_phi))
        else:
            baseline_phi_array = baseline_phi
        baseline_phi_blend = baseline_phi_array[1:]
        
        # Get RL residual
        obs = self._get_obs(sim)
        obs_tensor = torch.FloatTensor(obs).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            action_mean, action_std, value = self.net(obs_tensor)
            if deterministic:
                residual = action_mean.cpu().numpy().squeeze(0)
                log_prob = None
            else:
                dist = torch.distributions.Normal(action_mean, action_std)
                sampled = dist.sample()
                residual = sampled.squeeze(0).cpu().numpy()
                log_prob = dist.log_prob(sampled).sum(-1).item()
        
        # Apply residual to baseline phi
        correction = residual
        if self.config.bounded_exploration:
            correction = self.config.residual_scale * np.tanh(residual)
        final_phi_blend = np.clip(baseline_phi_blend + correction, 0.0, 1.0)
        
        # Reconstruct full phi array
        final_phi = np.zeros(self.p.n_stockpiles)
        final_phi[0] = 0.0  # Waste stockpile never drawn
        final_phi[1:] = final_phi_blend
        
        # Store for training (only during training, not evaluation)
        if not deterministic and getattr(self, '_training', False):
            self.storage['obs'].append(obs)
            self.storage['actions'].append(residual)
            self.storage['log_probs'].append(log_prob)
            self.storage['values'].append(value.item())
        
        return dig_frac, stockpile_assign, final_phi, drill
    
    def store_reward(self, reward: float, done: bool):
        """Store reward and done flag."""
        if self.storage['obs']:  # Only if we stored an action
            self.storage['rewards'].append(reward / self.config.reward_scale)
            self.storage['dones'].append(done)
    
    def compute_returns(self, next_value: float = 0.0) -> Tuple[np.ndarray, np.ndarray]:
        """Compute GAE returns and advantages."""
        rewards = np.array(self.storage['rewards'], dtype=np.float32)
        dones = np.array(self.storage['dones'], dtype=np.float32)
        values = np.array(self.storage['values'], dtype=np.float32)
        
        returns = np.zeros_like(rewards)
        advantages = np.zeros_like(rewards)
        
        gae = 0.0
        for t in reversed(range(len(rewards))):
            next_val = next_value if t == len(rewards) - 1 else values[t + 1]
            continuation = 1.0 - dones[t]
            delta = rewards[t] + self.config.gamma * next_val * continuation - values[t]
            gae = delta + self.config.gamma * self.config.gae_lambda * continuation * gae
            advantages[t] = gae
            returns[t] = advantages[t] + values[t]
        
        return returns, advantages
    
    def update(self, next_value: float = 0.0) -> Dict[str, float]:
        """PPO update."""
        if len(self.storage['obs']) == 0:
            return {}
        
        n = len(self.storage['obs'])
        if any(len(values) != n for values in self.storage.values()):
            raise RuntimeError("PPO rollout fields have different lengths")
        
        # Compute returns and advantages
        returns, advantages = self.compute_returns(next_value)
        
        # Convert to tensors
        obs = torch.FloatTensor(np.array(self.storage['obs'])).to(self.device)
        actions = torch.FloatTensor(np.array(self.storage['actions'])).to(self.device)
        old_log_probs = torch.FloatTensor(np.array(self.storage['log_probs'])).to(self.device)
        returns_t = torch.FloatTensor(returns).to(self.device)
        advantages_t = torch.FloatTensor(advantages).to(self.device)
        
        # Normalize advantages
        advantages_t = (advantages_t - advantages_t.mean()) / (advantages_t.std(unbiased=False) + 1e-8)
        
        # PPO epochs
        total_loss = 0.0
        policy_loss_total = 0.0
        value_loss_total = 0.0
        entropy_total = 0.0
        
        dataset_size = len(obs)
        n_updates = 0
        
        for _ in range(self.config.ppo_epochs):
            indices = torch.randperm(dataset_size, device=self.device)
            
            for start in range(0, dataset_size, self.config.minibatch_size):
                end = min(start + self.config.minibatch_size, dataset_size)
                mb_indices = indices[start:end]
                
                mb_obs = obs[mb_indices]
                mb_actions = actions[mb_indices]
                mb_returns = returns_t[mb_indices]
                mb_advantages = advantages_t[mb_indices]
                
                # Forward pass
                action_mean, action_std, values = self.net(mb_obs)
                
                # Compute log probs
                dist = torch.distributions.Normal(action_mean, action_std)
                new_log_probs = dist.log_prob(mb_actions).sum(-1)
                entropy = dist.entropy().sum(-1).mean()
                
                ratio = torch.exp(new_log_probs - old_log_probs[mb_indices])
                
                # PPO losses
                surr1 = ratio * mb_advantages
                surr2 = torch.clamp(ratio, 1 - self.config.clip_eps, 1 + self.config.clip_eps) * mb_advantages
                policy_loss = -torch.min(surr1, surr2).mean()
                
                value_loss = self.config.value_coef * ((values - mb_returns) ** 2).mean()
                
                loss = policy_loss + value_loss - self.config.entropy_coef * entropy
                
                # Optimize
                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), self.config.max_grad_norm)
                self.optimizer.step()
                
                total_loss += loss.item()
                policy_loss_total += policy_loss.item()
                value_loss_total += value_loss.item()
                entropy_total += entropy.item()
                n_updates += 1
        
        for values in self.storage.values():
            values.clear()
        
        return {
            'total_loss': total_loss / n_updates,
            'policy_loss': policy_loss_total / n_updates,
            'value_loss': value_loss_total / n_updates,
            'entropy': entropy_total / n_updates,
        }
    
    def save(self, path: str):
        """Save model."""
        torch.save({
            'net': self.net.state_dict(),
            'optimizer': self.optimizer.state_dict(),
            'config': self.config,
        }, path)
    
    def load(self, path: str):
        """Load model."""
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        self.net.load_state_dict(checkpoint['net'])
        self.optimizer.load_state_dict(checkpoint['optimizer'])


def run_rl_episode(agent: MultiSpecRLAgent, sim: MultiSpecSim, 
                   deterministic: bool = False, train: bool = True) -> float:
    """Run one episode with RL agent."""
    if train and deterministic:
        raise ValueError("PPO rollouts require stochastic actions")
    agent._training = train
    sim.reset()
    total_reward = 0.0
    
    while True:
        dig_frac, stockpile_assign, phi, drill = agent.act(sim, deterministic=deterministic)
        reward, terminal = sim.step(dig_frac, stockpile_assign, phi, drill)
        total_reward += reward
        
        if train:
            agent.store_reward(reward, terminal)
        if terminal:
            break
    
    agent._training = False
    if train and sum(agent.storage['dones']) >= agent.config.episodes_per_update:
        agent.update()
    
    return total_reward
