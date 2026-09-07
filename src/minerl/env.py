"""Gymnasium environment around MineSim, plus the observation and action mapping shared with policies."""
import numpy as np
import gymnasium as gym
from gymnasium import spaces

from .config import MineParams
from .mine import Mine
from .scenario import make_scenario
from .sim import MineSim

REWARD_SCALE = 2e-5   # about 60k profit per shift becomes about 1


def observe(sim: MineSim) -> np.ndarray:
    """What an operator can see at the start of a shift: no hidden true grades."""
    p, m, sc, t = sim.p, sim.mine, sim.scen, sim.t
    g = sim.pile_M / sim.pile_T if sim.pile_T > 1.0 else 0.0
    span = p.band_hi - p.band_lo
    o = [t / p.T, sim.pile_T / p.pile_cap, g / p.band_hi,
         (g - p.band_lo) / span if sim.pile_T > 1.0 else 0.0,
         sc.price[t] - 1.0,
         10.0 * (sc.price[t] / sc.price[max(t - 1, 0)] - 1.0),
         sc.price[t] / float(np.mean(sc.price[max(0, t - 5):t + 1])) - 1.0,
         sc.avail[t], sc.rain_factor[t]]
    o += [sc.rain_fcst[t, min(t + k, p.T - 1)] for k in range(1, 7)]
    for f in range(p.K):
        s = sim.seg[f]
        done = s >= p.N
        for j in range(3):
            if s + j < p.N:
                o += [m.est_grade[f, s + j] / p.band_hi, float(m.is_ore[f, s + j])]
            else:
                o += [0.0, 0.0]
        rem = 0.0 if done else sim.remaining(f) / m.tonn[f, s]
        o += [rem, sim.bias(f), float(done)]
    if p.extra_obs:
        tot = max(sim.pile_T, 1.0)
        o += [sim.last_ratio, sim.last_rec] + [float(sim.pile_face[f] / tot) for f in range(p.K)]
    if p.drill:
        for f in range(p.K):
            s = sim.seg[f]
            for j in range(3):
                if s + j < p.N and sim.revealed[f, s + j]:
                    o += [1.0, float(sim.scen.true_grade[f, s + j] / p.band_hi)]
                else:
                    o += [0.0, 0.0]
            if sim.rev_log[f]:
                near = max(sim.rev_log[f])               # most recent (deepest) revealed segment
                o += [sim.rev_log[f][near], (near - s) / p.N]
            else:
                o += [0.0, 0.0]
    if p.history > 0:
        pad = p.history - len(sim.hist)
        o += [0.0] * (4 * pad)
        for ran, g, u, r in sim.hist:
            o += [ran, g / p.band_hi, u, r]
    return np.asarray(o, dtype=np.float32)


def decode_action(u, p: MineParams):
    """Box action in [-1, 1]^(K+1) -> (dig fractions, reclaim level index)."""
    u = np.clip(np.asarray(u, dtype=float), -1.0, 1.0)
    frac = (u[:p.K] + 1.0) / 2.0
    level = int(round((u[p.K] + 1.0) / 2.0 * (len(p.phi_levels) - 1)))
    if p.drill:
        d = float(u[p.K + 1])
        return frac, level, (None if d < 0 else int(min(p.K - 1, d * p.K)))
    return frac, level


class MineEnv(gym.Env):
    """One episode is one random future of one mine. Reward is shift profit (scaled)."""
    metadata = {"render_modes": []}

    def __init__(self, mine: Mine, p: MineParams = MineParams(), seeds=None, sigmas=(0.3,),
                 price_series=None, rain_series=None):
        super().__init__()
        self.mine, self.p = mine, p
        self.seeds = list(seeds) if seeds is not None else None
        self.sigmas = tuple(sigmas)
        self.price_series, self.rain_series = price_series, rain_series
        self.action_space = spaces.Box(-1.0, 1.0, shape=(p.K + 1 + (1 if p.drill else 0),), dtype=np.float32)
        n_obs = 9 + 6 + p.K * 9 + ((p.K + 2) if p.extra_obs else 0) + 4 * p.history + (8 * p.K if p.drill else 0)
        self.observation_space = spaces.Box(-10.0, 10.0, shape=(n_obs,), dtype=np.float32)
        self.sim = None
        self._counter = 0

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if self.seeds is not None:
            sc_seed = self.seeds[self._counter % len(self.seeds)]
        else:
            sc_seed = int(self.np_random.integers(0, 2**31 - 1))
        self._counter += 1
        sigma = self.sigmas[int(self.np_random.integers(len(self.sigmas)))]
        scen = make_scenario(self.mine, self.p, sc_seed, grade_sigma=sigma,
                             price_series=self.price_series, rain_series=self.rain_series)
        self.sim = MineSim(self.mine, scen, self.p)
        return observe(self.sim), {"scenario_seed": sc_seed, "sigma": sigma}

    def step(self, action):
        reward, done = self.sim.step(*decode_action(action, self.p))
        obs = observe(self.sim) if not done else np.zeros(self.observation_space.shape, np.float32)
        return obs, float(reward * REWARD_SCALE), done, False, {"profit": self.sim.profit}


class PPOPolicy:
    """Wraps a trained Stable-Baselines3 model so it acts on a MineSim like the other planners."""
    name = "ppo"

    def __init__(self, model):
        self.model = model

    def act(self, sim: MineSim):
        u, _ = self.model.predict(observe(sim), deterministic=True)
        return decode_action(u, sim.p)
