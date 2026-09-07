import numpy as np
import pytest
from minerl import synthetic_mine, make_scenario, MineSim
from minerl.config import v2_params, MineParams
from minerl.env import MineEnv, observe
from minerl.planners import BlendAwareGreedy, run_episode

P2 = v2_params(T=20)


def make(seed=0):
    mine = synthetic_mine(seed, P2)
    return mine, MineSim(mine, make_scenario(mine, P2, seed), P2)


def test_v1_defaults_are_unchanged():
    assert MineParams().hardness_sigma == 0 and not MineParams().recovery_curve and not MineParams().extra_obs
    assert MineParams().planner_rev == MineParams().rev_per_gt


def test_recovery_curve_is_monotone_and_calibrated():
    p = v2_params()
    g = np.linspace(0.5, 2.5, 50)
    r = [p.recovery(x) for x in g]
    assert all(b >= a for a, b in zip(r, r[1:]))
    assert p.rev_per_gt * p.recovery(1.5) == pytest.approx(p.planner_rev, rel=0.01)


def test_hardness_is_hidden_mean_one_and_shared_in_faces():
    mine = synthetic_mine(1, P2)
    h = np.stack([make_scenario(mine, P2, s).true_hardness for s in range(400)])
    assert h.mean() == pytest.approx(1.0, abs=0.03)
    assert h.std() > 0.15
    mine2, sim = make(2)
    base = observe(sim).copy()
    sim.scen.true_hardness[:] *= 2.0     # changing the hidden truth must not change what the agent sees
    assert np.array_equal(base, observe(sim))


def test_conservation_and_limits_hold_with_hardness():
    mine, sim = make(3)
    run_episode(BlendAwareGreedy(), sim)
    assert sum(l["in_T"] for l in sim.log) == pytest.approx(sum(l["out_T"] for l in sim.log) + sim.pile_T, rel=1e-9)
    assert sim.pile_face.sum() == pytest.approx(sim.pile_T, rel=1e-6, abs=1e-3)
    assert all(l["out_T"] <= 1.25 * P2.plant_cap + 1e-6 for l in sim.log)


def test_harder_ore_lowers_plant_capacity():
    mine, sim = make(4)
    sim.scen.true_hardness[:] = 1.5
    sim.reset()
    ratios = []
    for _ in range(P2.T):
        sim.step(np.ones(P2.K), 5)
        if sim.log[-1]["out_T"] > 0:
            ratios.append(sim.last_ratio)
    assert ratios and max(ratios) == pytest.approx(1 / 1.5, rel=1e-6)


def test_env_observation_size_with_extra_features():
    env = MineEnv(synthetic_mine(0, P2), P2)
    o, _ = env.reset(seed=0)
    assert o.shape == env.observation_space.shape
