import numpy as np
import pytest
from minerl import synthetic_mine, make_scenario, MineSim
from minerl.config import v2_params, v3_params
from minerl.env import MineEnv, observe
from minerl.planners import BlendAwareGreedy, run_episode
from minerl.rules import AdaptiveRule, KNOBS_ADAPTIVE, theta_adaptive_from_unit

P3 = v3_params(T=20)


def make(seed=0):
    mine = synthetic_mine(seed, P3)
    return mine, MineSim(mine, make_scenario(mine, P3, seed), P3)


def test_v2_scenarios_are_unchanged_by_v3_code():
    mine = synthetic_mine(1, v2_params(T=20))
    a = make_scenario(mine, v2_params(T=20), 5)
    assert a.plant is None and a.fb_noise_draws is None


def test_plant_parameters_are_hidden_from_the_observation():
    mine, sim = make(2)
    base = observe(sim).copy()
    sim.scen.plant[:] = [1.5, 0.3, 1.4]
    assert np.array_equal(base, observe(sim))
    pol = BlendAwareGreedy()
    sim.reset()
    for _ in range(P3.T - 1):                      # stop before the final shift so observe() is valid
        sim.step(*pol.act(sim))
    o = observe(sim)
    assert 0 < len(sim.hist) <= P3.history and o.shape == MineEnv(mine, P3).observation_space.shape


def test_plant_parameters_change_revenue_but_feedback_is_noisy_and_close():
    mine, sim = make(3)
    sim.scen.plant[:] = [0.9, 0.2, 0.0]
    p_easy = run_episode(BlendAwareGreedy(), sim)
    sim.scen.plant[:] = [1.6, 0.2, 1.5]
    p_hard = run_episode(BlendAwareGreedy(), sim)
    assert p_easy > p_hard
    recs = [h[3] for h in sim.hist if h[0] > 0]
    assert recs and all(0.0 < r < 1.3 for r in recs)


def test_adaptive_rule_runs_and_respects_limits():
    mine, sim = make(4)
    rule = AdaptiveRule(theta_adaptive_from_unit([0.5] * len(KNOBS_ADAPTIVE)))
    run_episode(rule, sim)
    for l in sim.log:
        assert l["dug"].sum() <= l["cap"] + 1e-6 and l["pile_T"] <= P3.pile_cap + 1e-6
