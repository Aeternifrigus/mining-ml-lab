import numpy as np
import pytest
from minerl import MineParams, synthetic_mine, make_scenario, MineSim
from minerl.planners import RichestFirst, BlendAwareGreedy, run_episode

P = MineParams(T=20)


def make(seed=0, sigma=0.3):
    mine = synthetic_mine(seed, P)
    return mine, MineSim(mine, make_scenario(mine, P, seed, grade_sigma=sigma), P)


@pytest.mark.parametrize("policy", [RichestFirst(), BlendAwareGreedy()])
def test_tonnes_and_metal_are_conserved(policy):
    mine, sim = make(3)
    run_episode(policy, sim)
    ore_t = sum(l["in_T"] for l in sim.log)
    ore_m = sum(l["in_M"] for l in sim.log)
    fed_t = sum(l["out_T"] for l in sim.log)
    fed_m = sum(l["out_M"] for l in sim.log)
    assert ore_t == pytest.approx(fed_t + sim.pile_T, rel=1e-9)
    assert ore_m == pytest.approx(fed_m + sim.pile_M, rel=1e-9)


def test_limits_are_never_exceeded():
    mine, sim = make(5)
    rng = np.random.default_rng(0)
    sim.reset()
    for _ in range(P.T):
        sim.step(rng.random(P.K), int(rng.integers(len(P.phi_levels))))
    for l in sim.log:
        assert l["dug"].sum() <= l["cap"] + 1e-6
        assert l["dug"].max() <= P.face_cap + 1e-6
        assert l["out_T"] <= P.plant_cap + 1e-6
        assert l["pile_T"] <= P.pile_cap + 1e-6
        assert l["pile_T"] >= -1e-9 and l["pile_M"] >= -1e-9


def test_segments_are_dug_in_order_and_never_over_dug():
    mine, sim = make(7)
    sim.reset()
    dug_total = np.zeros((P.K, P.N))
    for _ in range(P.T):
        seg_before = sim.seg.copy()
        sim.step(np.ones(P.K), 0)
        for f in range(P.K):
            if seg_before[f] < P.N:
                dug_total[f, seg_before[f]] += sim.log[-1]["dug"][f]
    assert (dug_total <= mine.tonn + 1e-6).all()


def test_scenarios_are_reproducible_and_grade_is_unbiased():
    mine = synthetic_mine(1, P)
    a = make_scenario(mine, P, 42); b = make_scenario(mine, P, 42)
    assert np.array_equal(a.true_grade, b.true_grade) and np.array_equal(a.price, b.price)
    ratios = np.mean([make_scenario(mine, P, s, grade_sigma=0.4).true_grade / np.maximum(mine.est_grade, 1e-9)
                      for s in range(400)])
    assert ratios == pytest.approx(1.0, abs=0.05)


def test_observation_does_not_leak_true_grades():
    from minerl.env import observe
    mine, sim = make(2)
    base = observe(sim).copy()
    sim.scen.true_grade[:] = sim.scen.true_grade * 3.0   # change the hidden truth
    assert np.array_equal(base, observe(sim))
