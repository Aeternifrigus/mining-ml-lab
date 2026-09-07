import numpy as np
import pytest
from minerl import synthetic_mine, make_scenario, MineSim
from minerl.config import v4_params, MineParams
from minerl.env import MineEnv, observe
from minerl.planners import run_episode
from minerl.rules import DrillRule, KNOBS_DRILL, theta_drill_from_unit

P4 = v4_params(T=20)


def make(seed=0, p=P4):
    mine = synthetic_mine(seed, p)
    return mine, MineSim(mine, make_scenario(mine, p, seed, grade_sigma=0.5), p)


def test_defaults_unchanged_and_ar_correlation_along_face():
    assert not MineParams().drill and MineParams().grade_ar_rho == 0
    mine = synthetic_mine(1, P4)
    z = np.stack([np.log(make_scenario(mine, P4, s, grade_sigma=0.5).true_grade / np.maximum(mine.est_grade, 1e-9)) for s in range(500)])
    a, b = z[:, :, 3].ravel(), z[:, :, 4].ravel()
    near = np.corrcoef(a, b)[0, 1]
    far = np.corrcoef(z[:, :, 1].ravel(), z[:, :, 8].ravel())[0, 1]
    assert near > far + 0.15


def test_drilling_reveals_true_grade_charges_money_and_changes_routing():
    mine, sim = make(2)
    sim.reset()
    sim.scen.true_grade[0, 0] = 5.0                       # truth far above the cutoff
    mine.is_ore[0, 0] = False; sim.ore[0, 0] = False
    assert not sim.ore[0, 0]
    r, _ = sim.step(np.zeros(P4.K), 0, drill=0)
    assert sim.revealed[0, 0] and sim.ore[0, 0] and sim.drill_total == P4.drill_cost
    assert sim.log[-1]["drill"] == P4.drill_cost and r == pytest.approx(-P4.drill_cost)
    assert 0 in sim.rev_log[0]


def test_observation_never_shows_unrevealed_true_grades():
    mine, sim = make(3)
    sim.reset(); sim.step(np.zeros(P4.K), 0, drill=1)
    base = observe(sim).copy()
    hide = ~sim.revealed
    sim.scen.true_grade[hide] *= 3.0
    assert np.array_equal(base, observe(sim))
    assert observe(sim).shape == MineEnv(mine, P4).observation_space.shape


def test_info_oracle_world_reveals_everything_for_free():
    p = v4_params(T=20, drill=False, info_oracle=True)
    mine, sim = make(4, p)
    assert sim.revealed.all() and sim.drill_total == 0
    assert (sim.ore == (sim.scen.true_grade >= p.cutoff)).all()


def test_drill_rule_runs_drills_and_respects_limits():
    mine, sim = make(5)
    rule = DrillRule(theta_drill_from_unit([0.6] * len(KNOBS_DRILL)), drilling=True)
    run_episode(rule, sim)
    assert sim.drill_total > 0
    assert all(l["dug"].sum() <= l["cap"] + 1e-6 and l["pile_T"] <= P4.pile_cap + 1e-6 for l in sim.log)
    assert sum(l["in_T"] for l in sim.log) == pytest.approx(sum(l["out_T"] for l in sim.log) + sim.pile_T, rel=1e-9)


def test_no_drill_rule_never_drills_and_env_checker_passes():
    mine, sim = make(6)
    run_episode(DrillRule(theta_drill_from_unit([0.6] * len(KNOBS_DRILL)), drilling=False), sim)
    assert sim.drill_total == 0
    from stable_baselines3.common.env_checker import check_env
    check_env(MineEnv(mine, P4), warn=True)
