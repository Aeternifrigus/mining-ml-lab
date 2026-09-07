"""The MILP and the simulator must agree: replaying a MILP plan in the simulator
has to reproduce the MILP objective. This is what makes 'percent of hindsight profit' meaningful."""
import pytest
from minerl import MineParams, synthetic_mine, make_scenario, MineSim
from minerl.planners import solve_hindsight, ReplayPolicy, run_episode, RichestFirst, BlendAwareGreedy

P = MineParams(T=12)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_replay_matches_milp_objective(seed):
    mine = synthetic_mine(seed, P)
    sim = MineSim(mine, make_scenario(mine, P, seed), P)
    plan = solve_hindsight(sim, time_limit=60, rel_gap=1e-4)
    assert run_episode(ReplayPolicy(plan), sim) == pytest.approx(plan.objective, rel=1e-4, abs=1.0)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_hindsight_bound_dominates_every_policy(seed):
    mine = synthetic_mine(seed, P)
    sim = MineSim(mine, make_scenario(mine, P, seed), P)
    plan = solve_hindsight(sim, time_limit=60, rel_gap=1e-4)
    for pol in (RichestFirst(), BlendAwareGreedy()):
        assert run_episode(pol, sim) <= plan.bound + 1.0
