import pytest

from minerl.drift import DriftRule, DriftSim, drift_inputs
from minerl.drift_planner import planned_episode
from minerl.multispec_config import MultiSpecParams
from minerl.multispec_rules import run_episode


def test_planner_replays_a_continuation_that_dominates_adaptive():
    p = MultiSpecParams(T=12, K=3, N=4, n_stockpiles=3)
    inputs = drift_inputs(1000, p)
    adaptive = [0.35, 0.3, 0.1, 0.35]
    informed = [[0.35, 0.3, 0.1]] * 3
    expected = run_episode(DriftRule(p, "adaptive", adaptive), DriftSim(*inputs, p))
    result = planned_episode(DriftSim(*inputs, p), adaptive, informed, 4)
    assert result["adaptive"] == pytest.approx(expected)
    assert result["planner"] >= expected - 0.01
