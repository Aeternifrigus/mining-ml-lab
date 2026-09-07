"""mine-stockpile-rl: shift-level stockpile and blending control for an open-pit mine.

Compares a reinforcement learning agent against MILP planners built from the
published mining-optimization literature, inside one shared simulator.
"""
from .config import MineParams
from .mine import Mine, load_minelib_mine, synthetic_mine
from .scenario import Scenario, make_scenario
from .sim import MineSim
from .bayes import posterior_belief, compute_posterior_all, predict_grade_if_revealed
from .voi import select_drill_voi, voi_drill_candidate
from .rules import TunedRule, DrillRule, BayesianDrillRule, theta_from_unit, theta_drill_from_unit, theta_bayesian_from_unit

__all__ = ["MineParams", "Mine", "load_minelib_mine", "synthetic_mine",
           "Scenario", "make_scenario", "MineSim",
           "posterior_belief", "compute_posterior_all", "predict_grade_if_revealed",
           "select_drill_voi", "voi_drill_candidate",
           "TunedRule", "DrillRule", "BayesianDrillRule",
           "theta_from_unit", "theta_drill_from_unit", "theta_bayesian_from_unit"]
