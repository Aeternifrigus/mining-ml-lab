"""MineRL: Reinforcement Learning for Mine Stockpile Optimization."""

# Core modules
from .config import MineParams, v2_params, v3_params, v4_params
from .mine import Mine, load_minelib_mine, synthetic_mine
from .scenario import Scenario, make_scenario
from .sim import MineSim
from .bayes import (
    _build_covariance as build_covariance,
    condition_on_observations, 
    posterior_belief,
    compute_posterior_all,
    predict_grade_if_revealed
)
from .voi import select_drill_voi, voi_drill_candidate
from .rules import DrillRule, BayesianDrillRule, theta_bayesian_from_unit
from .rules_corrected import CorrectedBayesianDrillRule
from .milp import solve_plan, solve_plan_with_exposed_value
from .milp_enhanced import RollingMILPEnhanced, solve_plan_enhanced, build_enhanced_spec
from .planners import RollingMILP, RollingMILPLong, run_episode

# Multi-spec modules (Phase 5 extension)
from .multispec_config import (
    MultiSpecParams, 
    multispec_params, 
    multispec_hard, 
    multispec_truck_shovel,
    SPEC_NAMES,
    N_SPECS
)
from .multispec import (
    MultiSpecMine,
    MultiSpecScenario,
    MultiSpecSim,
    make_multispec_mine,
    make_multispec_scenario
)
from .multispec_rules import (
    MultiSpecRule,
    SimpleBlendingRule,
    GreedyBlendingRule,
    LookaheadBlendingRule,
    AdaptiveBlendingRule,
    StockpileOptimizingRule,
    MILPBlendingRule,
    MultiSpecOptimizingRule,
    theta_from_unit,
    run_episode as run_multispec_episode
)
from .multispec_milp import (
    RollingMILPBlending,
    MILPPlan,
    MILPBlendingRule
)
from .multispec_oracle import (
    MultiSpecOracleRule
)

# RL modules
from .rl_residual import (
    ResidualRLAgent,
    ResidualRLConfig,
    run_residual_episode
)
from .rl_model_residual import (
    ModelResidualRLAgent,
    ModelResidualConfig,
    run_model_residual_episode
)

__all__ = [
    # Core
    "MineParams", "v2_params", "v3_params", "v4_params",
    "Mine", "load_minelib_mine", "synthetic_mine",
    "Scenario", "make_scenario",
    "MineSim",
    "build_covariance", "condition_on_observations", "posterior_belief",
    "compute_posterior_all", "predict_grade_if_revealed",
    "select_drill_voi", "voi_drill_candidate",
    "DrillRule", "BayesianDrillRule", "theta_bayesian_from_unit",
    "CorrectedBayesianDrillRule",
    "solve_plan", "solve_plan_with_exposed_value",
    "RollingMILPEnhanced", "solve_plan_enhanced", "build_enhanced_spec",
    "RollingMILP", "RollingMILPLong", "run_episode",
    # Multi-spec
    "MultiSpecParams", "multispec_params", "multispec_hard", "multispec_truck_shovel",
    "SPEC_NAMES", "N_SPECS",
    "MultiSpecMine", "MultiSpecScenario", "MultiSpecSim",
    "make_multispec_mine", "make_multispec_scenario",
    "MultiSpecRule", "SimpleBlendingRule", "GreedyBlendingRule", 
    "LookaheadBlendingRule", "AdaptiveBlendingRule", "StockpileOptimizingRule", "MILPBlendingRule", "MultiSpecOptimizingRule",
    "theta_from_unit", "run_multispec_episode",
    "RollingMILPBlending", "MILPPlan", "MILPBlendingRule",
    "MultiSpecOracleRule",
    # RL
    "ResidualRLAgent", "ResidualRLConfig", "run_residual_episode",
    "ModelResidualRLAgent", "ModelResidualConfig", "run_model_residual_episode",
]
