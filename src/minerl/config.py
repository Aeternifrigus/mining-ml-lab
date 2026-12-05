from dataclasses import dataclass, asdict


@dataclass(frozen=True)
class MineParams:
    """All constants of the simulated mine. Money is in model units, metal in grade-tonnes.

    Economics (rev_per_gt, proc_cost) were fitted from the MineLib Newman1 block values,
    so they are real-data-derived but metal-agnostic. A price index of 1.0 reproduces them.
    """
    # horizon and layout
    T: int = 60                    # shifts per episode (2 per day, so 30 days)
    K: int = 4                     # faces
    N: int = 10                    # segments per face that can be reached in the horizon

    # capacities (tonnes per shift unless stated)
    haul_cap: float = 20_000.0     # total haulage with a healthy fleet
    face_cap: float = 12_000.0     # one face (one shovel)
    plant_cap: float = 8_000.0     # plant throughput
    pile_cap: float = 40_000.0     # stockpile size (tonnes)
    phi_levels: tuple = (0.0, 0.05, 0.10, 0.15, 0.20, 0.25)  # share of the pile reclaimed per shift

    # economics
    rev_per_gt: float = 16.19      # revenue per grade-tonne processed, at price index 1
    proc_cost: float = 16.86       # processing cost per tonne fed
    cutoff: float = 1.04           # estimated grade at or above which a segment goes to the pile
    band_lo: float = 1.30          # plant wants pile grade inside [band_lo, band_hi]
    band_hi: float = 2.00
    band_penalty: float = 3.0      # cost per grade-tonne of pile deviation outside the band (about the share of the pile fed per shift times revenue per grade-tonne)
    salvage_factor: float = 0.90   # haircut on the value of the pile left at the end

    # v2 layers (all off by default, so v1 results are unchanged)
    hardness_sigma: float = 0.0    # log-sd of hidden ore hardness (0 disables the hardness layer)
    recovery_curve: bool = False   # plant recovery depends nonlinearly on feed grade
    util_penalty: float = 0.0      # recovery loss per unit of utilisation above 80% of effective capacity
    extra_obs: bool = False        # add plant feedback and pile composition to the observation
    planner_rev_per_gt: float = 0.0  # linear revenue the MILP and rules believe in (0 = same as rev_per_gt)

    # v4 layer: spatially correlated grade error and paid grade-control drilling
    grade_ar_rho: float = 0.0      # AR(1) correlation of grade error along a face (0 = independent segments)
    drill: bool = False            # controller may drill one segment per shift
    drill_cost: float = 8000.0     # per drilled segment
    info_oracle: bool = False      # reference world: every true grade is known for free

    # v3 layer: plant parameters drawn per episode and only learnable from feedback
    plant_unknown: bool = False
    history: int = 0               # shifts of plant feedback shown to the controller
    fb_noise: float = 0.0          # relative noise on the measured recovery

    # scenario generator
    grade_sigma: float = 0.30      # log-sd of true grade versus estimate
    face_corr: float = 0.50        # share of grade error shared inside one face
    price_sigma: float = 0.018     # log price volatility per shift
    price_kappa: float = 0.02      # mean reversion of log price per shift
    rain_wet_given_dry: float = 0.25
    rain_wet_given_wet: float = 0.60
    rain_mean_mm: float = 15.0
    rain_r0: float = 10.0          # mm per day where haulage starts to suffer
    rain_r1: float = 50.0          # mm per day where haulage is at its minimum
    rain_min_factor: float = 0.30
    rain_clim_factor: float = 0.85 # forecast beyond 6 shifts
    p_down: float = 0.04           # fleet breakdown probability per shift
    p_up: float = 0.25             # recovery probability per shift
    avail_down: float = 0.40       # capacity share while the fleet is degraded

    @property
    def planner_rev(self) -> float:
        return self.planner_rev_per_gt if self.planner_rev_per_gt > 0 else self.rev_per_gt

    def recovery(self, g: float, g_mid: float = 1.1, g_scale: float = 0.25) -> float:
        """Share of metal recovered at feed grade g (1.0 when the curve layer is off)."""
        if not self.recovery_curve:
            return 1.0
        import math
        return 0.60 + 0.38 / (1.0 + math.exp(-(g - g_mid) / g_scale))

    @property
    def expected_avail(self) -> float:
        pi_down = self.p_down / (self.p_down + self.p_up)
        return 1.0 - pi_down * (1.0 - self.avail_down)

    def to_dict(self):
        return asdict(self)


def v2_params(**overrides) -> "MineParams":
    """The harder, more realistic mine used in the v2 experiment (fixed in docs/experiments/EXPERIMENT_PLAN.md).

    rev_per_gt is raised so that revenue at a typical feed grade (1.5, recovery about 0.916) equals the v1
    value; the planners keep believing in that linear v1 revenue.
    """
    base = dict(rev_per_gt=17.67, planner_rev_per_gt=16.19, hardness_sigma=0.25, recovery_curve=True,
                util_penalty=0.5, extra_obs=True)
    base.update(overrides)
    return MineParams(**base)


def v3_params(**overrides) -> "MineParams":
    """v2 plus hidden per-episode plant parameters and an 8-shift feedback window (docs/experiments/EXPERIMENT_PLAN_V3.md)."""
    base = dict(plant_unknown=True, history=8, fb_noise=0.03)
    base.update(overrides)
    return v2_params(**base)


def v4_params(**overrides) -> "MineParams":
    """v1 economics plus spatially correlated grade error and drilling (docs/experiments/EXPERIMENT_PLAN_V4.md)."""
    base = dict(face_corr=0.3, grade_ar_rho=0.7, drill=True)
    base.update(overrides)
    return MineParams(**base)
