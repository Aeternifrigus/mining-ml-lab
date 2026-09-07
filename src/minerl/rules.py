"""A parametric rule with six knobs. Tuned by CMA-ES on the same simulator the RL agent trains in,
so it is the fair opponent for RL: same information, same simulator, comparable tuning budget."""
import numpy as np

from .sim import MineSim

# (low, high) of each knob
KNOBS = [("ceiling_margin", 0.0, 0.5),   # keep the projected pile grade this far below the band ceiling
         ("bias_weight", 0.0, 1.5),      # how much to trust the grade bias seen at each face
         ("strip_spare", 0.0, 1.0),      # strip waste only if this share of haulage is still free
         ("pile_fill", 0.3, 1.0),        # stop adding ore above this pile fill
         ("util_target", 0.5, 1.0),      # run the plant at this share of its last observed capacity
         ("floor_grade", 1.0, 1.6)]      # skip ore believed poorer than this


def theta_from_unit(u):
    u = np.clip(np.asarray(u, dtype=float), 0.0, 1.0)
    return np.array([lo + x * (hi - lo) for x, (_, lo, hi) in zip(u, KNOBS)])


class TunedRule:
    name = "tuned_rule"

    def __init__(self, theta):
        self.th = np.asarray(theta, dtype=float)

    def act(self, sim: MineSim):
        p, m = sim.p, sim.mine
        margin, bw, strip_spare, fill, util, floor = self.th
        budget = sim.capacity()
        T, M = sim.pile_T, sim.pile_M
        room = max(0.0, fill * p.pile_cap - T)
        used = np.zeros(p.K)
        believed = {}
        ore_faces, waste_faces = [], []
        for f in range(p.K):
            s = sim.seg[f]
            if s >= p.N:
                continue
            g = m.est_grade[f, s] * np.exp(bw * sim.bias(f))
            if m.is_ore[f, s] and g >= floor:
                ore_faces.append(f); believed[f] = g
            elif not m.is_ore[f, s] and any(m.is_ore[f, j] for j in range(s + 1, p.N)):
                waste_faces.append(f)
        for _ in range(p.K):
            best, best_score, best_amt = None, -np.inf, 0.0
            for f in ore_faces:
                amt = min(sim.max_dig(f) - used[f], budget, room)
                if amt <= 1.0:
                    continue
                proj = (M + amt * believed[f]) / (T + amt)
                score = believed[f] - 10.0 * max(0.0, proj - (p.band_hi - margin))
                if score > best_score:
                    best, best_score, best_amt = f, score, amt
            if best is None:
                break
            used[best] += best_amt; budget -= best_amt; room -= best_amt
            T += best_amt; M += best_amt * believed[best]
        if budget >= strip_spare * p.haul_cap:
            for f in sorted(waste_faces, key=lambda f: -m.est_grade[f, min(p.N - 1, sim.seg[f] + 1)]):
                amt = min(sim.max_dig(f) - used[f], budget)
                if amt > 1.0:
                    used[f] += amt; budget -= amt
        frac = np.array([0.0 if sim.max_dig(f) <= 1e-9 else min(1.0, used[f] / sim.max_dig(f)) for f in range(p.K)])
        cap_seen = util * p.plant_cap * (sim.last_ratio if p.extra_obs else 1.0)
        level = sim.feasible_level(T, len(p.phi_levels) - 1, cap=cap_seen)
        return frac, level


KNOBS_ADAPTIVE = KNOBS + [("u_gain", 0.0, 4.0),    # how strongly lost recovery at high utilisation lowers the feed rate
                          ("f_gain", 0.0, 1.5),    # how strongly a steep recovery-versus-grade slope raises the grade floor
                          ("u_lo", 0.5, 0.9),      # lowest feed-rate target the rule may use
                          ("f_cap", 0.0, 0.5)]     # largest grade-floor increase the rule may add


def theta_adaptive_from_unit(u):
    u = np.clip(np.asarray(u, dtype=float), 0.0, 1.0)
    return np.array([lo + x * (hi - lo) for x, (_, lo, hi) in zip(u, KNOBS_ADAPTIVE)])


class AdaptiveRule(TunedRule):
    """TunedRule plus an online estimator over the 8-shift feedback window: the non-RL answer to
    plant parameters that are hidden and fixed within an episode."""
    name = "adaptive_rule"

    def act(self, sim: MineSim):
        base = self.th[:6].copy()
        u_gain, f_gain, u_lo, f_cap = self.th[6:]
        hist = [h for h in sim.hist if h[0] > 0]
        # recovery lost at high utilisation
        hi = [h[3] for h in hist if h[2] > 0.85]
        lo = [h[3] for h in hist if h[2] <= 0.8]
        if hi and lo:
            base[4] = float(np.clip(base[4] + u_gain * (np.mean(hi) - np.mean(lo)), u_lo, 1.0))
        # recovery slope against feed grade (uses shifts below the utilisation knee)
        pts = [(h[1], h[3]) for h in hist if h[2] <= 0.85]
        if len(pts) >= 3:
            g = np.array([x[0] for x in pts]); rv = np.array([x[1] for x in pts])
            if g.var() > 1e-4:
                slope = float(np.cov(g, rv, bias=True)[0, 1] / g.var())
                base[5] = base[5] + float(np.clip(f_gain * slope, 0.0, f_cap))
        saved = self.th
        self.th = base
        try:
            return TunedRule.act(self, sim)
        finally:
            self.th = saved


# ---- v4: rule with belief updating from revealed grades and an optional drilling policy ----------
KNOBS_DRILL_BASE = KNOBS + [("nbr_weight", 0.0, 1.5),    # weight on the nearest revealed segment's deviation
                            ("rho_hat", 0.2, 0.95),      # how fast that weight decays with distance along the face
                            ("grade_scale", 0.8, 1.2)]   # global correction on unrevealed estimates
KNOBS_DRILL = KNOBS_DRILL_BASE + [("drill_margin", 0.0, 0.6),   # drill if |log(belief / cutoff)| is below this
                                  ("drill_ahead", 0.0, 1.0)]    # 0 = current segment only, 1 = three segments ahead


def theta_drill_from_unit(u, drilling=True):
    knobs = KNOBS_DRILL if drilling else KNOBS_DRILL_BASE
    u = np.clip(np.asarray(u, dtype=float), 0.0, 1.0)
    return np.array([lo + x * (hi - lo) for x, (_, lo, hi) in zip(u, knobs)])


class DrillRule:
    """Blend rule that updates its belief about unrevealed segments from revealed ones and (optionally) drills
    the segments whose routing is most uncertain. Uses only information a mine operator would have."""

    def __init__(self, theta, drilling=True):
        self.th = np.asarray(theta, dtype=float)
        self.drilling = drilling
        self.name = "drill_rule" if drilling else "no_drill_rule"

    def belief(self, sim: MineSim, f, s):
        if sim.revealed[f, s]:
            return float(sim.scen.true_grade[f, s])
        bw, nw, rho, gs = self.th[1], self.th[6], self.th[7], self.th[8]
        est = sim.mine.est_grade[f, s] * gs
        log = sim.rev_log[f]
        if not log:
            return est
        mean = float(np.mean(list(log.values())))
        near = min(log, key=lambda j: abs(j - s))
        adj = bw * mean + nw * (rho ** abs(near - s)) * (log[near] - mean)
        return est * float(np.exp(adj))

    def act(self, sim: MineSim):
        p, m = sim.p, sim.mine
        margin, _, strip_spare, fill, util, floor = self.th[:6]
        budget = sim.capacity()
        T, M = sim.pile_T, sim.pile_M
        room = max(0.0, fill * p.pile_cap - T)
        used = np.zeros(p.K)
        believed, ore_faces, waste_faces = {}, [], []
        for f in range(p.K):
            s = sim.seg[f]
            if s >= p.N:
                continue
            g = self.belief(sim, f, s)
            if sim.ore[f, s] and g >= floor:
                ore_faces.append(f); believed[f] = g
            elif (not sim.ore[f, s]) and any(sim.ore[f, j] for j in range(s + 1, p.N)):
                waste_faces.append(f)
        for _ in range(p.K):
            best, best_score, best_amt = None, -np.inf, 0.0
            for f in ore_faces:
                amt = min(sim.max_dig(f) - used[f], budget, room)
                if amt <= 1.0:
                    continue
                proj = (M + amt * believed[f]) / (T + amt)
                score = believed[f] - 10.0 * max(0.0, proj - (p.band_hi - margin))
                if score > best_score:
                    best, best_score, best_amt = f, score, amt
            if best is None:
                break
            used[best] += best_amt; budget -= best_amt; room -= best_amt
            T += best_amt; M += best_amt * believed[best]
        if budget >= strip_spare * p.haul_cap:
            for f in sorted(waste_faces, key=lambda f: -m.est_grade[f, min(p.N - 1, sim.seg[f] + 1)]):
                amt = min(sim.max_dig(f) - used[f], budget)
                if amt > 1.0:
                    used[f] += amt; budget -= amt
        frac = np.array([0.0 if sim.max_dig(f) <= 1e-9 else min(1.0, used[f] / sim.max_dig(f)) for f in range(p.K)])
        cap_seen = util * p.plant_cap
        level = sim.feasible_level(T, len(p.phi_levels) - 1, cap=cap_seen)
        if not (self.drilling and p.drill):
            return frac, level
        d_margin, d_ahead = self.th[9], self.th[10]
        ahead = 1 + int(round(2 * d_ahead))
        best_f, best_u = None, d_margin
        if sim.t < p.T - 3:
            for f in range(p.K):
                s0 = sim.seg[f]
                for s in range(s0, min(p.N, s0 + ahead)):
                    if sim.revealed[f, s] or m.est_grade[f, s] <= 0.1:
                        continue
                    u = abs(np.log(max(self.belief(sim, f, s), 1e-6) / p.cutoff))
                    if u < best_u:
                        best_f, best_u = f, u
        return frac, level, best_f


# ---- v5: Bayesian grade updating + VOI drilling ---------------------------------
from .bayes import posterior_belief, compute_posterior_all

# Import VOI functions locally to avoid circular import
def _get_select_drill_voi():
    from .voi import select_drill_voi
    return select_drill_voi


def _get_select_drill_cc():
    from .milp_enhanced import select_drill_chance_constrained
    return select_drill_chance_constrained


KNOBS_BAYESIAN_DRILL_BASE = KNOBS_DRILL_BASE + [
    ("voi_threshold", 0.0, 50000.0),  # minimum VOI to drill (0 = always if beneficial)
]
KNOBS_BAYESIAN_DRILL = KNOBS_BAYESIAN_DRILL_BASE + [
    ("drill_ahead", 0.0, 1.0),        # how many segments ahead to consider
]


def theta_bayesian_from_unit(u, drilling=True):
    knobs = KNOBS_BAYESIAN_DRILL if drilling else KNOBS_BAYESIAN_DRILL_BASE
    u = np.clip(np.asarray(u, dtype=float), 0.0, 1.0)
    return np.array([lo + x * (hi - lo) for x, (_, lo, hi) in zip(u, knobs)])


class BayesianDrillRule(DrillRule):
    """
    DrillRule with:
    1. Proper Bayesian posterior over grades using known spatial correlation
    2. VOI-based drilling decisions (analytical or chance-constrained)
    """

    VOI_MODES = ["analytical", "chance_constrained"]

    def __init__(self, theta, drilling=True, voi_mode="chance_constrained"):
        super().__init__(theta, drilling)
        self.name = "bayesian_drill_rule" if drilling else "bayesian_no_drill_rule"
        self.voi_mode = voi_mode
        # voi_threshold is at index 9, drill_ahead at index 10
        self.voi_threshold = self.th[9] if drilling else 0.0

    def belief(self, sim, f, s):
        """Posterior mean grade using Bayesian updating."""
        if sim.revealed[f, s]:
            return float(sim.scen.true_grade[f, s])
        mean_grade, _ = posterior_belief(sim, f, s)
        return float(mean_grade)

    def belief_std(self, sim, f, s):
        """Posterior std of grade for VOI calculations."""
        if sim.revealed[f, s]:
            return 0.0
        _, std_grade = posterior_belief(sim, f, s)
        return float(std_grade)

    def act(self, sim):
        # Use Bayesian beliefs for digging decisions
        p, m = sim.p, sim.mine
        margin, _, strip_spare, fill, util, floor = self.th[:6]
        budget = sim.capacity()
        T, M = sim.pile_T, sim.pile_M
        room = max(0.0, fill * p.pile_cap - T)
        used = np.zeros(p.K)
        believed, ore_faces, waste_faces = {}, [], []

        for f in range(p.K):
            s = sim.seg[f]
            if s >= p.N:
                continue
            g = self.belief(sim, f, s)
            if sim.ore[f, s] and g >= floor:
                ore_faces.append(f)
                believed[f] = g
            elif (not sim.ore[f, s]) and any(sim.ore[f, j] for j in range(s + 1, p.N)):
                waste_faces.append(f)

        for _ in range(p.K):
            best, best_score, best_amt = None, -np.inf, 0.0
            for f in ore_faces:
                amt = min(sim.max_dig(f) - used[f], budget, room)
                if amt <= 1.0:
                    continue
                proj = (M + amt * believed[f]) / (T + amt)
                score = believed[f] - 10.0 * max(0.0, proj - (p.band_hi - margin))
                if score > best_score:
                    best, best_score, best_amt = f, score, amt
            if best is None:
                break
            used[best] += best_amt
            budget -= best_amt
            room -= best_amt
            T += best_amt
            M += best_amt * believed[best]

        if budget >= strip_spare * p.haul_cap:
            for f in sorted(waste_faces, key=lambda f: -m.est_grade[f, min(p.N - 1, sim.seg[f] + 1)]):
                amt = min(sim.max_dig(f) - used[f], budget)
                if amt > 1.0:
                    used[f] += amt
                    budget -= amt

        frac = np.array([0.0 if sim.max_dig(f) <= 1e-9 else min(1.0, used[f] / sim.max_dig(f)) for f in range(p.K)])
        cap_seen = util * p.plant_cap
        level = sim.feasible_level(T, len(p.phi_levels) - 1, cap=cap_seen)

        if not (self.drilling and p.drill):
            return frac, level

        # VOI-based drilling
        if self.voi_mode == "chance_constrained":
            select_drill = _get_select_drill_cc()
        else:
            select_drill = _get_select_drill_voi()
        best_f = select_drill(sim, self)
        return frac, level, best_f


class BayesianMILPRule(BayesianDrillRule):
    """
    Bayesian beliefs + Rolling MILP (Enhanced) for digging decisions.
    Uses the enhanced MILP with grade-bin blending and terminal value.
    """

    def __init__(self, theta, drilling=True, voi_mode="chance_constrained", milp_horizon=15, milp_bins=4):
        # Create a copy of theta for the MILP planner
        self.theta = theta
        super().__init__(theta, drilling, voi_mode)
        self.name = "bayesian_milp_rule"
        self.milp_planner = None
        self.milp_horizon = milp_horizon
        self.milp_bins = milp_bins
        self._init_milp()

    def _init_milp(self):
        """Initialize the enhanced MILP planner."""
        from .milp_enhanced import RollingMILPEnhanced
        self.milp_planner = RollingMILPEnhanced(
            horizon=self.milp_horizon,
            num_bins=self.milp_bins,
            bias_correction=True,
            time_limit=20.0,
            rel_gap=0.02,
            use_exposed_value=True,
            use_degradation=True,
            use_stockpile_bins=True
        )

    def act(self, sim):
        # Use Bayesian beliefs for the MILP spec
        p, m = sim.p, sim.mine

        # First, get Bayesian beliefs for current segments
        believed = {}
        for f in range(p.K):
            s = sim.seg[f]
            if s >= p.N:
                continue
            g = self.belief(sim, f, s)
            believed[f] = g

        # Use MILP planner for digging decisions
        if self.milp_planner is None:
            self._init_milp()

        # Temporarily patch the MILP planner's spec builder to use Bayesian grades
        original_build = self.milp_planner.build_spec

        def patched_build(sim_state):
            spec = original_build(sim_state)
            # Override grades with Bayesian posterior means
            for f in range(p.K):
                for s_idx in range(len(spec.grade[f])):
                    s_abs = sim_state.seg[f] + s_idx
                    if s_abs < p.N:
                        spec.grade[f][s_idx] = self.belief(sim_state, f, s_abs)
                        spec.is_ore[f][s_idx] = spec.grade[f][s_idx] >= self.th[5]  # floor_grade
            return spec

        self.milp_planner.build_spec = patched_build
        try:
            frac, level = self.milp_planner.act(sim)
        finally:
            self.milp_planner.build_spec = original_build

        # VOI-based drilling (using chance-constrained)
        if not (self.drilling and p.drill):
            return frac, level

        if self.voi_mode == "chance_constrained":
            select_drill = _get_select_drill_cc()
        else:
            select_drill = _get_select_drill_voi()
        best_f = select_drill(sim, self)
        return frac, level, best_f
