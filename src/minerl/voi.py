"""Value-of-Information (VOI) drilling policy.

Myopic VOI: for each drillable segment, compute the expected improvement in
the immediate next decision's profit from revealing its true grade.
"""
import numpy as np
from typing import Optional
from scipy.stats import norm

from .sim import MineSim
from .rules import DrillRule
from .bayes import posterior_belief, predict_grade_if_revealed, compute_posterior_all, condition_on_observations


def estimate_digging_decision(sim: MineSim, rule: DrillRule) -> tuple[np.ndarray, int]:
    """
    Get the digging decision (frac, level) WITHOUT triggering drilling logic.
    This avoids circular dependency with VOI.
    """
    p, m = sim.p, sim.mine

    # Get the rule's parameters
    if hasattr(rule, 'th'):
        th = rule.th
    else:
        # Fallback for base DrillRule
        th = rule.th if hasattr(rule, 'th') else np.array([0.25, 0.5, 0.5, 0.8, 0.8, 1.3])

    margin, _, strip_spare, fill, util, floor = th[:6]
    budget = sim.capacity()
    T, M = sim.pile_T, sim.pile_M
    room = max(0.0, fill * p.pile_cap - T)
    used = np.zeros(p.K)
    believed, ore_faces, waste_faces = {}, [], []

    # Use rule's belief method if available (BayesianDrillRule), else use DrillRule.belief
    belief_method = rule.belief if hasattr(rule, 'belief') else (lambda sim, f, s: rule.belief(sim, f, s))

    for f in range(p.K):
        s = sim.seg[f]
        if s >= p.N:
            continue
        g = belief_method(sim, f, s)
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

    return frac, level


def estimate_decision_profit(sim: MineSim, rule: DrillRule) -> float:
    """
    Estimate the immediate profit from the rule's next DIGGING action (no drilling).
    """
    frac, level = estimate_digging_decision(sim, rule)

    # Simulate one step's profit deterministically
    p = sim.p
    m = sim.mine
    t = sim.t

    # Mining
    d = np.zeros(p.K)
    for f in range(p.K):
        d[f] = float(np.clip(frac[f], 0.0, 1.0)) * sim.max_dig(f)

    cap = sim.capacity(t)
    if d.sum() > cap:
        d *= cap / d.sum()

    ore = np.array([sim.seg[f] < p.N and sim.ore[f, sim.seg[f]] for f in range(p.K)])
    inflow = d[ore].sum()
    room = max(p.pile_cap - sim.pile_T, 0.0)
    if inflow > room:
        d[ore] *= room / inflow

    # Profit components (simplified, not executing step)
    in_T = in_M = mining_cost = 0.0
    for f in range(p.K):
        if d[f] <= 0:
            continue
        s = sim.seg[f]
        if s >= p.N:
            continue
        g_true = sim.scen.true_grade[f, s]  # This is the TRUE grade
        mining_cost += d[f] * m.c_mine[f, s]
        if sim.ore[f, s]:
            in_T += d[f]
            in_M += d[f] * g_true

    # Pile after inflow
    Tp = sim.pile_T + in_T
    Mp = sim.pile_M + in_M

    # Band penalty
    dev = max(0.0, p.band_lo * Tp - Mp) + max(0.0, Mp - p.band_hi * Tp)
    penalty = p.band_penalty * dev

    # Plant
    Hp = sim.pile_H + sum(d[f] * sim.scen.true_hardness[f, sim.seg[f]] for f in range(p.K) if sim.seg[f] < p.N and sim.ore[f, sim.seg[f]] and d[f] > 0)
    h_pile = Hp / Tp if Tp > 1.0 else 1.0
    cap_eff = p.plant_cap
    if p.hardness_sigma > 0:
        cap_eff = min(1.25 * p.plant_cap, p.plant_cap / max(h_pile, 0.5))

    k = sim.feasible_level(Tp, level, cap=cap_eff)
    phi = p.phi_levels[k]
    out_T = phi * Tp
    out_M = phi * Mp
    g_feed = Mp / Tp if Tp > 1.0 else 0.0

    util = out_T / cap_eff if cap_eff > 0 else 0.0
    rec_curve = p.recovery(g_feed)
    rec = rec_curve * (1.0 - p.util_penalty * max(0.0, util - 0.8))
    revenue = p.rev_per_gt * sim.price[t] * out_M * rec
    proc = p.proc_cost * out_T

    return revenue - proc - mining_cost - penalty


def voi_drill_candidate(
    sim: MineSim,
    rule: DrillRule,
    f: int,
    s: int,
    voi_threshold: float = 0.0,
    drill_ahead: float = 0.0,
) -> float:
    """
    Compute VOI of drilling segment (f, s) - FAST APPROXIMATION.

    VOI = E[ profit(rule with updated beliefs) ] - profit(rule with current beliefs)
    - drill_cost

    Uses analytical approximation instead of Monte Carlo for speed.
    """
    p = sim.p

    if not (p.drill and sim.t < p.T - 3):
        return 0.0

    # Get current posterior at (f, s)
    mean_grade, std_grade = posterior_belief(sim, f, s)

    if std_grade < 1e-6:
        return 0.0  # Already known

    # Current belief (used for routing decision) - use rule's floor grade, not p.cutoff
    floor_grade = rule.th[5] if hasattr(rule, 'th') and len(rule.th) > 5 else p.cutoff
    current_belief = mean_grade
    current_ore = current_belief >= floor_grade

    # Probability that true grade changes classification
    # For lognormal: P(grade >= cutoff) = 1 - Phi((ln(cutoff) - mu) / sigma)
    # where mu, sigma are log-mean and log-std of the grade distribution
    obs_indices = []
    obs_values = []
    sigma = sim.scen.sigma
    for f_obs in range(p.K):
        for s_obs, log_ratio in sim.rev_log[f_obs].items():
            z_val = (log_ratio + 0.5 * sigma * sigma) / sigma
            obs_indices.append((f_obs, s_obs))
            obs_values.append(z_val)

    if not obs_indices:
        z_mean = 0.0
        z_std = 1.0
    else:
        post_z_mean, post_z_std = condition_on_observations(
            p.K, p.N, p.face_corr, p.grade_ar_rho, obs_indices, np.array(obs_values)
        )
        z_mean = post_z_mean[f, s]
        z_std = post_z_std[f, s]

    # Log-grade distribution: log(true_grade) ~ N(log(est) - 0.5σ² + σ*z_mean, σ²*z_std²)
    est = sim.mine.est_grade[f, s]
    mu_log = np.log(est) - 0.5 * sigma * sigma + sigma * z_mean
    sigma_log = sigma * z_std

    # P(true grade >= floor_grade) - use rule's floor grade for classification
    z_score = (np.log(max(floor_grade, 1e-6)) - mu_log) / max(sigma_log, 1e-6)
    p_ore = 1.0 - norm.cdf(z_score)

    # Probability of classification change
    if current_ore:
        prob_change = 1.0 - p_ore  # Currently believe ore, might be waste
    else:
        prob_change = p_ore  # Currently believe waste, might be ore

    if prob_change < 0.01:
        return 0.0  # Very unlikely to change classification

    # Value of correct routing per tonne (simplified)
    t = sim.t
    price_t = sim.price[t] if t < len(sim.price) else sim.price[-1]

    if current_ore:
        # Currently routing as ore: if actually waste, we waste processing + band penalty
        # Value = avoided processing cost + avoided band penalty per tonne
        value_per_tonne = p.proc_cost + p.band_penalty * max(0.0, current_belief - p.band_hi)
    else:
        # Currently routing as waste: if actually ore, we lose revenue
        # Use recovery at the floor grade as approximation
        value_per_tonne = price_t * p.rev_per_gt * p.recovery(floor_grade) - p.proc_cost - sim.mine.c_mine[f, s]

    # Expected tonnes at this segment
    tonnes = sim.max_dig(f)

    # VOI = prob_change * tonnes * value_per_tonne - drill_cost
    voi = prob_change * tonnes * max(0.0, value_per_tonne) - p.drill_cost

    # Apply VOI threshold from rule
    threshold = max(voi_threshold, p.drill_cost)
    if voi < threshold:
        return 0.0

    return voi


def select_drill_voi(sim: MineSim, rule: DrillRule) -> Optional[int]:
    """
    Select the best face to drill using VOI.

    Returns face index or None if no VOI > cost.
    """
    p = sim.p
    if not (p.drill and sim.t < p.T - 3):
        return None

    # Get rule parameters
    voi_threshold = getattr(rule, 'voi_threshold', 0.0)
    drill_ahead_param = getattr(rule, 'th', None)
    if drill_ahead_param is not None and len(drill_ahead_param) > 10:
        drill_ahead = drill_ahead_param[10]
    else:
        drill_ahead = 0.0
    ahead = 1 + int(round(2 * drill_ahead))  # 1 to 3 segments ahead

    best_f, best_voi = None, max(voi_threshold, p.drill_cost)

    for f in range(p.K):
        s0 = sim.seg[f]
        for s in range(s0, min(p.N, s0 + ahead)):
            if sim.revealed[f, s] or sim.mine.est_grade[f, s] <= 0.1:
                continue
            voi = voi_drill_candidate(sim, rule, f, s, voi_threshold, drill_ahead)
            if voi > best_voi:
                best_f, best_voi = f, voi

    return best_f


def voi_drill_candidate_milp(
    sim: MineSim,
    f: int,
    s: int,
    n_samples: int = 10,
) -> float:
    """
    VOI using rolling MILP value function.
    More accurate but slower: solve MILP with and without the info.
    """
    from .planners import RollingMILP, frac_from_tonnes
    from .milp import Spec

    p = sim.p

    if not (p.drill and sim.t < p.T - 3):
        return 0.0

    # Current MILP value
    planner = RollingMILP(horizon=8, time_limit=5.0)
    spec_current = planner.build_spec(sim)
    plan_current = planner.act(sim)  # This solves and returns action
    # Actually need to get the plan objective
    # Let's just use the planner's internal solve

    from .milp import solve_plan
    plan = solve_plan(spec_current, time_limit=5.0, rel_gap=0.05)
    current_obj = plan.objective

    # Sample from posterior at (f, s)
    est = sim.mine.est_grade[f, s]
    sigma = sim.scen.sigma

    from .bayes import condition_on_observations
    obs_indices = []
    obs_values = []
    for f_obs in range(p.K):
        for s_obs, log_ratio in sim.rev_log[f_obs].items():
            z_val = (log_ratio + 0.5 * sigma * sigma) / sigma
            obs_indices.append((f_obs, s_obs))
            obs_values.append(z_val)

    if not obs_indices:
        z_mean, z_std = 0.0, 1.0
    else:
        post_z_mean, post_z_std = condition_on_observations(
            p.K, p.N, p.face_corr, p.grade_ar_rho, obs_indices, np.array(obs_values)
        )
        z_mean = post_z_mean[f, s]
        z_std = post_z_std[f, s]

    rng = np.random.default_rng()
    z_samples = rng.normal(z_mean, z_std, n_samples)
    grade_samples = est * np.exp(-0.5 * sigma * sigma + sigma * z_samples)

    improved_obj = 0.0
    for g_sample in grade_samples:
        # Build spec with this grade revealed
        spec_hyp = planner.build_spec(sim)
        # Override the grade for this segment in the spec
        f_idx = f
        s_rel = s - sim.seg[f]
        if 0 <= s_rel < len(spec_hyp.grade[f_idx]):
            spec_hyp.grade[f_idx][s_rel] = g_sample
            spec_hyp.is_ore[f_idx][s_rel] = g_sample >= p.cutoff
        plan_hyp = solve_plan(spec_hyp, time_limit=5.0, rel_gap=0.05)
        improved_obj += plan_hyp.objective

    avg_improved = improved_obj / n_samples
    voi = avg_improved - current_obj - p.drill_cost
    return max(0.0, voi)
