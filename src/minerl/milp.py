"""MILP planner, built from the published structure of open-pit scheduling models.

Ingredients (see docs/): block-style sequencing with yes/no completion switches
(Caccetta and Hill style), a tonnes ledger and a metal ledger for the stockpile
(Moreno et al. style), a grade band on the pile, capacities, and discounted-free profit.

Stockpile choice made here: the pile is perfectly mixed, and the plant reclaims one of a
small menu of shares of the pile each shift. Fixing the menu makes the product
(share x pile content) exactly linearisable with big-M constraints, so no approximation
and no relaxation is involved. The same menu exists in the simulator.
"""
from dataclasses import dataclass
import numpy as np
import pyomo.environ as pyo
from pyomo.contrib import appsi

from .config import MineParams


@dataclass
class Spec:
    p: MineParams
    H: int                      # shifts in the plan
    tonn: list                  # per face: remaining tonnes of upcoming segments (first one may be partial)
    grade: list                 # per face: grade believed for those segments
    is_ore: list                # per face: bool per segment
    cmine: list                 # per face: mining cost per tonne
    T0: float                   # pile tonnes now
    M0: float                   # pile metal now (grade-tonnes)
    price: np.ndarray           # (H,) price index per shift
    cap: np.ndarray             # (H,) haulage capacity per shift
    p_end: float                # price used to value the pile at the end of the plan


@dataclass
class Plan:
    dig: np.ndarray             # (K, H) tonnes per face and shift
    level: np.ndarray           # (H,) index into phi_levels
    objective: float            # profit of the incumbent plan under the spec's beliefs
    bound: float                # best proven upper bound
    gap: float                  # relative gap between objective and bound
    status: str
    solve_seconds: float
    xseg: dict = None           # (f, s, t) -> tonnes, for diagnostics
    zseg: dict = None           # (f, s, t) -> 0/1 completion switch


def solve_plan(spec: Spec, time_limit: float = 60.0, rel_gap: float = 0.01, verbose=False) -> Plan:
    p, H, K = spec.p, spec.H, spec.p.K
    phis = p.phi_levels
    nseg = [min(len(spec.tonn[f]), H) for f in range(K)]
    FS = [(f, s) for f in range(K) for s in range(nseg[f])]
    gmax = max([spec.grade[f][s] for f, s in FS if spec.is_ore[f][s]] +
               [spec.M0 / spec.T0 if spec.T0 > 1e-9 else 0.0] + [1e-6]) * 1.001 + 1e-6
    Mcap = p.pile_cap * gmax

    m = pyo.ConcreteModel()
    m.FS = pyo.Set(initialize=FS, dimen=2)
    m.t = pyo.RangeSet(0, H - 1)
    m.k = pyo.RangeSet(0, len(phis) - 1)

    def xbounds(m, f, s, t):
        if s >= 1 and t == 0:
            return (0, 0)
        return (0, min(p.face_cap, spec.tonn[f][s]))
    m.x = pyo.Var(m.FS, m.t, bounds=xbounds)
    m.z = pyo.Var(m.FS, m.t, domain=pyo.Binary)

    m.cum = pyo.Constraint(m.FS, m.t, rule=lambda m, f, s, t:
        sum(m.x[f, s, k] for k in range(t + 1)) >= spec.tonn[f][s] * m.z[f, s, t])

    # a segment cannot yield more rock than it contains
    m.segcap = pyo.Constraint(m.FS, rule=lambda m, f, s:
        sum(m.x[f, s, t] for t in range(H)) <= spec.tonn[f][s])

    # strong precedence: nothing of segment s may be dug until segment s-1 is finished
    def seq(m, f, s, t):
        if s == 0 or t == 0:
            return pyo.Constraint.Skip
        return sum(m.x[f, s, k] for k in range(t + 1)) <= spec.tonn[f][s] * m.z[f, s - 1, t - 1]
    m.seq = pyo.Constraint(m.FS, m.t, rule=seq)

    m.facecap = pyo.Constraint([f for f in range(K) if nseg[f] > 0], m.t, rule=lambda m, f, t:
        sum(m.x[f, s, t] for s in range(nseg[f])) <= p.face_cap)
    m.haul = pyo.Constraint(m.t, rule=lambda m, t: sum(m.x[f, s, t] for f, s in FS) <= spec.cap[t])

    m.Tp = pyo.Var(m.t, bounds=(0, p.pile_cap)); m.Mp = pyo.Var(m.t, bounds=(0, Mcap))
    m.Tn = pyo.Var(m.t, bounds=(0, p.pile_cap)); m.Mn = pyo.Var(m.t, bounds=(0, Mcap))
    m.slo = pyo.Var(m.t, domain=pyo.NonNegativeReals); m.shi = pyo.Var(m.t, domain=pyo.NonNegativeReals)

    def inT(m, t): return sum(m.x[f, s, t] for f, s in FS if spec.is_ore[f][s])
    def inM(m, t): return sum(spec.grade[f][s] * m.x[f, s, t] for f, s in FS if spec.is_ore[f][s])
    m.Tbal = pyo.Constraint(m.t, rule=lambda m, t: m.Tp[t] == (spec.T0 if t == 0 else m.Tn[t - 1]) + inT(m, t))
    m.Mbal = pyo.Constraint(m.t, rule=lambda m, t: m.Mp[t] == (spec.M0 if t == 0 else m.Mn[t - 1]) + inM(m, t))
    m.bandlo = pyo.Constraint(m.t, rule=lambda m, t: m.Mp[t] + m.slo[t] >= p.band_lo * m.Tp[t])
    m.bandhi = pyo.Constraint(m.t, rule=lambda m, t: m.Mp[t] <= p.band_hi * m.Tp[t] + m.shi[t])

    m.y = pyo.Var(m.k, m.t, domain=pyo.Binary)
    m.yT = pyo.Var(m.k, m.t, bounds=(0, p.pile_cap)); m.yM = pyo.Var(m.k, m.t, bounds=(0, Mcap))
    m.one = pyo.Constraint(m.t, rule=lambda m, t: sum(m.y[k, t] for k in m.k) == 1)
    m.yT1 = pyo.Constraint(m.k, m.t, rule=lambda m, k, t: m.yT[k, t] <= p.pile_cap * m.y[k, t])
    m.yT2 = pyo.Constraint(m.k, m.t, rule=lambda m, k, t: m.yT[k, t] <= m.Tp[t])
    m.yT3 = pyo.Constraint(m.k, m.t, rule=lambda m, k, t: m.yT[k, t] >= m.Tp[t] - p.pile_cap * (1 - m.y[k, t]))
    m.yM1 = pyo.Constraint(m.k, m.t, rule=lambda m, k, t: m.yM[k, t] <= Mcap * m.y[k, t])
    m.yM2 = pyo.Constraint(m.k, m.t, rule=lambda m, k, t: m.yM[k, t] <= m.Mp[t])
    m.yM3 = pyo.Constraint(m.k, m.t, rule=lambda m, k, t: m.yM[k, t] >= m.Mp[t] - Mcap * (1 - m.y[k, t]))

    def outT(m, t): return sum(phis[k] * m.yT[k, t] for k in m.k)
    def outM(m, t): return sum(phis[k] * m.yM[k, t] for k in m.k)
    m.plantcap = pyo.Constraint(m.t, rule=lambda m, t: outT(m, t) <= p.plant_cap)
    m.Tout = pyo.Constraint(m.t, rule=lambda m, t: m.Tn[t] == m.Tp[t] - outT(m, t))
    m.Mout = pyo.Constraint(m.t, rule=lambda m, t: m.Mn[t] == m.Mp[t] - outM(m, t))

    def profit(m):
        total = 0
        for t in range(H):
            total += p.planner_rev * spec.price[t] * outM(m, t) - p.proc_cost * outT(m, t)
            total -= sum(spec.cmine[f][s] * m.x[f, s, t] for f, s in FS)
            total -= p.band_penalty * (m.slo[t] + m.shi[t])
        # Terminal value: salvage of end-of-horizon pile
        total += p.salvage_factor * (p.planner_rev * spec.p_end * m.Mn[H - 1] - p.proc_cost * m.Tn[H - 1])
        # Additional terminal value for EXPOSED but unmined ore (uncovered by finishing preceding segment)
        for f in range(K):
            for s in range(nseg[f]):
                # If segment s is completed (z[f,s,H-1] == 1), the NEXT segment s+1 is EXPOSED
                # Value of exposed ore = remaining tonnes * believed grade * planner_rev * p_end * salvage_factor
                if s + 1 < nseg[f] and spec.is_ore[f][s + 1]:
                    # Exposed if this segment is finished
                    # Remaining tonnes in exposed segment = tonn[f][s+1] - sum_t x[f,s+1,t]
                    # But we don't have x for s+1 if s+1 >= nseg[f]...
                    # Actually nseg[f] = min(len(tonn[f]), H), so s+1 might be beyond horizon
                    pass
        return total
    m.obj = pyo.Objective(rule=profit, sense=pyo.maximize)

    opt = appsi.solvers.Highs()
    opt.config.time_limit = time_limit
    opt.config.stream_solver = verbose
    opt.highs_options["mip_rel_gap"] = rel_gap
    res = opt.solve(m)
    if res.best_feasible_objective is None:
        raise RuntimeError(f"no feasible plan found: {res.termination_condition}")

    dig = np.zeros((K, H)); level = np.zeros(H, dtype=int)
    for t in range(H):
        for f, s in FS:
            dig[f, t] += pyo.value(m.x[f, s, t])
        level[t] = int(np.argmax([pyo.value(m.y[k, t]) for k in range(len(phis))]))
    obj = float(res.best_feasible_objective)
    bound = float(res.best_objective_bound) if res.best_objective_bound is not None else float("nan")
    gap = abs(bound - obj) / max(abs(obj), 1e-9) if np.isfinite(bound) else float("nan")
    xseg = {(f, s, t): pyo.value(m.x[f, s, t]) for f, s in FS for t in range(H)}
    zseg = {(f, s, t): round(pyo.value(m.z[f, s, t])) for f, s in FS for t in range(H)}
    return Plan(dig, level, obj, bound, gap, str(res.termination_condition), float(res.wallclock_time or 0.0), xseg, zseg)


def solve_plan_with_exposed_value(spec: Spec, time_limit: float = 60.0, rel_gap: float = 0.01, verbose=False) -> Plan:
    """
    Extended MILP with terminal value for EXPOSED ore segments.
    An ore segment is "exposed" if its preceding segment is fully mined (z=1).
    This encourages stripping waste to reach deeper ore.
    """
    p, H, K = spec.p, spec.H, spec.p.K
    phis = p.phi_levels
    # Use FULL segments available, not truncated to H
    nseg_full = [len(spec.tonn[f]) for f in range(K)]
    nseg = [min(nseg_full[f], H + 5) for f in range(K)]  # Allow seeing a bit further
    FS = [(f, s) for f in range(K) for s in range(nseg[f])]
    gmax = max([spec.grade[f][s] for f, s in FS if spec.is_ore[f][s]] +
               [spec.M0 / spec.T0 if spec.T0 > 1e-9 else 0.0] + [1e-6]) * 1.001 + 1e-6
    Mcap = p.pile_cap * gmax

    m = pyo.ConcreteModel()
    m.FS = pyo.Set(initialize=FS, dimen=2)
    m.t = pyo.RangeSet(0, H - 1)
    m.k = pyo.RangeSet(0, len(phis) - 1)

    def xbounds(m, f, s, t):
        if s >= 1 and t == 0:
            return (0, 0)
        return (0, min(p.face_cap, spec.tonn[f][s]))
    m.x = pyo.Var(m.FS, m.t, bounds=xbounds)
    m.z = pyo.Var(m.FS, m.t, domain=pyo.Binary)

    m.cum = pyo.Constraint(m.FS, m.t, rule=lambda m, f, s, t:
        sum(m.x[f, s, k] for k in range(t + 1)) >= spec.tonn[f][s] * m.z[f, s, t])

    m.segcap = pyo.Constraint(m.FS, rule=lambda m, f, s:
        sum(m.x[f, s, t] for t in range(H)) <= spec.tonn[f][s])

    def seq(m, f, s, t):
        if s == 0 or t == 0:
            return pyo.Constraint.Skip
        return sum(m.x[f, s, k] for k in range(t + 1)) <= spec.tonn[f][s] * m.z[f, s - 1, t - 1]
    m.seq = pyo.Constraint(m.FS, m.t, rule=seq)

    m.facecap = pyo.Constraint([f for f in range(K) if nseg[f] > 0], m.t, rule=lambda m, f, t:
        sum(m.x[f, s, t] for s in range(nseg[f])) <= p.face_cap)
    m.haul = pyo.Constraint(m.t, rule=lambda m, t: sum(m.x[f, s, t] for f, s in FS) <= spec.cap[t])

    m.Tp = pyo.Var(m.t, bounds=(0, p.pile_cap)); m.Mp = pyo.Var(m.t, bounds=(0, Mcap))
    m.Tn = pyo.Var(m.t, bounds=(0, p.pile_cap)); m.Mn = pyo.Var(m.t, bounds=(0, Mcap))
    m.slo = pyo.Var(m.t, domain=pyo.NonNegativeReals); m.shi = pyo.Var(m.t, domain=pyo.NonNegativeReals)

    def inT(m, t): return sum(m.x[f, s, t] for f, s in FS if spec.is_ore[f][s])
    def inM(m, t): return sum(spec.grade[f][s] * m.x[f, s, t] for f, s in FS if spec.is_ore[f][s])
    m.Tbal = pyo.Constraint(m.t, rule=lambda m, t: m.Tp[t] == (spec.T0 if t == 0 else m.Tn[t - 1]) + inT(m, t))
    m.Mbal = pyo.Constraint(m.t, rule=lambda m, t: m.Mp[t] == (spec.M0 if t == 0 else m.Mn[t - 1]) + inM(m, t))
    m.bandlo = pyo.Constraint(m.t, rule=lambda m, t: m.Mp[t] + m.slo[t] >= p.band_lo * m.Tp[t])
    m.bandhi = pyo.Constraint(m.t, rule=lambda m, t: m.Mp[t] <= p.band_hi * m.Tp[t] + m.shi[t])

    m.y = pyo.Var(m.k, m.t, domain=pyo.Binary)
    m.yT = pyo.Var(m.k, m.t, bounds=(0, p.pile_cap)); m.yM = pyo.Var(m.k, m.t, bounds=(0, Mcap))
    m.one = pyo.Constraint(m.t, rule=lambda m, t: sum(m.y[k, t] for k in m.k) == 1)
    m.yT1 = pyo.Constraint(m.k, m.t, rule=lambda m, k, t: m.yT[k, t] <= p.pile_cap * m.y[k, t])
    m.yT2 = pyo.Constraint(m.k, m.t, rule=lambda m, k, t: m.yT[k, t] <= m.Tp[t])
    m.yT3 = pyo.Constraint(m.k, m.t, rule=lambda m, k, t: m.yT[k, t] >= m.Tp[t] - p.pile_cap * (1 - m.y[k, t]))
    m.yM1 = pyo.Constraint(m.k, m.t, rule=lambda m, k, t: m.yM[k, t] <= Mcap * m.y[k, t])
    m.yM2 = pyo.Constraint(m.k, m.t, rule=lambda m, k, t: m.yM[k, t] <= m.Mp[t])
    m.yM3 = pyo.Constraint(m.k, m.t, rule=lambda m, k, t: m.yM[k, t] >= m.Mp[t] - Mcap * (1 - m.y[k, t]))

    def outT(m, t): return sum(phis[k] * m.yT[k, t] for k in m.k)
    def outM(m, t): return sum(phis[k] * m.yM[k, t] for k in m.k)
    m.plantcap = pyo.Constraint(m.t, rule=lambda m, t: outT(m, t) <= p.plant_cap)
    m.Tout = pyo.Constraint(m.t, rule=lambda m, t: m.Tn[t] == m.Tp[t] - outT(m, t))
    m.Mout = pyo.Constraint(m.t, rule=lambda m, t: m.Mn[t] == m.Mp[t] - outM(m, t))

    # Terminal value for EXPOSED ore: linearize exposed * remaining
    # exposed = z[f, s-1, H-1] (binary), remaining = tonn - sum_t x[f,s,t] >= 0
    # w[f,s] = exposed * remaining
    # w <= remaining, w <= M*exposed, w >= remaining - M*(1-exposed), w >= 0
    # where M = spec.tonn[f][s]
    # Create set of exposed segments: (f,s) where is_ore and s >= 1
    exposed_FS = [(f, s) for f in range(K) for s in range(nseg[f]) if spec.is_ore[f][s] and s >= 1]
    m.EFS = pyo.Set(initialize=exposed_FS, dimen=2)
    m.w = pyo.Var(m.EFS, domain=pyo.NonNegativeReals, initialize=0.0)

    def w_upper1(m, f, s):
        return m.w[f, s] <= spec.tonn[f][s] - sum(m.x[f, s, t] for t in range(H))
    m.w_ub1 = pyo.Constraint(m.EFS, rule=w_upper1)

    def w_upper2(m, f, s):
        return m.w[f, s] <= spec.tonn[f][s] * m.z[f, s - 1, H - 1]
    m.w_ub2 = pyo.Constraint(m.EFS, rule=w_upper2)

    def w_lower(m, f, s):
        return m.w[f, s] >= spec.tonn[f][s] - sum(m.x[f, s, t] for t in range(H)) - spec.tonn[f][s] * (1 - m.z[f, s - 1, H - 1])
    m.w_lb = pyo.Constraint(m.EFS, rule=w_lower)

    def profit(m):
        total = 0
        for t in range(H):
            total += p.planner_rev * spec.price[t] * outM(m, t) - p.proc_cost * outT(m, t)
            total -= sum(spec.cmine[f][s] * m.x[f, s, t] for f, s in FS)
            total -= p.band_penalty * (m.slo[t] + m.shi[t])
        # Terminal value: salvage of end-of-horizon pile
        total += p.salvage_factor * (p.planner_rev * spec.p_end * m.Mn[H - 1] - p.proc_cost * m.Tn[H - 1])
        # Terminal value for EXPOSED ore: segments whose predecessor is finished
        for f, s in exposed_FS:
            total += p.salvage_factor * p.planner_rev * spec.p_end * spec.grade[f][s] * m.w[f, s]
        return total
    m.obj = pyo.Objective(rule=profit, sense=pyo.maximize)

    opt = appsi.solvers.Highs()
    opt.config.time_limit = time_limit
    opt.config.stream_solver = verbose
    opt.highs_options["mip_rel_gap"] = rel_gap
    res = opt.solve(m)
    if res.best_feasible_objective is None:
        raise RuntimeError(f"no feasible plan found: {res.termination_condition}")

    dig = np.zeros((K, H)); level = np.zeros(H, dtype=int)
    for t in range(H):
        for f, s in FS:
            dig[f, t] += pyo.value(m.x[f, s, t])
        level[t] = int(np.argmax([pyo.value(m.y[k, t]) for k in range(len(phis))]))
    obj = float(res.best_feasible_objective)
    bound = float(res.best_objective_bound) if res.best_objective_bound is not None else float("nan")
    gap = abs(bound - obj) / max(abs(obj), 1e-9) if np.isfinite(bound) else float("nan")
    xseg = {(f, s, t): pyo.value(m.x[f, s, t]) for f, s in FS for t in range(H)}
    zseg = {(f, s, t): round(pyo.value(m.z[f, s, t])) for f, s in FS for t in range(H)}
    return Plan(dig, level, obj, bound, gap, str(res.termination_condition), float(res.wallclock_time or 0.0), xseg, zseg)
