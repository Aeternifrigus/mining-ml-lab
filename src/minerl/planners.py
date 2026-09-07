"""Policies that act on a MineSim: greedy rule, rolling-horizon MILP, hindsight MILP replay."""
import numpy as np

from .config import MineParams
from .milp import Spec, Plan, solve_plan, solve_plan_with_exposed_value
from .sim import MineSim


def frac_from_tonnes(sim: MineSim, tonnes):
    """Convert planned tonnes per face into the simulator's dig fractions."""
    frac = np.zeros(sim.p.K)
    for f in range(sim.p.K):
        cap = sim.max_dig(f)
        frac[f] = 0.0 if cap <= 1e-9 else min(1.0, max(0.0, tonnes[f] / cap))
    return frac


# Tried: holding the plant when the projected pile grade is below break-even. It made both rules
# clearly worse (the idle pile sits off-band and keeps paying the band penalty), so it is off.
HOLD_BELOW_BREAKEVEN = False


def feed_level(sim: MineSim, T_proj: float, M_proj: float) -> int:
    """Run the plant as hard as the limits allow."""
    p = sim.p
    if HOLD_BELOW_BREAKEVEN and T_proj > 1.0:
        g_be = p.proc_cost / (p.planner_rev * sim.price[sim.t])
        if M_proj / T_proj < 1.02 * g_be:
            return 0
    return sim.feasible_level(T_proj, len(p.phi_levels) - 1)


class RichestFirst:
    """Naive rule of thumb: dig the best ore faces, strip waste only to reach ore,
    run the plant as hard as it allows. No look-ahead and no blending logic."""
    name = "richest_first"

    def act(self, sim: MineSim):
        p, m = sim.p, sim.mine
        scores = {}
        for f in range(p.K):
            s = sim.seg[f]
            if s >= p.N:
                continue
            if m.is_ore[f, s]:
                scores[f] = m.est_grade[f, s]
            else:
                nxt = [j for j in range(s + 1, p.N) if m.is_ore[f, j]]
                if nxt:
                    scores[f] = 0.5 * m.est_grade[f, nxt[0]]
        budget = sim.capacity()
        room = p.pile_cap - sim.pile_T
        frac = np.zeros(p.K)
        inflow = 0.0
        inflow_m = 0.0
        for f in sorted(scores, key=scores.get, reverse=True):
            s = sim.seg[f]
            amt = min(sim.max_dig(f), budget)
            if m.is_ore[f, s]:
                amt = min(amt, max(room - inflow, 0.0))
            if amt <= 0:
                continue
            frac[f] = amt / sim.max_dig(f)
            budget -= amt
            if m.is_ore[f, s]:
                inflow += amt
                inflow_m += amt * m.est_grade[f, s]
        level = feed_level(sim, sim.pile_T + inflow, sim.pile_M + inflow_m)
        return frac, level


class RollingMILP:
    """Plan H shifts ahead on estimates and forecasts, execute the first shift, re-plan."""

    def __init__(self, horizon=8, bias_correction=True, time_limit=20.0, rel_gap=0.01):
        self.H, self.bias, self.tl, self.gap = horizon, bias_correction, time_limit, rel_gap
        self.name = "rolling_milp" + ("_bias" if bias_correction else "")
        self.solve_times, self.gaps = [], []

    def build_spec(self, sim: MineSim) -> Spec:
        p, m, t = sim.p, sim.mine, sim.t
        H = min(self.H, p.T - t)
        tonn, grade, is_ore, cm = [], [], [], []
        for f in range(p.K):
            s0 = sim.seg[f]
            n = max(0, min(p.N - s0, H))
            if n == 0:
                tonn.append(np.zeros(0)); grade.append(np.zeros(0)); is_ore.append(np.zeros(0, bool)); cm.append(np.zeros(0))
                continue
            tt = m.tonn[f, s0:s0 + n].copy()
            tt[0] -= sim.dug[f]
            scale = np.exp(sim.bias(f)) if self.bias else 1.0
            tonn.append(tt); grade.append(m.est_grade[f, s0:s0 + n] * scale)
            is_ore.append(m.is_ore[f, s0:s0 + n]); cm.append(m.c_mine[f, s0:s0 + n])
        price = np.full(H, sim.price[t])
        cap = np.array([sim.capacity(t)] + [p.haul_cap * p.expected_avail * sim.scen.rain_fcst[t, min(t + k, p.T - 1)]
                                            for k in range(1, H)])
        return Spec(p, H, tonn, grade, is_ore, cm, sim.pile_T, sim.pile_M, price, cap, price[-1])

    def act(self, sim: MineSim):
        plan = solve_plan(self.build_spec(sim), self.tl, self.gap)
        self.solve_times.append(plan.solve_seconds); self.gaps.append(plan.gap)
        return frac_from_tonnes(sim, plan.dig[:, 0]), int(plan.level[0])


class RollingMILPLong:
    """Rolling MILP with longer horizon and terminal value for exposed ore."""

    def __init__(self, horizon=15, bias_correction=True, time_limit=15.0, rel_gap=0.01):
        self.H, self.bias, self.tl, self.gap = horizon, bias_correction, time_limit, rel_gap
        self.name = "rolling_milp_long" + ("_bias" if bias_correction else "")
        self.solve_times, self.gaps = [], []

    def build_spec(self, sim: MineSim) -> Spec:
        p, m, t = sim.p, sim.mine, sim.t
        H = min(self.H, p.T - t)
        # Use H+5 segments per face to see a bit beyond the horizon for terminal value
        # but NOT all remaining segments (that makes MILP too large)
        tonn, grade, is_ore, cm = [], [], [], []
        for f in range(p.K):
            s0 = sim.seg[f]
            n = max(0, min(p.N - s0, H + 5))  # Limited lookahead for tractability
            if n == 0:
                tonn.append(np.zeros(0)); grade.append(np.zeros(0)); is_ore.append(np.zeros(0, bool)); cm.append(np.zeros(0))
                continue
            tt = m.tonn[f, s0:s0 + n].copy()
            tt[0] -= sim.dug[f]
            scale = np.exp(sim.bias(f)) if self.bias else 1.0
            tonn.append(tt); grade.append(m.est_grade[f, s0:s0 + n] * scale)
            is_ore.append(m.is_ore[f, s0:s0 + n]); cm.append(m.c_mine[f, s0:s0 + n])
        price = np.full(H, sim.price[t])
        cap = np.array([sim.capacity(t)] + [p.haul_cap * p.expected_avail * sim.scen.rain_fcst[t, min(t + k, p.T - 1)]
                                            for k in range(1, H)])
        return Spec(p, H, tonn, grade, is_ore, cm, sim.pile_T, sim.pile_M, price, cap, price[-1])

    def act(self, sim: MineSim):
        plan = solve_plan_with_exposed_value(self.build_spec(sim), self.tl, self.gap)
        self.solve_times.append(plan.solve_seconds); self.gaps.append(plan.gap)
        return frac_from_tonnes(sim, plan.dig[:, 0]), int(plan.level[0])


def hindsight_spec(sim: MineSim) -> Spec:
    """Everything known in advance: true grades, true prices, true capacity."""
    p, m, sc = sim.p, sim.mine, sim.scen
    return Spec(p, p.T, [m.tonn[f].copy() for f in range(p.K)],
                [sc.true_grade[f].copy() for f in range(p.K)],
                [m.is_ore[f].copy() for f in range(p.K)], [m.c_mine[f].copy() for f in range(p.K)],
                0.0, 0.0, sc.price.copy(),
                np.array([p.haul_cap * sc.avail[t] * sc.rain_factor[t] for t in range(p.T)]),
                float(sc.price[-1]))


def solve_hindsight(sim: MineSim, time_limit=120.0, rel_gap=0.01) -> Plan:
    return solve_plan(hindsight_spec(sim), time_limit, rel_gap)


class ReplayPolicy:
    """Executes a stored plan open loop. Used to check that the MILP and the simulator agree."""
    name = "hindsight_replay"

    def __init__(self, plan: Plan):
        self.plan = plan

    def act(self, sim: MineSim):
        t = sim.t
        return frac_from_tonnes(sim, self.plan.dig[:, t]), int(self.plan.level[t])


def run_episode(policy, sim: MineSim):
    sim.reset()
    done = False
    while not done:
        _, done = sim.step(*policy.act(sim))
    return sim.profit


class BlendAwareGreedy:
    """Rule-based planner with a blend guard: richest ore first (grades corrected by what the
    face has delivered so far), never lets the projected pile grade exceed the band ceiling,
    strips waste only with spare haulage, runs the plant as hard as it allows."""
    name = "blend_greedy"

    def act(self, sim: MineSim):
        p, m = sim.p, sim.mine
        target = 0.5 * (p.band_lo + p.band_hi)
        budget = sim.capacity()
        T, M = sim.pile_T, sim.pile_M
        room = p.pile_cap - T
        frac = np.zeros(p.K)
        used = np.zeros(p.K)
        ore_faces = [f for f in range(p.K) if sim.seg[f] < p.N and m.is_ore[f, sim.seg[f]]]
        waste_faces = []
        for f in range(p.K):
            s = sim.seg[f]
            if s < p.N and not m.is_ore[f, s] and any(m.is_ore[f, j] for j in range(s + 1, p.N)):
                waste_faces.append(f)
        # ore: richest first, but never push the projected pile grade above the band ceiling
        for _ in range(p.K):
            best, best_score, best_amt = None, -np.inf, 0.0
            for f in ore_faces:
                amt = min(sim.max_dig(f) - used[f], budget, room)
                if amt <= 1.0:
                    continue
                est = m.est_grade[f, sim.seg[f]] * np.exp(sim.bias(f))
                proj = (M + amt * est) / (T + amt)
                score = est - 10.0 * max(0.0, proj - p.band_hi)
                if score > best_score:
                    best, best_score, best_amt = f, score, amt
            if best is None:
                break
            used[best] += best_amt
            budget -= best_amt; room -= best_amt
            T += best_amt; M += best_amt * m.est_grade[best, sim.seg[best]] * np.exp(sim.bias(best))
        # strip waste with whatever haulage is left
        for f in sorted(waste_faces, key=lambda f: -m.est_grade[f, min(p.N - 1, sim.seg[f] + 1)]):
            amt = min(sim.max_dig(f) - used[f], budget)
            if amt > 1.0:
                used[f] += amt; budget -= amt
        for f in range(p.K):
            cap = sim.max_dig(f)
            frac[f] = 0.0 if cap <= 1e-9 else min(1.0, used[f] / cap)
        level = feed_level(sim, T, M)
        return frac, level
