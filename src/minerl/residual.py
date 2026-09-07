"""Observable grade residual learning on top of the existing rule."""
import numpy as np
from .rules import DrillRule


def features(sim, f, s, belief):
    log = sim.rev_log[f]
    near = min(log, key=lambda j: abs(j-s)) if log else None
    return np.array([1., np.log(max(belief, 1e-6)), len(log)/sim.p.N,
                     np.mean(list(log.values())) if log else 0.,
                     log[near] if log else 0., abs(near-s)/sim.p.N if log else 1.,
                     s/sim.p.N, float(bool(log))])


class ResidualRule(DrillRule):
    def __init__(self, theta, drilling, coef, weight):
        super().__init__(theta, drilling)
        self.coef, self.weight = np.asarray(coef), weight

    def belief(self, sim, f, s):
        base = super().belief(sim, f, s)
        if sim.revealed[f,s] or base <= 0.1:
            return base
        return base * np.exp(np.clip(self.weight * (features(sim,f,s,base) @ self.coef), -1., 1.))


def fit_ridge(x, y):
    x, y = np.asarray(x), np.asarray(y)
    return np.linalg.solve(x.T @ x + 10 * np.eye(x.shape[1]), x.T @ y)


def episode(sim, rule, collect=False):
    rows = []
    while sim.t < sim.p.T:
        pending = {}
        if collect:
            for f in range(sim.p.K):
                for s in range(sim.seg[f], sim.p.N):
                    if not sim.revealed[f,s] and sim.mine.est_grade[f,s] > .1:
                        b = rule.belief(sim,f,s)
                        pending[f,s] = (features(sim,f,s,b), b)
        action = rule.act(sim)
        sim.step(*action)
        for (f,s),(x,b) in pending.items():
            if sim.revealed[f,s]:
                rows.append((x, np.log(max(sim.scen.true_grade[f,s],1e-6)/b)))
    return sim.profit, rows
