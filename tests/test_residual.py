import numpy as np
from minerl import MineSim, synthetic_mine, make_scenario
from minerl.config import v4_params
from minerl.rules import DrillRule
from minerl.residual import ResidualRule, episode, fit_ridge


def test_residual_no_hidden_grade_leak_and_zero_weight():
    p=v4_params(T=10); m=synthetic_mine(3,p); sim=MineSim(m,make_scenario(m,p,4),p)
    theta=[.1,.5,.3,.7,.9,1.,1.,.7,1.]
    base=DrillRule(theta,False); rule=ResidualRule(theta,False,np.ones(8),0)
    np.testing.assert_allclose(base.act(sim)[0],rule.act(sim)[0])
    rule.weight=1; before=rule.act(sim); sim.scen.true_grade[~sim.revealed]*=3
    after=rule.act(sim); np.testing.assert_allclose(before[0],after[0]); assert before[1]==after[1]


def test_logged_labels_and_capacity():
    p=v4_params(T=10); m=synthetic_mine(3,p); sim=MineSim(m,make_scenario(m,p,4),p)
    rule=DrillRule([.1,.5,.3,.7,.9,1.,1.,.7,1.],False)
    _, rows=episode(sim,rule,True); assert rows
    x,y=zip(*rows); assert np.isfinite(fit_ridge(x,y)).all()
    assert all(r['dug'].sum()<=r['cap']+1e-6 and r['pile_T']<=p.pile_cap+1e-6 for r in sim.log)
