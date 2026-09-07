"""Run frozen V5 protocol; requires only numpy and existing mine data."""
import json, sys, csv
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from minerl import MineSim, make_scenario, load_minelib_mine
from minerl.config import v4_params
from minerl.rules import DrillRule
from minerl.residual import ResidualRule, fit_ridge, episode

def main():
    p=v4_params(); mine=load_minelib_mine(str(ROOT/'data/minelib/newman1/newman1.blocks'),p)
    specs={n:json.loads((ROOT/'results/v4'/f'{n}.json').read_text()) for n in ('no_drill_rule','drill_rule','info_oracle_rule')}
    def run(n, seed, coef=None, weight=0, collect=False):
        d=specs[n]; q=v4_params(drill=False,info_oracle=True) if n=='info_oracle_rule' else p
        sc=make_scenario(mine,p,seed,grade_sigma=(.5,.8)[seed%2]); sim=MineSim(mine,sc,q)
        rule=DrillRule(d['theta'],d['drilling']) if coef is None else ResidualRule(d['theta'],d['drilling'],coef,weight)
        return episode(sim,rule,collect)
    names=('no_drill_rule','drill_rule'); logs=[]
    for seed in range(81000,81120):
        for n in names: logs.extend(run(n,seed,collect=True)[1])
    train_count=len(logs); x,y=zip(*logs); coef=fit_ridge(x,y)
    candidates=[(n,w) for n in names for w in (0,.5,1)]
    val={f'{n}:{w}':float(np.mean([run(n,s,coef,w)[0] for s in range(82000,82040)])) for n,w in candidates}
    baseline=max([(n,0) for n in names],key=lambda a:val[f'{a[0]}:{a[1]}']); chosen=max(candidates,key=lambda a:val[f'{a[0]}:{a[1]}'])
    rows=[]; pred=[]
    for s in range(83000,83080):
        b, logs=run(baseline[0],s,collect=True); pred.extend(logs)
        a=run(chosen[0],s,coef,chosen[1])[0]; oracle=run('info_oracle_rule',s)[0]
        rows.append((s,(.5,.8)[s%2],b,a,oracle))
    x,y=map(np.asarray,zip(*pred)); rng=np.random.default_rng(42); stats={}
    for sig in (.5,.8):
        z=np.array([r[2:] for r in rows if r[1]==sig]); d=z[:,1]-z[:,0]; ci=np.percentile(rng.choice(d,(10000,len(d))).mean(axis=1),[2.5,97.5]); pct=100*d.mean()/z[:,0].mean()
        stats[str(sig)]={'baseline':float(z[:,0].mean()),'augmented':float(z[:,1].mean()),'oracle_reference':float(z[:,2].mean()),'difference':float(d.mean()),'ci95':ci.tolist(),'pct':float(pct),'loss_rates':(z<0).mean(axis=0).tolist(),'pass':bool(ci[0]>0 and pct>=3)}
    out=ROOT/'results/v5'; out.mkdir(exist_ok=True)
    result=dict(train_labels=train_count, coefficients=coef.tolist(),validation=val,baseline=baseline,chosen=chosen,test_prediction_rmse_baseline=float(np.sqrt(np.mean(y*y))),test_prediction_rmse_corrected=float(np.sqrt(np.mean((y-np.clip(x@coef,-1,1))**2))),test=stats,rl_gate='not evaluated: requires stronger sequential optimizer comparison')
    result['test_labels']=len(y)
    (out/'summary.json').write_text(json.dumps(result,indent=2)); print(json.dumps(result,indent=2))
    with (out/'paired.csv').open('w') as f:
        w=csv.writer(f); w.writerow(['seed','sigma','baseline','augmented','oracle_reference']); w.writerows(rows)
if __name__=='__main__': main()
