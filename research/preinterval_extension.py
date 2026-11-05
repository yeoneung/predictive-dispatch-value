"""Matched information timing for the price experiment; preserve old outputs."""
import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter
import numpy as np
from inputs import load_split
from dispatch import PRICE,WEAR
from stochastic import fit_residual
from price_extension import day_ends,daily_quantiles,bill
from variable_dispatch import daily_tables,total
from preinterval_dispatch import command_tables,replay_commands,rule_commands
from run import write,case_lock

ROOT=Path(__file__).resolve().parents[1]

def read(path):
    return json.loads(path.read_text(encoding='utf-8'))

def prepare(folder):
    original=read(folder/'summary.json'); site=original['site']
    reserve=read(ROOT/'extensions/price_rules'/folder.name/'summary.json')
    meta=read(ROOT/'data/manifest.json')['sites'][site]
    splits={name:load_split(meta,name) for name in ['train','validation','test']}
    if original['regime']=='dayahead':
        z=np.load(ROOT/f'data/prices/{site}_dayahead.npz')
        prices={k:PRICE+z[k]-float(z['training_mean_eur_kwh']) for k in splits}
        for k,d in splits.items(): np.testing.assert_array_equal(z[k+'_utc_ns'],d['utc_ns'])
    else:
        high={k:((d['slot']%96>=32)&(d['slot']%96<80)).astype(float) for k,d in splits.items()}
        center=high['train'].mean(); prices={k:PRICE+original['spread']*(v-center) for k,v in high.items()}
    slots=np.r_[splits['train']['slot'],splits['validation']['slot']]
    loads=np.r_[splits['train']['load_kw'],splits['validation']['load_kw']]
    profile=np.array([loads[slots==i].mean() for i in range(672)])
    np.testing.assert_array_equal(profile,np.array(original['profile_kw']))
    nodes,weights=fit_residual(dict(slot=slots,load_kw=loads,profile_kw=profile))
    cap=float(2*loads.max())
    cuts={k:day_ends(d) for k,d in splits.items()}
    daily={k:{q:daily_quantiles(prices[k],cuts[k][1],q) for q in [.1,.25,.5,.75,.9]} for k in splits}
    # Arrays are constructed only from training/validation metadata and prices.
    candidates=original['candidates']+reserve['candidates']
    assert len(candidates)==(194 if original['tariff']=='hinge' else 98)
    return original,reserve,meta,splits,prices,profile,nodes,weights,cap,cuts,daily,candidates

def replay_rule(data,price,profile,b,G,pars,daily,cap):
    buy=daily[pars[1]] if pars[0]==2 else np.zeros(len(price))
    sell=daily[pars[2]] if pars[0]==2 else np.zeros(len(price))
    lag=np.r_[False,np.diff(data['utc_ns'])==900_000_000_000]
    return rule_commands(data['load_kw'],profile[data['slot']],price,b,G,np.array(pars),buy,sell,cap,lag)

def job(folder,ns):
    with case_lock(f'preinterval:{folder.name}:{ns}'):
        return run_job(folder,ns)

def run_job(folder,ns):
    out=ROOT/'extensions'/f'preinterval_s{ns}'/folder.name; out.mkdir(parents=True,exist_ok=True)
    if (out/'summary.json').exists(): return out.name,'preserved'
    original,reserve,meta,splits,prices,profile,nodes,weights,cap,cuts,daily,candidates=prepare(folder)
    b=np.array(meta['battery']); G=original['threshold']; lam=original['coefficient']; grid=np.linspace(.1,.9,ns)
    start=perf_counter(); scores=[]
    for pars in candidates:
        value=0.
        for name in ['train','validation']:
            d=splits[name]; p=prices[name]
            chunks=[np.flatnonzero(d['month']==m) for m in dict.fromkeys(d['month'].tolist())] if name=='train' else [np.arange(len(p))]
            for ix in chunks:
                subset={k:v[ix] for k,v in d.items() if k!='profile_kw'}
                daily_subset={q:v[ix] for q,v in daily[name].items()}
                u,a,s,g,f=replay_rule(subset,p[ix],profile,b,G,pars,daily_subset,cap)
                value+=total(subset['load_kw'],p[ix],a,s,b,G,lam,WEAR)
        scores.append(float(value))
    choice=int(np.argmin(scores)); selected=candidates[choice]
    summary=dict(site=original['site'],regime=original['regime'],spread=original['spread'],tariff=original['tariff'],
        grid_nodes=ns,battery=b.tolist(),threshold=G,coefficient=lam,selected=selected,selected_index=choice,
        candidates=candidates,candidate_scores=scores,frozen_selected=reserve['selected'],
        profile_kw=profile.tolist(),nodes=nodes.tolist(),weights=weights.tolist(),forecast_cap_kw=cap,
        input_sha256=meta['sha256'],rule_selection_seconds=perf_counter()-start,
        information='command before current mean load; current local day prices; zero-export safety clamp only',
        source_sha256={p:hashlib.sha256((ROOT/'research'/p).read_bytes()).hexdigest() for p in
                       ['preinterval_extension.py','preinterval_dispatch.py','variable_dispatch.py','price_extension.py','stochastic.py']})
    data=splits['test']; price=prices['test']; base=profile[data['slot']]
    groups=(data['slot']//96>=5)*24+(data['slot']%96)//4; ends=cuts['test'][0]
    def save(name,trajectory,offline=0.,online=0.):
        u,a,s,g,forecast=trajectory
        result=bill(data,price,a,s,g,b,G,lam)
        result.update(offline_seconds=offline,online_seconds=online,
                      clamp_intervals=int(np.sum(u-a>1e-7)),clamp_energy_kwh=float(.25*np.sum(np.maximum(u-a,0.))),
                      command_max_kw=float(np.max(u)),forecast_rmse_kw=float(np.sqrt(np.mean((forecast-data['load_kw'])**2))))
        np.testing.assert_allclose(a,np.minimum(u,data['load_kw']),atol=1e-10)
        path=out/f'{name}.npz'
        if not path.exists():
            with path.open('xb') as f:
                np.savez_compressed(f,command_kw=u,action_kw=a,soc=s,grid_kw=g,forecast_kw=forecast,
                                    price_eur_kwh=price,utc_ns=data['utc_ns'])
        else:
            old=np.load(path)
            for key,val in [('command_kw',u),('action_kw',a),('soc',s),('grid_kw',g)]: np.testing.assert_array_equal(old[key],val)
        assert result['total_eur']>=original['oracle']['lower_bound_eur']-2e-4
        summary[name]=result
    for name,pars in [('rule',selected),('frozen_rule',reserve['selected'])]:
        start=perf_counter(); traj=replay_rule(data,price,profile,b,G,pars,daily['test'],cap)
        save(name,traj,online=perf_counter()-start)
    for name,nd,wt,matched in [('stochastic',nodes,weights,True),('deterministic',np.zeros((48,1)),np.ones(1),True),
                               ('frozen_dp',nodes,weights,False)]:
        if ns!=41 and name!='stochastic': continue
        start=perf_counter()
        table=(command_tables if matched else daily_tables)(base,price,groups,ends,nd,wt,cap,grid,b,G,lam,WEAR)
        offline=perf_counter()-start; start=perf_counter()
        traj=replay_commands(data['load_kw'],base,price,groups,ends,nd,wt,cap,grid,table,b,G,lam,WEAR,16,matched)
        save(name,traj,offline,perf_counter()-start)
    summary['observed_rule_eur']=reserve['rule']['total_eur']
    summary['observed_stochastic_eur']=original['stochastic']['total_eur']
    summary['oracle_eur']=original['oracle']['lower_bound_eur']
    write(out/'summary.json',summary)
    months=len(summary['rule']['months'])
    return out.name,dict(saving_eur_per_month=(summary['rule']['total_eur']-summary['stochastic']['total_eur'])/months,
                         matched_online_seconds=summary['stochastic']['online_seconds'])

def main():
    p=argparse.ArgumentParser(); p.add_argument('--workers',type=int,default=3); p.add_argument('--grid',type=int,default=41)
    p.add_argument('--sites',default='all'); args=p.parse_args()
    os.environ['OMP_NUM_THREADS']='1'; os.environ['OPENBLAS_NUM_THREADS']='1'
    jobs=[]
    for path in sorted((ROOT/'extensions/prices').glob('*/summary.json')):
        r=read(path)
        if args.sites!='all' and r['site'] not in args.sites.split(','): continue
        if r['regime']=='tou' and r['spread'] not in [.2,.3]: continue
        if args.grid!=41 and r['tariff']!='hinge': continue
        jobs.append(path.parent)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        fs=[pool.submit(job,j,args.grid) for j in jobs]
        for f in as_completed(fs): print('COMPLETE',args.grid,*f.result(),flush=True)

if __name__=='__main__': main()
