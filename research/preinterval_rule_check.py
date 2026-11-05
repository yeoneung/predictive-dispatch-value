"""Past-selected forecast-quantile rule sensitivity; never test-select a rule."""
import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
import hashlib
import os
from pathlib import Path
from time import perf_counter
import numpy as np
from preinterval_extension import ROOT,read,prepare
from preinterval_dispatch import rule_commands
from variable_dispatch import total
from price_extension import bill
from dispatch import WEAR
from run import write,case_lock

LEVELS=[None,.10,.50,.75,.90,.95]

def shifted_forecast(data,profile,nodes,weights,level,cap):
    base=profile[data['slot']]; mean=base.copy()
    lag=np.r_[False,np.diff(data['utc_ns'])==900_000_000_000]
    mean[1:]+=np.where(lag[1:],np.exp(-.25)*(data['load_kw'][:-1]-base[:-1]),0.)
    mean=np.clip(mean,0,cap)
    if level is not None:
        idx=min(int(np.searchsorted(np.cumsum(weights),level,side='left')),len(weights)-1)
        group=(data['slot']//96>=5)*24+(data['slot']%96)//4
        mean=np.clip(mean+nodes[group,idx],0,cap)
    return mean

def simulate(data,p,forecast,b,G,pars,daily,cap):
    buy=daily[pars[1]] if pars[0]==2 else np.zeros(len(p))
    sell=daily[pars[2]] if pars[0]==2 else np.zeros(len(p))
    return rule_commands(data['load_kw'],forecast,p,b,G,np.array(pars),buy,sell,cap,np.zeros(len(p),dtype=np.bool_))

def job(folder):
    with case_lock('preinterval_rule:'+folder.name):
        return run_job(folder)

def run_job(folder):
    out=ROOT/'extensions/preinterval_quantile_rules'/folder.name; out.mkdir(parents=True,exist_ok=True)
    if (out/'summary.json').exists(): return folder.name,'preserved'
    orig,reserve,meta,splits,prices,profile,nodes,weights,cap,cuts,daily,candidates=prepare(folder)
    b=np.array(meta['battery']); G=orig['threshold']; lam=orig['coefficient']; scores=[]
    start=perf_counter()
    for level in LEVELS:
        episodes=[]
        for name in ['train','validation']:
            d=splits[name]; p=prices[name]
            chunks=[np.flatnonzero(d['month']==m) for m in dict.fromkeys(d['month'].tolist())] if name=='train' else [np.arange(len(p))]
            for ix in chunks:
                sub={k:v[ix] for k,v in d.items() if k!='profile_kw'}
                f=shifted_forecast(sub,profile,nodes,weights,level,cap)
                episodes.append((sub,p[ix],f,{q:v[ix] for q,v in daily[name].items()}))
        for pars in candidates:
            value=0.
            for d,p,f,dq in episodes:
                u,a,s,g,forecast=simulate(d,p,f,b,G,pars,dq,cap)
                value+=total(d['load_kw'],p,a,s,b,G,lam,WEAR)
            scores.append(float(value))
    j=int(np.argmin(scores)); level=LEVELS[j//len(candidates)]; pars=candidates[j%len(candidates)]
    d=splits['test']; p=prices['test']; f=shifted_forecast(d,profile,nodes,weights,level,cap)
    u,a,s,g,f=simulate(d,p,f,b,G,pars,daily['test'],cap)
    result=bill(d,p,a,s,g,b,G,lam)
    with (out/'trajectory.npz').open('xb') as stream:
        np.savez_compressed(stream,command_kw=u,action_kw=a,soc=s,grid_kw=g,forecast_kw=f,
                            price_eur_kwh=p,utc_ns=d['utc_ns'])
    summary=dict(site=orig['site'],regime=orig['regime'],spread=orig['spread'],tariff=orig['tariff'],
                 forecast_quantile=level,selected=pars,selected_index=j,scores=scores,levels=LEVELS,
                 candidates_per_level=len(candidates),rule=result,selection_seconds=perf_counter()-start,
                 source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    write(out/'summary.json',summary)
    return folder.name,dict(quantile=level,cost_eur=result['total_eur'])

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--workers',type=int,default=2); args=p.parse_args()
    os.environ['OMP_NUM_THREADS']='1'; os.environ['OPENBLAS_NUM_THREADS']='1'
    folders=[]
    for path in sorted((ROOT/'extensions/prices').glob('*/summary.json')):
        r=read(path)
        if r['regime']=='tou' and r['spread'] not in [.2,.3]: continue
        folders.append(path.parent)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for f in as_completed([pool.submit(job,folder) for folder in folders]): print('COMPLETE',*f.result(),flush=True)
