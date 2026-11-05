"""Strengthen price-aware baselines with pre-test selected peak reserves."""
import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
import hashlib
import json
import os
from pathlib import Path
import numpy as np
from numba import njit
from inputs import load_split
from dispatch import PRICE,WEAR,limits,next_soc
from variable_dispatch import total
from price_extension import day_ends,daily_quantiles,bill
from run import write

ROOT=Path(__file__).resolve().parents[1]

@njit(cache=True)
def reserve_rule(load,prices,b,G,pars,buyday,sellday):
    mode,buy,sell,recharge,reserve=pars
    soc=.5; a=np.zeros(len(load)); s=a.copy(); g=a.copy()
    target=b[4]+reserve*(b[5]-b[4])
    for k in range(len(load)):
        lo,hi=limits(soc,b); hi=min(hi,load[k]); aa=0.
        cb=buy if mode==1 else buyday[k]; ds=sell if mode==1 else sellday[k]
        # Peak shaving has priority; price-only discharge cannot use the reserve.
        if load[k]>G: aa=min(load[k]-G,hi)
        if prices[k]>=ds:
            available=max(0.,(soc-target)*b[0]*b[3]/.25)
            aa=max(aa,min(hi,available))
        elif load[k]<=G:
            if prices[k]<=cb: aa=max(min(load[k]-recharge,0.),lo)
            elif soc<target:
                aa=max(min(load[k]-G,0.),lo,-(target-soc)*b[0]/(.25*b[2]))
        soc=next_soc(soc,aa,b); a[k]=aa; s[k]=soc; g[k]=load[k]-aa
    return a,s,g

def job(folder):
    original=json.loads((folder/'summary.json').read_text()); site=original['site']
    out=ROOT/'extensions/price_rules'/folder.name; out.mkdir(parents=True,exist_ok=True)
    if (out/'summary.json').exists(): return folder.name,'preserved'
    meta=json.loads((ROOT/'data/manifest.json').read_text())['sites'][site]
    splits={name:load_split(meta,name) for name in ['train','validation','test']}
    b=np.array(meta['battery']); G=original['threshold']; lam=original['coefficient']; prices={}
    if original['regime']=='dayahead':
        z=np.load(ROOT/f'data/prices/{site}_dayahead.npz')
        prices={k:PRICE+z[k]-float(z['training_mean_eur_kwh']) for k in splits}
    else:
        high={k:((d['slot']%96>=32)&(d['slot']%96<80)).astype(float) for k,d in splits.items()}
        center=high['train'].mean(); prices={k:PRICE+original['spread']*(v-center) for k,v in high.items()}
    cuts={k:day_ends(d)[1] for k,d in splits.items()}
    daily={k:{q:daily_quantiles(prices[k],cuts[k],q) for q in [.1,.25,.5,.75,.9]} for k in splits}
    candidates=[p+[r] for p in original['candidates'] if p[0]>0 for r in [0.,.25,.5,.75,1.]]
    scores=[]
    for pars in candidates:
        score=0.
        for name in ['train','validation']:
            data=splits[name]; price=prices[name]
            chunks=[np.flatnonzero(data['month']==m) for m in dict.fromkeys(data['month'].tolist())] if name=='train' else [np.arange(len(price))]
            buy=daily[name][pars[1]] if pars[0]==2 else np.zeros(len(price))
            sell=daily[name][pars[2]] if pars[0]==2 else np.zeros(len(price))
            for ix in chunks:
                a,s,g=reserve_rule(data['load_kw'][ix],price[ix],b,G,np.array(pars),buy[ix],sell[ix])
                score+=total(data['load_kw'][ix],price[ix],a,s,b,G,lam,WEAR)
        scores.append(float(score))
    old=min(original['candidate_scores']); j=int(np.argmin(scores)); data=splits['test']
    if scores[j]<old:
        selected=candidates[j]; buy=daily['test'][selected[1]] if selected[0]==2 else np.zeros(len(prices['test']))
        sell=daily['test'][selected[2]] if selected[0]==2 else np.zeros(len(prices['test']))
        a,s,g=reserve_rule(data['load_kw'],prices['test'],b,G,np.array(selected),buy,sell)
        value=bill(data,prices['test'],a,s,g,b,G,lam); family='reserve'
    else:
        z=np.load(folder/'rule.npz'); a=z['action_kw']; s=z['soc']; g=z['grid_kw']
        selected=original['selected']; value=original['rule']; family='original'
    with (out/'trajectory.npz').open('xb') as f:
        np.savez_compressed(f,action_kw=a,soc=s,grid_kw=g,price_eur_kwh=prices['test'],utc_ns=data['utc_ns'])
    result=dict(site=site,regime=original['regime'],spread=original['spread'],tariff=original['tariff'],
                selected=selected,family=family,rule=value,candidates=candidates,scores=scores,original_best_score=old,
                source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                stochastic_saving_eur=value['total_eur']-original['stochastic']['total_eur'],
                rule_improvement_eur=original['rule']['total_eur']-value['total_eur'])
    write(out/'summary.json',result)
    return folder.name,{k:round(result[k],3) for k in ['stochastic_saving_eur','rule_improvement_eur']}

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--workers',type=int,default=2); args=p.parse_args()
    os.environ['OMP_NUM_THREADS']='1'; os.environ['OPENBLAS_NUM_THREADS']='1'
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        fs=[pool.submit(job,p.parent) for p in (ROOT/'extensions/prices').glob('*/summary.json')]
        for f in as_completed(fs): print('COMPLETE',*f.result(),flush=True)
