"""Uncapped, continuous-action 24-hour LP-MPC on matched monthly data."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix
from inputs import load_split
from dispatch import PRICE, WEAR, next_soc, limits
from monthly_anchor import bill
from run import write

ROOT=Path(__file__).resolve().parents[1]

@lru_cache(maxsize=96)
def structure(n,b):
    e,p,ec,ed,sl,sh=b; t=np.arange(n)
    eq=coo_matrix((np.r_[np.full(n,-.25*ec),np.full(n,.25/ed),np.ones(n),-np.ones(n-1)],
                   (np.r_[t,t,t,t[1:]],np.r_[t,n+t,2*n+t,2*n+t[:-1]])),shape=(n,3*n+1)).tocsc()
    ub=coo_matrix((np.r_[np.ones(n),-np.ones(n),-np.ones(n),-np.ones(n),np.ones(n)],
                   (np.r_[t,t,t,n+t,n+t],np.r_[t,n+t,np.full(n,3*n),t,n+t])),shape=(2*n,3*n+1)).tocsc()
    bounds=np.array([(0,p)]*(2*n)+[(sl*e,sh*e)]*n+[(0,np.inf)],dtype=float)
    return eq,ub,bounds

def action(load,soc,peak,b,rate):
    n=len(load); eq,ub,bounds=structure(n,tuple(b)); bounds=bounds.copy(); bounds[-1,0]=peak
    rhs=np.zeros(n); rhs[0]=soc*b[0]
    c=np.r_[np.full(n,.25*(PRICE+WEAR)),np.full(n,.25*(WEAR-PRICE)),np.zeros(n),rate]
    c[3*n-1]=-PRICE*b[3]
    result=linprog(c,A_eq=eq,b_eq=rhs,A_ub=ub,b_ub=np.r_[-load,load],bounds=bounds,method='highs',
                   options={'primal_feasibility_tolerance':1e-8,'dual_feasibility_tolerance':1e-8})
    assert result.success,result.message
    assert np.max(np.minimum(result.x[:n],result.x[n:2*n]))<1e-6
    aa=result.x[n]-result.x[0]; lo,hi=limits(soc,b)
    assert lo-1e-6<=aa<=min(hi,load[0])+1e-6
    return min(max(aa,lo),hi,load[0])

def job(site,label):
    out=ROOT/f'extensions/monthly_lp/{site}_{label}'; out.mkdir(parents=True,exist_ok=True)
    if (out/'summary.json').exists(): return out.name,'preserved'
    meta=json.loads((ROOT/'data/manifest.json').read_text())['sites'][site]
    anchor=json.loads((ROOT/f'monthly_anchor/{site}_{label}/summary.json').read_text())
    train=load_split(meta,'train'); val=load_split(meta,'validation'); data=load_split(meta,'test')
    slots=np.r_[train['slot'],val['slot']]; loads=np.r_[train['load_kw'],val['load_kw']]
    profile=np.array([loads[slots==i].mean() for i in range(672)]); base=profile[data['slot']]
    b=np.array(meta['battery']); cap=2*loads.max(); rate=anchor['rate_eur_per_kw_month']
    a=np.zeros(len(base)); s=a.copy(); g=a.copy(); soc=.5; times=[]
    for month in dict.fromkeys(data['month'].tolist()):
        ix=np.flatnonzero(data['month']==month); end=ix[-1]+1; peak=0.
        for k in ix:
            start=perf_counter(); h=min(96,end-k)
            residual=0. if k==0 else data['load_kw'][k-1]-base[k-1]
            forecast=np.clip(base[k:k+h]+residual*np.exp(-(np.arange(h)+1)/4),0,cap)
            forecast[0]=data['load_kw'][k]
            aa=action(forecast,soc,peak,b,rate); times.append(perf_counter()-start)
            soc=next_soc(soc,aa,b); a[k]=aa; s[k]=soc; g[k]=data['load_kw'][k]-aa; peak=max(peak,g[k])
        print(out.name,month,'seconds',round(sum(times),1),flush=True)
    result=bill(data,a,s,g,b,rate)
    result.update(site=site,variant=label,rate=rate,horizon=96,solver='HiGHS LP; no time limit',
                  mean_seconds=float(np.mean(times)),total_seconds=sum(times),
                  source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  input_sha256=meta['sha256'],profile_kw=profile.tolist(),
                  rule_saving_eur=anchor['rule']['total_eur']-result['total_eur'],
                  oracle_gap_eur=result['total_eur']-anchor['oracle']['lower_bound_eur'])
    assert result['oracle_gap_eur']>=-1e-4
    with (out/'trajectory.npz').open('xb') as f: np.savez_compressed(f,action_kw=a,soc=s,grid_kw=g,utc_ns=data['utc_ns'])
    write(out/'summary.json',result)
    return out.name,result['rule_saving_eur']

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--workers',type=int,default=2); args=p.parse_args()
    os.environ['OMP_NUM_THREADS']='1'; os.environ['OPENBLAS_NUM_THREADS']='1'
    sites=json.loads((ROOT/'data/manifest.json').read_text())['sites']
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        fs=[pool.submit(job,site,label) for site in sites for label in ['reference','matched_training']]
        for f in as_completed(fs): print('COMPLETE',*f.result(),flush=True)
