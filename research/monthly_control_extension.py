"""Matched-history running-peak DP on all seven measured sites."""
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
from monthly_anchor import bill
from peak_dispatch import backward,replay_month
from run import write

ROOT=Path(__file__).resolve().parents[1]

def job(site,label,ns,nm,methods,first_month=False):
    meta=json.loads((ROOT/'data/manifest.json').read_text())['sites'][site]
    anchor=json.loads((ROOT/f'monthly_anchor/{site}_{label}/summary.json').read_text())
    train=load_split(meta,'train'); val=load_split(meta,'validation'); data=load_split(meta,'test')
    slots=np.r_[train['slot'],val['slot']]; loads=np.r_[train['load_kw'],val['load_kw']]
    profile=np.array([loads[slots==i].mean() for i in range(672)])
    b=np.array(meta['battery']); cap=float(2*loads.max()); rate=anchor['rate_eur_per_kw_month']
    s=np.linspace(.1,.9,ns); m=np.linspace(0,cap+b[1]+1,nm)
    assert data['load_kw'].max()+b[1]<=m[-1]
    if first_month:
        mask=data['month']==data['month'][0]
        data={k:(v[mask] if k!='profile_kw' else v) for k,v in data.items()}
    suffix='_firstmonth' if first_month else ''
    out=ROOT/f'extensions/monthly_control/{site}_{label}_s{ns}_m{nm}{suffix}'; out.mkdir(parents=True,exist_ok=True)
    todo=[name for name in methods if not (out/f'{name}.json').exists()]
    if not todo: return out.name,'preserved'
    if not (out/'config.json').exists():
        write(out/'config.json',dict(site=site,variant=label,ns=ns,nm=nm,battery=b.tolist(),rate=rate,
                                    profile_kw=profile.tolist(),forecast_cap_kw=cap,input_sha256=meta['sha256'],
                                    source_sha256={p:hashlib.sha256((ROOT/'research'/p).read_bytes()).hexdigest() for p in ['peak_dispatch.py','monthly_control_extension.py']},
                                    information='Observed current mean; pooled-history forecast; no future actual loads'))
    arrays={name:[np.zeros(len(data['load_kw'])) for _ in range(3)] for name in todo}
    socs={name:.5 for name in todo}; times={name:0. for name in todo}; builds=0.
    terminal=np.broadcast_to((-PRICE*b[3]*b[0]*s)[:,None],(ns,nm)).copy()
    for month in dict.fromkeys(data['month'].tolist()):
        ix=np.flatnonzero(data['month']==month); base=profile[data['slot'][ix]]
        start=perf_counter(); table=backward(base,s,m,terminal,b,PRICE,WEAR,rate); builds+=perf_counter()-start
        residual=0. if ix[0]==0 else data['load_kw'][ix[0]-1]-profile[data['slot'][ix[0]-1]]
        for name in todo:
            start=perf_counter()
            a,ss,g=replay_month(data['load_kw'][ix],base,socs[name],residual,s,m,table,b,PRICE,WEAR,rate,cap,1 if name=='cached_dp' else 16)
            times[name]+=perf_counter()-start; socs[name]=ss[-1]
            for target,arr in zip(arrays[name],[a,ss,g]): target[ix]=arr
        print(out.name,month,'online_s',round(sum(times.values()),1),'offline_s',round(builds,1),flush=True)
    totals={}
    for name in todo:
        a,ss,g=arrays[name]; result=bill(data,a,ss,g,b,rate)
        result.update(offline_seconds=builds,online_seconds=times[name])
        if not first_month:
            result.update(rule_saving_eur=anchor['rule']['total_eur']-result['total_eur'],
                          oracle_gap_eur=result['total_eur']-anchor['oracle']['lower_bound_eur'])
            assert result['oracle_gap_eur']>=-1e-4
        with (out/f'{name}.npz').open('xb') as f: np.savez_compressed(f,action_kw=a,soc=ss,grid_kw=g,utc_ns=data['utc_ns'])
        write(out/f'{name}.json',result); totals[name]=result.get('rule_saving_eur',result['total_eur'])
    return out.name,totals

def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--workers',type=int,default=2)
    parser.add_argument('--ns',type=int,default=17); parser.add_argument('--nm',type=int,default=41)
    parser.add_argument('--sites',default='all'); parser.add_argument('--variants',default='reference,matched_training')
    parser.add_argument('--first-month',action='store_true')
    parser.add_argument('--methods',default='cached_dp,corrected_dp'); args=parser.parse_args()
    os.environ['OMP_NUM_THREADS']='1'; os.environ['OPENBLAS_NUM_THREADS']='1'
    sites=list(json.loads((ROOT/'data/manifest.json').read_text())['sites']) if args.sites=='all' else args.sites.split(',')
    jobs=[(site,label,args.ns,args.nm,args.methods.split(','),args.first_month) for site in sites for label in args.variants.split(',')]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures=[pool.submit(job,*args) for args in jobs]
        for f in as_completed(futures): print('COMPLETE',*f.result(),flush=True)

if __name__=='__main__': main()
