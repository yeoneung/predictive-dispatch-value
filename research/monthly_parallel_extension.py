"""Complete monthly stochastic comparators without replacing earlier outputs."""
import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
import hashlib,json,os
from pathlib import Path
from time import perf_counter
import numpy as np
from inputs import load_split
from dispatch import PRICE,WEAR
from stochastic import fit_residual
from monthly_anchor import bill
from monthly_parallel_dispatch import backward,replay
from run import write,case_lock
ROOT=Path(__file__).resolve().parents[1]

def job(site,label):
    with case_lock('monthly_stochastic:'+site+':'+label): return run_job(site,label)

def run_job(site,label):
    from numba import set_num_threads
    set_num_threads(6)
    out=ROOT/f'extensions/monthly_stochastic/{site}_{label}'; out.mkdir(parents=True,exist_ok=True)
    if (out/'summary.json').exists(): return out.name,'preserved'
    meta=json.loads((ROOT/'data/manifest.json').read_text())['sites'][site]
    anchor=json.loads((ROOT/f'monthly_anchor/{site}_{label}/summary.json').read_text())
    train,val,data=[load_split(meta,k) for k in ['train','validation','test']]
    slots=np.r_[train['slot'],val['slot']]; loads=np.r_[train['load_kw'],val['load_kw']]
    profile=np.array([loads[slots==i].mean() for i in range(672)])
    nodes,weights=fit_residual(dict(slot=slots,load_kw=loads,profile_kw=profile))
    b=np.array(meta['battery']); cap=float(2*loads.max()); rate=anchor['rate_eur_per_kw_month']
    s=np.linspace(.1,.9,17); m=np.linspace(0,cap+b[1]+1,41)
    assert data['load_kw'].max()+b[1]<=m[-1]
    summary=dict(site=site,variant=label,ns=17,nm=41,battery=b.tolist(),rate=rate,profile_kw=profile.tolist(),
        nodes=nodes.tolist(),weights=weights.tolist(),forecast_cap_kw=cap,input_sha256=meta['sha256'],
        numba_threads=6,source_sha256={p:hashlib.sha256((ROOT/'research'/p).read_bytes()).hexdigest() for p in
            ['monthly_parallel_dispatch.py','monthly_parallel_extension.py','peak_dispatch.py','stochastic.py']},
        information='Observed current load; expected-minimum residual quadrature; no future actual loads')
    arrays={name:[np.zeros(len(data['load_kw'])) for _ in range(3)] for name in ['cached_dp','corrected_dp']}
    socs={name:.5 for name in arrays}; times={name:0. for name in arrays}; builds=0.
    terminal=np.broadcast_to((-PRICE*b[3]*b[0]*s)[:,None],(len(s),len(m))).copy()
    groups=(data['slot']//96>=5)*24+(data['slot']%96)//4
    for month in dict.fromkeys(data['month'].tolist()):
        ix=np.flatnonzero(data['month']==month); base=profile[data['slot'][ix]]
        start=perf_counter(); table=backward(base,groups[ix],nodes,weights,cap,s,m,terminal,b,PRICE,WEAR,rate)
        builds+=perf_counter()-start
        residual=0. if ix[0]==0 else data['load_kw'][ix[0]-1]-profile[data['slot'][ix[0]-1]]
        for name in arrays:
            start=perf_counter()
            a,ss,g=replay(data['load_kw'][ix],base,groups[ix],nodes,weights,socs[name],residual,s,m,table,b,PRICE,WEAR,rate,cap,1 if name=='cached_dp' else 16)
            times[name]+=perf_counter()-start; socs[name]=ss[-1]
            for target,arr in zip(arrays[name],[a,ss,g]): target[ix]=arr
        print(out.name,month,'online_s',round(sum(times.values()),1),'offline_s',round(builds,1),flush=True)
    for name,(a,ss,g) in arrays.items():
        result=bill(data,a,ss,g,b,rate)
        result.update(offline_seconds=builds,online_seconds=times[name],rule_saving_eur=anchor['rule']['total_eur']-result['total_eur'],oracle_gap_eur=result['total_eur']-anchor['oracle']['lower_bound_eur'])
        assert result['oracle_gap_eur']>=-1e-4
        with (out/f'{name}.npz').open('xb') as f: np.savez_compressed(f,action_kw=a,soc=ss,grid_kw=g,utc_ns=data['utc_ns'])
        summary[name]=result
    write(out/'summary.json',summary)
    return out.name,{k:summary[k]['rule_saving_eur'] for k in arrays}

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--workers',type=int,default=2); p.add_argument('--sites',default='all'); args=p.parse_args()
    os.environ['OMP_NUM_THREADS']='1'; os.environ['OPENBLAS_NUM_THREADS']='1'
    sites=list(json.loads((ROOT/'data/manifest.json').read_text())['sites']) if args.sites=='all' else args.sites.split(',')
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        fs=[pool.submit(job,s,v) for s in sites for v in ['reference','matched_training']]
        for f in as_completed(fs): print('COMPLETE',*f.result(),flush=True)
