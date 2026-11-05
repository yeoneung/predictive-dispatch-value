"""Battery size sensitivity, with strong rules and independently solved bounds."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter
import numpy as np
from inputs import load_split
from dispatch import solve,run_rule,cost,PRICE,WEAR
from run import choose_rule,summarize,write
from rule_robustness import apply_piece
from monthly_anchor import rule as peak_rule, bill as peak_bill, oracle as peak_oracle,months

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'extensions/size'

def episodes(train,val):
    pieces=[]
    for month in dict.fromkeys(train['month'].tolist()):
        ix=train['month']==month
        pieces.append({k:(v if k=='profile_kw' else v[ix]) for k,v in train.items()})
    return pieces+[val]

def interval_rule(train,val,b,t,cap):
    _,candidates=choose_rule(val,b,t,cap,2,WEAR)
    chunks=episodes(train,val)[:-1]
    for c in candidates:
        for piece in chunks:
            load=piece['load_kw']
            if c['parameters'] is None:
                a=np.zeros(len(load)); s=np.full(len(load),.5)
            else:
                a,s,_=apply_piece(load,b,t,np.array(c['parameters']),.5)
            c['cost_eur']+=float(cost(a,s,load,b,t))
    return min(candidates,key=lambda x:x['cost_eur']),candidates

def save_trajectory(folder,name,a,s,g,data):
    path=folder/f'{name}.npz'
    if not path.exists():
        with path.open('xb') as f:
            np.savez_compressed(f,action_kw=a,soc=s,grid_kw=g,utc_ns=data['utc_ns'])

def job(site,ratio,hours,kind,seconds):
    manifest=json.loads((ROOT/'data/manifest.json').read_text())
    meta=manifest['sites'][site]
    label=['step','ramp','hinge','monthly'][kind]
    folder=OUT/f'{site}_p{ratio:g}_h{hours:g}_{label}'
    folder.mkdir(parents=True,exist_ok=True)
    if (folder/'summary.json').exists():
        return folder.name,'preserved'
    train=load_split(meta,'train'); val=load_split(meta,'validation'); data=load_split(meta,'test')
    b=np.array(meta['battery']); b[1]*=ratio/.25; b[0]=hours*b[1]
    start=perf_counter()
    summary=dict(site=site,power_ratio=ratio,duration_hours=hours,battery=b.tolist(),
                 tariff=label,input_sha256=meta['sha256'],
                 source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    if kind==3:
        targets=np.quantile(train['load_kw'],[.5,.6,.7,.8,.85,.9,.95,.99])
        candidates=[(-1.,-1.,False)]+[(float(g),float(g*r),track) for g in targets for r in [.5,.75,1.] for track in [False,True]]
        scores=[]
        for pars in candidates:
            score=0.
            for piece in episodes(train,val):
                a,s,g=peak_rule(piece['load_kw'],months(piece),b,*pars)
                score+=peak_bill(piece,a,s,g,b,29.06)['total_eur']
            scores.append(score)
        pars=candidates[int(np.argmin(scores))]
        a,s,g=peak_rule(data['load_kw'],months(data),b,*pars)
        summary['rule']=peak_bill(data,a,s,g,b,29.06)
        summary['selected']=pars; summary['candidate_scores']=scores
        summary['candidate_parameters']=candidates
        save_trajectory(folder,'rule',a,s,g,data)
        oracle,aa,ss=peak_oracle(data,b,29.06)
        summary['oracle']=oracle
        save_trajectory(folder,'oracle',aa,ss,data['load_kw']-aa,data)
        lower=oracle['lower_bound_eur']; upper=oracle['total_eur']
    else:
        th=next(x for x in meta['thresholds'] if x['quantile']==.9)
        coef=12.79*([1,th['ramp_multiplier'],th['hinge_per_kw']][kind])
        t=np.array([kind,th['threshold_kw'],th['width_kw'],coef])
        selected,candidates=interval_rule(train,val,b,t,meta['forecast_cap_kw'])
        summary.update(parameters=t.tolist(),selected=selected,candidates=candidates)
        for name,pars in [('rule',selected['parameters']),('canonical',[t[1],b[1],0.])]:
            if pars is None:
                a=np.zeros(len(data['load_kw'])); s=np.full(len(a),.5); g=data['load_kw'].copy()
            else:
                a,s,g=apply_piece(data['load_kw'],b,t,np.array(pars),.5)
            summary[name]=summarize(data,a,s,g,b,t,WEAR,0.,0.)
            save_trajectory(folder,name,a,s,g,data)
        oracle=solve(data['load_kw'],.5,b,t,time_limit=seconds if kind!=2 else None)
        if 'action' in oracle:
            aa,ss=oracle.pop('action'),oracle.pop('soc')
            save_trajectory(folder,'oracle',aa,ss,data['load_kw']-aa,data)
        summary['oracle']=oracle
        lower=oracle['lower_bound']; upper=oracle.get('objective')
        rho=b[2]*b[3]; alpha=PRICE*(1-rho)+WEAR
        summary['K_eur']=float(alpha*b[0]*(b[5]-b[4])/b[2])
        summary['hinge_condition']=bool(kind==2 and t[3]>=WEAR+alpha/rho)
        if kind==2:
            gap=summary['canonical']['total_eur']-lower
            assert -.0001<=gap<=summary['K_eur']+.0001,(site,ratio,hours,gap,summary['K_eur'])
            summary['canonical_gap_eur']=gap
    r=summary['rule']['total_eur']
    summary['headroom_lower_eur']=None if upper is None else max(0.,r-upper)
    summary['headroom_upper_eur']=None if lower is None else r-lower
    if lower is not None: assert lower<=r+.0001,(folder,lower,r)
    summary['wall_seconds']=perf_counter()-start
    write(folder/'summary.json',summary)
    return folder.name,dict(headroom_lower=summary['headroom_lower_eur'],headroom_upper=summary['headroom_upper_eur'],seconds=summary['wall_seconds'])

def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--workers',type=int,default=3)
    parser.add_argument('--seconds',type=float,default=20)
    parser.add_argument('--kinds',default='2,3'); parser.add_argument('--sites',default='all')
    args=parser.parse_args()
    os.environ['OMP_NUM_THREADS']='1'; os.environ['OPENBLAS_NUM_THREADS']='1'
    sites=list(json.loads((ROOT/'data/manifest.json').read_text())['sites']) if args.sites=='all' else args.sites.split(',')
    jobs=[(site,p,h,k,args.seconds) for site in sites for p in [.25,.5,1.] for h in [1.,2.,4.] for k in map(int,args.kinds.split(','))]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures=[pool.submit(job,*j) for j in jobs]
        for f in as_completed(futures): print(*f.result(),flush=True)

if __name__=='__main__': main()
