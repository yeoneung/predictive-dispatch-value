"""Cross prices with no peak fee/linear excess, retaining price-aware rules."""
import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter
import numpy as np
from scipy.optimize import Bounds,LinearConstraint,milp
from scipy.sparse import coo_matrix
from inputs import load_split
from dispatch import PRICE,WEAR
from stochastic import fit_residual
from variable_dispatch import daily_tables,replay,rule,total
from run import write

ROOT=Path(__file__).resolve().parents[1]

def day_ends(data):
    # Consecutive local calendar slots mark day boundaries; DST hours remain
    # represented by actual UTC quarters in the continuous validation/test data.
    weekdays=data['slot']//96
    # A repeated hour at autumn DST is NOT a new day. Changes in weekday
    # identify local midnight; source gaps mark independent training fragments.
    boundary=(weekdays[1:]!=weekdays[:-1]) | (np.diff(data['utc_ns'])>900_000_000_000)
    cuts=np.r_[0,np.flatnonzero(boundary)+1,len(weekdays)]
    ends=np.empty(len(weekdays),dtype=np.int64)
    for l,r in zip(cuts[:-1],cuts[1:]): ends[l:r]=r
    return ends,cuts

def daily_quantiles(prices,cuts,q):
    out=np.empty(len(prices))
    for l,r in zip(cuts[:-1],cuts[1:]): out[l:r]=np.quantile(prices[l:r],q)
    return out

def bill(data,prices,a,s,g,b,G,lam,wear=WEAR):
    previous=np.r_[.5,s[:-1]]
    expected=previous+.25*(b[2]*np.maximum(-a,0)-np.maximum(a,0)/b[3])/b[0]
    error=max(np.max(np.abs(s-expected)),np.max(np.abs(g-data['load_kw']+a)),
              max(0.,np.abs(a).max()-b[1],b[4]-s.min(),s.max()-b[5],-g.min()))
    assert error<2e-6,error
    rows=[]
    for month in dict.fromkeys(data['month'].tolist()):
        ix=np.flatnonzero(data['month']==month)
        energy=.25*np.sum(prices[ix]*g[ix]); fee=.25*lam*np.maximum(g[ix]-G,0).sum()
        wear_cost=.25*wear*np.abs(a[ix]).sum(); credit=PRICE*b[3]*b[0]*(s[ix[-1]]-previous[ix[0]])
        rows.append(dict(month=month,energy_eur=float(energy),tariff_eur=float(fee),wear_eur=float(wear_cost),
                         credit_eur=float(credit),total_eur=float(energy+fee+wear_cost-credit)))
    result=dict(total_eur=sum(r['total_eur'] for r in rows),months=rows,physical_error=float(error))
    assert abs(result['total_eur']-total(data['load_kw'],prices,a,s,b,G,lam,wear))<1e-5
    return result

def oracle(data,prices,b,G,lam):
    load=data['load_kw']; n=len(load); ix=np.arange(n); e,p,ec,ed,sl,sh=b
    rr=np.r_[ix,ix,ix,ix[1:],n+ix,n+ix,2*n+ix,2*n+ix,2*n+ix]
    cc=np.r_[ix,n+ix,2*n+ix,2*n+ix[:-1],ix,n+ix,ix,n+ix,3*n+ix]
    vv=np.r_[np.full(n,-.25*ec),np.full(n,.25/ed),np.ones(n),-np.ones(n-1),np.ones(n),-np.ones(n),np.ones(n),-np.ones(n),-np.ones(n)]
    matrix=coo_matrix((vv,(rr,cc)),shape=(3*n,4*n)).tocsc()
    lower=np.r_[np.zeros(n),-load,np.full(n,-np.inf)]; upper=np.r_[np.zeros(n),np.full(n,np.inf),G-load]
    lower[0]=upper[0]=.5*e
    c=np.r_[.25*(prices+WEAR),.25*(WEAR-prices),np.zeros(n),np.full(n,.25*lam)]
    c[3*n-1]=-PRICE*ed
    result=milp(c,bounds=Bounds(np.r_[np.zeros(2*n),np.full(n,sl*e),np.zeros(n)],np.r_[np.full(2*n,p),np.full(n,sh*e),np.full(n,np.inf)]),
                constraints=LinearConstraint(matrix,lower,upper),options={'presolve':True})
    assert result.success,result.message
    charge,discharge=result.x[:n],result.x[n:2*n]
    d=np.minimum(charge,discharge/(ec*ed)); a=discharge-ec*ed*d-(charge-d)
    s=.5+np.cumsum(.25*(ec*np.maximum(-a,0)-np.maximum(a,0)/ed)/e); g=load-a
    bound=float(result.fun+.25*np.sum(prices*load)+PRICE*ed*e*.5)
    physical=bill(data,prices,a,s,g,b,G,lam)
    assert abs(physical['total_eur']-bound)<1e-4
    return dict(**physical,lower_bound_eur=bound),a,s,g

def job(site,regime,tariff,spread,ns=41):
    meta=json.loads((ROOT/'data/manifest.json').read_text())['sites'][site]
    splits={name:load_split(meta,name) for name in ['train','validation','test']}
    b=np.array(meta['battery']); th=next(x for x in meta['thresholds'] if x['quantile']==.9)
    G=th['threshold_kw'] if tariff=='hinge' else 1e9
    lam=12.79*th['hinge_per_kw'] if tariff=='hinge' else 0.
    category='prices' if ns==41 else f'price_grid{ns}'
    folder=ROOT/f'extensions/{category}/{site}_{regime}{spread:g}_{tariff}'; folder.mkdir(parents=True,exist_ok=True)
    if (folder/'summary.json').exists(): return folder.name,'preserved'
    prices={}
    if regime=='dayahead':
        source=np.load(ROOT/f'data/prices/{site}_dayahead.npz')
        for name,data in splits.items():
            np.testing.assert_array_equal(source[f'{name}_utc_ns'],data['utc_ns'])
            prices[name]=PRICE+source[name]-float(source['training_mean_eur_kwh'])
    else:
        high={k:((d['slot']%96>=32)&(d['slot']%96<80)).astype(float) for k,d in splits.items()}
        center=high['train'].mean()
        prices={k:PRICE+spread*(v-center) for k,v in high.items()}
    assert min(v.min() for v in prices.values())>0,'Negative prices need an explicit complementarity treatment'
    slots=np.r_[splits['train']['slot'],splits['validation']['slot']]
    loads=np.r_[splits['train']['load_kw'],splits['validation']['load_kw']]
    profile=np.array([loads[slots==i].mean() for i in range(672)])
    nodes,weights=fit_residual(dict(slot=slots,load_kw=loads,profile_kw=profile))
    cap=float(2*loads.max()); grid=np.linspace(.1,.9,ns)
    cuts={k:day_ends(d) for k,d in splits.items()}
    qvalues=[.1,.25,.5,.75,.9]
    daily={k:{q:daily_quantiles(prices[k],cuts[k][1],q) for q in qvalues} for k in splits}
    past_prices=np.r_[prices['train'],prices['validation']]
    pq={q:float(np.quantile(past_prices,q)) for q in qvalues}
    candidates=[[-1.,0.,0.,0.],[0.,0.,0.,G]]
    for qbuy in [.1,.25,.5]:
        for qsell in [.5,.75,.9]:
            if qbuy>=qsell: continue
            for recharge in ([G,1e9] if tariff=='hinge' else [1e9]):
                candidates.extend([[1.,pq[qbuy],pq[qsell],recharge],[2.,qbuy,qsell,recharge]])
    scores=[]; start=perf_counter()
    for pars in candidates:
        value=0.
        for name in ['train','validation']:
            data=splits[name]; price=prices[name]
            # Training episodes are separate months because quality filtering can leave gaps.
            chunks=[np.flatnonzero(data['month']==month) for month in dict.fromkeys(data['month'].tolist())] if name=='train' else [np.arange(len(price))]
            buy=daily[name][pars[1]] if pars[0]==2 else np.zeros(len(price))
            sell=daily[name][pars[2]] if pars[0]==2 else np.zeros(len(price))
            for ix in chunks:
                a,s,g=rule(data['load_kw'][ix],price[ix],b,G,np.array(pars),buy[ix],sell[ix])
                value+=total(data['load_kw'][ix],price[ix],a,s,b,G,lam,WEAR)
        scores.append(float(value))
    selected=candidates[int(np.argmin(scores))]
    data=splits['test']; price=prices['test']; base=profile[data['slot']]
    groups=(data['slot']//96>=5)*24+(data['slot']%96)//4
    summary=dict(site=site,regime=regime,spread=spread,tariff=tariff,grid_nodes=ns,battery=b.tolist(),threshold=G,coefficient=lam,
                 selected=selected,candidates=candidates,candidate_scores=scores,input_sha256=meta['sha256'],
                 price_min=float(price.min()),price_max=float(price.max()),price_mean=float(price.mean()),
                 rule_selection_seconds=perf_counter()-start,profile_kw=profile.tolist(),
                 known_price_horizon='current local calendar day only; no next-day publication assumption',
                 source_sha256={p:hashlib.sha256((ROOT/'research'/p).read_bytes()).hexdigest() for p in ['variable_dispatch.py','price_extension.py']})
    def save(name,a,s,g,result=None):
        if result is None: result=bill(data,price,a,s,g,b,G,lam)
        path=folder/f'{name}.npz'
        if not path.exists():
            with path.open('xb') as f: np.savez_compressed(f,action_kw=a,soc=s,grid_kw=g,price_eur_kwh=price,utc_ns=data['utc_ns'])
        summary[name]=result
    buy=daily['test'][selected[1]] if selected[0]==2 else np.zeros(len(price))
    sell=daily['test'][selected[2]] if selected[0]==2 else np.zeros(len(price))
    a,s,g=rule(data['load_kw'],price,b,G,np.array(selected),buy,sell); save('rule',a,s,g)
    save('no_battery',np.zeros(len(price)),np.full(len(price),.5),data['load_kw'].copy())
    for name,nd,wt in [('deterministic',np.zeros((48,1)),np.ones(1)),('stochastic',nodes,weights)]:
        start=perf_counter(); table=daily_tables(base,price,groups,cuts['test'][0],nd,wt,cap,grid,b,G,lam,WEAR)
        offline=perf_counter()-start; start=perf_counter()
        a,s,g=replay(data['load_kw'],base,price,groups,cuts['test'][0],nd,wt,cap,grid,table,b,G,lam,WEAR,16)
        result=bill(data,price,a,s,g,b,G,lam); result.update(offline_seconds=offline,online_seconds=perf_counter()-start)
        save(name,a,s,g,result)
    result,a,s,g=oracle(data,price,b,G,lam); save('oracle',a,s,g,result)
    for name in ['rule','deterministic','stochastic','no_battery']:
        assert summary[name]['total_eur']>=summary['oracle']['lower_bound_eur']-1e-4
    write(folder/'summary.json',summary)
    return folder.name,{name:round(summary['rule']['total_eur']-summary[name]['total_eur'],3) for name in ['deterministic','stochastic','oracle']}

def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--workers',type=int,default=2)
    parser.add_argument('--regimes',default='tou'); parser.add_argument('--sites',default='all')
    parser.add_argument('--grid',type=int,default=41); parser.add_argument('--spreads',default='0,0.1,0.2,0.3')
    parser.add_argument('--tariffs',default='none,hinge'); args=parser.parse_args()
    os.environ['OMP_NUM_THREADS']='1'; os.environ['OPENBLAS_NUM_THREADS']='1'
    sites=list(json.loads((ROOT/'data/manifest.json').read_text())['sites']) if args.sites=='all' else args.sites.split(',')
    jobs=[]
    for regime in args.regimes.split(','):
        for site in sites:
            if regime=='dayahead' and not (ROOT/f'data/prices/{site}_dayahead.npz').exists(): continue
            for spread in (list(map(float,args.spreads.split(','))) if regime=='tou' else [0.]):
                for tariff in args.tariffs.split(','): jobs.append((site,regime,tariff,spread,args.grid))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures=[pool.submit(job,*args) for args in jobs]
        for f in as_completed(futures): print('COMPLETE',*f.result(),flush=True)

if __name__=='__main__': main()
