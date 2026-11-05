"""Seven-site monthly-maximum rule/oracle anchor under common physical accounting."""
import json
from pathlib import Path
import numpy as np
from numba import njit
from scipy.optimize import Bounds,LinearConstraint,milp
from scipy.sparse import coo_matrix
from dispatch import limits,next_soc,PRICE,WEAR
from run import write
from inputs import load_split

ROOT=Path(__file__).resolve().parents[1]

def months(data):
    return np.unique(data['month'],return_inverse=True)[1]

@njit(cache=True)
def rule(load,month,b,target,recharge,track):
    a=np.zeros(len(load)); s=a.copy(); g=a.copy(); soc=.5; peak=0.
    for k in range(len(load)):
        if k==0 or month[k]!=month[k-1]: peak=0.
        threshold=max(target,peak) if track else target
        ref=max(recharge,peak) if track else recharge
        lo,hi=limits(soc,b)
        aa=0. if target<0 else min(max(load[k]-threshold,0.),hi) if load[k]>threshold else max(min(load[k]-ref,0.),lo)
        a[k]=min(aa,load[k]); soc=next_soc(soc,a[k],b)
        s[k]=soc; g[k]=load[k]-a[k]; peak=max(peak,g[k])
    return a,s,g

def bill(data,a,s,g,b,rate):
    previous=np.r_[.5,s[:-1]]
    expected=previous+.25*(b[2]*np.maximum(-a,0)-np.maximum(a,0)/b[3])/b[0]
    err=max(np.max(np.abs(expected-s)),np.max(np.abs(g-data['load_kw']+a)),max(0,b[4]-s.min(),s.max()-b[5],np.abs(a).max()-b[1],-g.min()))
    assert err<1e-7,err
    out=[]
    for month in dict.fromkeys(data['month'].tolist()):
        ix=np.flatnonzero(data['month']==month)
        energy=.25*PRICE*g[ix].sum(); fee=rate*g[ix].max(); wear=.25*WEAR*np.abs(a[ix]).sum()
        credit=PRICE*b[3]*b[0]*(s[ix[-1]]-previous[ix[0]])
        out.append(dict(month=month,energy_eur=float(energy),tariff_eur=float(fee),wear_eur=float(wear),credit_eur=float(credit),total_eur=float(energy+fee+wear-credit)))
    return dict(total_eur=sum(x['total_eur'] for x in out),months=out,physical_error=float(err))

def oracle(data,b,rate):
    load=data['load_kw']; mon=months(data); n=len(load); m=int(mon.max()+1)
    e,p,ec,ed,sl,sh=b; ix=np.arange(n)
    rr=np.r_[ix,ix,ix,ix[1:],n+ix,n+ix,2*n+ix,2*n+ix,2*n+ix]
    cc=np.r_[ix,n+ix,2*n+ix,2*n+ix[:-1],ix,n+ix,ix,n+ix,3*n+mon]
    vv=np.r_[np.full(n,-.25*ec),np.full(n,.25/ed),np.ones(n),-np.ones(n-1),np.ones(n),-np.ones(n),np.ones(n),-np.ones(n),-np.ones(n)]
    matrix=coo_matrix((vv,(rr,cc)),shape=(3*n,3*n+m)).tocsc()
    lower=np.r_[np.zeros(n),-load,np.full(n,-np.inf)]
    upper=np.r_[np.zeros(n),np.full(n,np.inf),-load]
    lower[0]=upper[0]=.5*e
    c=np.r_[np.full(n,.25*(PRICE+WEAR)),np.full(n,.25*(WEAR-PRICE)),np.zeros(n),np.full(m,rate)]
    c[3*n-1]=-PRICE*ed
    r=milp(c,bounds=Bounds(np.r_[np.zeros(2*n),np.full(n,sl*e),np.zeros(m)],np.r_[np.full(2*n,p),np.full(n,sh*e),np.full(m,np.inf)]),constraints=LinearConstraint(matrix,lower,upper),options={'presolve':True})
    assert r.success,r.message
    charge,discharge=r.x[:n],r.x[n:2*n]
    d=np.minimum(charge,discharge/(ec*ed))
    a=discharge-ec*ed*d-(charge-d)
    s=.5+np.cumsum(.25*(ec*np.maximum(-a,0)-np.maximum(a,0)/ed)/e)
    result=bill(data,a,s,load-a,b,rate)
    bound=r.fun+.25*PRICE*load.sum()+PRICE*ed*e*.5
    assert abs(result['total_eur']-bound)<1e-4
    result['lower_bound_eur']=float(bound)
    return result,a,s

def main():
    manifest=json.loads((ROOT/'data/manifest.json').read_text())
    root=ROOT/'monthly_anchor'; root.mkdir(exist_ok=True)
    for site,meta in manifest['sites'].items():
        train=load_split(meta,'train'); val=load_split(meta,'validation'); data=load_split(meta,'test')
        b=np.array(meta['battery']); training=[]
        for month in dict.fromkeys(train['month'].tolist()):
            ix=train['month']==month
            training.append({k:(v[ix] if k!='profile_kw' else v) for k,v in train.items()})
        th=meta['thresholds'][1]['threshold_kw']
        matched=.25*12.79*np.sum(train['load_kw']>th)/sum(x['load_kw'].max() for x in training)
        targets=np.quantile(train['load_kw'],[.5,.6,.7,.8,.85,.9,.95,.99])
        candidates=[(-1.,-1.,False)]+[(float(g),float(g*r),track) for g in targets for r in [.5,.75,1.] for track in [False,True]]
        for label,rate in [('reference',29.06),('matched_training',matched)]:
            out=root/f'{site}_{label}'; out.mkdir(exist_ok=True)
            if (out/'summary.json').exists(): continue
            scores=[]
            for pars in candidates:
                score=0.
                for split in [*training,val]:
                    a,s,g=rule(split['load_kw'],months(split),b,*pars)
                    score+=bill(split,a,s,g,b,rate)['total_eur']
                scores.append(score)
            selected=candidates[int(np.argmin(scores))]
            a,s,g=rule(data['load_kw'],months(data),b,*selected)
            r=bill(data,a,s,g,b,rate)
            with (out/'rule.npz').open('xb') as f: np.savez_compressed(f,action_kw=a,soc=s,grid_kw=g,utc_ns=data['utc_ns'])
            zero=np.zeros(len(g)); nob=bill(data,zero,np.full(len(g),.5),data['load_kw'],b,rate)
            o,oa,os=oracle(data,b,rate)
            with (out/'oracle.npz').open('xb') as f: np.savez_compressed(f,action_kw=oa,soc=os,grid_kw=data['load_kw']-oa,utc_ns=data['utc_ns'])
            summary=dict(site=site,variant=label,rate_eur_per_kw_month=float(rate),selected=selected,candidate_parameters=candidates,candidate_scores=scores,input_sha256=meta['sha256'],rule=r,oracle=o,no_battery=nob,
                         headroom_eur=r['total_eur']-o['lower_bound_eur'],fraction_of_available_savings=(nob['total_eur']-r['total_eur'])/(nob['total_eur']-o['lower_bound_eur']))
            write(out/'summary.json',summary)
            print(site,label,'rule',round(r['total_eur'],2),'oracle',round(o['total_eur'],2),'headroom',round(summary['headroom_eur'],2),flush=True)

if __name__=='__main__': main()
