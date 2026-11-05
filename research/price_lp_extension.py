"""Uncapped certainty-equivalent LP with matched pre-interval information."""
import argparse,hashlib,os
from concurrent.futures import ProcessPoolExecutor,as_completed
from functools import lru_cache
from time import perf_counter
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix
from dispatch import PRICE,WEAR,limits,next_soc
from preinterval_extension import ROOT,prepare,read
from price_extension import bill
from run import write,case_lock

@lru_cache(maxsize=101)
def structure(n,b):
    e,p,ec,ed,sl,sh=b; t=np.arange(n)
    eq=coo_matrix((np.r_[np.full(n,-.25*ec),np.full(n,.25/ed),np.ones(n),-np.ones(n-1)],
        (np.r_[t,t,t,t[1:]],np.r_[t,n+t,2*n+t,2*n+t[:-1]])),shape=(n,4*n)).tocsc()
    ub=coo_matrix((np.r_[-np.ones(n),np.ones(n),np.ones(n),-np.ones(n),-np.ones(n)],
        (np.r_[t,t,n+t,n+t,n+t],np.r_[t,n+t,t,n+t,3*n+t])),shape=(2*n,4*n)).tocsc()
    bounds=np.array([(0,p)]*(2*n)+[(sl*e,sh*e)]*n+[(0,np.inf)]*n,dtype=float)
    return eq,ub,bounds

def action(load,prices,soc,b,G,lam,details=False):
    assert np.min(prices)>0
    n=len(load); eq,ub,bounds=structure(n,tuple(b)); rhs=np.zeros(n); rhs[0]=soc*b[0]
    c=np.r_[.25*(prices+WEAR),.25*(WEAR-prices),np.zeros(n),np.full(n,.25*lam)]
    c[3*n-1]=-PRICE*b[3]
    r=linprog(c,A_eq=eq,b_eq=rhs,A_ub=ub,b_ub=np.r_[load,G-load],bounds=bounds,method='highs',
        options={'primal_feasibility_tolerance':1e-8,'dual_feasibility_tolerance':1e-8})
    assert r.success,r.message
    assert np.max(np.minimum(r.x[:n],r.x[n:2*n]))<1e-6
    aa=r.x[n]-r.x[0]; lo,hi=limits(soc,b)
    assert lo-1e-6<=aa<=min(hi,load[0])+1e-6
    aa=min(max(aa,lo),hi,load[0])
    if details: return aa,r.fun+.25*np.dot(prices,load)+PRICE*b[3]*b[0]*soc,r.x
    return aa

def replay(load,base,prices,ends,cap,b,G,lam):
    n=len(load); u=np.zeros(n); a=u.copy(); s=u.copy(); g=u.copy(); means=u.copy(); soc=.5
    for k in range(n):
        end=ends[k]; f=base[k:end].copy(); h=min(16,len(f))
        residual=0. if k==0 else load[k-1]-base[k-1]
        f[:h]=np.clip(f[:h]+residual*np.exp(-(np.arange(h)+1)/4),0.,cap)
        u[k]=action(f,prices[k:end],soc,b,G,lam); means[k]=f[0]
        a[k]=min(u[k],load[k]); soc=next_soc(soc,a[k],b); s[k]=soc; g[k]=load[k]-a[k]
    return u,a,s,g,means

def job(folder):
    with case_lock('price_lp:'+folder.name): return run_job(folder)

def run_job(folder):
    out=ROOT/'extensions/price_lp'/folder.name; out.mkdir(parents=True,exist_ok=True)
    if (out/'summary.json').exists(): return out.name,'preserved'
    original,reserve,meta,splits,prices,profile,nodes,weights,cap,cuts,daily,candidates=prepare(folder)
    data=splits['test']; b=np.array(meta['battery']); G=original['threshold']; lam=original['coefficient']
    start=perf_counter()
    u,a,s,g,f=replay(data['load_kw'],profile[data['slot']],prices['test'],cuts['test'][0],cap,b,G,lam)
    seconds=perf_counter()-start; result=bill(data,prices['test'],a,s,g,b,G,lam)
    assert result['total_eur']>=original['oracle']['lower_bound_eur']-2e-4
    result.update(site=original['site'],regime=original['regime'],spread=original['spread'],tariff=original['tariff'],
        battery=b.tolist(),threshold=G,coefficient=lam,forecast_cap_kw=cap,profile_kw=profile.tolist(),
        input_sha256=meta['sha256'],source_sha256={p:hashlib.sha256((ROOT/'research'/p).read_bytes()).hexdigest() for p in
            ['price_lp_extension.py','preinterval_extension.py','price_extension.py']},
        total_seconds=seconds,mean_seconds=seconds/len(a),solver='HiGHS LP; no time limit',
        information='Pre-interval command; current-day prices; 16-step lag-residual prefix, pooled-profile tail',
        clamp_intervals=int(np.sum(u-a>1e-7)),clamp_energy_kwh=float(.25*np.sum(u-a)))
    with (out/'trajectory.npz').open('xb') as stream:
        np.savez_compressed(stream,command_kw=u,action_kw=a,soc=s,grid_kw=g,forecast_kw=f,price_eur_kwh=prices['test'],utc_ns=data['utc_ns'])
    write(out/'summary.json',result)
    return out.name,dict(total_eur=result['total_eur'],seconds=seconds)

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--workers',type=int,default=3); p.add_argument('--sites',default='all'); args=p.parse_args()
    os.environ['OMP_NUM_THREADS']='1'; os.environ['OPENBLAS_NUM_THREADS']='1'
    folders=[]
    for path in sorted((ROOT/'extensions/preinterval_s41').glob('*/summary.json')):
        if args.sites!='all' and read(path)['site'] not in args.sites.split(','): continue
        folders.append(ROOT/'extensions/prices'/path.parent.name)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        fs=[pool.submit(job,f) for f in folders]
        for f in as_completed(fs): print('COMPLETE',*f.result(),flush=True)
