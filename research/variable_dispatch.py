"""Known-current-day price planning; future actual loads never enter planning."""
import numpy as np
from numba import njit
from dispatch import limits,next_soc,interpolated,PRICE,WEAR

@njit(cache=True)
def stage(a,load,p,threshold,lam,wear):
    grid=max(load-a,0.)
    return .25*(p*grid+wear*abs(a)+lam*max(grid-threshold,0.))

@njit(cache=True)
def action(s,load,p,grid,value,b,threshold,lam,wear):
    lo,hi=limits(s,b); hi=min(hi,load); best=np.inf; chosen=0.
    for a in (lo,hi,0.,load-threshold):
        if lo<=a<=hi:
            q=stage(a,load,p,threshold,lam,wear)+interpolated(next_soc(s,a,b),grid,value)
            if q<best: best=q; chosen=a
    for i in range(len(grid)):
        sn=grid[i]
        a=(s-sn)*b[0]/(.25*b[2]) if sn>=s else (s-sn)*b[0]*b[3]/.25
        if lo<a<hi:
            q=stage(a,load,p,threshold,lam,wear)+value[i]
            if q<best: best=q; chosen=a
    return chosen,best

@njit(cache=True)
def backup(mean,p,errors,weights,cap,grid,value,b,threshold,lam,wear):
    out=np.zeros_like(value)
    for j in range(len(weights)):
        load=min(max(mean+errors[j],0.),cap)
        for i in range(len(grid)):
            out[i]+=weights[j]*action(grid[i],load,p,grid,value,b,threshold,lam,wear)[1]
    return out

@njit(cache=True)
def daily_tables(base,prices,groups,ends,nodes,weights,cap,grid,b,threshold,lam,wear):
    n=len(base); table=np.empty((n+1,len(grid)))
    terminal=-PRICE*b[3]*b[0]*grid; table[n]=terminal
    for k in range(n-1,-1,-1):
        value=terminal if k+1==ends[k] else table[k+1]
        table[k]=backup(base[k],prices[k],nodes[groups[k]],weights,cap,grid,value,b,threshold,lam,wear)
    return table

@njit(cache=True)
def replay(load,base,prices,groups,ends,nodes,weights,cap,grid,table,b,threshold,lam,wear,depth):
    n=len(load); a=np.zeros(n); s=a.copy(); g=a.copy(); soc=.5
    terminal=-PRICE*b[3]*b[0]*grid
    for k in range(n):
        residual=0. if k==0 else load[k-1]-base[k-1]
        h=min(max(depth,1),ends[k]-k)
        value=terminal.copy() if k+h==ends[k] else table[k+h].copy()
        for j in range(h-1,0,-1):
            mean=min(max(base[k+j]+residual*np.exp(-(j+1)/4),0.),cap)
            value=backup(mean,prices[k+j],nodes[groups[k+j]],weights,cap,grid,value,b,threshold,lam,wear)
        aa=action(soc,load[k],prices[k],grid,value,b,threshold,lam,wear)[0]
        soc=next_soc(soc,aa,b); a[k]=aa; s[k]=soc; g[k]=load[k]-aa
    return a,s,g

@njit(cache=True)
def rule(load,prices,b,threshold,pars,buy_day,sell_day):
    # mode -1 inactive; 0 ordinary threshold; 1 fixed prices; 2 daily quantiles.
    mode,buy,sell,recharge=pars
    n=len(load); a=np.zeros(n); s=a.copy(); g=a.copy(); soc=.5
    for k in range(n):
        lo,hi=limits(soc,b); hi=min(hi,load[k]); aa=0.
        if mode>=0:
            if load[k]>threshold: aa=min(load[k]-threshold,hi)
            if mode==0:
                if load[k]<=threshold: aa=max(min(load[k]-recharge,0.),lo)
            else:
                cb=buy if mode==1 else buy_day[k]
                ds=sell if mode==1 else sell_day[k]
                if prices[k]>=ds: aa=hi
                elif prices[k]<=cb and load[k]<=threshold: aa=max(min(load[k]-recharge,0.),lo)
        soc=next_soc(soc,aa,b); a[k]=aa; s[k]=soc; g[k]=load[k]-aa
    return a,s,g

@njit(cache=True)
def total(load,prices,a,s,b,threshold,lam,wear):
    value=0.
    for k in range(len(load)): value+=stage(a[k],load[k],prices[k],threshold,lam,wear)
    return value-PRICE*b[3]*b[0]*(s[-1]-.5)
