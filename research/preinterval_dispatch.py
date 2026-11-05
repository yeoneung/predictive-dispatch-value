"""Pre-observation commands, with zero-export safety as the only load feedback."""
import numpy as np
from numba import njit
from dispatch import limits,next_soc,interpolated,PRICE
from variable_dispatch import stage,action,backup

@njit(cache=True)
def expected_value(command,s,loads,weights,p,grid,value,b,G,lam,wear):
    out=0.
    for j in range(len(loads)):
        actual=min(command,loads[j])
        out+=weights[j]*(stage(actual,loads[j],p,G,lam,wear)+
                         interpolated(next_soc(s,actual,b),grid,value))
    return out

@njit(cache=True)
def command_action(s,loads,weights,p,grid,value,b,G,lam,wear):
    lo,hi=limits(s,b); hi=min(hi,np.max(loads))
    # The expected objective is affine between this union of breakpoints.
    candidates=np.empty(3+len(grid)+2*len(loads)); candidates[:3]=lo,hi,0.
    z=3
    for sn in grid:
        candidates[z]=(s-sn)*b[0]/(.25*b[2]) if sn>=s else (s-sn)*b[0]*b[3]/.25
        z+=1
    for load in loads:
        candidates[z]=load; candidates[z+1]=load-G; z+=2
    best=np.inf; chosen=0.
    for u in candidates:
        if lo<=u<=hi:
            q=expected_value(u,s,loads,weights,p,grid,value,b,G,lam,wear)
            if q<best:
                best=q; chosen=u
    return chosen,best

@njit(cache=True)
def command_backup(mean,p,errors,weights,cap,grid,value,b,G,lam,wear):
    loads=np.minimum(np.maximum(mean+errors,0.),cap)
    out=np.empty_like(value)
    for i in range(len(grid)):
        out[i]=command_action(grid[i],loads,weights,p,grid,value,b,G,lam,wear)[1]
    return out

@njit(cache=True)
def command_tables(base,prices,groups,ends,nodes,weights,cap,grid,b,G,lam,wear):
    n=len(base); table=np.empty((n+1,len(grid)))
    terminal=-PRICE*b[3]*b[0]*grid; table[n]=terminal
    for k in range(n-1,-1,-1):
        value=terminal if k+1==ends[k] else table[k+1]
        table[k]=command_backup(base[k],prices[k],nodes[groups[k]],weights,cap,grid,value,b,G,lam,wear)
    return table

@njit(cache=True)
def replay_commands(load,base,prices,groups,ends,nodes,weights,cap,grid,table,b,G,lam,wear,depth,matched=True):
    n=len(load); commands=np.zeros(n); a=commands.copy(); s=a.copy(); g=a.copy(); means=a.copy()
    terminal=-PRICE*b[3]*b[0]*grid; soc=.5
    for k in range(n):
        residual=0. if k==0 else load[k-1]-base[k-1]
        h=min(max(depth,1),ends[k]-k)
        value=terminal.copy() if k+h==ends[k] else table[k+h].copy()
        for j in range(h-1,0,-1):
            mean=min(max(base[k+j]+residual*np.exp(-(j+1)/4),0.),cap)
            if matched:
                value=command_backup(mean,prices[k+j],nodes[groups[k+j]],weights,cap,grid,value,b,G,lam,wear)
            else:
                value=backup(mean,prices[k+j],nodes[groups[k+j]],weights,cap,grid,value,b,G,lam,wear)
        mean=min(max(base[k]+residual*np.exp(-.25),0.),cap); means[k]=mean
        if matched:
            loads=np.minimum(np.maximum(mean+nodes[groups[k]],0.),cap)
            command=command_action(soc,loads,weights,prices[k],grid,value,b,G,lam,wear)[0]
        else:
            command=action(soc,mean,prices[k],grid,value,b,G,lam,wear)[0]
        actual=min(command,load[k])
        soc=next_soc(soc,actual,b)
        commands[k]=command; a[k]=actual; s[k]=soc; g[k]=load[k]-actual
    return commands,a,s,g,means

@njit(cache=True)
def rule_commands(load,base,prices,b,G,pars,buyday,sellday,cap,lag_available):
    # Original modes: -1 inactive, 0 threshold, 1 fixed prices, 2 daily quantiles.
    # A fifth parameter selects the reserve-family variant.
    mode,buy,sell,recharge=pars[:4]; reserve_family=len(pars)==5
    target=b[4]+(pars[4] if reserve_family else 0.)*(b[5]-b[4])
    n=len(load); commands=np.zeros(n); a=commands.copy(); s=a.copy(); g=a.copy(); means=a.copy(); soc=.5
    for k in range(n):
        residual=load[k-1]-base[k-1] if k>0 and lag_available[k] else 0.
        mean=min(max(base[k]+residual*np.exp(-.25),0.),cap); means[k]=mean
        lo,hi=limits(soc,b); hi=min(hi,mean); u=0.
        if mode>=0:
            if mean>G: u=min(mean-G,hi)
            if mode==0:
                if mean<=G: u=max(min(mean-recharge,0.),lo)
            else:
                cb=buy if mode==1 else buyday[k]; ds=sell if mode==1 else sellday[k]
                if reserve_family:
                    if prices[k]>=ds:
                        available=max(0.,(soc-target)*b[0]*b[3]/.25)
                        u=max(u,min(hi,available))
                    elif mean<=G:
                        if prices[k]<=cb: u=max(min(mean-recharge,0.),lo)
                        elif soc<target: u=max(min(mean-G,0.),lo,-(target-soc)*b[0]/(.25*b[2]))
                else:
                    if prices[k]>=ds: u=hi
                    elif prices[k]<=cb and mean<=G: u=max(min(mean-recharge,0.),lo)
        actual=min(u,load[k]); soc=next_soc(soc,actual,b)
        commands[k]=u; a[k]=actual; s[k]=soc; g[k]=load[k]-actual
    return commands,a,s,g,means
