"""Continuous-action DP and independent LP/MILP for matched interval tariffs.

Tariff tuple: kind (0 step,1 capped ramp,2 hinge), G kW, W kW, coefficient.
For the hinge, coefficient is EUR/kWh of excess; otherwise it is EUR/hour.
"""
from functools import lru_cache
from time import perf_counter
import numpy as np
from numba import njit
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix

DT, PRICE, WEAR = .25,.2213,.0375

@njit(cache=True)
def limits(s,b):
    return -min(b[1],(b[5]-s)*b[0]/(DT*b[2])),min(b[1],(s-b[4])*b[0]*b[3]/DT)

@njit(cache=True)
def next_soc(s,a,b):
    return s+DT*(b[2]*max(-a,0)-max(a,0)/b[3])/b[0]

@njit(cache=True)
def fee(g,t):
    if t[0] == 0:
        return DT*t[3]*(g>t[1])
    if t[0] == 1:
        return DT*t[3]*min(max((g-t[1])/t[2],0.),1.)
    return DT*t[3]*max(g-t[1],0.)

@njit(cache=True)
def interpolated(s,grid,value):
    i = min(max(int((s-grid[0])/(grid[1]-grid[0])),0),len(grid)-2)
    u = (s-grid[i])/(grid[i+1]-grid[i])
    return value[i]+u*(value[i+1]-value[i])

@njit(cache=True)
def stage(a,load,t,wear=WEAR):
    g = max(load-a,0.)
    # Exact boundary candidate is compared in action coordinates to avoid
    # cancellation in load-(load-G). No finite-width smoothing is introduced.
    charge = DT*t[3]*(a < load-t[1]) if t[0] == 0 else fee(g,t)
    return DT*(PRICE*g+wear*abs(a))+charge

@njit(cache=True)
def action(s,load,grid,value,b,t,wear=WEAR):
    lo,hi = limits(s,b)
    hi = min(hi,load)
    best,chosen = np.inf,0.
    for a in (lo,hi,0.,load-t[1],load-t[1]-t[2]):
        if lo <= a <= hi:
            q = stage(a,load,t,wear)+interpolated(next_soc(s,a,b),grid,value)
            if q < best:
                best,chosen = q,a
    for i in range(len(grid)):
        sn = grid[i]
        a = (s-sn)*b[0]/(DT*b[2]) if sn >= s else (s-sn)*b[0]*b[3]/DT
        if lo < a < hi:
            q = stage(a,load,t,wear)+value[i]
            if q < best:
                best,chosen = q,a
    return chosen,best

@njit(cache=True)
def backup(load,grid,value,b,t,wear=WEAR):
    out = np.empty_like(value)
    for i in range(len(grid)):
        out[i] = action(grid[i],load,grid,value,b,t,wear)[1]
    return out

@njit(cache=True)
def backward(load,grid,b,t,wear=WEAR):
    values = np.empty((len(load)+1,len(grid)))
    values[-1] = -PRICE*b[3]*b[0]*grid
    for k in range(len(load)-1,-1,-1):
        values[k] = backup(load[k],grid,values[k+1],b,t,wear)
    return values

@njit(cache=True)
def forecast(base,k,h,residual,cap):
    out = base[k:k+h].copy()
    for j in range(h):
        out[j] = min(max(out[j]+(residual*np.exp(-(j+1)/4) if j<16 else 0.),0.),cap)
    return out

@njit(cache=True)
def rule_action(s,load,b,t,parameters):
    recharge,shave_width,mode = parameters
    lo,hi = limits(s,b)
    excess = load-t[1]
    if excess > 0:
        if mode == 0:
            return min(excess,hi)
        if excess <= min(hi,shave_width):
            return excess
        return lo if mode == 2 else 0.
    return max(min(load-recharge,0.),lo)

@njit(cache=True)
def run_rule(load,b,t,parameters,wear=WEAR,feedback=True,base=None,cap=1e9):
    n = len(load)
    a,s,g = np.zeros(n),np.zeros(n),np.zeros(n)
    soc = .5
    for k in range(n):
        observed = load[k]
        if not feedback:
            residual = 0. if k==0 else load[k-1]-base[k-1]
            observed = min(max(base[k]+residual*np.exp(-.25),0.),cap)
        a[k] = min(rule_action(soc,observed,b,t,parameters),load[k])
        soc = next_soc(soc,a[k],b)
        s[k] = soc
        g[k] = load[k]-a[k]
    return a,s,g

@njit(cache=True)
def cost(a,s,load,b,t,wear=WEAR):
    out = 0.
    for k in range(len(load)):
        out += stage(a[k],load[k],t,wear)
    return out-PRICE*b[3]*b[0]*(s[-1]-.5)

@njit(cache=True)
def replay(load,base,starts,ends,grid,table,b,t,depth,mode,cap,wear=WEAR):
    """mode0 target tracking, mode1 commanded power, mode2 observed-load recourse.

    mode2 is the primary shared idealized observed-load model; mode1 is the
    strict pre-interval power-command sensitivity. Neither sees future loads.
    depth0 cached, depth16 corrected, depth-16/ -96 terminal-only lookahead.
    """
    n = len(load)
    a,s,g = np.zeros(n),np.zeros(n),np.zeros(n)
    soc = .5
    terminal = -PRICE*b[3]*b[0]*grid
    for k in range(n):
        residual = 0. if k==0 else load[k-1]-base[k-1]
        h = min(max(abs(depth),1),ends[k]-k)
        f = forecast(base,k,h,residual,cap)
        value = terminal.copy() if depth < 0 or k+h==ends[k] else table[k+h].copy()
        for j in range(h-1,0,-1):
            value = backup(f[j],grid,value,b,t,wear)
        input_load = load[k] if mode==2 else f[0]
        command = action(soc,input_load,grid,value,b,t,wear)[0]
        lo,hi = limits(soc,b)
        if mode==0:
            target = max(f[0]-command,0.)
            if abs(target-t[1])<1e-10:
                target = t[1]
            actual = min(max(load[k]-target,lo),hi)
        else:
            actual = min(command,load[k])
        a[k] = actual
        soc = next_soc(soc,actual,b)
        s[k],g[k] = soc,load[k]-actual
    return a,s,g

@lru_cache(maxsize=32)
def structure(n,kind):
    # charge, discharge, stored energy, tariff epigraph, binary if required.
    t = np.arange(n)
    rows = np.r_[t,t,t,t[1:],n+t,n+t,2*n+t,2*n+t,2*n+t]
    cols = np.r_[t,n+t,2*n+t,2*n+t[:-1],t,n+t,t,n+t,3*n+t]
    vals = np.r_[np.zeros(n),np.zeros(n),np.ones(n),-np.ones(n-1),np.ones(n),-np.ones(n),np.ones(n),-np.ones(n),-np.ones(n)]
    return rows,cols,vals

def solve(load,soc,b,t,wear=WEAR,time_limit=None,relax=False):
    """Independent sparse LP/MILP; lower_bound includes the objective constants."""
    begin = perf_counter()
    load = np.asarray(load,dtype=float)
    n,kind = len(load),int(t[0])
    e,p,ec,ed,sl,sh = b
    rows,cols,vals = [x.copy() for x in structure(n,kind)]
    vals[:n],vals[n:2*n] = -DT*ec,DT/ed
    count = 4*n if kind==2 else 5*n
    lo = np.r_[np.zeros(2*n),np.full(n,sl*e),np.zeros(count-3*n)]
    hi = np.r_[np.full(2*n,p),np.full(n,sh*e),np.full(count-3*n,np.inf)]
    obj = np.r_[np.full(n,DT*(PRICE+wear)),np.full(n,DT*(wear-PRICE)),np.zeros(count-2*n)]
    obj[3*n-1] = -PRICE*ed
    integrality = np.zeros(count,dtype=int)
    lower = np.r_[np.zeros(n),-load,np.full(n,-np.inf)]
    upper = np.r_[np.zeros(n),np.full(n,np.inf),t[1]-load]
    lower[0] = upper[0] = e*soc
    if kind==0:
        # epigraph unused; binary activates the duration fee.
        hi[3*n:4*n] = 0.
        rows = np.r_[rows,2*n+np.arange(n)]
        cols = np.r_[cols,4*n+np.arange(n)]
        vals = np.r_[vals,-np.maximum(load+p-t[1],0.)]
        obj[4*n:] = DT*t[3]
    elif kind==1:
        hi[3*n:4*n] = t[2]
        obj[3*n:4*n] = DT*t[3]/t[2]
        obj[4*n:] = DT*t[3]
        rows = np.r_[rows,2*n+np.arange(n)]
        cols = np.r_[cols,4*n+np.arange(n)]
        vals = np.r_[vals,-np.maximum(load+p-t[1],0.)]
    else:
        obj[3*n:] = DT*t[3]
    if kind != 2:
        integrality[4*n:] = 0 if relax else 1
        hi[4*n:] = 1.
    matrix = coo_matrix((vals,(rows,cols)),shape=(3*n,count)).tocsc()
    options = {'mip_rel_gap':1e-8,'presolve':True}
    if time_limit is not None:
        options['time_limit'] = time_limit
    result = milp(obj,integrality=integrality,bounds=Bounds(lo,hi),constraints=LinearConstraint(matrix,lower,upper),options=options)
    constant = DT*PRICE*load.sum()+PRICE*ed*e*soc
    bound = getattr(result,'mip_dual_bound',None)
    if result.success and bound is None:
        bound = result.fun
    output = dict(status=int(result.status),success=bool(result.success),seconds=perf_counter()-begin,
                  lower_bound=None if bound is None else float(bound+constant),message=str(result.message))
    if result.x is not None:
        c,d = result.x[:n],result.x[n:2*n]
        simultaneous = float(np.max(np.minimum(c,d)))
        # Any time-limited incumbent may contain simultaneous flow. Cancel a
        # state-neutral pair: (dc,dd)=(delta,eta_c*eta_d*delta). This preserves
        # stored energy while reducing import and throughput for monotone tariffs.
        delta = np.minimum(c,d/(ec*ed))
        cc,dd = c-delta,d-ec*ed*delta
        actions = dd-cc
        # Recover exact tariff-boundary actions from solver feasibility tolerance.
        # This affects at most 1e-7 kW per command and is checked against all
        # physical constraints after reconstructing SOC, not treated as free power.
        boundary = load-t[1]
        snap = np.abs(actions-boundary)<1e-7
        actions[snap] = boundary[snap]
        cc,dd = np.maximum(-actions,0),np.maximum(actions,0)
        states = soc+np.cumsum(DT*(ec*cc-dd/ed)/e)
        physical = max(0.,float(sl-states.min()),float(states.max()-sh),float(np.max(np.abs(actions))-p),float(np.max(actions-load)))
        output.update(raw_simultaneous_kw=simultaneous,boundary_roundoff_recoveries=int(snap.sum()),physical_residual=physical,
                      solver_incumbent_objective=float(result.fun+constant),
                      solver_gap=float(getattr(result,'mip_gap',0.) or 0.))
        if physical < 2e-6:
            actual = sum(stage(actions[k],load[k],t,wear) for k in range(n))-PRICE*ed*e*(states[-1]-soc)
            output.update(action=actions,soc=states,objective=float(actual),
                          recovered_gap_eur=None if output['lower_bound'] is None else float(actual-output['lower_bound']))
    return output
