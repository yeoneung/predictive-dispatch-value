"""Residual-quadrature DP with observed-load recourse and running peak."""
import numpy as np
from numba import njit,prange
from dispatch import next_soc
from peak_dispatch import backup,exact_action

@njit(cache=True,parallel=True)
def expected_backup(mean,errors,weights,cap,s,m,w,b,price,wear,rate):
    out=np.zeros_like(w)
    # Different state cells are independent. Each cell retains the original
    # scenario accumulation order and the original exact-action evaluator.
    for i in prange(len(s)):
        for j in range(len(m)):
            for q in range(len(weights)):
                net=min(max(mean+errors[q],0.),cap)
                out[i,j]+=weights[q]*exact_action(s[i],m[j],net,s,m,w,b,price,wear,rate)[1]
    return out

@njit(cache=True)
def backward(base,groups,nodes,weights,cap,s,m,terminal,b,price,wear,rate):
    table=np.empty((len(base)+1,len(s),len(m))); table[-1]=terminal
    for k in range(len(base)-1,-1,-1):
        table[k]=expected_backup(base[k],nodes[groups[k]],weights,cap,s,m,table[k+1],b,price,wear,rate)
    return table

@njit(cache=True)
def prefix(current,means,groups,nodes,weights,cap,soc,peak,s,m,tail,b,price,wear,rate,prune=True):
    j0=0; j1=len(m)-1
    if prune:
        upper=max(peak,current+b[1])
        for k in range(1,len(means)):
            for e in nodes[groups[k]]:
                upper=max(upper,min(max(means[k]+e,0.),cap)+b[1])
        if upper>m[-1]+1e-8: raise ValueError('Reachable peak exceeds grid')
        j0=min(max(np.searchsorted(m,peak,side='right')-1,0),len(m)-2)
        j1=min(max(np.searchsorted(m,upper,side='left'),j0+1),len(m)-1)
    mg=m[j0:j1+1]; w=tail[:,j0:j1+1].copy()
    for k in range(len(means)-1,0,-1):
        w=expected_backup(means[k],nodes[groups[k]],weights,cap,s,mg,w,b,price,wear,rate)
    return exact_action(soc,peak,current,s,mg,w,b,price,wear,rate)

@njit(cache=True)
def replay(load,base,groups,nodes,weights,initial_soc,previous_residual,s,m,table,b,price,wear,rate,cap,depth):
    n=len(load); a=np.zeros(n); ss=a.copy(); gg=a.copy(); soc=initial_soc; peak=0.
    residual=previous_residual
    for k in range(n):
        h=min(max(depth,1),n-k); means=base[k:k+h].copy()
        for j in range(h): means[j]=min(max(means[j]+residual*np.exp(-(j+1)/4),0.),cap)
        if depth<=1:
            aa=exact_action(soc,peak,load[k],s,m,table[k+1],b,price,wear,rate)[0]
        else:
            aa=prefix(load[k],means,groups[k:k+h],nodes,weights,cap,soc,peak,s,m,table[k+h],b,price,wear,rate)[0]
        soc=next_soc(soc,aa,b); peak=max(peak,load[k]-aa)
        a[k]=aa; ss[k]=soc; gg[k]=load[k]-aa; residual=load[k]-base[k]
    return a,ss,gg
