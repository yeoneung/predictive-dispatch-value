"""Continuous action search for a bilinear (SOC, running-peak) continuation."""
import numpy as np
from numba import njit
from dispatch import limits,next_soc

@njit(cache=True)
def interpolate(s,m,w,soc,peak):
    i=min(max(np.searchsorted(s,soc,side='right')-1,0),len(s)-2)
    j=min(max(np.searchsorted(m,peak,side='right')-1,0),len(m)-2)
    u=(soc-s[i])/(s[i+1]-s[i]); v=(peak-m[j])/(m[j+1]-m[j])
    return (1-u)*(1-v)*w[i,j]+u*(1-v)*w[i+1,j]+(1-u)*v*w[i,j+1]+u*v*w[i+1,j+1]

@njit(cache=True)
def objective(a,soc,peak,net,s,m,w,b,price,wear,demand):
    sn=min(max(next_soc(soc,a,b),s[0]),s[-1]); g=max(net-a,0.); mn=max(peak,g)
    return .25*(price*g+wear*abs(a))+demand*(mn-peak)+interpolate(s,m,w,sn,mn)

@njit(cache=True)
def exact_action(soc,peak,net,s,m,w,b,price,wear,demand):
    lo,hi=limits(soc,b); hi=min(hi,net)
    if peak>m[-1]+1e-8 or net-lo>m[-1]+1e-8: raise ValueError('Peak grid exceeded')
    cuts=np.empty(len(s)+len(m)+5); count=0
    for a in (lo,hi,0.,net-peak,net):
        if lo<=a<=hi: cuts[count]=a; count+=1
    for sn in s:
        a=(soc-sn)*b[0]/(.25*b[2]) if sn>=soc else (soc-sn)*b[0]*b[3]/.25
        if lo<a<hi: cuts[count]=a; count+=1
    for mn in m:
        a=net-mn
        if mn>=peak and lo<a<hi: cuts[count]=a; count+=1
    cuts=np.sort(cuts[:count]); best=np.inf; chosen=0.
    for a in cuts:
        q=objective(a,soc,peak,net,s,m,w,b,price,wear,demand)
        if q<best: best=q; chosen=a
    for h in range(count-1):
        left,right=cuts[h],cuts[h+1]
        if right-left<1e-12: continue
        mid=(left+right)*.5
        ds=-.25*(b[2] if mid<0 else 1/b[3])/b[0]
        ms=-1. if net-mid>peak else 0.; mi=net if ms else peak
        i=min(max(np.searchsorted(s,soc+ds*mid,side='right')-1,0),len(s)-2)
        j=min(max(np.searchsorted(m,mi+ms*mid,side='right')-1,0),len(m)-2)
        u0,u1=(soc-s[i])/(s[i+1]-s[i]),ds/(s[i+1]-s[i])
        v0,v1=(mi-m[j])/(m[j+1]-m[j]),ms/(m[j+1]-m[j])
        bx,by=w[i+1,j]-w[i,j],w[i,j+1]-w[i,j]
        cross=w[i+1,j+1]-w[i+1,j]-w[i,j+1]+w[i,j]
        quadratic=cross*u1*v1
        linear=bx*u1+by*v1+cross*(u0*v1+u1*v0)-.25*price
        linear+=.25*wear*(1 if mid>0 else -1)+demand*ms
        if quadratic>0:
            v=-linear/(2*quadratic)
            if left<v<right:
                q=objective(v,soc,peak,net,s,m,w,b,price,wear,demand)
                if q<best: best=q; chosen=v
    return chosen,best

@njit(cache=True)
def backup(net,s,m,w,b,price,wear,demand):
    out=np.empty_like(w)
    for i in range(len(s)):
        for j in range(len(m)):
            out[i,j]=exact_action(s[i],m[j],net,s,m,w,b,price,wear,demand)[1]
    return out

@njit(cache=True)
def backward(load,s,m,terminal,b,price,wear,demand):
    table=np.empty((len(load)+1,len(s),len(m))); table[-1]=terminal
    for k in range(len(load)-1,-1,-1): table[k]=backup(load[k],s,m,table[k+1],b,price,wear,demand)
    return table

@njit(cache=True)
def prefix(load,soc,peak,s,m,tail,b,price,wear,demand):
    j0=min(max(np.searchsorted(m,peak,side='right')-1,0),len(m)-2)
    upper=max(peak,np.max(load)+b[1])
    if upper>m[-1]+1e-8: raise ValueError('Reachable peak exceeds grid')
    j1=min(max(np.searchsorted(m,upper,side='left'),j0+1),len(m)-1)
    mg=m[j0:j1+1]; w=tail[:,j0:j1+1].copy()
    for k in range(len(load)-1,0,-1): w=backup(load[k],s,mg,w,b,price,wear,demand)
    return exact_action(soc,peak,load[0],s,mg,w,b,price,wear,demand)

@njit(cache=True)
def replay_month(load,base,initial_soc,previous_residual,s,m,table,b,price,wear,demand,cap,depth):
    n=len(load); a=np.zeros(n); ss=a.copy(); gg=a.copy(); soc=initial_soc; peak=0.
    residual=previous_residual
    for k in range(n):
        h=min(max(depth,1),n-k)
        f=base[k:k+h].copy()
        for j in range(h): f[j]=min(max(f[j]+residual*np.exp(-(j+1)/4),0.),cap)
        f[0]=load[k]  # shared primary observed-load recourse
        if depth<=1: aa=exact_action(soc,peak,load[k],s,m,table[k+1],b,price,wear,demand)[0]
        else: aa=prefix(f,soc,peak,s,m,table[k+h],b,price,wear,demand)[0]
        soc=next_soc(soc,aa,b); peak=max(peak,load[k]-aa)
        a[k]=aa; ss[k]=soc; gg[k]=load[k]-aa; residual=load[k]-base[k]
    return a,ss,gg
