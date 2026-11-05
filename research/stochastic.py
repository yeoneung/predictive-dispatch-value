"""Training-only residual quadrature for observed-load-recourse stochastic DP.

This comparator explicitly models forecast uncertainty. It is not neural learning.
The conditional-independent residual approximation is stated, not called truth.
"""
import argparse
import json
from pathlib import Path
from time import perf_counter
import numpy as np
from numba import njit
from dispatch import action,limits,next_soc,forecast,PRICE,WEAR
from run import write,summarize
from inputs import load_split

ROOT = Path(__file__).resolve().parents[1]

def fit_residual(data):
    slots=data['slot']
    group=(slots//96>=5)*24+(slots%96)//4
    residual=data['load_kw']-data['profile_kw'][slots]
    edges=np.array([0,.1,.3,.5,.7,.9,.95,.99,1.])
    weights=np.diff(edges)
    nodes=np.empty((48,len(weights)))
    for g in range(48):
        values=np.sort(residual[group==g])
        if len(values)<20:
            raise ValueError('Insufficient training errors in hour/day-type group')
        for j in range(len(weights)):
            # Means over empirical quantile bins, retaining a high-load tail node.
            l=int(np.floor(edges[j]*len(values)))
            r=max(l+1,int(np.floor(edges[j+1]*len(values))))
            nodes[g,j]=np.mean(values[l:r])
    return nodes,weights

@njit(cache=True)
def backup(mean,errors,weights,cap,grid,value,b,t,wear):
    out=np.zeros_like(value)
    for j in range(len(weights)):
        load=min(max(mean+errors[j],0.),cap)
        for i in range(len(grid)):
            out[i]+=weights[j]*action(grid[i],load,grid,value,b,t,wear)[1]
    return out

@njit(cache=True)
def backward(base,groups,nodes,weights,cap,grid,b,t,wear):
    table=np.empty((len(base)+1,len(grid)))
    table[-1]=-PRICE*b[3]*b[0]*grid
    for k in range(len(base)-1,-1,-1):
        table[k]=backup(base[k],nodes[groups[k]],weights,cap,grid,table[k+1],b,t,wear)
    return table

@njit(cache=True)
def replay(load,base,groups,ends,nodes,weights,cap,grid,table,b,t,depth,mode,wear):
    n=len(load)
    a,s,g=np.zeros(n),np.zeros(n),np.zeros(n)
    terminal=-PRICE*b[3]*b[0]*grid
    soc=.5
    for k in range(n):
        residual=0. if k==0 else load[k-1]-base[k-1]
        h=min(max(depth,1),ends[k]-k)
        f=forecast(base,k,h,residual,cap)
        value=terminal.copy() if k+h==ends[k] else table[k+h].copy()
        for j in range(h-1,0,-1):
            value=backup(f[j],nodes[groups[k+j]],weights,cap,grid,value,b,t,wear)
        # The higher-information primary shares the current observed load with
        # every rule and DP. The strict causal sensitivity withholds it equally.
        current=load[k] if mode==2 else f[0]
        command=action(soc,current,grid,value,b,t,wear)[0]
        a[k]=min(command,load[k])
        soc=next_soc(soc,a[k],b)
        s[k],g[k]=soc,load[k]-a[k]
    return a,s,g

def run_folder(folder,manifest):
    cfg=json.loads((folder/'config.json').read_text())
    meta=manifest['sites'][cfg['site']]
    methods={'stochastic_cached':0,'stochastic_corrected':16}
    if all((folder/f'{name}.json').exists() for name in methods):
        return
    data=load_split(meta,'test')
    train=load_split(meta,'train')
    b,t=np.array(cfg['battery']),np.array(cfg['parameters'])
    cap,wear=meta['forecast_cap_kw'],cfg['wear']
    grid=np.linspace(.1,.9,cfg['grid'])
    base=data['profile_kw'][data['slot']]
    groups=(data['slot']//96>=5)*24+(data['slot']%96)//4
    nodes,weights=fit_residual(train)
    ends=np.empty(len(base),dtype=np.int64)
    table=np.empty((len(base)+1,len(grid)))
    start=perf_counter()
    for month in dict.fromkeys(data['month'].tolist()):
        ix=np.flatnonzero(data['month']==month)
        l,r=ix[0],ix[-1]+1
        ends[l:r]=r
        table[l:r]=backward(base[l:r],groups[l:r],nodes,weights,cap,grid,b,t,wear)[:-1]
    table[-1]=-PRICE*b[3]*b[0]*grid
    offline=perf_counter()-start
    if not (folder/'residual_model.json').exists():
        write(folder/'residual_model.json',dict(nodes=nodes.tolist(),weights=weights.tolist(),
                                               assumption='Training-only hour/day-type residual quadrature; independent future shocks; lagged residual mean correction',
                                               calibrated_on=meta['sha256']['train']))
    for name,depth in methods.items():
        if (folder/f'{name}.json').exists():
            continue
        start=perf_counter()
        a,s,g=replay(data['load_kw'],base,groups,ends,nodes,weights,cap,grid,table,b,t,depth,cfg['mode'],wear)
        sec=perf_counter()-start
        result=summarize(data,a,s,g,b,t,wear,sec,offline)
        with (folder/f'{name}.npz').open('xb') as f:
            np.savez_compressed(f,action_kw=a,soc=s,grid_kw=g,utc_ns=data['utc_ns'])
        write(folder/f'{name}.json',result)
        print(folder.name,name,round(result['total_eur'],3),'seconds',round(sec,2),flush=True)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--sites',default='all')
    parser.add_argument('--phase',choices=['core','all','fine','causal'],default='core')
    args=parser.parse_args()
    manifest=json.loads((ROOT/'data/manifest.json').read_text())
    # Warm JIT independently of evaluation.
    b=np.array([50.,25.,.95,.95,.1,.9]); grid=np.linspace(.1,.9,41)
    t=np.array([0.,50.,5.,12.79]); load=np.array([40.,60.]); groups=np.zeros(2,dtype=np.int64)
    nodes=np.zeros((48,8)); weights=np.ones(8)/8
    table=backward(load,groups,nodes,weights,200.,grid,b,t,WEAR)
    replay(load,load,groups,np.full(2,2,dtype=np.int64),nodes,weights,200.,grid,table,b,t,1,2,WEAR)
    for folder in sorted((ROOT/'results').glob('*')):
        if not (folder/'complete.json').exists():
            continue
        cfg=json.loads((folder/'config.json').read_text())
        if args.sites!='all' and cfg['site'] not in args.sites.split(','):
            continue
        if args.phase=='core' and (cfg['threshold_quantile']!=.9 or cfg['intensity']!=1 or cfg['grid']!=41 or cfg['mode']!=2 or cfg['tariff'].endswith('unmatched')):
            continue
        if args.phase=='fine' and cfg['grid']!=81:
            continue
        if args.phase=='causal' and cfg['mode']!=1:
            continue
        run_folder(folder,manifest)

if __name__=='__main__':
    main()
