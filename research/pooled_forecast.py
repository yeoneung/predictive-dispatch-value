"""Refit the fixed stochastic policy architecture on pooled pre-test history."""
import argparse
import json
from pathlib import Path
from time import perf_counter
import numpy as np
from inputs import load_split
from dispatch import PRICE
from stochastic import fit_residual,backward,replay
from run import summarize,write

ROOT=Path(__file__).resolve().parents[1]

def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--sites',default='all'); args=parser.parse_args()
    manifest=json.loads((ROOT/'data/manifest.json').read_text())
    for folder in sorted((ROOT/'results').glob('*_g0.90_q1_n41_m2_w0.0375')):
        cfg=json.loads((folder/'config.json').read_text())
        if cfg['tariff'].endswith('unmatched'): continue
        if args.sites!='all' and cfg['site'] not in args.sites.split(','): continue
        if (folder/'pooled_stochastic.json').exists(): continue
        meta=manifest['sites'][cfg['site']]; train=load_split(meta,'train'); val=load_split(meta,'validation'); data=load_split(meta,'test')
        start=perf_counter()
        combined={k:np.concatenate([train[k],val[k]]) for k in ['load_kw','slot']}
        profile=np.array([combined['load_kw'][combined['slot']==i].mean() for i in range(672)])
        combined['profile_kw']=profile
        nodes,weights=fit_residual(combined); cap=float(2*combined['load_kw'].max())
        b,t=np.array(cfg['battery']),np.array(cfg['parameters']); wear=cfg['wear']; grid=np.linspace(.1,.9,cfg['grid'])
        base=profile[data['slot']]; groups=(data['slot']//96>=5)*24+(data['slot']%96)//4
        ends=np.empty(len(base),dtype=np.int64); table=np.empty((len(base)+1,len(grid)))
        for month in dict.fromkeys(data['month'].tolist()):
            ix=np.flatnonzero(data['month']==month); l,r=ix[0],ix[-1]+1; ends[l:r]=r
            table[l:r]=backward(base[l:r],groups[l:r],nodes,weights,cap,grid,b,t,wear)[:-1]
        table[-1]=-PRICE*b[3]*b[0]*grid; offline=perf_counter()-start; start=perf_counter()
        a,s,g=replay(data['load_kw'],base,groups,ends,nodes,weights,cap,grid,table,b,t,16,2,wear)
        sec=perf_counter()-start; result=summarize(data,a,s,g,b,t,wear,sec,offline)
        result['fit_input_sha256']={k:meta['sha256'][k] for k in ['train','validation']}
        result['profile_kw']=profile.tolist(); result['forecast_cap_kw']=cap; result['residual_nodes']=nodes.tolist(); result['residual_weights']=weights.tolist()
        with (folder/'pooled_stochastic.npz').open('xb') as f: np.savez_compressed(f,action_kw=a,soc=s,grid_kw=g,utc_ns=data['utc_ns'])
        write(folder/'pooled_stochastic.json',result)
        print(cfg['site'],cfg['tariff'],'pooled_stochastic',round(result['total_eur'],3),flush=True)

if __name__=='__main__': main()
