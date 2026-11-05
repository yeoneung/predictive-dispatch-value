"""Additional strong, causal rule-selection comparators; preserve original results."""
import json
import argparse
from pathlib import Path
from time import perf_counter
import numpy as np
from numba import njit
from dispatch import run_rule,rule_action,next_soc,cost
from run import choose_rule,summarize,write
from inputs import load_split

ROOT=Path(__file__).resolve().parents[1]

@njit(cache=True)
def apply_piece(load,b,t,pars,initial):
    n=len(load); a=np.zeros(n); s=np.zeros(n); g=np.zeros(n); soc=initial
    for k in range(n):
        a[k]=0. if pars[0]<0 else min(rule_action(soc,load[k],b,t,pars),load[k])
        soc=next_soc(soc,a[k],b); s[k]=soc; g[k]=load[k]-a[k]
    return a,s,g

def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--all-cases',action='store_true'); args=parser.parse_args()
    manifest=json.loads((ROOT/'data/manifest.json').read_text())
    pattern='*' if args.all_cases else '*_g0.90_q1_n41_m2_w0.0375'
    for folder in sorted((ROOT/'results').glob(pattern)):
        if not (folder/'config.json').exists(): continue
        cfg=json.loads((folder/'config.json').read_text())
        if cfg['mode']!=2: continue
        meta=manifest['sites'][cfg['site']]
        train=load_split(meta,'train'); val=load_split(meta,'validation'); data=load_split(meta,'test')
        b,t=np.array(cfg['battery']),np.array(cfg['parameters']); wear=cfg['wear']; cap=meta['forecast_cap_kw']
        central=cfg['grid']==41 and cfg['threshold_quantile']==.9 and cfg['intensity']==1 and not cfg['tariff'].endswith('unmatched')
        for method in (['pooled_rule','adaptive_rule','canonical_rule'] if central else ['pooled_rule','canonical_rule']):
            if (folder/f'{method}.json').exists(): continue
            start=perf_counter(); selection=[]
            if method=='canonical_rule':
                offline=0.
                p=np.array([t[1],b[1],0.])
                selection=[dict(parameters=p.tolist(),selection='No fitting: charge to G and shave to G')]
                a,s,g=apply_piece(data['load_kw'],b,t,p,.5)
            elif method=='pooled_rule':
                candidates=[]
                for candidate in cfg['rule_candidates']:
                    p=candidate['parameters']; total=candidate['cost_eur']
                    for month in dict.fromkeys(train['month'].tolist()):
                        load=train['load_kw'][train['month']==month]
                        a,s,g=apply_piece(load,b,t,np.array(p if p is not None else [-1.,0.,0.]),.5)
                        total+=cost(a,s,load,b,t,wear)
                    candidates.append(dict(parameters=p,cost_eur=total))
                selected=min(candidates,key=lambda c:c['cost_eur']); selection=candidates
                p=selected['parameters']; offline=perf_counter()-start; start=perf_counter()
                a,s,g=apply_piece(data['load_kw'],b,t,np.array(p if p is not None else [-1.,0.,0.]),.5)
            else:
                a=np.zeros(len(data['load_kw'])); s=a.copy(); g=a.copy(); soc=.5
                selected=cfg['rule']; previous=None; offline=0.
                for month in dict.fromkeys(data['month'].tolist()):
                    ix=np.flatnonzero(data['month']==month)
                    if previous is not None:
                        selected,_=choose_rule(previous,b,t,cap,2,wear)
                    p=selected['parameters']
                    selection.append(dict(applies_to=month,selected_on='validation' if previous is None else str(previous['month'][0]),parameters=p,retrospective_cost_eur=selected['cost_eur']))
                    aa,ss,gg=apply_piece(data['load_kw'][ix],b,t,np.array(p if p is not None else [-1.,0.,0.]),soc)
                    a[ix],s[ix],g[ix]=aa,ss,gg; soc=ss[-1]
                    previous={k:(v[ix] if k!='profile_kw' else v) for k,v in data.items()}
            seconds=perf_counter()-start
            result=summarize(data,a,s,g,b,t,wear,seconds,offline)
            result['selection']=selection
            with (folder/f'{method}.npz').open('xb') as f:
                np.savez_compressed(f,action_kw=a,soc=s,grid_kw=g,utc_ns=data['utc_ns'])
            write(folder/f'{method}.json',result)
            print(folder.name,method,round(result['total_eur'],3),flush=True)

if __name__=='__main__': main()
