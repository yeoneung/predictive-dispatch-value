"""Validate state-parallel arithmetic against a completed serial site replay."""
import json
from time import perf_counter
import numpy as np
from preinterval_extension import ROOT,read
from inputs import load_split
from dispatch import PRICE,WEAR
from monthly_parallel_dispatch import backward,replay
from monthly_anchor import bill
def main():
    from numba import set_num_threads
    set_num_threads(6)
    folder=ROOT/'extensions/monthly_stochastic/industrial3_reference'
    r=read(folder/'summary.json'); meta=read(ROOT/'data/manifest.json')['sites']['industrial3']; data=load_split(meta,'test')
    assert 'monthly_stochastic_dispatch.py' in r['source_sha256'],'A retained serial reference is required for this audit'
    profile=np.array(r['profile_kw']); nodes=np.array(r['nodes']); weights=np.array(r['weights']); b=np.array(r['battery'])
    cap=r['forecast_cap_kw']; s=np.linspace(.1,.9,17); m=np.linspace(0,cap+b[1]+1,41); rate=r['rate']
    terminal=np.broadcast_to((-PRICE*b[3]*b[0]*s)[:,None],(17,41)).copy()
    groups=(data['slot']//96>=5)*24+(data['slot']%96)//4
    soc=.5; a=np.zeros(len(data['load_kw'])); ss=a.copy(); g=a.copy(); start=perf_counter()
    for month in dict.fromkeys(data['month'].tolist()):
        ix=np.flatnonzero(data['month']==month); base=profile[data['slot'][ix]]
        tab=backward(base,groups[ix],nodes,weights,cap,s,m,terminal,b,PRICE,WEAR,rate)
        residual=0. if ix[0]==0 else data['load_kw'][ix[0]-1]-profile[data['slot'][ix[0]-1]]
        aa,st,gg=replay(data['load_kw'][ix],base,groups[ix],nodes,weights,soc,residual,s,m,tab,b,PRICE,WEAR,rate,cap,16)
        a[ix]=aa; ss[ix]=st; g[ix]=gg; soc=st[-1]
        print(month,'elapsed',perf_counter()-start,flush=True)
    old=np.load(folder/'corrected_dp.npz'); result=bill(data,a,ss,g,b,rate)
    differences={key:float(np.max(np.abs(val-old[key]))) for key,val in [('action_kw',a),('soc',ss),('grid_kw',g)]}
    difference=result['total_eur']-r['corrected_dp']['total_eur']
    assert difference==0. and max(differences.values())==0.,(difference,differences)
    report=dict(site='industrial3',variant='reference',months=5,intervals=len(a),cost_difference_eur=difference,
        max_differences=differences,parallel_seconds=perf_counter()-start,
        original_seconds=r['corrected_dp']['offline_seconds']+r['corrected_dp']['online_seconds'])
    (ROOT/'analysis/comparator_completion/parallel_monthly_audit.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(report,flush=True)
if __name__=='__main__': main()
