"""Frozen matched-case replay. Completed numerical results are never overwritten."""
import argparse
import hashlib
import json
import contextlib
import os
import time
from pathlib import Path
from time import perf_counter
import numpy as np
from dispatch import backward,replay,run_rule,cost,stage,PRICE,WEAR
from inputs import load_split

ROOT = Path(__file__).resolve().parents[1]
METHODS = {'cached':0,'corrected':16,'lookahead4h':-16,'lookahead24h':-96}

@contextlib.contextmanager
def case_lock(key):
    """Serialize identical new-worker cases while independent phases run in parallel."""
    folder=ROOT/'research/.locks'; folder.mkdir(exist_ok=True)
    with (folder/(hashlib.sha256(key.encode()).hexdigest()+'.lock')).open('a+b') as f:
        if f.tell()==0:
            f.write(b'0'); f.flush()
        while True:
            try:
                f.seek(0)
                if os.name=='nt':
                    import msvcrt
                    msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
                else:
                    import fcntl
                    fcntl.flock(f.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
                break
            except OSError: time.sleep(.2)
        try: yield
        finally:
            f.seek(0)
            if os.name=='nt': msvcrt.locking(f.fileno(),msvcrt.LK_UNLCK,1)
            else: fcntl.flock(f.fileno(),fcntl.LOCK_UN)

def write(path,obj):
    with path.open('x',encoding='utf-8') as f:
        json.dump(obj,f,indent=2,allow_nan=False)

def tables(data,b,t,grid,wear):
    base = data['profile_kw'][data['slot']]
    n = len(base)
    starts,ends = np.empty(n,dtype=np.int64),np.empty(n,dtype=np.int64)
    table = np.empty((n+1,len(grid)))
    for month in dict.fromkeys(data['month'].tolist()):
        ix = np.flatnonzero(data['month']==month)
        a,z = ix[0],ix[-1]+1
        starts[a:z],ends[a:z] = a,z
        table[a:z] = backward(base[a:z],grid,b,t,wear)[:-1]
    table[-1] = -PRICE*b[3]*b[0]*grid
    return base,starts,ends,table

def choose_rule(data,b,t,cap,mode,wear):
    load = data['load_kw']
    base = data['profile_kw'][data['slot']]
    options = []
    # Include inactive control explicitly; do not force cycling.
    zero = np.zeros(len(load))
    inactive = cost(zero,np.full(len(load),.5),load,b,t,wear)
    options.append(dict(parameters=None,cost_eur=float(inactive)))
    for recharge in [.5*t[1],.75*t[1],t[1]]:
        for kind in [0,1,2]:
            for width in ([b[1]] if kind==0 else [.25*b[1],.5*b[1],b[1],1e9]):
                pars = np.array([recharge,width,kind])
                a,s,g = run_rule(load,b,t,pars,wear,mode!=1,base,cap)
                options.append(dict(parameters=pars.tolist(),cost_eur=float(cost(a,s,load,b,t,wear))))
    return min(options,key=lambda x:x['cost_eur']),options

def summarize(data,a,s,g,b,t,wear,seconds,offline):
    previous = np.r_[.5,s[:-1]]
    expected = previous+.25*(b[2]*np.maximum(-a,0)-np.maximum(a,0)/b[3])/b[0]
    error = max(float(np.max(np.abs(s-expected))),float(np.max(np.abs(g-(data['load_kw']-a)))),
                float(max(0.,np.max(np.abs(a))-b[1],b[4]-s.min(),s.max()-b[5],-g.min())))
    assert error<1e-7,error
    # Independently calculate physical billing; exact boundary ties are expressed
    # in action coordinates, consistently with the strict threshold definition.
    if t[0]==0:
        fees = .25*t[3]*(a < data['load_kw']-t[1])
    elif t[0]==1:
        fees = .25*t[3]*np.minimum(np.maximum((g-t[1])/t[2],0),1)
    else:
        fees = .25*t[3]*np.maximum(g-t[1],0)
    monthly = []
    for month in dict.fromkeys(data['month'].tolist()):
        ix = np.flatnonzero(data['month']==month)
        energy,charge = float(.25*PRICE*g[ix].sum()),float(fees[ix].sum())
        w = float(.25*wear*np.abs(a[ix]).sum())
        credit = float(PRICE*b[3]*b[0]*(s[ix[-1]]-previous[ix[0]]))
        monthly.append(dict(month=month,n=len(ix),energy_eur=energy,tariff_eur=charge,wear_eur=w,
                            credit_eur=credit,total_eur=energy+charge+w-credit,
                            exceedance_hours=float(.25*np.sum(a[ix]<data['load_kw'][ix]-t[1])),
                            throughput_kwh=float(.25*np.abs(a[ix]).sum()),
                            start_soc=float(previous[ix[0]]),end_soc=float(s[ix[-1]])))
    total = sum(r['total_eur'] for r in monthly)
    assert abs(total-cost(a,s,data['load_kw'],b,t,wear))<1e-5
    return dict(months=monthly,total_eur=total,online_seconds=seconds,offline_seconds=offline,
                physical_error=error,mean_online_ms=1000*seconds/len(a),amortized_ms=1000*(seconds+offline)/len(a))

def run_case(site,meta,threshold,intensity,kind,size,mode,folder,unmatched=False,wear=WEAR):
    label = ['step','ramp','hinge'][kind]+('_unmatched' if unmatched else '')
    name = f'{site}_{label}_g{threshold["quantile"]:.2f}_q{intensity:g}_n{size}_m{mode}_w{wear:g}'
    out = folder/name
    out.mkdir(parents=True,exist_ok=True)
    b = np.array(meta['battery'])
    coef = 12.79*intensity
    if kind==1 and not unmatched:
        coef *= threshold['ramp_multiplier']
    elif kind==2:
        coef *= threshold['hinge_per_kw']
    t = np.array([kind,threshold['threshold_kw'],threshold['width_kw'],coef])
    data = load_split(meta,'test')
    validation = load_split(meta,'validation')
    cap = meta['forecast_cap_kw']
    grid = np.linspace(.1,.9,size)
    if (out/'complete.json').exists():
        print('Preserved',name,flush=True)
        return out
    if not (out/'config.json').exists():
        begin = perf_counter()
        selected,candidates = choose_rule(validation,b,t,cap,mode,wear)
        rule_seconds = perf_counter()-begin
        write(out/'config.json',dict(site=site,tariff=label,parameters=t.tolist(),battery=b.tolist(),
                                    threshold_quantile=threshold['quantile'],intensity=intensity,grid=size,mode=mode,wear=wear,
                                    rule=selected,rule_candidates=candidates,rule_selection_seconds=rule_seconds,
                                    input_sha256=meta['sha256'],
                                    source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.glob('*.py')},
                                    protocol_sha256=hashlib.sha256((ROOT/'research/PROTOCOL.txt').read_bytes()).hexdigest()))
    cfg = json.loads((out/'config.json').read_text())
    start = perf_counter()
    base,starts,ends,table = tables(data,b,t,grid,wear)
    construction = perf_counter()-start
    for method in ['no_battery','rule',*METHODS]:
        if (out/f'{method}.json').exists():
            continue
        start = perf_counter()
        if method=='no_battery' or method=='rule' and cfg['rule']['parameters'] is None:
            a,s,g = np.zeros(len(base)),np.full(len(base),.5),data['load_kw'].copy()
        elif method=='rule':
            a,s,g = run_rule(data['load_kw'],b,t,np.array(cfg['rule']['parameters']),wear,mode!=1,base,cap)
        else:
            a,s,g = replay(data['load_kw'],base,starts,ends,grid,table,b,t,METHODS[method],mode,cap,wear)
        seconds = perf_counter()-start
        offline = cfg['rule_selection_seconds'] if method=='rule' else construction if method in ['cached','corrected'] else 0.
        result = summarize(data,a,s,g,b,t,wear,seconds,offline)
        with (out/f'{method}.npz').open('xb') as f:
            np.savez_compressed(f,action_kw=a,soc=s,grid_kw=g,utc_ns=data['utc_ns'])
        write(out/f'{method}.json',result)
        print(name,method,round(result['total_eur'],3),'sec',round(seconds,2),flush=True)
    write(out/'complete.json',dict(completed=True,methods=['no_battery','rule',*METHODS]))
    return out

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--sites',default='all')
    parser.add_argument('--phase',choices=['core','sensitivity','fine','causal','unmatched'],default='core')
    parser.add_argument('--with-stochastic',action='store_true')
    args = parser.parse_args()
    manifest = json.loads((ROOT/'data/manifest.json').read_text())
    # Warm all JIT paths on tiny, outcome-independent inputs, not test samples.
    b = np.array([50.,25.,.95,.95,.1,.9])
    grid = np.linspace(.1,.9,41)
    t = np.array([0.,50.,5.,12.79])
    base = np.array([40.,60.])
    table = backward(base,grid,b,t)
    replay(base,base,np.zeros(2,dtype=np.int64),np.full(2,2,dtype=np.int64),grid,table,b,t,1,2,200.)
    run_rule(base,b,t,np.array([50.,25.,1.]),base=base)
    cost(np.zeros(2),np.full(2,.5),base,b,t)
    selected = list(manifest['sites']) if args.sites=='all' else args.sites.split(',')
    for site in selected:
        meta = manifest['sites'][site]
        for th in meta['thresholds']:
            if args.phase!='sensitivity' and th['quantile']!=.9:
                continue
            for scale in ([.5,1.,2.] if args.phase=='sensitivity' else [1.]):
                for kind in ([1] if args.phase=='unmatched' else [0,1,2]):
                    key=f"{site}:{args.phase}:{th['quantile']}:{scale}:{kind}"
                    with case_lock(key):
                        folder=run_case(site,meta,th,scale,kind,81 if args.phase=='fine' else 41,
                                        1 if args.phase=='causal' else 2,ROOT/'results',args.phase=='unmatched')
                        if args.with_stochastic:
                            from stochastic import run_folder
                            run_folder(folder,manifest)

if __name__ == '__main__':
    main()
