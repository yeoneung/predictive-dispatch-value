"""Full-sequence perfect-information LP/MILP bounds, never a causal comparator."""
import argparse
import json
from pathlib import Path
import numpy as np
from dispatch import solve
from inputs import load_split

ROOT = Path(__file__).resolve().parents[1]

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--seconds',type=float,default=60.)
    parser.add_argument('--sites',default='all')
    args=parser.parse_args()
    manifest=json.loads((ROOT/'data/manifest.json').read_text())
    for folder in sorted((ROOT/'results').glob('*_g0.90_q1_n41_m2_w0.0375')):
        cfg=json.loads((folder/'config.json').read_text())
        if cfg['tariff'].endswith('unmatched') or args.sites!='all' and cfg['site'] not in args.sites.split(','):
            continue
        path=folder/f'oracle_{args.seconds:g}s.json'
        if path.exists():
            continue
        data=load_split(manifest['sites'][cfg['site']],'test')
        result=solve(data['load_kw'],.5,np.array(cfg['battery']),np.array(cfg['parameters']),cfg['wear'],args.seconds)
        for key in ['action','soc']:
            if key in result:
                with (folder/f'oracle_{args.seconds:g}s_{key}.npy').open('xb') as f:
                    np.save(f,result.pop(key))
        result['information']='Full realized future over the entire continuous test sequence; LP/MILP bound only'
        result['bound_scope']='Same linear-throughput objective; not a rainflow-cost certificate'
        with path.open('x',encoding='utf-8') as f:
            json.dump(result,f,indent=2,allow_nan=False)
        print(folder.name,result,flush=True)

if __name__=='__main__':
    main()
