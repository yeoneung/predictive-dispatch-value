"""Verify historical price coverage; keep hourly source labels and provenance."""
import hashlib
import json
from pathlib import Path
import requests
import numpy as np
import pandas as pd
from inputs import load_split
from run import write

ROOT=Path(__file__).resolve().parents[1]

def main():
    raw=ROOT/'data/raw'; raw.mkdir(exist_ok=True)
    name='opsd_prices_source_2018-06-30.csv'; path=raw/name
    url='https://data.open-power-system-data.org/time_series/2018-06-30/time_series_60min_singleindex.csv'
    if not path.exists():
        r=requests.get(url,timeout=(15,60),stream=True); r.raise_for_status()
        temporary=path.with_suffix('.part')
        with temporary.open('wb') as f:
            for chunk in r.iter_content(1024*1024): f.write(chunk)
        assert temporary.stat().st_size>1000000
        temporary.replace(path)
    cols=['utc_timestamp','DE_price_day_ahead','DE_AT_LU_price_day_ahead']
    df=pd.read_csv(path,usecols=cols)
    df.index=pd.to_datetime(df['utc_timestamp'],utc=True)
    prices=df['DE_price_day_ahead'].combine_first(df['DE_AT_LU_price_day_ahead'])
    manifest=json.loads((ROOT/'data/manifest.json').read_text())
    out=ROOT/'data/prices'; out.mkdir(exist_ok=True)
    provenance=dict(url=url,source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                    unit='EUR/MWh; divide by 1000 for EUR/kWh',
                    hierarchy=cols[1:],bidding_zone='DE-AT-LU before 2018-10-01',sites={})
    for site in ['industrial1','industrial3']:
        meta=manifest['sites'][site]; arrays={}; audit={}
        for split in ['train','validation','test']:
            data=load_split(meta,split); dates=pd.to_datetime(data['utc_ns'],utc=True)
            hourly=dates.floor('h'); values=prices.reindex(hourly).to_numpy()
            missing=hourly[~np.isfinite(values)].unique()
            audit[split]=dict(quarters=len(values),missing_hours=[str(x) for x in missing],
                              first=str(dates[0]),last=str(dates[-1]))
            if len(missing): raise ValueError((site,split,audit[split]))
            arrays[split]=values/1000
            arrays[f'{split}_utc_ns']=data['utc_ns']
        train_mean=float(arrays['train'].mean())
        target=out/f'{site}_dayahead.npz'
        if not target.exists():
            with target.open('xb') as f: np.savez_compressed(f,**arrays,training_mean_eur_kwh=train_mean)
        provenance['sites'][site]=dict(coverage=audit,training_mean_eur_kwh=train_mean,
                                     test_min_eur_mwh=float(arrays['test'].min()*1000),
                                     test_max_eur_mwh=float(arrays['test'].max()*1000))
    if not (out/'german_source.json').exists(): write(out/'german_source.json',provenance)
    print(json.dumps(provenance,indent=2),flush=True)

if __name__=='__main__': main()
