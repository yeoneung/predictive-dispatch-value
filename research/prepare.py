"""Quality-only external-meter selection and matched tariff calibration."""
from pathlib import Path
import hashlib
import json
import zipfile
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OPSD = ROOT/'data/opsd'

def save(path,obj):
    with path.open('x',encoding='utf-8') as f:
        json.dump(obj,f,indent=2,allow_nan=False)

def main():
    out = ROOT/'data'
    out.mkdir(exist_ok=True)
    if (out/'manifest.json').exists():
        print('Frozen manifest exists',flush=True)
        return
    sites = {}
    previous = json.loads((OPSD/'manifest.json').read_text())
    for site in ['industrial1','industrial3']:
        meta = previous['sites'][site]
        sites[site] = dict(source='OPSD/CoSSMic',battery=[meta['battery_energy_kwh'],meta['battery_power_kw'],.95,.95,.1,.9],paths={})
        for split in ['train','validation','test']:
            sites[site]['paths'][split] = (OPSD/f'{site}_{split}.npz').relative_to(ROOT).as_posix()
    archive = out/'raw/electricityloaddiagrams20112014.zip'
    with zipfile.ZipFile(archive) as z:
        member = next(n for n in z.namelist() if n == 'LD2011_2014.txt')
        with z.open(member) as f:
            df = pd.read_csv(f,sep=';',decimal=',',index_col=0)
    timestamps = pd.DatetimeIndex(pd.to_datetime(df.index))-pd.Timedelta(minutes=15)
    assert timestamps.is_unique and timestamps.is_monotonic_increasing
    assert np.all(np.diff(timestamps.asi8) == 900_000_000_000)
    train_mask = (timestamps.year == 2012) & ~np.isin(timestamps.strftime('%Y-%m-%d'),['2012-03-25','2012-10-28'])
    train = df.loc[train_mask]
    p99 = train.quantile(.99)
    eligible = []
    for col in df.columns:
        a = train[col].to_numpy()
        monthly_positive = all(train[col][timestamps[train_mask].month == m].sum() > 0 for m in range(1,13))
        if 36 <= p99[col] <= 250 and np.isfinite(a).all() and a.min() >= 0 and np.mean(a==0) <= .1 and monthly_positive:
            eligible.append(col)
    chosen = sorted(np.random.default_rng(20261104).choice(sorted(eligible),size=5,replace=False).tolist())
    print('UCI quality eligible',len(eligible),'selected',chosen,flush=True)
    selection = dict(seed=20261104,eligible=eligible,selected=chosen,dst_training_dates_removed=['2012-03-25','2012-10-28'],
                     units='kW; integrate with dt=0.25 hours; do not divide kW by four twice',
                     label_semantics='end-of-interval labels shifted back 15 minutes; fixed quarter-hour source grid',
                     scope='unknown customer types and contracts; Apr-Sep blocks avoid source DST distortion')
    for col in chosen:
        site = 'uci_'+col
        profile = np.empty(672)
        slots = np.asarray(timestamps.dayofweek*96+timestamps.hour*4+timestamps.minute//15)
        load = df[col].to_numpy()
        for k in range(672):
            profile[k] = np.mean(load[train_mask & (slots == k)])
        power = .25*float(p99[col])
        sites[site] = dict(source='UCI ElectricityLoadDiagrams20112014',battery=[2*power,power,.95,.95,.1,.9],paths={})
        masks = dict(train=train_mask,validation=(timestamps.year==2013)&(timestamps.month>=4)&(timestamps.month<=9),
                     test=(timestamps.year==2014)&(timestamps.month>=4)&(timestamps.month<=9))
        for split,mask in masks.items():
            local = timestamps[mask]
            if split == 'train':
                # Training need not be a contiguous replay; retain source labels.
                ns = local.asi8
            else:
                ns = local.tz_localize('Europe/Lisbon',ambiguous='raise',nonexistent='raise').tz_convert('UTC').asi8
                assert np.all(np.diff(ns) == 900_000_000_000)
                assert len(local) == 183*96
            values = load[mask]
            assert np.isfinite(values).all() and np.min(values) >= 0
            path = out/f'{site}_{split}.npz'
            arrays = dict(utc_ns=ns,load_kw=values,slot=slots[mask],month=np.asarray(local.strftime('%Y-%m'),dtype='U7'),profile_kw=profile)
            if path.exists():
                old = np.load(path)
                for key,value in arrays.items():
                    np.testing.assert_array_equal(old[key],value)
            else:
                with path.open('xb') as f:
                    np.savez_compressed(f,**arrays)
            sites[site]['paths'][split] = path.relative_to(ROOT).as_posix()
    for site,meta in sites.items():
        train = np.load(ROOT/meta['paths']['train'])['load_kw']
        meta['forecast_cap_kw'] = float(2*train.max())
        meta['thresholds'] = []
        for quantile in [.8,.9,.95]:
            g = float(np.quantile(train,quantile))
            width = .1*g
            duration = float(np.mean(train>g))
            ramp = float(np.minimum(np.maximum((train-g)/width,0),1).mean())
            hinge = float(np.maximum(train-g,0).mean())
            assert min(g,width,duration,ramp,hinge)>0
            meta['thresholds'].append(dict(quantile=quantile,threshold_kw=g,width_kw=width,
                                           ramp_multiplier=duration/ramp,hinge_per_kw=duration/hinge))
        meta['sha256'] = {split:hashlib.sha256((ROOT/path).read_bytes()).hexdigest() for split,path in meta['paths'].items()}
        print(site,'P/E',meta['battery'][1],meta['battery'][0],'G', [r['threshold_kw'] for r in meta['thresholds']],flush=True)
    save(out/'manifest.json',dict(sites=sites,external_selection=selection,
                                 protocol_sha256=hashlib.sha256((ROOT/'research/PROTOCOL.txt').read_bytes()).hexdigest()))

if __name__ == '__main__':
    main()
