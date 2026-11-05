"""Preserve OPSD originals; derive exact-boundary import intervals and splits."""
from pathlib import Path
import hashlib
import json
import zipfile
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / 'data/raw'
SITES = ['industrial1', 'industrial3']


def prepare():
    out = ROOT / 'data/opsd'
    out.mkdir(parents=True,exist_ok=True)
    if (out / 'manifest.json').exists():
        raise FileExistsError('Do not overwrite the frozen data manifest')
    archive = RAW / 'opsd_exact_boundary_source.zip'
    channels = [f'DE_KN_{s}_grid_import' for s in SITES]
    with zipfile.ZipFile(archive) as z:
        names = [n for n in z.namelist() if n.endswith('household_data_1min_singleindex.csv')]
        if len(names) != 1:
            raise ValueError(z.namelist())
        with z.open(names[0]) as f:
            df = pd.read_csv(f, usecols=['utc_timestamp', 'interpolated'] + channels,
                             dtype={'interpolated':'string'})
    t = pd.DatetimeIndex(pd.to_datetime(df.utc_timestamp, utc=True))
    assert t.is_monotonic_increasing and t.is_unique
    assert np.all(np.diff(t.asi8) == 60_000_000_000)
    nodes = np.flatnonzero((t.minute % 15 == 0) & (t.second == 0))
    assert np.all(np.diff(nodes) == 15)
    start = t[nodes[:-1]]
    local = start.tz_convert('Europe/Berlin')
    months = np.asarray(local.strftime('%Y-%m'))
    slots = np.asarray(local.dayofweek * 96 + local.hour * 4 + local.minute // 15)
    marks = df.interpolated.fillna('').str.lower()
    meta = dict(source='https://data.open-power-system-data.org/household_data/2020-04-15/',
                archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),
                source_member=names[0], resolution_minutes=15,
                interval_semantics='C(t+15min)-C(t) at exact 1min-release clock boundaries',
                sites={})
    for site, channel in zip(SITES, channels):
        reading = df[channel].to_numpy()
        energy = np.diff(reading[nodes])
        valid = np.isfinite(energy) & (energy >= 0)
        flag = marks.str.contains(channel.lower(), regex=False).to_numpy(dtype=int)
        prefix = np.r_[0, np.cumsum(flag)]
        # Include both endpoints and all intermediate source interpolation marks.
        marked = prefix[nodes[1:]+1] - prefix[nodes[:-1]] > 0
        records = []
        for month in sorted(set(months)):
            ix = months == month
            a = pd.Timestamp(month+'-01', tz='Europe/Berlin')
            b = a + pd.offsets.MonthBegin(1)
            expected = int((b.tz_convert('UTC')-a.tz_convert('UTC')).total_seconds()/900)
            complete = int(ix.sum()) == expected and bool(valid[ix].all())
            records.append(dict(month=month, expected=expected, available=int(ix.sum()),
                                complete=complete, flag_fraction=float(marked[ix].mean()),
                                eligible=bool(complete and marked[ix].mean() <= .01)))
        eligible = {r['month']:r['eligible'] for r in records}
        # Last contiguous eligible training block before fixed validation dates.
        end = pd.Period('2016-10', freq='M')
        while not eligible.get(str(end), False):
            end -= 1
        train = [str(end)]
        while eligible.get(str(end-1), False):
            end -= 1
            train.insert(0, str(end))
        val = ['2016-11', '2016-12']
        assert all(eligible.get(m, False) for m in val)
        test, cur = [], pd.Period('2017-01', freq='M')
        while eligible.get(str(cur), False):
            test.append(str(cur))
            cur += 1
        assert len(train) >= 2 and len(test) >= 2
        profile = np.zeros(7*96)
        trix = np.isin(months, train)
        for k in range(7*96):
            profile[k] = np.mean(4*energy[trix & (slots == k)])
        assert np.isfinite(profile).all()
        power = .25 * float(np.quantile(4*energy[trix], .99))
        site_meta = dict(channel=channel, months=records, train=train, validation=val,
                         test=test, battery_power_kw=power, battery_energy_kwh=2*power,
                         training_peak_kw=float(np.max(4*energy[trix])),
                         training_annualized_kwh=float(energy[trix].sum()/trix.sum()*96*365))
        for name, chosen in [('train', train), ('validation', val), ('test', test)]:
            ix = np.isin(months, chosen)
            tt = start[ix]
            assert np.all(np.diff(tt.asi8) == 900_000_000_000)
            path = out / f'{site}_{name}.npz'
            arrays = dict(utc_ns=tt.asi8, load_kw=4*energy[ix], marked=marked[ix],
                          month=months[ix].astype('U7'), slot=slots[ix], profile_kw=profile)
            if path.exists():
                old = np.load(path)
                for key,value in arrays.items():
                    np.testing.assert_array_equal(old[key],value)
            else:
                with path.open('xb') as f:
                    np.savez_compressed(f,**arrays)
            site_meta[name+'_sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
        meta['sites'][site] = site_meta
        print(site, 'train', train, 'validation', val, 'test', test, 'battery kW/kWh', power,2*power,flush=True)
    serialized = json.dumps(meta,indent=2,allow_nan=False)
    with (out/'manifest.json').open('x',encoding='utf-8') as f:
        f.write(serialized)


if __name__ == '__main__':
    prepare()
