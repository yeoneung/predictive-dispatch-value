"""Optional reconstruction from provider CSVs. Supplied numerical arrays suffice for all runs."""

import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd


def main():
    arg = argparse.ArgumentParser()
    arg.add_argument("--csv-dir", type=Path, required=True)
    arg.add_argument("--opsd", type=Path, required=True)
    arg.add_argument("--out", type=Path, required=True)
    a = arg.parse_args()
    a.out.mkdir(exist_ok=True, parents=True)
    files = [a.opsd]
    p = pd.read_csv(
        a.opsd,
        usecols=["utc_timestamp", "DE_price_day_ahead", "DE_AT_LU_price_day_ahead"],
    )
    p.index = pd.to_datetime(p.utc_timestamp, utc=True)
    p = p.DE_price_day_ahead.fillna(p.DE_AT_LU_price_day_ahead) / 1000
    sites = {}
    excluded = []
    for year, n in [(2016, 20), (2017, 30)]:
        path = a.csv_dir / f"LoadProfile_{n}IPs_{year}.csv"
        files.append(path)
        x = pd.read_csv(path, sep=";", skiprows=1, index_col=0)
        # The second fall clock hour is tagged " b". Both occurrences are ordered.
        dt = pd.to_datetime(
            x.index.str[:19], format="%d.%m.%Y %H:%M:%S"
        ) - pd.Timedelta("15min")
        x.index = dt.tz_localize("Europe/Berlin", nonexistent="NaT", ambiguous="infer")
        x = x.loc[x.index.notna() & (x.index.month < 12)]
        times = x.index
        assert np.all(np.diff(times.asi8) == 900000000000)
        price = p.reindex(times.tz_convert("UTC").floor("h")).to_numpy()
        assert np.isfinite(price).all()
        m = times.month.to_numpy()
        price = price - price[m < 6].mean() + 0.2213
        assert price.min() > 0
        slot = times.dayofweek * 96 + times.hour * 4 + times.minute // 15
        by = {}
        for j, col in enumerate(x):
            kw = x[col].to_numpy(float)
            site = f"IP{year}_{j + 1:02d}"
            key = hashlib.sha256(kw.tobytes()).hexdigest()
            if key in by:
                excluded.append([site, by[key], "duplicate"])
                continue
            by[key] = site
            assert np.isfinite(kw).all() and kw.min() >= 0
            assert kw[m < 6].max() > np.quantile(kw[m < 6], 0.90)
            source = {}
            for tag, mask in [
                ("fit", m < 6),
                ("val", (m >= 6) & (m <= 7)),
                ("test", m >= 8),
            ]:
                source[tag + "_ns"] = times.asi8[mask]
                source[tag + "_slot"] = slot.to_numpy(np.int16)[mask]
                source[tag + "_kw"] = kw[mask]
                if tag != "fit":
                    source[tag + "_month"] = m[mask].astype(np.int16)
                    source[tag + "_historical"] = price[mask]
            file = a.out / (site + ".npz")
            np.savez_compressed(file, **source)
            sites[site] = dict(
                year=year,
                column=col,
                intervals=int((m >= 8).sum()),
                sha256=hashlib.sha256(file.read_bytes()).hexdigest(),
            )
    summary = dict(
        sites=sites,
        excluded=excluded,
        sources={s.name: hashlib.sha256(s.read_bytes()).hexdigest() for s in files},
    )
    (a.out / "industry.json").write_text(json.dumps(summary, indent=2))
    print(len(sites), excluded, summary["sources"])


if __name__ == "__main__":
    main()
