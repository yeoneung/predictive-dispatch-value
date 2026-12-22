"""Integrity and accounting tests across the complete output tree. Recompute grouped diagnostics."""

import argparse
import json

import numpy as np
import pandas as pd
from design import CORE, MAIN, PANEL, ROOT, SITES, cases
from report import stats
from run import bill, setup


def read(path):
    return json.loads(path.read_text())


def audit(folder, out):
    rows = []
    summary = []
    expected = sum(len(list(cases(s))) for s in SITES)
    for site in PANEL["extra"]:
        for name in ["tou20", "irish", "da2022", "da2022_only"]:
            d = read(folder / f"{site}-{name}_slope.json")
            for x, y in zip(d["months"]["strong"], d["months"]["ridge8"]):
                assert x["month"] == y["month"]
                rows.append(
                    dict(
                        case=name,
                        site=site,
                        month=x["month"],
                        gain=x["total"] - y["total"],
                        baseline=x["total"],
                        cash=x["energy"] + x["fee"] - y["energy"] - y["fee"],
                        capacity=read(folder / f"{site}-flat-base.json")["parameters"][
                            0
                        ]
                        / 0.76,
                        headroom=x["total"] - d["perfect"] / len(d["months"]["strong"]),
                    )
                )
    for n, g in pd.DataFrame(rows).groupby("case"):
        summary.append(dict(case=n, **stats(g)))
    pd.DataFrame(summary).to_csv(out / "low_slope.csv", index=False)
    y = pd.read_csv(out / "replay.csv")
    assert len(y[["case", "site", "variant"]].drop_duplicates()) == expected
    assert not y.duplicated(["case", "site", "variant", "month", "method"]).any()
    assert (
        np.isfinite(
            y[["energy", "fee", "wear", "inventory", "total", "peak", "throughput"]]
        )
        .all()
        .all()
    )
    assert (y[["fee", "wear", "throughput", "peak"]].min() >= -1e-6).all()
    for s in SITES:
        for n in MAIN:
            z = y.query('site==@s and case==@n and variant=="base"')
            assert len(z[z.method == "strong"]) == len(z[z.method == "markov"])
            if not n.endswith("_only"):
                assert len(z[z.method == "ridge8"]) == len(z[z.method == "markov"])
    point = []
    for site in PANEL["extra"] + CORE[:2]:
        names = (
            ["flat", "tou20", "tou30", "irish", "da2022", "da2024", "da2022_only"]
            if site not in CORE
            else ["historical"]
        )
        for name in names:
            z = read(folder / f"{site}-{name}_point.json")["months"]
            key = "slope" if name == "da2022_only" else "stress"
            ref = read(folder / f"{site}-{name}_{key}.json")["months"]
            ridge = (
                ref["ridge8"]
                if site not in CORE
                else read(folder / f"{site}-{name}_rich.json")["months"]["ridge8"]
            )
            for a, b, c in zip(z, ref["strong"], ridge):
                assert a["month"] == b["month"] == c["month"]
                point.append(
                    dict(
                        case=name,
                        site=site,
                        month=a["month"],
                        baseline=b["total"],
                        gain=b["total"] - a["total"],
                        ridge=b["total"] - c["total"],
                        difference=a["total"] - c["total"],
                    )
                )
    df = pd.DataFrame(point)
    df.to_csv(out / "certainty.csv", index=False)
    print(df.groupby("case")[["gain", "ridge", "difference"]].mean().round(2))
    maxerr = 0.0
    traces = 0
    envelope = []
    for site in CORE:
        for name, ch in cases(site):
            if ch != "base":
                continue
            file = folder / f"{site}-{name}-{ch}.npz"
            d = read(file.with_suffix(".json"))
            f, v, t, fit, p = setup(site, name, ch)
            with np.load(file) as a:
                for method, rec in a.items():
                    check = bill(t, rec, *p, np.empty((0, 15)))
                    for m, n in zip(check, d["months"][method]):
                        maxerr = max(maxerr, max(abs(m[k] - n[k]) for k in m))
                    traces += 1
            if name == "monthly":
                fine = read(folder / f"{site}-monthly-fine.json")
                for m, n in zip(d["months"]["markov"], fine["months"]["markov"]):
                    envelope.append(
                        dict(
                            site=site,
                            month=m["month"],
                            peak=m["peak"],
                            change=n["peak"] - m["peak"],
                            cost_change=n["total"] - m["total"],
                        )
                    )
    assert maxerr < 1e-5
    pd.DataFrame(envelope).to_csv(out / "grid_months.csv", index=False)
    # Test all extra-meter means against the difference of separately summed costs.
    diff = pd.read_csv(out / "comparisons.csv")
    for _, r in diff[diff.panel == "extra"].iterrows():
        g = y[
            (y.variant == "base") & (y.case == r["case"]) & y.site.isin(PANEL["extra"])
        ]
        a = g[g.method == r.reference]
        b = g[g.method == r.method]
        mu = (a.total.sum() - b.total.sum()) / len(a)
        assert len(a) == len(b) == 210 and abs(mu - r["mean"]) < 1e-6
    record = dict(
        cases=expected,
        meters=len(SITES),
        trajectory_rechecks=traces,
        max_component_error=maxerr,
        monthly_records=len(y),
        test_intervals=sum(m["n"] for m in read(folder / "bounds.json").values()),
        test_site_months=sum(
            m["months"] for m in read(folder / "bounds.json").values()
        ),
        status="complete",
    )
    (out / "audit.json").write_text(json.dumps(record, indent=2))
    print(record)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="results")
    ap.add_argument("--out", default="analysis")
    a = ap.parse_args()
    audit(ROOT / a.input, ROOT / a.out)
