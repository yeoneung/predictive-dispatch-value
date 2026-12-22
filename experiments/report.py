"""Recompute paired statistics directly from per-month cost components."""

import argparse
import json

import numpy as np
import pandas as pd
from design import CORE, MAIN, PANEL, ROOT, SITES, cases
from forecast import DEEP


def unpack(folder, strict=True):
    rows = []
    missing = []
    for s in SITES:
        for n, ch in cases(s):
            path = folder / f"{s}-{n}-{ch}.json"
            if not path.is_file():
                missing.append(path.name)
                continue
            d = json.loads(path.read_text())
            assert [d["site"], d["case"], d["variant"]] == [s, n, ch]
            months = d["months"]
            opt = d["perfect"]
            gate = np.nan
            if n == "monthly" and ch == "base":
                alt = json.loads((folder / (s + "_rolling.json")).read_text())
                months["block"] = alt["months"]
                opt = alt["perfect"]
            if s in CORE and n in DEEP and ch == "base":
                file = folder / f"{s}-{n}_rich.json"
                if file.exists():
                    months.update(json.loads(file.read_text())["months"])
                else:
                    missing.append(file.name)
            if n in MAIN and ch == "base":
                file = folder / f"{s}-{n}_gate.json"
                if file.exists():
                    m = json.loads(file.read_text())
                    gate = (d["validation_cost"] - m["validation"]) / m["n"]
                else:
                    missing.append(file.name)
            if (n in MAIN or n == "historical") and ch == "base":
                stress = folder / f"{s}-{n}_stress.json"
                if stress.exists():
                    sd = json.loads(stress.read_text())
                    assert sd["validation"] <= d["validation_cost"] + 1e-5
                    months.update(sd["months"])
                else:
                    missing.append(stress.name)
            for k, records in months.items():
                assert len(records) == len(months["rule"])
                if opt is not None:
                    assert sum(m["total"] for m in records) >= opt - 1e-4
                for r, base in zip(records, months["rule"]):
                    assert r["month"] == base["month"]
                    assert (
                        abs(
                            sum(r[x] for x in ["energy", "fee", "wear", "inventory"])
                            - r["total"]
                        )
                        < 1e-6
                    )
                    rows.append(
                        dict(
                            site=s,
                            case=n,
                            variant=ch,
                            method=k,
                            **r,
                            baseline=base["total"],
                            gain=base["total"] - r["total"],
                            cash=base["energy"] + base["fee"] - r["energy"] - r["fee"],
                            peak_delta=base["peak"] - r["peak"],
                            headroom=np.nan
                            if opt is None
                            else base["total"] - opt / len(records),
                            validation_gain=gate,
                            capacity=d["parameters"][0] / 0.76,
                        )
                    )
    if strict:
        assert not missing, missing
    return pd.DataFrame(rows)


def stats(df, boot=5000):
    """All meters in the same cohort use the same drawn calendar months.
    Incomplete panels: divide the summed gains by the sampled record count."""
    rng = np.random.default_rng(20261221)
    per = df.groupby("site").gain.agg(["sum", "count"])
    mu = df.gain.mean()
    omit = (per["sum"].sum() - per["sum"]) / (per["count"].sum() - per["count"])
    out = dict(
        N=len(df),
        sites=len(per),
        mean=mu,
        win=int((per["sum"] > 0).sum()),
        median=(per["sum"] / per["count"]).median(),
        headroom=df.headroom.mean(),
        bill=df.cash.mean(),
        low_loo=omit.min(),
        high_loo=omit.max(),
        share=100 * df.gain.sum() / df.baseline.sum(),
        unit=(df.gain / df.capacity).mean(),
    )
    for b in [1, 2, 3]:
        num = np.zeros(boot)
        den = np.zeros(boot)
        for _, g in df.groupby(df.site.str.startswith("ind")):
            x = g.groupby("month").gain.agg(["sum", "count"]).to_numpy()
            m = len(x)
            u = rng.integers(0, m, (boot, (m + b - 1) // b))
            ix = ((u[:, :, None] + np.arange(b)) % m).reshape(boot, -1)[:, :m]
            sample = x[ix].sum(axis=1)
            num += sample[:, 0]
            den += sample[:, 1]
        out["lo" + str(b)], out["hi" + str(b)] = np.quantile(num / den, [0.025, 0.975])
    # Paired site-only bootstrap. A sensitivity to observed site composition.
    mat = per.to_numpy()[rng.integers(0, len(per), (boot, len(per)))].sum(axis=1)
    out["sites_lo"], out["sites_hi"] = np.quantile(
        mat[:, 0] / mat[:, 1], [0.025, 0.975]
    )
    return out


def report(folder, out, strict=True):
    out.mkdir(exist_ok=True)
    df = unpack(folder, strict)
    df.to_csv(out / "replay.csv", index=False)
    panels = {"core": CORE, "extra": PANEL["extra"], "DE": CORE[:2], "all": SITES}
    rows = []
    gates = []
    for panel, sites in panels.items():
        sub = df[df.site.isin(sites)]
        if panel == "DE":
            sub = sub[
                sub.case.isin(
                    [
                        "historical",
                        "tou20",
                        "tou30",
                        "da2022",
                        "da2024",
                        "irish",
                        "monthly",
                    ]
                )
            ]
        for (name, ch, method), data in sub.groupby(["case", "variant", "method"]):
            if method == "rule":
                continue
            if ch != "base" and panel not in ["core", "DE"]:
                continue
            summary = (
                stats(data, 5000)
                if ch == "base"
                else dict(
                    mean=data.gain.mean(),
                    win=int((data.groupby("site").gain.sum() > 0).sum()),
                    bill=data.cash.mean(),
                )
            )
            rows.append(
                dict(panel=panel, case=name, variant=ch, method=method, **summary)
            )
            if (
                method == "markov"
                and ch == "base"
                and data.validation_gain.notna().all()
            ):
                for fee in [0, 25, 50, 100]:
                    accept = data.validation_gain > fee
                    net = data.gain - fee
                    gates.append(
                        dict(
                            panel=panel,
                            case=name,
                            fee=fee,
                            adopt=data.site[accept].nunique(),
                            unconditional=net.mean(),
                            gated=np.where(accept, net, 0).mean(),
                            profitable=int(
                                (net[accept].groupby(data.site[accept]).sum() > 0).sum()
                            ),
                        )
                    )
    pd.DataFrame(rows).to_csv(out / "contrasts.csv", index=False)
    pd.DataFrame(gates).to_csv(out / "gate.csv", index=False)
    cal = json.loads((folder / "calibration.json").read_text())
    score = []
    for key, models in cal.items():
        for name, x in models.items():
            s, n = key.split("-")
            score.append(
                dict(
                    site=s,
                    nodes=n,
                    method=name,
                    **{k: v for k, v in x.items() if k != "bins"},
                )
            )
    pd.DataFrame(score).to_csv(out / "forecast.csv", index=False)
    alt = []
    for panel, sites in panels.items():
        sub = df[(df.variant == "base") & df.site.isin(sites)]
        for name, g in sub.groupby("case"):
            wide = g.pivot(index=["site", "month"], columns="method", values="total")
            for ref, method in [
                ("strong", "markov"),
                ("strong", "ridge8"),
                ("rich_rule", "lag8"),
                ("markov", "ridge8"),
                ("independent", "markov"),
            ]:
                if ref not in wide or method not in wide:
                    continue
                zz = wide[[ref, method]].dropna().reset_index()
                if not len(zz):
                    continue
                data = g[g.method == method].merge(zz, on=["site", "month"])
                data["gain"] = data[ref] - data[method]
                data["headroom"] += data[ref] - data.baseline
                data["baseline"] = data[ref]
                c = g[g.method == ref].set_index(["site", "month"])
                cash = c["fee"] + c["energy"]
                data["cash"] = (
                    cash.reindex(
                        pd.MultiIndex.from_frame(data[["site", "month"]])
                    ).values
                    - data.energy
                    - data.fee
                )
                alt.append(
                    dict(
                        panel=panel,
                        case=name,
                        method=method,
                        reference=ref,
                        **stats(data),
                    )
                )
    pd.DataFrame(alt).to_csv(out / "comparisons.csv", index=False)
    print(
        "audited rows",
        len(df),
        "cases",
        len(df[["site", "case", "variant"]].drop_duplicates()),
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="results")
    ap.add_argument("--out", default="analysis")
    ap.add_argument("--interim", action="store_true")
    args = ap.parse_args()
    report(ROOT / args.input, ROOT / args.out, not args.interim)
