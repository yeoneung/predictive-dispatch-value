"""Rebuild extension effects and diagnostics from archived records and fitting/test splits."""

import os

for k in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[k] = "1"
import argparse, json
from pathlib import Path
import pandas as pd
import numpy as np
from design import SITES, CORE, ROOT
from forecast import direct
from direct_dp import dependence
from industry import INDUSTRY, SLOPES
from direct_tests import VARIANTS, targets
from run import setup
from report import stats


def scores():
    rows = []
    for site in SITES:
        f, v, t, fit, p = setup(site, "flat", "base")
        bins, mass, err = direct(f, v, t, fit, return_errors=True)
        W, reg = dependence(err, mass)
        G = p[2]
        for depth in [4, 8, 16]:
            actual = np.lib.stride_tricks.sliding_window_view(t["kw"] > G, depth)
            truth = actual.all(1)
            d = len(truth)
            probs = np.zeros((d, 3))
            probs[:, 0] = 1
            iid = np.ones(d)
            duration = np.zeros(d)
            indep = np.zeros(d)
            for j in range(depth):
                hit = t["base"][j : j + d, None] + t["shift"][:d, j, None] + bins[j] > G
                iid *= hit @ mass
                probs = ((probs @ W[j]) * hit) @ np.eye(3)[reg]
                duration += probs.sum(1)
                indep += iid
            dep = probs.sum(1)
            run = actual.cumprod(axis=1).sum(1)
            anchor = actual[:, 0].sum()
            # Expected length of the leading positive run, conditional on a positive first quarter.
            first = t["base"][:d, None] + t["shift"][:d, 0, None] + bins[0]
            prob1 = (first > G) @ mass
            rows.append(
                dict(
                    site=site,
                    depth=depth,
                    truth=truth.mean(),
                    iid=iid.mean(),
                    serial=dep.mean(),
                    brier_iid=np.mean((iid - truth) ** 2),
                    brier_serial=np.mean((dep - truth) ** 2),
                    run_obs=run.sum() / max(1, anchor),
                    run_iid=indep.sum() / max(1e-10, prob1.sum()),
                    run_serial=duration.sum() / max(1e-10, prob1.sum()),
                )
            )
    return pd.DataFrame(rows)


def read(file):
    return json.loads(file.read_text())


def unpack(folder, include_dp=True):
    rows = []

    def add(site, panel, name, variant, d, method, capacity, lam):
        ref = d["months"]["rule"]
        sim = d["months"][method]
        assert len(sim) == len(ref)
        for a, b in zip(ref, sim):
            assert a["month"] == b["month"]
            for x in (a, b):
                assert (
                    abs(
                        sum(x[j] for j in ["energy", "fee", "wear", "inventory"])
                        - x["total"]
                    )
                    < 1e-6
                )
                assert x["peak"] >= 0 and x["wear"] >= 0
            gain = a["total"] - b["total"]
            rows.append(
                dict(
                    site=site,
                    panel=panel,
                    case=name,
                    variant=variant,
                    month=a["month"],
                    capacity=capacity,
                    penalty=lam,
                    baseline=a["total"],
                    cost=b["total"],
                    gain=gain,
                    cash=a["energy"] + a["fee"] - b["energy"] - b["fee"],
                    peak_gain=a["peak"] - b["peak"],
                    wear_gain=a["wear"] - b["wear"],
                    terminal_gain=a["inventory"] - b["inventory"],
                    headroom=a["total"] - d.get("oracle", np.nan) / len(ref),
                )
            )

    for site in INDUSTRY:
        for ch in SLOPES:
            d = read(folder / f"{site}_{ch}.json")
            for r in d["months"].values():
                assert sum(m["total"] for m in r) >= d["oracle"] - 1e-4
            add(
                site,
                "industry" + site[2:6],
                "index",
                ch,
                d,
                "direct",
                2 * d["params"][1],
                d["params"][3],
            )
    for site in SITES:
        d = read(folder / f"{site}_mpc.json")
        for method in ("point", "paths", "shuffled"):
            add(
                site,
                "core" if site in CORE else "extra",
                "monthly",
                method,
                d,
                method,
                2 * d["power"],
                0.0,
            )
    if include_dp:
        for site, name in targets():
            for ch in VARIANTS:
                d = read(folder / f"{site}_{name}_{ch}.json")
                add(
                    site,
                    "core" if site in CORE else "extra",
                    name,
                    ch,
                    d,
                    "direct",
                    d["params"][0] / (0.8 * d["eta"]),
                    d["params"][3],
                )
    return pd.DataFrame(rows)


def summarize(df):
    rows = []
    for (name, ch), group in df.groupby(["case", "variant"]):
        for panel, g in [("pooled", group), *group.groupby("panel")]:
            # Distinct calendar years have independent block draws, as do the two original sources.
            d = g.copy()
            if name == "index":
                d.site = d.site.str.replace("IP2016", "ind2016", regex=False)
            m = stats(d)
            m.update(
                median_unit=(d.gain / d.capacity).groupby(d.site).mean().median(),
                peak_change=d.peak_gain.mean(),
                wear_change=d.wear_gain.mean(),
                inventory_change=d.terminal_gain.mean(),
                min_slope=d.penalty.min(),
                max_slope=d.penalty.max(),
            )
            rows.append(dict(panel=panel, case=name, variant=ch, **m))
    return pd.DataFrame(rows)


def main(folder, out, partial=False):
    out.mkdir(exist_ok=True, parents=True)
    df = unpack(folder / "extension", not partial)
    assert (df.gain - df.cash - df.wear_gain - df.terminal_gain).abs().max() < 1e-6
    table = summarize(df)
    for name, t in [("extension_months", df), ("extension_summary", table)]:
        t.to_csv(out / (name + ".csv"), index=False)
    scored = scores()
    scored.to_csv(out / "serial_scores.csv", index=False)
    print(scored.groupby("depth").median(numeric_only=True).round(5).to_string())
    print(
        table.query("case in ('index','monthly')")[
            [
                "panel",
                "case",
                "variant",
                "sites",
                "N",
                "mean",
                "median",
                "win",
                "sites_lo",
                "sites_hi",
                "low_loo",
                "high_loo",
                "unit",
                "share",
            ]
        ]
        .round(4)
        .to_string(index=False)
    )
    if partial:
        return
    screen = []
    for (site, ch), g in df.query("case=='index'").groupby(["site", "variant"]):
        val = read(folder / "extension" / f"{site}_{ch}_screen.json")
        base = val["rule"]
        sim = val["direct"]
        assert [x["month"] for x in base] == [6, 7] and list(g.month) == [8, 9, 10, 11]
        gain = np.mean([x["total"] - y["total"] for x, y in zip(base, sim)])
        net = g.gain.mean() - 50.0
        screen.append(
            dict(
                site=site,
                variant=ch,
                validation=gain,
                test=g.gain.mean(),
                all_net=net,
                selected=int(gain > 50.0),
                covered=int(net > 0),
                wins=int(gain > 50.0 and net > 0),
                screen_net=net if gain > 50.0 else 0.0,
            )
        )
    screen = pd.DataFrame(screen)
    screen.to_csv(out / "industry_screen.csv", index=False)
    print(
        screen.groupby("variant").agg(
            dict(
                selected="sum",
                covered="sum",
                wins="sum",
                all_net="mean",
                screen_net="mean",
            )
        )
    )
    paired = (
        df[~df.case.isin(["index", "monthly"])]
        .pivot(
            index=["site", "case", "month", "panel"], columns="variant", values="gain"
        )
        .reset_index()
    )
    assert not paired.isna().any().any()
    old = pd.read_csv(out / "replay.csv")
    ref = old.query("variant=='base' and method=='strong'")[
        ["site", "case", "month", "total"]
    ]
    check = old.query("variant=='base' and method=='ridge8'").merge(
        ref, on=["site", "case", "month"], suffixes=("_sim", "_ref")
    )
    chk = paired.merge(check, on=["site", "case", "month"], validate="one_to_one")
    assert len(chk) == len(paired)
    paired = chk[["site", "case", "month", "panel"] + VARIANTS].copy()
    paired["original"] = chk.total_ref - chk.total_sim
    paired["implementation_delta"] = paired.replicate - paired.original
    paired["serial_delta"] = paired.serial - paired.replicate
    paired.to_csv(out / "direct_paired.csv", index=False)
    contrasts = []
    for (name, panel), g in paired.groupby(["case", "panel"]):
        for ch in ["serial", "tail", "nodes16", "fine"]:
            diff = g[ch] - g.replicate
            tab = g[["site", "month"]].assign(
                gain=diff, baseline=1.0, cash=0.0, capacity=1.0, headroom=0.0
            )
            contrasts.append(dict(case=name, panel=panel, variant=ch, **stats(tab)))
    contrasts = pd.DataFrame(contrasts)
    contrasts[
        [
            "case",
            "panel",
            "variant",
            "N",
            "sites",
            "mean",
            "median",
            "win",
            "lo2",
            "hi2",
            "sites_lo",
            "sites_hi",
            "low_loo",
            "high_loo",
        ]
    ].to_csv(out / "direct_deltas.csv", index=False)
    print(
        paired.groupby(["panel", "case"]).mean(numeric_only=True).round(3).to_string()
    )
    print(
        "Maximum mean implementation difference",
        paired.groupby(["panel", "case"]).implementation_delta.mean().abs().max(),
    )
    print("Extension records", len(df), "daily pairs", len(paired))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, default=ROOT / "results")
    ap.add_argument("--out", type=Path, default=ROOT / "analysis")
    ap.add_argument("--partial", action="store_true")
    a = ap.parse_args()
    main(a.input, a.out, a.partial)
