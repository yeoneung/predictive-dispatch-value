"""Incremental fee tests and forecast reliability for the expanded comparison."""

import argparse
import json

import numpy as np
import pandas as pd
from design import CORE, MAIN, PANEL, ROOT, SITES
from forecast import DEEP, direct
from run import setup


def read(p):
    return json.loads(p.read_text())


def run(folder, out):
    gate = []
    profile = []
    bench = []
    metric = []
    reliability = []
    for s in SITES:
        f, v, t, fit, p = setup(s, "flat", "base")
        B, P, G, lam, w, curv, gamma = p
        bins, weight = direct(f, v, t, fit)
        L = t["kw"]
        raw = L > G
        at = t["ridge"]
        new = t["base"] + t["shift"][:, 0]
        forecast = np.maximum(0.0, new[:, None] + bins[0])
        hit = (forecast > G) @ weight
        magnitude = np.maximum(forecast - G, 0) @ weight
        truth = np.lib.stride_tricks.sliding_window_view(raw, 4).all(1)
        prob = np.ones(len(truth))
        for k in range(4):
            pred = t["base"][k : k + len(truth)] + t["shift"][: len(truth), k]
            prob *= ((pred[:, None] + bins[k]) > G) @ weight
        metric.append(
            dict(
                site=s,
                actual=raw.mean(),
                prob=hit.mean(),
                brier=((hit - raw) ** 2).mean(),
                four=truth.mean(),
                pred4=prob.mean(),
                brier4=((prob - truth) ** 2).mean(),
                excess=np.maximum(L - G, 0).mean(),
                pred_excess=magnitude.mean(),
                pred_magnitude=magnitude.sum() / max(hit.sum(), 1e-10),
                mae=np.abs(L - at).mean(),
                lag_mae=np.abs(L - t["fore"][0]).mean(),
            )
        )
        for edge, top in zip(
            [0, 0.01, 0.05, 0.1, 0.2, 0.4, 0.6, 0.8],
            [0.01, 0.05, 0.1, 0.2, 0.4, 0.6, 0.8, 1.01],
        ):
            ix = (hit >= edge) & (hit < top)
            reliability.append(
                dict(
                    site=s,
                    lo=edge,
                    n=ix.sum(),
                    sum_p=hit[ix].sum(),
                    events=raw[ix].sum(),
                )
            )
        for name in MAIN:
            if name not in DEEP:
                continue
            strong = read(folder / f"{s}-{name}_stress.json")
            val = read(folder / f"{s}-{name}_validation.json")
            ridge = read(folder / f"{s}-{name}_rich.json") if s in CORE else strong
            obs = strong["months"]["strong"]
            real = ridge["months"]["ridge8"]
            saved = sum(a["total"] - b["total"] for a, b in zip(obs, real)) / len(real)
            deploy = (strong["validation"] - val["cost"]) / len(val["months"])
            gate.append(
                dict(site=s, case=name, validation=deploy, test=saved, n=len(real))
            )
    d = pd.DataFrame(gate)
    d.to_csv(out / "fee_by_site.csv", index=False)
    for name, sub in d[d.site.isin(PANEL["extra"])].groupby("case"):
        for fee in range(0, 201, 5):
            take = sub.validation > fee
            net = sub.test - fee
            profile.append(
                dict(
                    case=name,
                    fee=fee,
                    adopt=take.sum(),
                    wins=(take & (net > 0)).sum(),
                    always=net.mean(),
                    screen=np.where(take, net, 0.0).mean(),
                    net_per_adopter=net[take].mean(),
                )
            )
    pd.DataFrame(profile).to_csv(out / "fee_policy.csv", index=False)
    pd.DataFrame(metric).to_csv(out / "direct_metrics.csv", index=False)
    pd.DataFrame(reliability).to_csv(out / "direct_bins.csv", index=False)
    for s in CORE[:2]:
        for name in ["historical", "tou20", "irish", "da2022"]:
            for variant in ["trace", "resolution", "device"]:
                d = read(folder / f"{s}-{name}_{variant}.json")
                coarse = read(folder / f"{s}-{name}_rich.json")["months"]["ridge8"]
                base = read(folder / f"{s}-{name}_stress.json")["months"]["strong"]
                for r, m, r0, m0 in zip(d["rule"], d["months"], base, coarse):
                    if variant == "trace":
                        assert (
                            abs(m0["total"] - m["total"]) < 1e-6
                            and abs(r0["total"] - r["total"]) < 1e-6
                        )
                    bench.append(
                        dict(
                            site=s,
                            case=name,
                            variant=variant,
                            month=m["month"],
                            gain=r["total"] - m["total"],
                            rule_peak=r["peak"],
                            ridge_peak=m["peak"],
                            rule_change=r["peak"] - r0["peak"],
                            ridge_change=m["peak"] - m0["peak"],
                        )
                    )
    pd.DataFrame(bench).to_csv(out / "device.csv", index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="results")
    ap.add_argument("--out", default="analysis")
    a = ap.parse_args()
    run(ROOT / a.input, ROOT / a.out)
