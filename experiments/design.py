"""Chronological split, forecasting, tariff and validation library definitions."""

import json
from pathlib import Path

import numpy as np
from engine import REF

ROOT = Path(__file__).resolve().parents[1]
PANEL = json.loads((ROOT / "data/panel.json").read_text())
SITES = PANEL["core"] + PANEL["extra"]
CORE = PANEL["core"]
MAIN = [
    "flat",
    "tou20",
    "tou30",
    "irish",
    "irish_only",
    "da2022",
    "da2024",
    "tou20_only",
]
EXTRA = [
    "tou05",
    "tou10",
    "tou15",
    "tou25",
    "late",
    "split",
    "early",
    "da2022_only",
    "da2024_only",
    "monthly",
]


def split(a, tag):
    d = {k[len(tag) + 1 :]: a[k] for k in a if k.startswith(tag + "_")}
    d["daycut"] = np.r_[
        0, np.flatnonzero(np.diff(d["slot"] // 96) != 0) + 1, len(d["kw"])
    ]
    if tag != "fit":
        d["monthcut"] = np.r_[
            0, np.flatnonzero(np.diff(d["month"]) != 0) + 1, len(d["kw"])
        ]
    return d


def inputs(site):
    with np.load(ROOT / "data" / (site + ".npz")) as z:
        a = dict(z)
    f, v, t = [split(a, k) for k in ("fit", "val", "test")]
    v["minute"] = np.empty((0, 15))
    t["minute"] = a.get("minute", np.empty((0, 15)))
    P = 0.25 * np.quantile(f["kw"], 0.99)
    G = np.quantile(f["kw"], 0.90)
    lam = 12.79 * np.mean(f["kw"] > G) / np.mean(np.maximum(f["kw"] - G, 0))
    return f, v, t, P, G, lam


def prices(d, name):
    key = name.split("_")[0]
    hour = (d["slot"] % 96) / 4.0
    if key in ("historical", "da2022", "da2024"):
        return d[key]
    if key in ("flat", "monthly"):
        return np.full(len(hour), REF)
    if key == "irish":
        return np.select(
            [(hour < 8) | (hour >= 23), (hour >= 17) & (hour < 19)],
            [0.1967, 0.4241],
            0.4035,
        )
    high = (hour >= 8) & (hour < 20)
    if key == "late":
        high = hour >= 12
    elif key == "early":
        high = hour < 12
    elif key == "split":
        high = ((hour >= 6) & (hour < 12)) | ((hour >= 16) & (hour < 22))
    spread = int(key[3:]) / 100 if key.startswith("tou") else 0.20
    return REF + spread * (high.astype(float) - 0.5)


def groups(d):
    x = d["slot"]
    return (x // 96 >= 5) * 24 + (x % 96) // 4


def train(f, n=8):
    slots = f["slot"]
    X = f["kw"]
    mu = np.bincount(slots, X, minlength=672) / np.bincount(slots, minlength=672)
    assert np.isfinite(mu).all()
    errors = X - mu[slots]
    g = groups(f)
    edges = np.array([0, 0.1, 0.3, 0.5, 0.7, 0.9, 0.95, 0.99, 1.0])
    if n == 16:
        edges = np.sort(np.r_[edges, (edges[1:] + edges[:-1]) / 2])
    bins = np.empty((48, n))
    cuts = np.empty((48, n - 1))
    which = np.empty(len(g), dtype=int)
    for i in range(48):
        x = errors[g == i]
        cuts[i] = np.quantile(x, edges[1:-1])
        ix = np.searchsorted(cuts[i], x, side="right")
        which[g == i] = ix
        for j in range(n):
            bins[i, j] = (
                x[ix == j].mean()
                if np.any(ix == j)
                else np.quantile(x, (edges[j] + edges[j + 1]) / 2)
            )
    regime = np.searchsorted([0.5, 0.9], edges[:-1], side="right")
    ok = np.diff(f["ns"]) == 900000000000
    count = np.zeros((3, n))
    np.add.at(count, (regime[which[:-1][ok]], which[1:][ok]), 1)
    iid = np.bincount(which, minlength=n) / len(which)
    transition = (count + 30 * iid) / (count.sum(axis=1)[:, None] + 30)
    return mu, bins, cuts, regime, iid, transition


def signals(d, fit):
    mu, bins, cuts, regime, iid, M = fit
    g = groups(d)
    base = mu[d["slot"]]
    res = d["kw"] - base
    nodes = np.maximum(0, base[:, None] + bins[g])
    cls = regime[(res[:, None] >= cuts[g]).sum(axis=1)]
    prev = np.r_[0, cls[:-1]]
    lag = np.maximum(0, base + np.exp(-0.25) * np.r_[0.0, res[:-1]])
    qs = [0.10, 0.50, 0.75, 0.90, 0.95]
    forecasts = np.vstack(
        [lag]
        + [
            np.maximum(
                0, lag + bins[g, min(np.searchsorted(iid.cumsum(), q), len(iid) - 1)]
            )
            for q in qs
        ]
        + [(nodes * M[prev]).sum(1)]
        + [
            nodes[np.arange(len(base)), (M[prev].cumsum(1) < q).sum(1)]
            for q in [0.5, 0.9, 0.95]
        ]
    )
    d.update(
        nodes=nodes, prev=prev, base=base, fore=np.ascontiguousarray(forecasts), cls=cls
    )
    return d


def rules(v, t, G, monthly):
    Q = [0.1, 0.25, 0.5, 0.75, 0.9]
    pairs = [(i, j) for i in range(3) for j in range(2, 5) if i < j]
    fixed = np.quantile(v["price"], Q)
    for d in (v, t):
        p = d["price"]
        cuts = d["daycut"]
        daily = np.array([np.quantile(p[l:r], Q) for l, r in zip(cuts, cuts[1:])]).T
        vals = np.repeat(daily, np.diff(cuts), axis=1)
        d["buy"] = np.vstack(
            [np.full(len(p), fixed[i]) for i, j in pairs] + [vals[i] for i, j in pairs]
        )
        d["sell"] = np.vstack(
            [np.full(len(p), fixed[j]) for i, j in pairs] + [vals[j] for i, j in pairs]
        )
    lib = [[0, 0, 0, 0, 0, 0]]
    for fi in range(len(t["fore"])):
        if monthly:
            for target in [0.7, 0.8, 0.9, 1, 1.1, 1.2, 1.4]:
                for refill in [0.7, 0.85, 0.95, 1.0]:
                    for track in [0.0, 1.0]:
                        lib.append([1, fi, 0, refill, target, track])
        else:
            if G < 1e7:
                lib.append([1, fi, 0, 0, 0, 0])
            for q in range(len(pairs) * 2):
                for fill in [G, 1e9] if G < 1e7 else [1e9]:
                    for rev in [0, 0.25, 0.5, 0.75, 1.0]:
                        lib.append([2, fi, q, rev, fill, 0])
    return np.array(lib, dtype=float)


def cases(site):
    names = MAIN.copy()
    if site in CORE:
        names += EXTRA
    if site in CORE[:2]:
        names += ["historical", "historical_only"]
    for name in names:
        yield name, "base"
        if site not in CORE:
            continue
        if name in (
            "tou20",
            "tou30",
            "da2022",
            "da2024",
            "historical",
            "irish",
            "flat",
        ):
            for ch in ["fine", "nodes16", "tail", "wear05", "wear2", "curve"]:
                yield name, ch
            if name in ("tou20", "da2022", "irish"):
                yield name, "power"
        if name == "monthly":
            yield name, "fine"
        if site in CORE[:2] and name in (
            "historical",
            "tou20",
            "monthly",
            "da2022",
            "irish",
        ):
            yield name, "minute"
