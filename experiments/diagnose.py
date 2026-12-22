"""Out-of-time forecast checks, chronological block MPC and perfect-foresight benchmark."""

import os

for name in ["MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"]:
    os.environ[name] = "1"
import argparse
import hashlib
import json

import numpy as np
from design import CORE, PANEL, ROOT, SITES, inputs, prices, signals, train
from engine import DT, REF, RHO, move, oracle, stage
from numba import njit
from run import bill, setup
from scipy import sparse
from scipy.optimize import linprog


def forecast(t, fit, G):
    nodes = t["nodes"]
    mask = nodes > G
    load = t["kw"]
    raw = load > G
    rows = {}
    for name, W in [("independent", fit[4][None, :]), ("markov", fit[-1])]:
        prev = np.minimum(t["prev"], len(W) - 1)
        probs = W[prev]
        es = (probs * mask).sum(axis=1)
        vol = (probs * np.maximum(0, nodes - G)).sum(axis=1)
        # Joint survival of four upcoming quarters, under the model itself.
        surv = np.ones((len(raw) - 3, len(W)))
        for k in (3, 2, 1, 0):
            surv = (
                surv[:, np.minimum(fit[3], len(W) - 1)] * mask[k : k + len(surv)]
            ) @ W.T
        four = surv[np.arange(len(surv)), prev[:-3]]
        truth = raw[:-3] & raw[1:-2] & raw[2:-1] & raw[3:]
        starts = raw & ~np.r_[False, raw[:-1]]
        # Ratio of predicted total duration to expected starts in generative sequences.
        A = np.eye(len(W))[np.minimum(fit[3], len(W) - 1)]
        T = W @ A
        stationary = np.linalg.lstsq(
            np.vstack((T.T - np.eye(len(W)), np.ones(len(W)))),
            np.r_[np.zeros(len(W)), 1],
            rcond=None,
        )[0]
        prob = stationary @ W
        exp = mask @ prob
        lastbelow = (~mask[:-1] * prob) @ A
        pstart = exp[0] + (lastbelow * (mask[1:] @ W.T)).sum()
        rows[name] = dict(
            n=len(raw),
            rate=raw.mean(),
            p=es.mean(),
            brier=((es - raw) ** 2).mean(),
            excess=np.maximum(0, load - G).mean(),
            pred_excess=vol.mean(),
            magnitude=np.maximum(0, load - G).sum() / max(1, raw.sum()),
            pred_magnitude=vol.sum() / max(1e-12, es.sum()),
            run=raw.sum() / max(1, starts.sum()),
            modelrun=exp.sum() / max(pstart, 1e-12),
            four=truth.mean(),
            pred4=four.mean(),
            brier4=((truth - four) ** 2).mean(),
            mae=np.abs((probs * nodes).sum(1) - load).mean(),
            lag_mae=np.abs(t["fore"][0] - load).mean(),
            bins=[
                [int(ix.sum()), float(es[ix].sum()), int(raw[ix].sum())]
                for ix in [
                    (es >= a) & (es < b)
                    for a, b in zip(
                        [0, 0.01, 0.05, 0.1, 0.2, 0.4, 0.6, 0.8],
                        [0.01, 0.05, 0.1, 0.2, 0.4, 0.6, 0.8, 1.01],
                    )
                ]
            ],
        )
    return rows


def lp(load, prices, B, P, G, lam, w, gamma=0.0, months=None, credit=REF):
    """Independent continuous LP. AC powers and inventory, separate excess and monthly epigraphs."""
    n = len(load)
    m = 0 if not gamma else int(months.max())
    I = sparse.eye(n, format="csr")
    A = sparse.hstack(
        [
            -DT * RHO * I,
            DT * I,
            I - sparse.eye(n, k=-1, format="csr"),
            sparse.csr_matrix((n, n + m)),
        ]
    )
    rhs = np.zeros(n)
    rhs[0] = B * 0.5
    zero = sparse.csr_matrix((n, n))
    empty = sparse.csr_matrix((n, m))
    M = [
        sparse.hstack([-I, I, zero, zero, empty]),
        sparse.hstack([I, -I, zero, -I, empty]),
    ]
    b = [load, G - load]
    if gamma:
        H = sparse.coo_matrix((np.ones(n), (np.arange(n), months - 1)), shape=(n, m))
        M.append(sparse.hstack([I, -I, zero, zero, -H]))
        b.append(-load)
    c = np.r_[
        DT * (prices + w),
        DT * (w - prices),
        np.zeros(n - 1),
        -credit,
        np.full(n, DT * lam),
        np.full(m, gamma),
    ]
    res = linprog(
        c,
        A_ub=sparse.vstack(M),
        b_ub=np.concatenate(b),
        A_eq=A,
        b_eq=rhs,
        bounds=[(0, P)] * (2 * n) + [(0, B)] * n + [(0, None)] * (n + m),
        method="highs",
    )
    if not res.success:
        raise RuntimeError(res.message)
    return res.fun + DT * prices @ load + credit * B * 0.5


@njit(cache=True)
def scenario(load, base, month, slot, history, idx, count, B, P, G, gamma):
    """Every quarter, evaluate one command and a causal lag-policy rollout on 12 contiguous analogue blocks."""
    z = 0.5 * B
    r = 0.0
    rec = np.zeros((len(load), 4))
    for k in range(len(load)):
        if k > 0 and month[k] != month[k - 1]:
            r = 0.0
        h = 1
        while h < 16 and k + h < len(load) and month[k + h] == month[k]:
            h += 1
        lag = load[k - 1] - base[k - 1] if k else 0.0
        s = slot[k]
        sel = np.empty(12, dtype=np.int64)
        dist = np.full(12, np.inf)
        for i in range(count[s]):
            j = idx[s, i]
            diff = abs(history[j - 1] - lag)
            if diff < dist[11]:
                l = 11
                while l > 0 and dist[l - 1] > diff:
                    dist[l] = dist[l - 1]
                    sel[l] = sel[l - 1]
                    l -= 1
                dist[l] = diff
                sel[l] = j
        best = np.inf
        chosen = 0.0
        for ci in range(-8, 10):
            u = P * ci / 8 if ci <= 8 else base[k] + 0.778800783 * lag - max(G, r)
            u = max(-P, (z - B) / (DT * RHO), min(z / DT, P, u))
            val = 0.0
            for i in range(12):
                j = sel[i]
                zz = z
                rr = r
                ll = lag
                for d in range(h):
                    L = max(0.0, base[k + d] + history[j + d])
                    cmd = u
                    if d > 0:
                        mean = max(0.0, base[k + d] + 0.778800783 * ll)
                        cmd = max(
                            -P,
                            (zz - B) / (DT * RHO),
                            min(zz / DT, P, mean - max(rr, G)),
                        )
                    zz, a = move(zz, cmd, L, B)
                    rr = max(rr, L - a)
                    ll = L - base[k + d]
                    val += DT * (-REF * a + 0.0375 * abs(a))
                val += gamma * (rr - r) - REF * (zz - z)
            if val < best:
                best = val
                chosen = u
        z, a = move(z, chosen, load[k], B)
        r = max(r, load[k] - a)
        rec[k, 0] = chosen
        rec[k, 1] = a
        rec[k, 2] = z
        rec[k, 3] = load[k] - a
    return rec


def monthly(site):
    f, v, t, fit, p = setup(site, "monthly", "base")
    B, P, G, lam, w, curv, gamma = p
    hist = f["kw"] - fit[0][f["slot"]]
    slot = lambda a: ((a["slot"] // 96 >= 5) * 96 + a["slot"] % 96).astype(np.int64)
    grid = slot(f)
    valid = np.r_[
        False,
        f["ns"][16:] - f["ns"][:-16] == 16 * 900000000000,
        np.zeros(15, dtype=bool),
    ]
    ids = [np.flatnonzero((grid == s) & valid) for s in range(192)]
    count = np.array(list(map(len, ids)))
    assert min(count) >= 12
    idx = np.zeros((192, max(count)), dtype=np.int64)
    for i, m in enumerate(ids):
        idx[i, : len(m)] = m
    rec = scenario(
        t["kw"], t["base"], t["month"], slot(t), hist, idx, count, B, P, G, gamma
    )
    rows = bill(t, rec, *p, np.empty((0, 15)))
    opt = lp(t["kw"], t["price"], B, P, G, lam, w, gamma, t["month"])
    return dict(months=rows, perfect=opt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results")
    out = ROOT / ap.parse_args().out
    out.mkdir(exist_ok=True)
    samples = {}
    bounds = {}
    for site in SITES:
        path = ROOT / "data" / (site + ".npz")
        assert (
            hashlib.sha256(path.read_bytes()).hexdigest() == PANEL["hashes"][path.name]
        )
        f, v, t, P, G, lam = inputs(site)
        B = 0.95 * 0.8 * 2 * P
        for n in (8, 16):
            fit = train(f, n)
            signals(t, fit)
            m = forecast(t, fit, G)
            samples[site + "-" + str(n)] = m
        p = prices(t, "flat")
        val = oracle(t["kw"], p, B, P, G, lam, 0.0375)
        z = B * 0.5
        cost = 0.0
        for L in t["kw"]:
            u = max(-P, (z - B) / (DT * RHO), min(P, z / DT, L - G))
            z, a = move(z, u, L, B)
            cost += stage(a, L, REF, G, lam, 0.0375, 0.0, P)
        cost -= REF * (z - B * 0.5)
        nu = (REF * (1 - RHO) + 0.0375) / RHO
        bounds[site] = dict(
            K=B * nu,
            zend=z,
            actual=cost - val,
            threshold=G,
            slope=lam,
            n=len(p),
            months=len(t["monthcut"]) - 1,
            capacity=P * 2,
            ok=bool(lam >= 0.0375 + nu),
        )
        if lam >= 0.0375 + nu:
            assert -1e-5 <= cost - val <= z * nu + 1e-5
    for name, d in [("calibration", samples), ("bounds", bounds)]:
        (out / (name + ".json")).write_text(json.dumps(d, allow_nan=False))
    print("forecast and bounds complete", flush=True)
    for site in CORE:
        path = out / (site + "_rolling.json")
        if not path.exists():
            path.write_text(json.dumps(monthly(site), allow_nan=False))
        print(site, flush=True)


if __name__ == "__main__":
    main()
