"""Paired four-hour stochastic rollout. Contiguous and shuffled paths share all lead marginals."""

import os

for key in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse
import numpy as np
from numba import njit
from design import SITES, rules
from forecast import direct
from engine import DT, RHO, REF, move, select_rule, simulate
from run import setup, bill, rule_args


@njit(cache=True)
def rollout(load, months, base, shifts, errors, B, P, G, lam, w, curve, gamma):
    """First-action search with causal recourse. errors index [origin, path, lead]."""
    n, paths, horizon = errors.shape
    z, peak = B / 2, 0.0
    rec = np.empty((n, 4))
    future = np.empty((paths, horizon))
    actions = np.empty((paths, horizon))
    for k in range(n):
        if k and months[k] != months[k - 1]:
            peak = 0.0
        h = 1
        while h < horizon and k + h < n and months[k + h] == months[k]:
            h += 1
        mean = 0.0
        for i in range(paths):
            for j in range(h):
                mu = base[k + j] + shifts[k, j]
                future[i, j] = max(0.0, mu + errors[k, i, j])
                # Recourse at step j only sees the previous scenario observations.
                actions[i, j] = max(
                    0.0,
                    mu
                    + (
                        0.0
                        if j == 0
                        else 0.778800783
                        * (future[i, j - 1] - base[k + j - 1] - shifts[k, j - 1])
                    ),
                )
            mean += future[i, 0] / paths
        best, chosen = np.inf, 0.0
        for c in range(-8, 10):
            req = P * c / 8 if c <= 8 else mean - max(peak, G)
            first = max(-P, (z - B) / (DT * RHO), min(z / DT, P, req))
            score = 0.0
            for i in range(paths):
                zz, rr = z, peak
                loss = 0.0
                for j in range(h):
                    if j == 0:
                        u = first
                    else:
                        plan = actions[i, j] - max(rr, G)
                        u = max(-P, (zz - B) / (DT * RHO), min(zz / DT, P, plan))
                    L = future[i, j]
                    zz, a = move(zz, u, L, B)
                    rr = max(rr, L - a)
                    loss += DT * (w * abs(a) - REF * a)
                score += loss + gamma * (rr - peak) - REF * (zz - z)
            if score < best:
                best, chosen = score, first
        z, a = move(z, chosen, load[k], B)
        peak = max(peak, load[k] - a)
        rec[k, 0] = chosen
        rec[k, 1] = a
        rec[k, 2] = z
        rec[k, 3] = load[k] - a
    return rec


def task(args):
    site, out = args
    dest = out / (site + "_mpc.json")
    if dest.exists():
        return site
    f, v, t, fit, p = setup(site, "monthly", "base")
    _, _, errors = direct(f, v, t, fit, return_errors=True)
    lib = rules(v, t, p[2], True)
    ix = select_rule(*rule_args(v), *p, lib).argmin()
    empty = np.empty((0, 15))
    _, rec = simulate(*rule_args(t), *p, lib[ix], empty, True)
    rows = {"rule": bill(t, rec, *p, empty)}
    rng = np.random.default_rng(713 + SITES.index(site))
    samples = errors[rng.integers(len(errors), size=(len(rec), 24))]

    def play(e):
        r = rollout(t["kw"], t["month"], t["base"], t["shift"], e, *p)
        return bill(t, r, *p, empty)

    rows["point"] = play(samples.mean(1, keepdims=True))
    rows["paths"] = play(samples)
    shuffled = rng.permuted(samples, axis=1)
    np.testing.assert_allclose(samples.mean(1), shuffled.mean(1), atol=1e-10)
    rows["shuffled"] = play(shuffled)
    tmp = dest.with_suffix(".part")
    tmp.write_text(json.dumps(dict(months=rows, choice=lib[ix].tolist(), power=p[1])))
    tmp.replace(dest)
    return site


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--out", type=Path, default=Path("results"))
    ap.add_argument("--site", choices=SITES)
    a = ap.parse_args()
    folder = a.out / "extension"
    folder.mkdir(exist_ok=True, parents=True)
    jobs = [(s, folder) for s in ([a.site] if a.site else SITES)]
    print(task(jobs[0]), flush=True)
    with ProcessPoolExecutor(a.workers) as pool:
        for name in pool.map(task, jobs[1:]):
            print(name, flush=True)
