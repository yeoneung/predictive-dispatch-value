"""Direct planner robustness suite with matched information and re-selected rules."""

import os

for key in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"
import argparse, json, time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
from numba import njit
from design import CORE, SITES
from forecast import direct, enhanced
from direct_dp import dispatch, dependence
from engine import REF, simulate_physics
from run import bill, setup, rule_args

VARIANTS = [
    "replicate",
    "serial",
    "nodes16",
    "tail",
    "wear05",
    "wear2",
    "curve",
    "stress",
    "eta90",
    "eta98",
    "power",
    "fine",
]


def targets():
    for name in ("da2022", "da2024", "historical", "flat", "tou20", "tou30", "irish"):
        cohort = (
            SITES
            if name in ("da2022", "da2024")
            else CORE[:2]
            if name == "historical"
            else CORE
        )
        for site in cohort:
            yield site, name


@njit(cache=True)
def choose(
    load, fore, pr, buy, sell, mo, B, P, G, lam, w, curve, gamma, lib, rho, stress
):
    best, ix = np.inf, 0
    empty = np.empty((0, 15))
    for i in range(len(lib)):
        cost, _ = simulate_physics(
            load,
            fore,
            pr,
            buy,
            sell,
            mo,
            B,
            P,
            G,
            lam,
            w,
            curve,
            gamma,
            lib[i],
            empty,
            False,
            rho,
            stress,
        )
        if cost < best:
            best, ix = cost, i
    return ix


def solve(site, name, ch):
    f, v, t, fit, p = setup(
        site, name, ch if ch in ("wear05", "wear2", "curve", "power") else "base"
    )
    B, P, G, lam, w, curve, gamma = p
    eta = {"eta90": 0.90, "eta98": 0.98}.get(ch, 0.95)
    rho = eta**2
    if ch.startswith("eta"):
        B = 2 * P * 0.8 * eta
    stress = 0.0
    if ch == "stress":
        curve = stress = w
    p = B, P, G, lam, w, curve, gamma
    bins, mass, errors = direct(
        f, v, t, fit, n=16 if ch == "nodes16" else 8, return_errors=True
    )
    if ch == "serial":
        W, reg = dependence(errors, mass)
    else:
        W = np.tile(mass, (16, 1, 1))
        reg = np.zeros(len(mass), np.int64)
    nz, steps = (65, 8) if ch == "fine" else (33, 4)

    def play(d, tail, learn):
        return dispatch(
            d["kw"],
            d["base"],
            d["shift"],
            d["price"],
            d["daycut"],
            d["nodes"],
            fit[4][None, :].copy(),
            bins,
            W,
            reg,
            B,
            P,
            G,
            lam,
            w,
            curve,
            rho,
            stress,
            steps,
            tail,
            learn,
        )

    tail = -REF * np.linspace(0.0, B, nz)
    if ch == "tail":
        tail = play(v, tail, True)[1]
    rec = play(t, tail, False)[0]
    lib = enhanced(v, t, G)
    idx = choose(*rule_args(v), *p, lib, rho, stress)
    empty = np.empty((0, 15))
    score, reference = simulate_physics(
        *rule_args(t), *p, lib[idx], empty, True, rho, stress
    )
    rows = {
        k: bill(t, r, *p, empty, rho, stress)
        for k, r in (("rule", reference), ("direct", rec))
    }
    assert abs(sum(r["total"] for r in rows["rule"]) - score) < 1e-5
    return dict(
        months=rows,
        params=p,
        eta=eta,
        stress=stress,
        choice=lib[idx].tolist(),
        nodes=len(mass),
        nz=nz,
        steps=steps,
    )


def task(job):
    site, name, ch, folder = job
    dest = folder / f"{site}_{name}_{ch}.json"
    if dest.exists():
        return dest.stem + " cached"
    tic = time.perf_counter()
    result = solve(site, name, ch)
    tmp = dest.with_suffix(".part")
    tmp.write_text(json.dumps(result, allow_nan=False))
    tmp.replace(dest)
    return f"{dest.stem} {time.perf_counter() - tic:.2f}s"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--out", type=Path, default=Path("results"))
    ap.add_argument("--site", choices=SITES)
    ap.add_argument("--case")
    ap.add_argument("--variant", choices=VARIANTS)
    a = ap.parse_args()
    folder = a.out / "extension"
    folder.mkdir(exist_ok=True, parents=True)
    jobs = [
        (s, n, c, folder)
        for s, n in targets()
        if (not a.site or s == a.site) and (not a.case or n == a.case)
        for c in VARIANTS
        if not a.variant or c == a.variant
    ]
    if not jobs:
        raise ValueError("No matching design cell")
    print(task(jobs[0]), flush=True)
    with ProcessPoolExecutor(a.workers) as pool:
        futures = [pool.submit(task, job) for job in jobs[1:]]
        for fut in as_completed(futures):
            print(fut.result(), flush=True)
