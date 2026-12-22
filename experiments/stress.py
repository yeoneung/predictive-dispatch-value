"""Exploratory expanded rule and direct-forecast checks after the initial panel comparison."""

import os

for k in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ[k] = "1"
import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from design import CORE, MAIN, ROOT, SITES
from engine import select_rule, simulate
from forecast import DEEP, direct, enhanced, rich_sim
from run import bill, rule_args, setup


def task(args):
    site, name, folder = args
    path = folder / f"{site}-{name}_stress.json"
    if path.exists():
        return "skip"
    f, v, t, fit, p = setup(site, name, "base")
    B, P, G, lam, w, curve, gamma = p
    bins, weights = direct(f, v, t, fit)
    lib = enhanced(v, t, G)
    scores = select_rule(*rule_args(v), *p, lib)
    pars = lib[scores.argmin()]
    empty = np.empty((0, 15))
    _, rec = simulate(*rule_args(t), *p, pars, empty, True)
    rows = {"strong": bill(t, rec, *p, empty)}
    if site not in CORE and name in DEEP:
        rec = rich_sim(
            t["kw"],
            t["base"],
            t["price"],
            t["daycut"],
            t["shift"],
            bins,
            weights,
            t["nodes"],
            fit[4],
            *p,
            1,
            empty,
            33,
            4,
        )
        rows["ridge8"] = bill(t, rec, *p, empty)
    payload = dict(
        months=rows,
        choice=pars.tolist(),
        validation=min(scores),
        library=len(lib),
        mae=np.mean(abs(t["ridge"] - t["kw"])),
        lag=np.mean(abs(t["fore"][0] - t["kw"])),
    )
    path.with_suffix(".part").write_text(json.dumps(payload, allow_nan=False))
    path.with_suffix(".part").replace(path)
    return path.stem


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    folder = ROOT / a.out
    folder.mkdir(exist_ok=True)
    jobs = [
        (s, n, folder)
        for s in SITES
        for n in MAIN + (["historical"] if s in CORE[:2] else [])
    ]
    print(task(jobs[0]), flush=True)
    with ProcessPoolExecutor(a.workers) as pool:
        for item in pool.map(task, jobs[1:]):
            print(item, flush=True)
