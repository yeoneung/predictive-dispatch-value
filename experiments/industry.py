"""Out-of-source assessment on German industrial loads. Keep both price years separate."""

import os

for key in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from design import ROOT
from engine import select_rule, simulate, oracle
from forecast import direct, enhanced, rich_sim
from run import setup, bill, rule_args

INDUSTRY = list(json.loads((ROOT / "data/industry.json").read_text())["sites"])
SLOPES = ["matched", "uniform", "energy"]


def task(job):
    site, mode, out = job
    dest = out / f"{site}_{mode}.json"
    if dest.exists():
        return dest.stem
    f, v, t, fit, p = setup(site, "historical", "base")
    B, P, G, lam, w, curv, gamma = p
    if mode == "uniform":
        lam = 0.15
    if mode == "energy":
        G, lam = 1e9, 0.0
    p = (B, P, G, lam, w, curv, gamma)
    bins, weights = direct(f, v, t, fit)
    lib = enhanced(v, t, G)
    ix = select_rule(*rule_args(v), *p, lib).argmin()
    empty = np.empty((0, 15))
    _, r = simulate(*rule_args(t), *p, lib[ix], empty, True)
    m = rich_sim(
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
    cost = oracle(t["kw"], t["price"], B, P, G, lam, w)
    rows = {"rule": bill(t, r, *p, empty), "direct": bill(t, m, *p, empty)}
    for records in rows.values():
        assert sum(x["total"] for x in records) >= cost - 1e-4
    data = dict(months=rows, params=p, choice=lib[ix].tolist(), oracle=cost)
    tmp = dest.with_suffix(".part")
    tmp.write_text(json.dumps(data, allow_nan=False))
    tmp.replace(dest)
    return dest.stem


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--out", type=Path, default=Path("results"))
    ap.add_argument("--site", choices=INDUSTRY)
    a = ap.parse_args()
    folder = a.out / "extension"
    folder.mkdir(exist_ok=True, parents=True)
    jobs = [(s, k, folder) for k in SLOPES for s in ([a.site] if a.site else INDUSTRY)]
    print(task(jobs[0]), flush=True)
    with ProcessPoolExecutor(a.workers) as pool:
        for name in pool.map(task, jobs[1:]):
            print(name, flush=True)
