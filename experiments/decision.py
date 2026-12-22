"""Decision screen inputs and paired sub-interval and grid diagnostics."""

import os

for key in ["MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"]:
    os.environ[key] = "1"
import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from design import CORE, MAIN, ROOT, SITES
from engine import select_rule, simulate
from forecast import DEEP, direct, enhanced, rich_sim
from run import bill, rule_args, setup


def task(args):
    site, name, check, folder = args
    path = folder / f"{site}-{name}_{check}.json"
    if path.exists():
        return "skip"
    f, v, t, fit, p = setup(site, name, "base")
    B, P, G, lam, w, curv, gamma = p
    bins, weights = direct(f, v, t, fit)
    d = v if check == "validation" else t
    minute = t["minute"] if check == "device" else np.empty((0, 15))
    nz, levels = (65, 8) if check == "resolution" else (33, 4)
    rec = rich_sim(
        d["kw"],
        d["base"],
        d["price"],
        d["daycut"],
        d["shift"],
        bins,
        weights,
        d["nodes"],
        fit[4],
        *p,
        1,
        minute,
        nz,
        levels,
    )
    rows = bill(d, rec, *p, minute)
    payload = dict(months=rows, cost=sum(x["total"] for x in rows), nz=nz)
    if check != "validation":
        lib = enhanced(v, t, G)
        scores = select_rule(*rule_args(v), *p, lib)
        _, record = simulate(*rule_args(t), *p, lib[scores.argmin()], minute, True)
        payload["rule"] = bill(t, record, *p, minute)
        np.savez_compressed(path.with_suffix(".npz"), ridge=rec, rule=record)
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
        (s, n, ch, folder)
        for ch in ("trace", "device", "resolution")
        for s in CORE[:2]
        for n in ("historical", "tou20", "irish", "da2022")
    ]
    jobs += [(s, n, "validation", folder) for s in SITES for n in MAIN if n in DEEP]
    print(task(jobs[0]), flush=True)
    with ProcessPoolExecutor(a.workers) as pool:
        for item in pool.map(task, jobs[1:]):
            print(item, flush=True)
