"""Evaluate the service-fee screen without tuning it to the new industrial panel."""

import os

for key in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"
import argparse, json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from engine import simulate
from forecast import direct, enhanced, rich_sim
from industry import INDUSTRY, SLOPES
from run import setup, bill, rule_args


def task(job):
    site, mode, folder = job
    dest = folder / f"{site}_{mode}_screen.json"
    if dest.exists():
        return dest.stem
    # Only the preselected parameters and training/calibration choice are read here.
    model = json.loads((folder / f"{site}_{mode}.json").read_text())
    p = tuple(model["params"])
    f, v, t, fit, _ = setup(site, "historical", "base")
    bins, weights = direct(f, v, t, fit)
    enhanced(v, t, p[2])
    empty = np.empty((0, 15))
    _, r = simulate(*rule_args(v), *p, np.array(model["choice"]), empty, True)
    m = rich_sim(
        v["kw"],
        v["base"],
        v["price"],
        v["daycut"],
        v["shift"],
        bins,
        weights,
        v["nodes"],
        fit[4],
        *p,
        1,
        empty,
        33,
        4,
    )
    rows = {"rule": bill(v, r, *p, empty), "direct": bill(v, m, *p, empty)}
    tmp = dest.with_suffix(".part")
    tmp.write_text(json.dumps(rows, allow_nan=False))
    tmp.replace(dest)
    return dest.stem


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--out", type=Path, default=Path("results"))
    a = ap.parse_args()
    jobs = [(s, k, a.out / "extension") for k in SLOPES for s in INDUSTRY]
    with ProcessPoolExecutor(a.workers) as pool:
        for name in pool.map(task, jobs):
            print(name, flush=True)
