"""Isolate distribution modeling from direct forecast quality on identical horizons."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from design import CORE, MAIN, PANEL, ROOT
from forecast import DEEP, direct, rich_sim
from run import bill, setup


def task(item):
    s, n, folder = item
    path = folder / f"{s}-{n}_point.json"
    if path.exists():
        return "skip"
    f, v, t, fit, p = setup(s, n, "base")
    bins, weights = direct(f, v, t, fit)
    # Conditional means after clipping the same nodes. The near-field supports are all nonnegative.
    lag = t["shift"]
    for k in range(16):
        orig = t["base"][k:] + lag[: len(lag) - k, k]
        lag[: len(lag) - k, k] = (
            np.maximum(0.0, orig[:, None] + bins[k]) @ weights - t["base"][k:]
        )
    mean = (t["nodes"] @ fit[4])[:, None].copy()
    empty = np.empty((0, 15))
    rec = rich_sim(
        t["kw"],
        t["base"],
        t["price"],
        t["daycut"],
        lag,
        np.zeros((16, 1)),
        np.ones(1),
        mean,
        np.ones(1),
        *p,
        1,
        empty,
        33,
        4,
    )
    data = bill(t, rec, *p, empty)
    path.with_suffix(".part").write_text(json.dumps(dict(months=data), allow_nan=False))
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
        for s in PANEL["extra"]
        for n in list(filter(lambda n: n in DEEP, MAIN)) + ["da2022_only"]
    ]
    jobs += [(s, "historical", folder) for s in CORE[:2]]
    with ProcessPoolExecutor(a.workers) as pool:
        for item in pool.map(task, jobs):
            print(item, flush=True)
