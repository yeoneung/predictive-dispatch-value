"""Check that the site-matched excess penalty is not doing all the work."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from design import PANEL, ROOT
from engine import oracle, select_rule, simulate
from forecast import direct, enhanced, rich_sim
from run import bill, rule_args, setup


def task(args):
    s, n, folder = args
    path = folder / f"{s}-{n}_slope.json"
    if path.exists():
        return "skip"
    f, v, t, fit, p = setup(s, n, "base")
    B, P, G, lam, w, curv, gamma = p
    lam = 0.15 if not n.endswith("_only") else 0.0
    p = (B, P, G, lam, w, curv, gamma)
    bins, weights = direct(f, v, t, fit)
    lib = enhanced(v, t, G)
    scores = select_rule(*rule_args(v), *p, lib)
    pars = lib[scores.argmin()]
    minute = np.empty((0, 15))
    _, rec = simulate(*rule_args(t), *p, pars, minute, True)
    rows = {"strong": bill(t, rec, *p, minute)}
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
        minute,
        33,
        4,
    )
    rows["ridge8"] = bill(t, rec, *p, minute)
    best = oracle(t["kw"], t["price"], B, P, G, lam, w)
    assert all(sum(x["total"] for x in y) >= best - 1e-4 for y in rows.values())
    path.with_suffix(".part").write_text(
        json.dumps(
            dict(
                site=s, case=n, slope=lam, months=rows, rule=pars.tolist(), perfect=best
            ),
            allow_nan=False,
        )
    )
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
        for n in ["tou20", "irish", "da2022", "da2022_only"]
    ]
    with ProcessPoolExecutor(a.workers) as pool:
        for item in pool.map(task, jobs):
            print(item, flush=True)
