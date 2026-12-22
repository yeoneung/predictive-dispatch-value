"""Exploratory pretest gate and richer direct autoregressive forecast benchmark."""

import os

for key in ["MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"]:
    os.environ[key] = "1"
import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from design import CORE, MAIN, ROOT, SITES, rules
from engine import REF, plan, select_rule, simulate
from forecast import DEEP, direct, rich_sim
from run import bill, rule_args, setup


def task(args):
    site, name, folder, deep = args
    path = folder / (site + "-" + name + ("_rich.json" if deep else "_gate.json"))
    if path.exists():
        return "skip"
    f, v, t, fit, p = setup(site, name, "base")
    B, P, G, lam, w, curv, gamma = p
    empty = np.empty((0, 15))
    if deep:
        bins, weights = direct(f, v, t, fit)
        lib = rules(v, t, G, False)
        scores = select_rule(*rule_args(v), *p, lib)
        pars = lib[scores.argmin()]
        _, rec = simulate(*rule_args(t), *p, pars, empty, True)
        rows = {"rich_rule": bill(t, rec, *p, empty)}
        for i, model in enumerate(["lag8", "ridge8"]):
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
                i,
                empty,
                33,
                4,
            )
            rows[model] = bill(t, rec, *p, empty)
        payload = dict(
            months=rows,
            rule=pars.tolist(),
            mae=np.mean(np.abs(t["ridge"] - t["kw"])),
            lag_mae=np.mean(np.abs(t["fore"][0] - t["kw"])),
        )
    else:
        tail = (-REF * np.linspace(0, B, 33))[:, None, None].repeat(3, axis=2)
        rec, _ = plan(
            v["kw"],
            v["price"],
            v["base"],
            v["nodes"],
            fit[5],
            fit[3],
            v["prev"],
            v["daycut"],
            *p,
            1.0,
            4,
            tail,
            empty,
            False,
            False,
        )
        rows = bill(v, rec, *p, empty)
        payload = dict(n=len(rows), validation=sum(x["total"] for x in rows))
    path.with_suffix(".part").write_text(json.dumps(payload, allow_nan=False))
    path.with_suffix(".part").replace(path)
    return path.stem


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    folder = ROOT / args.out
    folder.mkdir(exist_ok=True)
    tasks = [
        (s, n, folder, True)
        for s in CORE
        for n in DEEP
        if n != "historical" or s in CORE[:2]
    ]
    tasks += [(s, n, folder, False) for s in SITES for n in MAIN]
    print(task(tasks[0]), flush=True)
    with ProcessPoolExecutor(args.workers) as pool:
        for result in pool.map(task, tasks[1:]):
            print(result, flush=True)
