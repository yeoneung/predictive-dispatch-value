"""Reproduce the paired benchmark with restartable per-case files."""

import os

for key in (
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "NUMBA_NUM_THREADS",
):
    os.environ[key] = "1"
import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
from design import CORE, ROOT, SITES, cases, inputs, prices, rules, signals, train
from engine import REF, RHO, oracle, plan, select_rule, simulate


def bill(d, rec, B, P, G, lam, w, curv, gamma, minute, rho=RHO, soc_fee=0.0):
    u, a, z, g = rec.T
    prev = np.r_[0.5 * B, z[:-1]]
    low = np.maximum(-P, (prev - B) / (0.25 * rho))
    high = np.minimum(P, 4 * prev)
    assert np.max(low - u) < 1e-6 and np.max(u - high) < 1e-6
    clamp = (
        np.minimum(u[:, None], minute).mean(1)
        if len(minute)
        else np.minimum(u, d["kw"])
    )
    np.testing.assert_allclose(a, clamp, atol=1e-7)
    np.testing.assert_allclose(g, d["kw"] - a, atol=1e-7)
    np.testing.assert_allclose(
        z, prev + 0.25 * (rho * np.maximum(-a, 0) - np.maximum(a, 0)), atol=1e-7
    )
    assert min(g.min(), z.min(), B - z.max()) >= -1e-6
    rows = []
    for l, r in zip(d["monthcut"], d["monthcut"][1:]):
        s = slice(l, r)
        energy = 0.25 * np.dot(d["price"][s], g[s])
        fee = 0.25 * lam * np.maximum(g[s] - G, 0).sum() + gamma * g[s].max()
        loss = (
            0.25
            * (
                w * np.abs(a[s])
                + curv * a[s] ** 2 / P
                + soc_fee * np.abs(a[s]) * (2 * prev[s] / B - 1) ** 2
            ).sum()
        )
        credit = -REF * (z[r - 1] - prev[l])
        rows.append(
            dict(
                month=int(d["month"][l]),
                energy=energy,
                fee=fee,
                wear=loss,
                inventory=credit,
                total=energy + fee + loss + credit,
                peak=g[s].max(),
                throughput=np.abs(a[s]).sum() * 0.25,
                limited=int((a[s] < u[s] - 1e-6).sum()),
            )
        )
    return rows


def setup(site, name, ch):
    f, v, t, P, G, lam = inputs(site)
    B = 2 * P * 0.8 * 0.95
    w = 0.0375
    curv = 0.0
    gamma = 29.06 if name == "monthly" else 0.0
    if gamma:
        lam = 0.0
    if name.endswith("_only"):
        G = 1e9
        lam = 0.0
    if ch == "power":
        P *= 0.65
    if ch == "wear05":
        w *= 0.5
    if ch == "wear2":
        w *= 2
    if ch == "curve":
        curv = w
    fit = train(f, 16 if ch == "nodes16" else 8)
    for d in (v, t):
        signals(d, fit)
        d["price"] = prices(d, name)
    return f, v, t, fit, (B, P, G, lam, w, curv, gamma)


def rule_args(d):
    return d["kw"], d["fore"], d["price"], d["buy"], d["sell"], d["month"]


def job(site, name, ch, folder):
    path = folder / f"{site}-{name}-{ch}.json"
    if path.exists():
        return path.stem, "exists"
    tic = time.perf_counter()
    f, v, t, fit, param = setup(site, name, ch)
    B, P, G, lam, w, curv, gamma = param
    minute = t["minute"] if ch == "minute" else np.empty((0, 15))
    lib = rules(v, t, G, gamma)
    scores = select_rule(*rule_args(v), *param, lib)
    ix = np.argmin(scores)
    pars = lib[ix]
    cost, rec = simulate(*rule_args(t), *param, pars, minute, True)
    rows = {"rule": bill(t, rec, *param, minute)}
    assert abs(sum(row["total"] for row in rows["rule"]) - cost) < 1e-5
    tracks = {"rule": rec}
    # Compare against a cheaper calibration with only the plain lag forecast.
    restrict = np.flatnonzero(lib[:, 1] == 0)
    simple = lib[restrict[scores[restrict].argmin()]]
    simplecost, rs = simulate(*rule_args(t), *param, simple, minute, True)
    rows["lag_rule"] = bill(t, rs, *param, minute)
    nz = (33 if ch == "fine" else 17) if gamma else (65 if ch == "fine" else 33)
    nr = (81 if ch == "fine" else 41) if gamma else 1
    steps = 8 if ch == "fine" else 4
    R = max(f["kw"].max(), t["nodes"].max()) + P
    # The node envelope is determined by the fitted calendar and residuals alone.
    full = None
    if not gamma and not curv:
        full = oracle(t["kw"], t["price"], B, P, G, lam, w)
    timings = {"setup_rule_oracle": time.perf_counter() - tic}
    methods = ["markov"]
    if ch == "base":
        methods += ["independent", "point"]
    if ch == "fine" and gamma:
        methods += ["independent"]
    for method in methods:
        before = time.perf_counter()

        def solve(d, tail, learn):
            nodes, weights, reg, prev = d["nodes"], fit[5], fit[3], d["prev"]
            if method == "independent":
                weights = fit[4].reshape(1, -1)
                reg = reg * 0
                prev = prev * 0
            if method == "point":
                nodes = d["base"][:, None].copy()
                weights = np.ones((1, 1))
                reg = np.zeros(1, dtype=int)
                prev = prev * 0
            if tail is None:
                tail = np.broadcast_to(
                    -REF * np.linspace(0, B, nz)[:, None, None], (nz, nr, len(weights))
                ).copy()
            cuts = d["monthcut"] if gamma else d["daycut"]
            return plan(
                d["kw"],
                d["price"],
                d["base"],
                nodes,
                weights,
                reg,
                prev,
                cuts,
                *param,
                R,
                steps,
                tail,
                minute,
                method == "point",
                learn,
            )

        tail = None
        if ch == "tail":
            tail = solve(v, None, True)[1]
        rec, _ = solve(t, tail, False)
        timings[method] = time.perf_counter() - before
        rows[method] = bill(t, rec, *param, minute)
        tracks[method] = rec
    if full is not None:
        assert full <= min(sum(m["total"] for m in x) for x in rows.values()) + 1e-4
    if site in CORE and ch == "base":
        np.savez_compressed(path.with_suffix(".npz"), **tracks)
    payload = dict(
        site=site,
        case=name,
        variant=ch,
        parameters=param,
        nz=nz,
        nr=nr,
        steps=steps,
        R=R,
        validation_rule=pars.tolist(),
        library=len(lib),
        validation_cost=scores[ix],
        perfect=full,
        months=rows,
        timing=timings,
    )
    path.with_suffix(".part").write_text(json.dumps(payload, allow_nan=False))
    path.with_suffix(".part").replace(path)
    return path.stem, round(time.perf_counter() - tic, 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument(
        "--suite", choices=["smoke", "prices", "monthly", "all"], default="all"
    )
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    folder = ROOT / args.out
    folder.mkdir(exist_ok=True, parents=True)
    tasks = [
        (s, n, c, folder)
        for s in SITES
        for n, c in cases(s)
        if args.suite == "all"
        or (args.suite == "monthly" and n == "monthly")
        or (args.suite == "prices" and n != "monthly")
        or (
            args.suite == "smoke"
            and s == "industrial1"
            and n == "tou20"
            and c == "base"
        )
    ]
    tasks.sort(key=lambda t: (t[2] != "base", t[1] == "monthly", t[2] == "fine"))
    pending = [a for a in tasks if not (folder / ("%s-%s-%s.json" % a[:3])).exists()]
    print("pending", len(pending), "of", len(tasks), flush=True)
    if not pending:
        return
    print(job(*pending.pop(0)), flush=True)
    with ProcessPoolExecutor(args.workers) as pool:
        futures = {pool.submit(job, *a): a for a in pending}
        errors = []
        for future in as_completed(futures):
            try:
                print(future.result(), flush=True)
            except Exception:
                import traceback

                traceback.print_exc()
                errors.append(futures[future])
                print("failed", errors[-1], flush=True)
        if errors:
            raise RuntimeError(errors)


if __name__ == "__main__":
    main()
