"""Independent LP tests for the closed-form perfect-information gap."""

import argparse
import json

import numpy as np
import pandas as pd
from design import ROOT, SITES, inputs
from diagnose import lp
from engine import DT, REF, RHO, move, stage


def gap(load, B, P, G, lam, p, w, delta):
    nu = (p * (1 - RHO) + w) / RHO
    beta = lam - w
    z = z0 = B * 0.5
    D = 0.0
    H = 0.0
    actual = 0.0
    for x in load:
        a = max(-P, (z - B) / (DT * RHO), min(P, z / DT, x - G))
        z, a = move(z, a, x, B)
        actual += stage(a, x, p, G, lam, w, 0.0, P)
        D += DT * max(a, 0)
        H += DT * max(0.0, min(x - G, P))
    actual -= (p + delta) * (z - z0)
    if beta >= nu:
        formula = (nu - delta) * (z - max(z0 - D, 0))
    else:
        formula = (
            (nu - beta) * D
            + (nu - delta) * (z - z0)
            + max(0, beta - delta) * min(z0, H)
        )
    return dict(
        cost=actual,
        gap=formula,
        terminal=z,
        initial=z0,
        discharge=D,
        service=H,
        cutoff=w + nu,
        high=bool(beta >= nu),
    )


def run(folder, out):
    rng = np.random.default_rng(911)
    errors = []
    for k in range(200):
        P = rng.uniform(1, 150)
        B = P * rng.uniform(0.1, 4.0)
        p = rng.uniform(0.05, 0.6)
        w = rng.uniform(0, 0.15)
        G = rng.uniform(0, 300)
        nu = (p * (1 - RHO) + w) / RHO
        lam = [0, w * 0.5, w + 0.6 * nu, w + nu, w + 2 * nu][k % 5]
        delta = [0, nu * 0.4, nu, nu * rng.random()][(k // 5) % 4]
        L = rng.uniform(0, 400, rng.integers(1, 300))
        b = gap(L, B, P, G, lam, p, w, delta)
        best = lp(L, np.full(len(L), p), B, P, G, lam, w, credit=p + delta)
        errors.append(abs(b["cost"] - best - b["gap"]))
    assert max(errors) < 1e-5
    bounds = json.loads((folder / "bounds.json").read_text())
    results = []
    for s in SITES:
        f, v, t, P, G, lam = inputs(s)
        b = gap(t["kw"], 2 * P * 0.76, P, G, lam, REF, 0.0375, 0)
        err = abs(bounds[s]["actual"] - b["gap"])
        assert err < 1e-5
        results.append(dict(site=s, slope=lam, oracle_error=err, **b))
    pd.DataFrame(results).to_csv(out / "certificate.csv", index=False)
    print(
        "LP tests",
        len(errors),
        "max absolute error",
        max(errors),
        "meter errors",
        max(x["oracle_error"] for x in results),
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="results")
    ap.add_argument("--out", default="analysis")
    a = ap.parse_args()
    run(ROOT / a.input, ROOT / a.out)
