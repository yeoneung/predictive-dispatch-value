"""Numerical cross-checks. No file output, no random split changes."""

import numpy as np
from design import CORE, signals
from diagnose import lp
from engine import REF, RHO, decide, oracle, plan
from run import setup


def test():
    rng = np.random.default_rng(704)
    errors = []
    for length in [1, 2, 6, 24, 96, 384]:
        for k in range(10):
            P = rng.uniform(2, 20)
            B = P * rng.uniform(0.1, 4.0)
            L = rng.uniform(0, 40, length)
            p = rng.uniform(0, 0.6, length)
            lam = 0.0 if k % 2 else rng.uniform(0.1, 4)
            G = rng.uniform(0, 30)
            w = 0.0375
            errors.append(
                abs(lp(L, p, B, P, G, lam, w) - oracle(L, p, B, P, G, lam, w))
            )
    for site in CORE[:2]:
        for name in ["da2022", "tou20", "historical"]:
            f, v, t, fit, par = setup(site, name, "base")
            B, P, G, lam, w, _, _ = par
            a = t["kw"][:2976]
            p = t["price"][:2976]
            errors.append(
                abs(lp(a, p, B, P, G, lam, w) - oracle(a, p, B, P, G, lam, w))
            )
    assert max(errors) < 1e-5, max(errors)
    print("Independent LP comparisons", len(errors), "max abs EUR", max(errors))
    # Explicit bilinear interpolation and brute-force expected cost at a state.
    worst = 0.0
    for trial in range(100):
        z, r = rng.uniform(0, 8), rng.uniform(0, 20)
        nodes = rng.uniform(0, 14, 8)
        W = rng.dirichlet(np.ones(8), 3)
        reg = np.array([0, 0, 0, 1, 1, 2, 2, 2])
        v = rng.normal(size=(17, 41, 3))
        o = np.empty(3)
        u = decide(
            z,
            r,
            2,
            nodes,
            W,
            reg,
            0.24,
            v,
            8.0,
            5.0,
            10.0,
            0.0,
            0.0375,
            0.0,
            29.06,
            22.0,
            4,
            o,
        )
        lo = max(-5.0, (z - 8.0) * 4 / RHO)
        hi = min(z * 4, 5.0)

        def score(x):
            a = np.minimum(x, nodes)
            g = nodes - a
            q = np.clip(z - 0.25 * np.where(a < 0, RHO * a, a), 0, 8) * 2
            b = np.minimum(22, np.maximum(g, r)) * 40 / 22
            i = np.minimum(q.astype(int), 15)
            j = np.minimum(b.astype(int), 39)
            y = q - i
            e = b - j
            value = sum(
                v[i + di, j + dj, reg] * wi * wj
                for di, wi in enumerate([1 - y, y])
                for dj, wj in enumerate([1 - e, e])
            )
            return W[2] @ (
                value
                + 0.25 * (0.24 * g + 0.0375 * abs(a))
                + 29.06 * np.maximum(g - r, 0)
            )

        brute = min(
            score(x)
            for x in np.r_[0, lo, hi, 1.25 * np.arange(-3, 4), nodes - r, nodes]
            if lo <= x <= hi
        )
        worst = max(worst, abs(score(u) - brute), abs(o[2] - brute))
    assert worst < 1e-8
    print("Monthly decisions 100 max abs EUR", worst)
    for site in CORE[:2]:
        f, v, t, fit, p = setup(site, "historical", "base")
        B, P, G, lam, w, _, _ = p

        def short(perturb):
            a = dict(t)
            a["kw"] = a["kw"].copy()
            if perturb:
                a["kw"][48:] = a["kw"][48:] + 120
            signals(a, fit)
            return plan(
                a["kw"][:96],
                a["price"][:96],
                a["base"][:96],
                a["nodes"][:96],
                fit[5],
                fit[3],
                a["prev"][:96],
                np.array([0, 96]),
                *p,
                1.0,
                4,
                (-REF * np.linspace(0, B, 33))[:, None, None].repeat(3, axis=2),
                np.empty((0, 15)),
                False,
                False,
            )[0]

        np.testing.assert_allclose(
            short(False)[:49, 0], short(True)[:49, 0], atol=1e-10
        )
        np.testing.assert_allclose(t["minute"].mean(1), t["kw"], atol=1e-6)
    print("Past-only decisions, meter aggregation: OK")


if __name__ == "__main__":
    test()
