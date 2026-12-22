"""Independent objective checks and nonanticipation tests for the follow-up planners."""

import os

for k in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ[k] = "1"
import numpy as np
from direct_dp import sweep, dependence, dispatch
from monthly_direct import rollout
from forecast import direct
from run import setup
from engine import REF


def compare():
    rng = np.random.default_rng(915)
    worst = 0.0
    for trial in range(200):
        nh = 1 if trial % 2 else 3
        n = 8 if trial % 3 else 16
        nz = 33 if trial % 4 else 65
        G = rng.uniform(0, 20)
        B = rng.uniform(1, 20)
        P = rng.uniform(1, 12)
        price = rng.uniform(0.02, 0.65)
        fee = rng.uniform(0.1, 6)
        soc = rng.choice([0.0, 0.0375])
        curve = rng.choice([0.0, 0.0375])
        rho = rng.choice([0.9, 0.95, 0.98]) ** 2
        load = rng.uniform(0, 30, n)
        W = rng.dirichlet(np.ones(n), nh)
        reg = rng.integers(0, nh, n)
        steps = rng.choice([4, 8])
        V = rng.normal(size=(nz, nh))
        args = (load, W, reg, price, V, B, P, G, fee, 0.0375, curve, rho, soc, steps)
        states = np.linspace(0.0, B, nz)
        values, _ = sweep(*args, -1.0)
        for i in (0, nz - 1, rng.integers(1, nz - 1), -1):
            z = states[i] if i >= 0 else rng.uniform(0, B)
            lo = max(-P, (z - B) * 4 / rho)
            hi = min(P, z * 4)
            grid = np.r_[
                lo, hi, 0.0, np.arange(-steps, steps + 1) * P / steps, load, load - G
            ]
            grid = grid[(grid >= lo) & (grid <= hi)]
            if i < 0:
                v, u = sweep(*args, z)
                assert lo - 1e-9 <= u <= hi + 1e-9
                grid = np.r_[grid, u]
            else:
                v = values[i : i + 1]
            a = np.minimum(grid[:, None], load)
            g = load - a
            zz = z - 0.25 * np.where(a >= 0, a, rho * a)
            cont = np.array(
                [np.interp(zz[:, j], states, V[:, reg[j]]) for j in range(n)]
            ).T
            cost = (
                cont
                + 0.25
                * (
                    price * g
                    + fee * np.maximum(g - G, 0)
                    + 0.0375 * abs(a)
                    + curve * a * a / P
                    + soc * abs(a) * (2 * z / B - 1) ** 2
                )
            ) @ W.T
            worst = max(worst, abs(cost.min(0) - v[0]).max())
            if i < 0:
                worst = max(worst, abs(cost[-1, 0] - cost[:, 0].min()))
    assert worst < 1e-8, worst
    print("800 state checks incl. randomized dynamics and serial quadrature", worst)


def causal():
    def run(perturb):
        f, v, t, fit, p = setup("industrial1", "historical", "base")
        if perturb:
            t["kw"][48:] += 100.0
        bins, w, err = direct(f, v, t, fit, return_errors=True)
        W, reg = dependence(err, w)
        B, P, G, lam, wear, curve, gamma = p
        u = dispatch(
            t["kw"][:96],
            t["base"],
            t["shift"],
            t["price"],
            np.array([0, 96]),
            t["nodes"],
            fit[4][None, :].copy(),
            bins,
            W,
            reg,
            B,
            P,
            G,
            lam,
            wear,
            curve,
            0.95**2,
            0.0,
            4,
            -REF * np.linspace(0, B, 33),
            False,
        )[0]
        e = err[np.arange(96 * 24).reshape(96, 24)]
        m = rollout(
            t["kw"][:96],
            t["month"],
            t["base"],
            t["shift"],
            e,
            B,
            P,
            G,
            0.0,
            wear,
            0.0,
            29.06,
        )
        return u, m

    for a, b in zip(run(False), run(True)):
        np.testing.assert_allclose(a[:49, 0], b[:49, 0], atol=1e-10)
    print("Both new controllers passed the current-and-future-load perturbation check.")


if __name__ == "__main__":
    compare()
    causal()
