"""Daily direct planner with marginal-preserving serial errors and parametric wear.

Sweep feasible commands across inventory levels. Where no node clips a command,
the next inventory is common and the interpolation is outside the quadrature.
"""

import numpy as np
from numba import njit
from engine import DT, stage


def dependence(errors, mass):
    """Adjacent-lead transition rows on rank strata, balanced to the original node masses."""
    n = len(errors)
    reg = np.searchsorted(
        [0.5, 0.9], np.round(np.r_[0.0, mass.cumsum()[:-1]], 10), side="right"
    )
    q = np.bincount(reg, weights=mass)
    ranks = errors.argsort(axis=0, kind="stable").argsort(axis=0)
    bins = np.searchsorted(np.floor(n * mass.cumsum()[:-1]), ranks, side="right")
    W = np.tile(mass, (16, 3, 1))
    for j in range(1, 16):
        table = 30 * q[:, None] * mass
        np.add.at(table, (reg[bins[:, j - 1]], bins[:, j]), 1.0)
        for _ in range(500):
            table *= mass / table.sum(0)
            table *= (q / table.sum(1))[:, None]
            if abs(table.sum(0) - mass).max() < 1e-13:
                break
        W[j] = table / q[:, None]
    np.testing.assert_allclose(W.sum(2), 1.0, atol=1e-10)
    np.testing.assert_allclose(q @ W, np.tile(mass, (16, 1)), rtol=0, atol=1e-10)
    return W, reg


@njit(cache=True)
def sweep(load, W, cls, price, V, B, P, G, lam, w, curve, rho, soc_fee, steps, z0):
    """Return all grid values if z0 < 0, otherwise just the actual first command."""
    nz, nh = V.shape
    dz = B / (nz - 1)
    count = nz if z0 < 0 else 1
    best = np.full((count, nh), np.inf)
    cmd = 0.0
    cand = np.empty(2 * nz + 2 * steps + 2 * len(load) + 4)
    only = np.full(len(cand), -1, np.int64)
    cand[0] = 0.0
    j = 1
    for sign in (-1.0, 1.0):
        cand[j] = sign * P
        j += 1
    for m in range(1, steps):
        cand[j] = m * P / steps
        cand[j + 1] = -cand[j]
        j += 2
    for x in load:
        if -P < x - G < P:
            cand[j] = x - G
            j += 1
        if 0 < x < P:
            cand[j] = x
            j += 1
    for i in range(count):
        z = i * dz if z0 < 0 else z0
        lo = (z - B) / (DT * rho)
        hi = z / DT
        if -P < lo < 0:
            cand[j] = lo
            only[j] = i
            j += 1
        if 0 < hi < P:
            cand[j] = hi
            only[j] = i
            j += 1
    costs = np.empty(nh)
    transitions = np.empty((nh, nh))
    wt = np.empty(nh)
    for c in range(j):
        u = cand[c]
        delta = -DT * (u if u >= 0 else rho * u)
        start = 0
        stop = count
        if only[c] >= 0:
            start = only[c]
            stop = start + 1
        elif z0 >= 0:
            if z0 + delta < -1e-10 or z0 + delta > B + 1e-10:
                continue
        elif delta > 0:
            stop = int(np.floor((B - delta) / dz + 1e-10)) + 1
        else:
            start = int(np.ceil(-delta / dz - 1e-10))
        if start >= stop:
            continue
        costs[:] = 0.0
        wt[:] = 0.0
        transitions[:, :] = 0.0
        clip = False
        for a in range(len(load)):
            actual = min(load[a], u)
            expense = stage(actual, load[a], price, G, lam, w, curve, P)
            if actual < u:
                clip = True
            for d in range(nh):
                costs[d] += W[d, a] * expense
                wt[d] += W[d, a] * abs(actual)
                transitions[d, cls[a]] += W[d, a]
        if nh == 1 and not clip:
            # For uniform grids the fractional offset is identical across levels.
            t = (delta + max(0.0, z0)) / dz
            jump = int(np.floor(t))
            frac = t - jump
            for i in range(start, stop):
                h = i + jump
                v = (
                    V[min(nz - 1, max(0, h)), 0] * (1 - frac)
                    + V[min(nz - 1, max(0, h + 1)), 0] * frac
                )
                z = i * dz if z0 < 0 else z0
                val = costs[0] + v + DT * soc_fee * abs(u) * (2 * z / B - 1) ** 2
                if val < best[i, 0]:
                    best[i, 0] = val
                    if z0 >= 0:
                        cmd = u
            continue
        for i in range(start, stop):
            z = i * dz if z0 < 0 else z0
            for d in range(nh):
                val = costs[d] + DT * soc_fee * wt[d] * (2 * z / B - 1) ** 2
                if clip:
                    for a in range(len(load)):
                        x = (z - DT * min(load[a], u)) / dz
                        k = min(nz - 2, max(0, int(x)))
                        frac = x - k
                        b = cls[a]
                        val += W[d, a] * ((1 - frac) * V[k, b] + frac * V[k + 1, b])
                else:
                    x = (z + delta) / dz
                    k = min(nz - 2, max(0, int(x)))
                    frac = x - k
                    for b in range(nh):
                        val += transitions[d, b] * (
                            (1 - frac) * V[k, b] + frac * V[k + 1, b]
                        )
                if val < best[i, d]:
                    best[i, d] = val
                    if z0 >= 0 and d == 0:
                        cmd = u
    return best, cmd


@njit(cache=True)
def dispatch(
    load,
    base,
    shift,
    price,
    cuts,
    nodes,
    prob,
    bins,
    W,
    reg,
    B,
    P,
    G,
    lam,
    w,
    curve,
    rho,
    soc_fee,
    steps,
    tail,
    learn,
):
    z = B / 2
    n = len(tail)
    nh = W.shape[1]
    rec = np.zeros((len(load), 4))
    zero = np.zeros(prob.shape[1], np.int64)
    avg = np.zeros(n)
    for day in range(len(cuts) - 1):
        l, r = cuts[day], cuts[day + 1]
        V = np.empty((r - l + 1, n, 1))
        V[-1, :, 0] = tail
        for k in range(r - 1, l - 1, -1):
            V[k - l] = sweep(
                nodes[k],
                prob,
                zero,
                price[k],
                V[k - l + 1],
                B,
                P,
                G,
                lam,
                w,
                curve,
                rho,
                soc_fee,
                steps,
                -1.0,
            )[0]
        for k in range(l, r):
            depth = min(16, r - k)
            v = np.empty((n, nh))
            for b in range(nh):
                v[:, b] = V[k - l + depth, :, 0]
            u = 0.0
            for j in range(depth - 1, -1, -1):
                x = np.maximum(0.0, base[k + j] + shift[k, j] + bins[j])
                v, u = sweep(
                    x,
                    W[j],
                    reg,
                    price[k + j],
                    v,
                    B,
                    P,
                    G,
                    lam,
                    w,
                    curve,
                    rho,
                    soc_fee,
                    steps,
                    z if j == 0 and not learn else -1.0,
                )
            if learn:
                avg += v[:, 0] - v[0, 0]
                break
            a = min(u, load[k])
            z = min(B, max(0.0, z - DT * (a if a >= 0 else rho * a)))
            rec[k, 0] = u
            rec[k, 1] = a
            rec[k, 2] = z
            rec[k, 3] = load[k] - a
    return rec, avg / (len(cuts) - 1)
