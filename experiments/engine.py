"""Quarter-hour precommitment. State is deliverable energy above minimum, in kWh."""

import numpy as np
from numba import njit

DT = 0.25
RHO = 0.95**2
REF = 0.2213


@njit(cache=True)
def move(z, u, L, B):
    a = min(u, L)
    return min(B, max(0.0, z - DT * (a if a >= 0 else RHO * a))), a


@njit(cache=True)
def stage(a, L, p, G, lam, w, curv, P):
    g = L - a
    return DT * (p * g + lam * max(g - G, 0.0) + w * abs(a) + curv * a * a / P)


@njit(cache=True)
def decide(
    z, r, h, nodes, weights, regime, p, v, B, P, G, lam, w, curv, gamma, R, steps, out
):
    """At grid points solve for all lag classes together. At the actual state return the selected command."""
    nz, nr, nh = v.shape
    lo = max(-P, (z - B) / (DT * RHO))
    hi = min(P, z / DT)
    candidates = np.empty(2 * steps + 5 + 2 * len(nodes))
    candidates[0] = 0.0
    candidates[1] = lo
    candidates[2] = hi
    n = 3
    for x in range(1, steps):
        d = P * x / steps
        if d < hi:
            candidates[n] = d
            n += 1
        if -d > lo:
            candidates[n] = -d
            n += 1
    target = G if gamma == 0 else r
    for L in nodes:
        d = L - target
        if lo < d < hi:
            candidates[n] = d
            n += 1
        if 0 < L < hi:
            candidates[n] = L
            n += 1
    out[:] = np.inf
    chosen = 0.0
    vals = np.empty(nh)
    for t in range(n):
        u = candidates[t]
        vals[:] = 0.0
        for j in range(len(nodes)):
            L = nodes[j]
            zz, a = move(z, u, L, B)
            g = L - a
            c = stage(a, L, p, G, lam, w, curv, P)
            y = zz * (nz - 1) / B
            i = min(int(y), nz - 2)
            f = y - i
            b = regime[j]
            if nr == 1:
                c += (1 - f) * v[i, 0, b] + f * v[i + 1, 0, b]
            else:
                rr = max(r, g)
                c += gamma * (rr - r)
                x = min(rr / R, 1.0) * (nr - 1)
                k = min(int(x), nr - 2)
                e = x - k
                c += (1 - e) * ((1 - f) * v[i, k, b] + f * v[i + 1, k, b]) + e * (
                    (1 - f) * v[i, k + 1, b] + f * v[i + 1, k + 1, b]
                )
            for d in range(nh):
                vals[d] += weights[d, j] * c
        for d in range(nh):
            if vals[d] < out[d]:
                out[d] = vals[d]
                if h == d:
                    chosen = u
    return chosen


@njit(cache=True)
def backup(nodes, weights, regime, p, v, B, P, G, lam, w, curv, gamma, R, steps):
    nz, nr, nh = v.shape
    dest = np.empty_like(v)
    for i in range(nz):
        for k in range(nr):
            decide(
                B * i / (nz - 1),
                R * k / max(1, nr - 1),
                0,
                nodes,
                weights,
                regime,
                p,
                v,
                B,
                P,
                G,
                lam,
                w,
                curv,
                gamma,
                R,
                steps,
                dest[i, k],
            )
    return dest


@njit(cache=True)
def plan(
    load,
    price,
    base,
    nodes,
    weights,
    regime,
    prev,
    cut,
    B,
    P,
    G,
    lam,
    w,
    curv,
    gamma,
    R,
    steps,
    tail,
    minute,
    point,
    learn,
):
    """One local day or billing month per backward pass. Same-day prices only except fixed-price monthly plans."""
    z = 0.5 * B
    result = np.zeros((len(load), 4))
    nz, nr, nh = tail.shape
    out = np.empty(nh)
    avg = np.zeros_like(tail)
    for c in range(len(cut) - 1):
        start, end = cut[c], cut[c + 1]
        table = np.empty((end - start + 1, nz, nr, nh))
        table[-1] = tail
        for k in range(end - 1, start - 1, -1):
            table[k - start] = backup(
                nodes[k],
                weights,
                regime,
                price[k],
                table[k - start + 1],
                B,
                P,
                G,
                lam,
                w,
                curv,
                gamma,
                R,
                steps,
            )
        if learn:
            avg += table[0] - table[0, 0, 0, 0]
            continue
        r = 0.0
        for k in range(start, end):
            v = table[k - start + 1]
            loads = nodes[k]
            if point:
                residual = load[k - 1] - base[k - 1] if k > 0 else 0.0
                depth = min(16, end - k)
                v = table[k - start + depth]
                for j in range(depth - 1, 0, -1):
                    correction = max(
                        0.0, base[k + j] + residual * np.exp(-(j + 1) / 4.0)
                    )
                    v = backup(
                        np.array([correction]),
                        weights,
                        regime,
                        price[k + j],
                        v,
                        B,
                        P,
                        G,
                        lam,
                        w,
                        curv,
                        gamma,
                        R,
                        steps,
                    )
                loads = np.array([max(0.0, base[k] + residual * np.exp(-0.25))])
            u = decide(
                z,
                r,
                prev[k],
                loads,
                weights,
                regime,
                price[k],
                v,
                B,
                P,
                G,
                lam,
                w,
                curv,
                gamma,
                R,
                steps,
                out,
            )
            if len(minute):
                a = np.minimum(u, minute[k]).mean()
                z, a = move(z, a, load[k], B)
            else:
                z, a = move(z, u, load[k], B)
            r = max(r, load[k] - a)
            result[k, 0] = u
            result[k, 1] = a
            result[k, 2] = z
            result[k, 3] = load[k] - a
    return result, avg / (len(cut) - 1)


@njit(cache=True)
def simulate_physics(
    load,
    fore,
    price,
    buy,
    sell,
    months,
    B,
    P,
    G,
    lam,
    w,
    curv,
    gamma,
    pars,
    minute,
    save,
    rho,
    soc_fee,
):
    """Reserve, delayed recharge and adaptive-peak policies. Forecast index is a policy parameter."""
    mode, fi, qt, rev, fill, track = pars
    fi = int(fi)
    qt = int(qt)
    z = B * 0.5
    peak = 0.0
    cost = 0.0
    record = np.empty((len(load) if save else 0, 4))
    for k in range(len(load)):
        if k > 0 and months[k] != months[k - 1]:
            peak = 0.0
        L = fore[fi, k]
        u = 0.0
        if gamma > 0:
            target = max(G * fill, peak * track)
            if mode > 0:
                u = max(0.0, L - target) if L > target else min(0.0, L - target * rev)
        elif mode > 0:
            u = max(0.0, L - G)
            if mode == 1:
                u = L - G
            elif price[k] >= sell[qt, k]:
                u = max(u, min(L, max(0.0, (z - rev * B) / DT)))
            elif L <= G:
                if price[k] <= buy[qt, k]:
                    u = min(0.0, L - fill)
                elif z < rev * B:
                    u = max(L - G, (z - rev * B) / (DT * rho))
        u = max(-P, (z - B) / (DT * rho), min(u, P, z / DT))
        if len(minute):
            a = np.minimum(u, minute[k]).mean()
            a = min(a, load[k])
        else:
            a = min(u, load[k])
        cost += DT * soc_fee * abs(a) * (2 * z / B - 1) ** 2
        z = min(B, max(0.0, z - DT * (a if a >= 0 else rho * a)))
        g = load[k] - a
        cost += stage(a, load[k], price[k], G, lam, w, curv, P) + gamma * max(
            0.0, g - peak
        )
        peak = max(peak, g)
        if save:
            record[k, 0] = u
            record[k, 1] = a
            record[k, 2] = z
            record[k, 3] = g
    return cost - REF * (z - 0.5 * B), record


@njit(cache=True)
def simulate(
    load,
    fore,
    price,
    buy,
    sell,
    months,
    B,
    P,
    G,
    lam,
    w,
    curv,
    gamma,
    pars,
    minute,
    save,
):
    return simulate_physics(
        load,
        fore,
        price,
        buy,
        sell,
        months,
        B,
        P,
        G,
        lam,
        w,
        curv,
        gamma,
        pars,
        minute,
        save,
        RHO,
        0.0,
    )


@njit(cache=True)
def select_rule(
    load, fore, price, buy, sell, months, B, P, G, lam, w, curv, gamma, library
):
    score = np.empty(len(library))
    for j in range(len(score)):
        score[j] = simulate(
            load,
            fore,
            price,
            buy,
            sell,
            months,
            B,
            P,
            G,
            lam,
            w,
            curv,
            gamma,
            library[j],
            np.empty((0, 15)),
            False,
        )[0]
    return score


@njit(cache=True)
def oracle(load, price, B, P, G, lam, w):
    """Exact convex piecewise-linear inventory cost. Infimal convolution by merging marginal segments."""
    # A fixed start is a singleton, then increase the reachable domain each period.
    lower = upper = B * 0.5
    origin = 0.0
    stack = np.zeros((2 * len(load) + 8, 2))
    tmp = np.empty_like(stack)
    n = 0
    for k in range(len(load)):
        L = load[k]
        p = price[k]
        D = min(P, L) * DT
        C = P * DT * RHO
        cut = max(0.0, min(D, DT * (L - G)))
        free = min(C, max(0.0, DT * RHO * (G - L)))
        lengths = (D - cut, cut, free, C - free)
        slopes = (p - w, p + lam - w, (p + w) / RHO, (p + lam + w) / RHO)
        # At most one of cut and free is positive. Retained slopes are ordered.
        origin += stage(D / DT, L, p, G, lam, w, 0.0, P)
        start = lower - D
        upper = min(B, upper + C)
        lower = max(0.0, start)
        pos = start
        i = 0
        j = 0
        m = 0
        while (i < n or j < 4) and pos < upper - 1e-12:
            while j < 4 and lengths[j] < 1e-13:
                j += 1
            if j == 4 and i == n:
                break
            if i < n and (j == 4 or stack[i, 0] <= slopes[j]):
                slope = stack[i, 0]
                width = stack[i, 1]
                i += 1
            else:
                slope = slopes[j]
                width = lengths[j]
                j += 1
            origin += max(0.0, min(width, lower - pos)) * slope
            q = min(pos + width, upper) - max(pos, lower)
            if q > 1e-13:
                if m > 0 and slope == tmp[m - 1, 0]:
                    tmp[m - 1, 1] += q
                else:
                    tmp[m, 0] = slope
                    tmp[m, 1] = q
                    m += 1
            pos += width
        stack, tmp = tmp, stack
        n = m
    value = origin - REF * (lower - 0.5 * B)
    for j in range(n):
        value += min(stack[j, 0] - REF, 0.0) * stack[j, 1]
    return value
