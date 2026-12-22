"""Direct multi-output forecasts, validation rule expansion and rolling lookahead."""

import numpy as np
from design import rules
from engine import REF, backup, decide, move
from numba import njit

DEEP = ["tou20", "da2022", "da2024", "historical", "irish", "flat", "tou30"]


def direct(f, v, t, fit, n=8, return_errors=False):
    """Direct ridge predictions of residuals at 16 leads. No test labels in coefficients."""
    lag = [1, 2, 3, 4, 8, 12, 16, 24, 48, 96, 192, 672]

    def features(d):
        error = d["kw"] - fit[0][d["slot"]]
        x = np.zeros((len(error), len(lag)))
        for i, l in enumerate(lag):
            x[l:, i] = np.where(
                d["ns"][l:] - d["ns"][:-l] == l * 900000000000, error[:-l], 0.0
            )
        return x, error

    x, e = features(f)
    y = np.lib.stride_tricks.sliding_window_view(e, 16)
    keep = (f["ns"][15:] - f["ns"][:-15]) == 15 * 900000000000
    x = x[: len(y)][keep]
    y = y[keep]
    scale = x.std(0).clip(0.001)
    x = x / scale
    coef = np.linalg.solve(x.T @ x + len(x) * 0.01 * np.eye(x.shape[1]), x.T @ y)
    err = y - x @ coef
    grid = np.array([0, 0.1, 0.3, 0.5, 0.7, 0.9, 0.95, 0.99, 1])
    if n == 16:
        grid = np.sort(np.r_[grid, (grid[1:] + grid[:-1]) / 2])
    elif n != 8:
        raise ValueError("Only 8 or 16 residual nodes are supported")
    quant = np.quantile(err[:, 0], [0.5, 0.75, 0.9, 0.95])
    indices = np.floor(grid * len(x)).astype(int)
    bins = np.array(
        [np.sort(err, axis=0)[l:r].mean(0) for l, r in zip(indices, indices[1:])]
    ).T.copy()
    for d in (v, t):
        shift = (features(d)[0] / scale) @ coef
        d["shift"] = shift
        d["ridge"] = np.maximum(0, d["base"] + shift[:, 0])
        d["fore"] = np.vstack(
            [d["fore"], d["ridge"]] + [np.maximum(0, d["ridge"] + q) for q in quant]
        )
    if return_errors:
        return bins, np.diff(grid), err
    return bins, np.diff(grid)


@njit(cache=True)
def rich_sim(
    load,
    base,
    price,
    cut,
    shift,
    bins,
    weights,
    nodes,
    iid,
    B,
    P,
    G,
    lam,
    w,
    curv,
    gamma,
    model,
    minute,
    nz,
    steps,
):
    z = 0.5 * B
    rec = np.zeros((len(load), 4))
    tail = (-REF * np.linspace(0, B, nz)).reshape(nz, 1, 1)
    reg = np.zeros(len(iid), dtype=np.int64)
    W = iid.reshape(1, -1)
    V = weights.reshape(1, -1)
    result = np.empty(1)
    for day in range(len(cut) - 1):
        l, r = cut[day], cut[day + 1]
        tab = np.empty((r - l + 1, nz, 1, 1))
        tab[-1] = tail
        for k in range(r - 1, l - 1, -1):
            tab[k - l] = backup(
                nodes[k],
                W,
                reg,
                price[k],
                tab[k - l + 1],
                B,
                P,
                G,
                lam,
                w,
                0.0,
                0.0,
                1.0,
                steps,
            )
        for k in range(l, r):
            depth = min(r - k, 16)
            v = tab[k - l + depth]
            lag = load[k - 1] - base[k - 1] if k else 0.0
            u = 0.0
            for j in range(depth - 1, -1, -1):
                if model == 0:
                    scenario = np.maximum(
                        0.0, nodes[k + j] + lag * np.exp(-(j + 1) / 4.0)
                    )
                    ww = W
                else:
                    scenario = np.maximum(0.0, base[k + j] + shift[k, j] + bins[j])
                    ww = V
                if j:
                    v = backup(
                        scenario,
                        ww,
                        reg,
                        price[k + j],
                        v,
                        B,
                        P,
                        G,
                        lam,
                        w,
                        0.0,
                        0.0,
                        1.0,
                        steps,
                    )
                else:
                    u = decide(
                        z,
                        0.0,
                        0,
                        scenario,
                        ww,
                        reg,
                        price[k],
                        v,
                        B,
                        P,
                        G,
                        lam,
                        w,
                        0.0,
                        0.0,
                        1.0,
                        steps,
                        result,
                    )
            actual = np.minimum(minute[k], u).mean() if len(minute) else u
            z, a = move(z, actual, load[k], B)
            rec[k, 0] = u
            rec[k, 1] = a
            rec[k, 2] = z
            rec[k, 3] = load[k] - a
    return rec


def enhanced(v, t, G):
    lib = rules(v, t, G, False)
    # Duplicate the purchase thresholds of each 90th-percentile sell rule.
    # Add fixed and daily 95th and 99th percentiles to cover two-hour premium windows.
    more = []
    for q in (0.95, 0.99):
        for source in [2, 5, 7, 10, 13, 15]:
            sel = lib[(lib[:, 0] == 2) & (lib[:, 2] == source)].copy()
            sel[:, 2] = len(v["buy"])
            more.append(sel)
            for d in (v, t):
                cuts = d["daycut"]
                price = d["price"]
                high = (
                    np.repeat(
                        [np.quantile(price[l:r], q) for l, r in zip(cuts, cuts[1:])],
                        np.diff(cuts),
                    )
                    if source >= 8
                    else np.full(len(price), np.quantile(v["price"], q))
                )
                d["buy"] = np.vstack((d["buy"], d["buy"][source]))
                d["sell"] = np.vstack((d["sell"], high))
    lib = np.vstack([lib] + more)
    return lib
