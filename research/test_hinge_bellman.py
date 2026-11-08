"""Small independent checks for the Bellman lemmas, not experimental reruns."""
import unittest

import numpy as np
from scipy.optimize import linprog

from dispatch import DT, PRICE, solve


def restricted_lp(load, battery, threshold, lam, wear, z0):
    """Deliverable-energy LP, independent of dispatch.solve's formulation."""
    energy, power, ec, ed, lower, upper = battery
    rho = ec * ed
    capacity = ed * energy * (upper - lower)
    q = (PRICE * (1 - rho) + wear) / rho
    beta = lam - wear
    n = len(load)
    arrivals = rho * DT * np.minimum(power, np.maximum(threshold - load, 0))
    demands = DT * np.minimum(power, np.maximum(load - threshold, 0))
    balance = np.zeros((n, 3 * n))
    for k in range(n):
        balance[k, k] = -1
        balance[k, n + k] = 1
        balance[k, 2 * n + k] = 1
        if k:
            balance[k, 2 * n + k - 1] = -1
    rhs = np.zeros(n)
    rhs[0] = z0
    objective = np.r_[np.full(n, q), np.full(n, -beta), np.zeros(n)]
    bounds = ([(0, float(a)) for a in arrivals]
              + [(0, float(d)) for d in demands] + [(0, capacity)] * n)
    result = linprog(objective, A_eq=balance, b_eq=rhs, bounds=bounds,
                     method="highs")
    if not result.success:
        raise AssertionError(result.message)
    return result, arrivals, demands, capacity, q, beta


def canonical_path(arrivals, demands, capacity, z0):
    z = z0
    states, discharges = [], []
    for arrival, demand in zip(arrivals, demands):
        r = min(arrival, capacity - z)
        d = min(demand, z)
        z += r - d
        states.append(z)
        discharges.append(d)
    return np.asarray(states), np.asarray(discharges)


class HingeBellmanTests(unittest.TestCase):
    def test_value_slopes_restriction_and_prefix_dominance(self):
        rng = np.random.default_rng(64021)
        for case in range(24):
            energy = rng.uniform(3, 40)
            power = rng.uniform(1, 30)
            ec, ed = (1., 1.) if case % 6 == 0 else rng.uniform(.65, 1., 2)
            wear = 0. if case % 4 == 0 else rng.uniform(.01, .2)
            battery = np.array([energy, power, ec, ed, .1, .9])
            rho = ec * ed
            q = (PRICE * (1 - rho) + wear) / rho
            lam = wear + q + (0. if case % 3 == 0 else rng.uniform(.01, 3.))
            threshold = 0. if case % 8 == 0 else rng.uniform(1, 30)
            load = rng.uniform(0, max(2 * threshold, 3), 8)
            load[0], load[1] = 0., threshold
            capacity = ed * energy * .8
            z_values = np.linspace(0, capacity, 7)
            values = []
            for z0 in z_values:
                res, arrivals, demands, cap, q, beta = restricted_lp(
                    load, battery, threshold, lam, wear, z0)
                values.append(res.fun)
                soc0 = .1 + z0 / (ed * energy)
                tariff = np.array([2., threshold, 1., lam])
                full = solve(load, soc0, battery, tariff, wear)
                self.assertTrue(full['success'])
                baseline = DT * (PRICE * load + lam * np.maximum(load - threshold, 0)).sum()
                self.assertAlmostEqual(res.fun, full['lower_bound'] - baseline, places=7)

                states, discharge = canonical_path(arrivals, demands, cap, z0)
                n = len(load)
                other_d = np.cumsum(res.x[n:2 * n])
                greedy_d = np.cumsum(discharge)
                self.assertTrue(np.all(greedy_d >= other_d - 1e-8))
                self.assertTrue(np.all(states + greedy_d >= res.x[2 * n:] + other_d - 1e-8))
                greedy_cost = -(beta - q) * greedy_d[-1] + q * (states[-1] - z0)
                gap = greedy_cost - res.fun
                self.assertGreaterEqual(gap, -1e-7)
                self.assertLessEqual(gap, q * cap + 1e-7)
                self.assertLessEqual(gap, q * (states[-1] - res.x[-1]) + 1e-7)
                self.assertLessEqual(gap, q * states[-1] + 1e-7)
                if abs(states[-1]) < 1e-9:
                    self.assertAlmostEqual(gap, 0., places=7)
            differences = -np.diff(values)
            self.assertTrue(np.all(differences >= -1e-8))
            self.assertTrue(np.all(differences <= beta * np.diff(z_values) + 1e-8))

    def test_action_projection_preserves_bounds_and_bellman_cost(self):
        rng = np.random.default_rng(81102)
        for case in range(500):
            cap, power = rng.uniform(.1, 10, 2)
            rho = rng.uniform(.4, 1.)
            wear = rng.uniform(0, .3)
            alpha = PRICE * (1 - rho) + wear
            lam = wear + alpha / rho + rng.uniform(0, 2)
            beta = lam - wear
            load, threshold = rng.uniform(0, 15, 2)
            z = [0., cap, rng.uniform(0, cap)][case % 3]
            if case % 2:
                c = min(power * DT, (cap - z) / rho) * rng.uniform(0, 1)
                d = 0.
            else:
                c = 0.
                d = min(power * DT, load * DT, z) * rng.uniform(0, 1)
            cp = min(c, DT * max(threshold - load, 0))
            dp = min(d, DT * max(load - threshold, 0))
            zp = z + rho * cp - dp
            self.assertGreaterEqual(zp, -1e-12)
            self.assertLessEqual(zp, cap + 1e-12)
            self.assertGreaterEqual(load + (cp - dp) / DT, -1e-12)
            self.assertLessEqual(max(cp, dp), power * DT + 1e-12)

            # This continuation is decreasing, with slope in [-beta, 0].
            def value(x):
                return -beta * cap * np.log1p(x / cap)

            def bellman(charge, discharge):
                b = DT * (load - threshold)
                stage = (alpha * charge + wear * discharge
                         + lam * (max(b + charge - discharge, 0) - max(b, 0)))
                return stage + value(z + rho * charge - discharge)

            self.assertLessEqual(bellman(cp, dp), bellman(c, d) + 1e-10)

    def test_tight_terminal_inventory_premium(self):
        battery = np.array([5., 10., .9, .9, .1, .9])
        load = np.zeros(4)
        res, arrivals, demands, cap, q, beta = restricted_lp(
            load, battery, threshold=10., lam=1., wear=.04, z0=0.)
        states, discharge = canonical_path(arrivals, demands, cap, 0.)
        self.assertAlmostEqual(res.fun, 0.)
        self.assertAlmostEqual(states[-1], cap)
        self.assertAlmostEqual(discharge.sum(), 0.)
        gap = -(beta - q) * discharge.sum() + q * states[-1] - res.fun
        self.assertAlmostEqual(gap, q * cap)


if __name__ == '__main__':
    unittest.main()
