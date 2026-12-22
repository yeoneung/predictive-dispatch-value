"""Reprice complete trajectories, keeping cycles that span billing boundaries."""

import argparse
import json

import numpy as np
import pandas as pd
from design import CORE, ROOT, inputs
from vendor import rainflow


def analyze(folder, out):
    rows = []
    for site in CORE:
        f, v, t, P, G, lam = inputs(site)
        energy = 2 * P
        for case in [
            "flat",
            "tou20",
            "tou30",
            "da2022",
            "da2024",
            "irish",
            "monthly",
            "historical",
        ]:
            if case == "historical" and site not in CORE[:2]:
                continue
            families = [("base", "markov")]
            if site in CORE[:2] and case in ["historical", "tou20", "irish", "da2022"]:
                families.append(("trace", "ridge"))
            for var, method in families:
                path = folder / (
                    f"{site}-{case}-base" if var == "base" else f"{site}-{case}_trace"
                )
                info = json.loads(path.with_suffix(".json").read_text())
                with np.load(path.with_suffix(".npz")) as rec:
                    totals = []
                    for key in ["rule", method]:
                        m = (
                            info["months"][key]
                            if var == "base"
                            else info["rule" if key == "rule" else "months"]
                        )
                        fixed = sum(a["total"] - a["wear"] for a in m)
                        soc = np.r_[0.5, 0.1 + rec[key][:, 2] / (0.95 * energy)]
                        depths = np.array(
                            [(d, c) for d, _, c, _, _ in rainflow.extract_cycles(soc)]
                        ).reshape(-1, 2)
                        assert np.isclose(
                            np.sum(np.abs(np.diff(soc))),
                            2 * np.prod(depths, axis=1).sum(),
                        )
                        totals.append(
                            [fixed]
                            + [
                                energy
                                * 0.075
                                * np.sum(depths[:, 0] ** b * depths[:, 1])
                                for b in (1, 1.5, 2)
                            ]
                        )
                    diff = np.subtract(*totals)
                    for j, b in enumerate([1, 1.5, 2]):
                        for scale in [0.5, 1.0, 2.0]:
                            rows.append(
                                dict(
                                    site=site,
                                    case=case,
                                    method=method,
                                    beta=b,
                                    scale=scale,
                                    n=len(m),
                                    saving=diff[0] + scale * diff[j + 1],
                                )
                            )
    df = pd.DataFrame(rows)
    df.to_csv(out / "rainflow.csv", index=False)
    y = df.groupby(["case", "method", "beta", "scale"])[["saving", "n"]].sum()
    print((y.saving / y.n).groupby(level=[0, 1]).agg(["min", "max"]).round(2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="results")
    ap.add_argument("--out", default="analysis")
    args = ap.parse_args()
    analyze(ROOT / args.input, ROOT / args.out)
