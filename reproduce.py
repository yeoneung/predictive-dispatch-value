"""Independent check and rerun entry point. All inputs are local to the extracted bundle."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

root = Path(__file__).resolve().parent
os.environ.update(
    OPENBLAS_NUM_THREADS="1",
    MKL_NUM_THREADS="1",
    OMP_NUM_THREADS="1",
    NUMBA_NUM_THREADS="1",
)


def call(module, *args):
    cmd = [sys.executable, "-u", str(root / "experiments" / f"{module}.py"), *args]
    print(" ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=root, check=True)


def compare(folder):
    for p in (root / "analysis").glob("*.csv"):
        if not (folder / p.name).is_file():
            raise RuntimeError(p.name)
        import pandas as pd

        pd.testing.assert_frame_equal(
            pd.read_csv(p),
            pd.read_csv(folder / p.name),
            check_exact=False,
            atol=1e-6,
            rtol=1e-8,
        )
    print("Reference CSV results reproduced within numerical tolerances.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["check", "smoke", "full"])
    ap.add_argument("--workers", default="3")
    ap.add_argument("--dest", default="replication")
    args = ap.parse_args()
    dest = Path(args.dest).resolve()
    assert dest not in (root, root / "results", root / "analysis", root / "data")
    dest.mkdir(exist_ok=True, parents=True)
    panel = json.loads((root / "data/panel.json").read_text())
    for k, v in panel["hashes"].items():
        if hashlib.sha256((root / "data" / k).read_bytes()).hexdigest() != v:
            raise RuntimeError(k)
    industry = json.loads((root / "data/industry.json").read_text())
    for name, info in industry["sites"].items():
        if (
            hashlib.sha256((root / "data" / (name + ".npz")).read_bytes()).hexdigest()
            != info["sha256"]
        ):
            raise RuntimeError(name)
    print("All input checksums passed.")
    results = str(dest / "results")
    out = str(dest / "analysis")
    if args.mode == "smoke":
        call("run", "--out", results, "--suite", "smoke")
        fn = "industrial1-tou20-base.json"
        expected = json.loads((root / "results" / fn).read_text())
        actual = json.loads((dest / "results" / fn).read_text())
        for key, seq in expected["months"].items():
            for u, v in zip(seq, actual["months"][key]):
                assert abs(u["total"] - v["total"]) < 1e-5
        call("monthly_direct", "--out", results, "--site", "industrial1")
        call(
            "direct_tests",
            "--out",
            results,
            "--site",
            "industrial1",
            "--case",
            "da2022",
            "--variant",
            "serial",
        )
        call("industry", "--out", results, "--site", "IP2016_01")
        for f in (dest / "results/extension").glob("*.json"):
            ref = json.loads((root / "results/extension" / f.name).read_text())[
                "months"
            ]
            got = json.loads(f.read_text())["months"]
            assert got.keys() == ref.keys()
            for k in ref:
                assert len(got[k]) == len(ref[k])
                assert (
                    max(abs(x["total"] - y["total"]) for x, y in zip(got[k], ref[k]))
                    < 1e-5
                )
        print(
            "Smoke run matched original, direct serial, monthly and industrial monthly costs."
        )
        return
    if args.mode == "full":
        for name in ["run", "robust", "stress", "decision", "slope", "certainty"]:
            call(name, "--workers", args.workers, "--out", results)
        call("diagnose", "--out", results)
        for name in ["monthly_direct", "industry", "industry_screen", "direct_tests"]:
            call(name, "--workers", args.workers, "--out", results)
    else:
        results = str(root / "results")
    call("checks")
    call("extension_checks")
    for mod in [
        "report",
        "economics",
        "aging",
        "certificate",
        "audit",
        "extension_report",
    ]:
        call(mod, "--input", results, "--out", out)
    compare(dest / "analysis")


if __name__ == "__main__":
    main()
