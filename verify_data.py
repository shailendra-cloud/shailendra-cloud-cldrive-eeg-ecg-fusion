#!/usr/bin/env python
"""
verify_data.py
==============
Confirms the CL-Drive .npy files are present, correctly shaped, and identical
to the copy the existing results were produced from.

Run it on BOTH machines and compare the fingerprint line:

    ant-pc :  python verify_data.py --data_dir /path/to/CL_Drive_Enhanced/data
    DGX    :  python verify_data.py --data_dir data

If the FINGERPRINT strings match, the transfer is byte-exact and the baselines
will be trained on the same data as the existing ablations. If they differ, do
not run the sweep -- the comparison table would be meaningless.

Depends only on numpy and the standard library.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import sys

import numpy as np

# Expected values, from the paper (Section IV-A) and the CL-Drive release.
EXPECTED = {
    "n_samples": 3035,
    "n_subjects": 21,
    "X_eeg": dict(shape=(3035, 2560, 4), dtype="float32"),
    "X_ecg": dict(shape=(3035, 5120, 3), dtype="float32"),
    "binary_counts": [1277, 1758],
    "ternary_counts": [802, 1587, 646],
}

FILES = ["X_eeg.npy", "X_ecg.npy", "y_binary.npy", "y_ternary.npy",
         "subject_id.npy"]


def sha256(path: str, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--quick", action="store_true",
                    help="skip sha256 (shape and label checks only)")
    args = ap.parse_args()

    d = args.data_dir
    problems: list[str] = []

    print("=" * 70)
    print(f"CL-Drive data verification   dir: {os.path.abspath(d)}")
    print("=" * 70)

    # ---- presence and size ------------------------------------------------
    missing = [f for f in FILES if not os.path.exists(os.path.join(d, f))]
    if missing:
        print("\nMISSING FILES:")
        for f in missing:
            print(f"   {f}")
        print(f"\nCopy them from the ant-pc machine into {os.path.abspath(d)}")
        return 1

    print(f"\n{'FILE':<17}{'SIZE':>13}{'SHAPE':>20}{'DTYPE':>12}")
    print("-" * 70)
    arrays = {}
    for f in FILES:
        p = os.path.join(d, f)
        a = np.load(p, mmap_mode="r")
        arrays[f[:-4]] = a
        print(f"{f:<17}{os.path.getsize(p)/1e6:>10.1f} MB"
              f"{str(a.shape):>20}{str(a.dtype):>12}")

    # ---- structural checks -------------------------------------------------
    print("\n" + "-" * 70)
    print("STRUCTURAL CHECKS")
    print("-" * 70)

    def ok(label: str, cond: bool, detail: str = ""):
        print(f"  {'PASS' if cond else 'FAIL'}  {label}"
              f"{'   ' + detail if detail and not cond else ''}")
        if not cond:
            problems.append(label)

    xe, xc = arrays["X_eeg"], arrays["X_ecg"]
    yb, yt = np.asarray(arrays["y_binary"]), np.asarray(arrays["y_ternary"])
    sid = np.asarray(arrays["subject_id"])

    ok("X_eeg shape is (3035, 2560, 4)",
       tuple(xe.shape) == EXPECTED["X_eeg"]["shape"], str(xe.shape))
    ok("X_ecg shape is (3035, 5120, 3)",
       tuple(xc.shape) == EXPECTED["X_ecg"]["shape"], str(xc.shape))
    ok("channel-LAST layout (last axis is channels)",
       xe.shape[2] == 4 and xc.shape[2] == 3)
    ok("all arrays agree on sample count",
       len({xe.shape[0], xc.shape[0], yb.shape[0], yt.shape[0], sid.shape[0]}) == 1)
    ok("21 unique subjects", len(np.unique(sid)) == EXPECTED["n_subjects"],
       f"found {len(np.unique(sid))}")

    bc = np.bincount(yb, minlength=2).tolist()
    tc = np.bincount(yt, minlength=3).tolist()
    ok(f"binary class counts {EXPECTED['binary_counts']}",
       bc == EXPECTED["binary_counts"], f"found {bc}")
    ok(f"ternary class counts {EXPECTED['ternary_counts']}",
       tc == EXPECTED["ternary_counts"], f"found {tc}")

    # ---- integrity ----------------------------------------------------------
    print("\n" + "-" * 70)
    print("INTEGRITY")
    print("-" * 70)
    sample_e = np.asarray(xe[:64])
    sample_c = np.asarray(xc[:64])
    ok("no NaN in EEG sample", np.isfinite(sample_e).all())
    ok("no NaN in ECG sample", np.isfinite(sample_c).all())
    ok("EEG is not all-zero", float(np.abs(sample_e).max()) > 0)
    ok("ECG is not all-zero", float(np.abs(sample_c).max()) > 0)

    # ---- fingerprint --------------------------------------------------------
    print("\n" + "=" * 70)
    if args.quick:
        print("FINGERPRINT: skipped (--quick)")
    else:
        print("Hashing (about 311 MB, a few seconds)...")
        digests = []
        for f in FILES:
            h = sha256(os.path.join(d, f))
            digests.append(h)
            print(f"  {f:<17} {h[:16]}...")
        combined = hashlib.sha256("".join(digests).encode()).hexdigest()
        print()
        print(f"FINGERPRINT: {combined[:32]}")
        print()
        print("Run this on the ant-pc copy too. The two FINGERPRINT strings")
        print("must be identical before you launch the sweep.")

    print("=" * 70)
    if problems:
        print(f"RESULT: {len(problems)} CHECK(S) FAILED -- do not run the sweep")
        return 1
    print("RESULT: all checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
