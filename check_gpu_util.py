#!/usr/bin/env python3
"""
Summarize GPU utilization log from run_all_ablations.sh.

Usage:
    python check_gpu_util.py                     # summary over all time
    python check_gpu_util.py --last 3600         # last 1 hour
    python check_gpu_util.py --log logs/gpu_util.log

Prints:
    Mean / median / p10 / p90 GPU utilization %
    Mean / max VRAM used
    Mean / max GPU temperature
    Fraction of time GPU was >90% utilized
    Fraction of time GPU was <10% utilized (idle)
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import os
import statistics
import sys


def parse_log(path: str, last_seconds: int = None):
    """Return list of (timestamp, util%, mem_used, mem_total, temp, power)."""
    rows = []
    if not os.path.exists(path):
        print(f"[fatal] log file not found: {path}")
        sys.exit(1)

    with open(path) as f:
        reader = csv.reader(f)
        header = next(reader, None)  # skip header
        if header is None or "gpu_util_pct" not in ",".join(header):
            print(f"[fatal] unrecognized log format in {path}")
            sys.exit(1)

        for row in reader:
            if len(row) < 6:
                continue
            try:
                ts = dt.datetime.strptime(row[0], "%Y-%m-%dT%H:%M:%SZ")
                util = float(row[1])
                mem_used = float(row[2])
                mem_total = float(row[3])
                temp = float(row[4])
                power = float(row[5]) if row[5].strip() not in ("", "[N/A]") else None
                rows.append((ts, util, mem_used, mem_total, temp, power))
            except (ValueError, TypeError):
                continue

    if last_seconds is not None and rows:
        cutoff = rows[-1][0] - dt.timedelta(seconds=last_seconds)
        rows = [r for r in rows if r[0] >= cutoff]

    return rows


def summarize(rows):
    if not rows:
        print("No log samples to summarize.")
        return

    utils = [r[1] for r in rows]
    mems = [r[2] for r in rows]
    mem_total = rows[0][3]
    temps = [r[4] for r in rows]
    powers = [r[5] for r in rows if r[5] is not None]

    duration = (rows[-1][0] - rows[0][0]).total_seconds()

    def pct(seq, p):
        if not seq:
            return 0.0
        s = sorted(seq)
        k = int(len(s) * p / 100)
        return s[min(k, len(s) - 1)]

    high_util = sum(1 for u in utils if u >= 90) / len(utils) * 100
    idle = sum(1 for u in utils if u < 10) / len(utils) * 100

    print("=" * 60)
    print("  GPU utilization summary")
    print("=" * 60)
    print(f"  Samples          : {len(rows)}")
    print(f"  Duration covered : {duration/3600:.1f} hours")
    print(f"  First sample     : {rows[0][0]}")
    print(f"  Last sample      : {rows[-1][0]}")
    print()
    print(f"  GPU utilization")
    print(f"    Mean  : {statistics.mean(utils):.1f}%")
    print(f"    Median: {statistics.median(utils):.1f}%")
    print(f"    p10   : {pct(utils, 10):.1f}%")
    print(f"    p90   : {pct(utils, 90):.1f}%")
    print(f"    Time >90% util : {high_util:.1f}%  (higher = better)")
    print(f"    Time <10% util : {idle:.1f}%  (lower = better)")
    print()
    print(f"  VRAM")
    print(f"    Mean used : {statistics.mean(mems):.0f} MiB / {mem_total:.0f} MiB "
          f"({statistics.mean(mems)/mem_total*100:.1f}%)")
    print(f"    Max used  : {max(mems):.0f} MiB "
          f"({max(mems)/mem_total*100:.1f}%)")
    print()
    print(f"  Temperature")
    print(f"    Mean : {statistics.mean(temps):.1f}°C")
    print(f"    Max  : {max(temps):.1f}°C  "
          f"({'THROTTLING RISK' if max(temps) >= 93 else 'safe'})")
    if powers:
        print()
        print(f"  Power draw")
        print(f"    Mean : {statistics.mean(powers):.0f} W")
        print(f"    Max  : {max(powers):.0f} W")

    print()
    if statistics.mean(utils) < 60:
        print("  ⚠ Mean util below 60% — GPU is being underutilized.")
        print("    Possible causes: torch.compile disabled, batch too small,")
        print("    CPU bottleneck, or many short evaluation phases.")
    elif high_util < 40:
        print("  ⚠ Only ~40% of samples at >90% util. Check for CPU-side stalls")
        print("    or frequent optimizer/eval gaps.")
    else:
        print("  ✓ GPU is well-utilized.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--log", default="logs/gpu_util.log")
    parser.add_argument("--last", type=int, default=None,
                        help="Only summarize the last N seconds of the log.")
    args = parser.parse_args()

    rows = parse_log(args.log, args.last)
    summarize(rows)


if __name__ == "__main__":
    main()
