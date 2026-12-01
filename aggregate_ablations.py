"""
Aggregate ablation results and produce a paper-ready table with paired
statistical significance tests.

Reads:
  results/{task}_{protocol}.json                                    (baseline)
  results/{ablation}_seed{seed}_{task}_{protocol}.json              (48 files)

For each experiment (binary 10-fold, binary LOSO, ternary 10-fold, ternary
LOSO), computes for each ablation:
  - Mean accuracy and F1 across seeds
  - SD across seeds
  - Paired Wilcoxon signed-rank test vs full model per fold (across matched
    seeds, folds paired by fold index / subject ID)
  - Cohen's d effect size
  - Holm-Bonferroni corrected p-value (correction is applied across the 6
    ablations within each experiment separately)

Output:
  results/ablation_summary.json — machine-readable
  results/ablation_table.txt    — human-readable ASCII table
  results/ablation_table.tex    — LaTeX-ready table for the paper

Usage:
  python aggregate_ablations.py
  python aggregate_ablations.py --results_dir results
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from collections import defaultdict

import numpy as np
from scipy.stats import wilcoxon


# --------------------------------------------------------------------------- #
# Constants
# --------------------------------------------------------------------------- #

ABLATIONS = [
    "eeg_only",
    "ecg_only",
    "concat_no_attn",
    "no_cross_attn",
    "tcn_to_bigru",
    "no_mixup_no_weights",
]
SEEDS = [42, 123]
EXPERIMENTS = [
    ("binary", "10fold"),
    ("binary", "loso"),
    ("ternary", "10fold"),
    ("ternary", "loso"),
]

# Pretty names for the paper
ABLATION_LABELS = {
    "full":                 "Full model (ours)",
    "eeg_only":             "EEG only",
    "ecg_only":             "ECG only",
    "concat_no_attn":       "Concat (no attention fusion)",
    "no_cross_attn":        "Self-attention only (no cross)",
    "tcn_to_bigru":         "BiGRU (no TCN)",
    "no_mixup_no_weights":  "No mixup, no class weights",
}
EXPERIMENT_LABELS = {
    ("binary", "10fold"):  "Binary / 10-fold CV",
    ("binary", "loso"):    "Binary / LOSO",
    ("ternary", "10fold"): "Ternary / 10-fold CV",
    ("ternary", "loso"):   "Ternary / LOSO",
}


# --------------------------------------------------------------------------- #
# I/O helpers
# --------------------------------------------------------------------------- #

def load_json(path: str):
    with open(path) as f:
        return json.load(f)


def load_per_fold(path: str) -> tuple[list, list]:
    """Return (accs, f1s) for each fold from a result file."""
    data = load_json(path)
    folds = data["per_fold"]
    accs = [r["accuracy"] for r in folds]
    f1s = [r["f1"] for r in folds]
    return accs, f1s


def try_load_baseline(results_dir: str, task: str, protocol: str):
    """Load baseline (full model) per-seed data.

    Returns a dict {seed: (accs, f1s)} or None if no baseline data found.
    Recognizes two file naming conventions:
      - Legacy: results/{task}_{protocol}.json     (treated as seed=42)
      - Namespaced: results/full_seed{S}_{task}_{protocol}.json
    """
    baselines_by_seed = {}

    # Legacy file → seed 42
    legacy_path = os.path.join(results_dir, f"{task}_{protocol}.json")
    if os.path.exists(legacy_path):
        baselines_by_seed[42] = load_per_fold(legacy_path)

    # Namespaced files
    for seed in SEEDS:
        ns_path = os.path.join(results_dir,
                                f"full_seed{seed}_{task}_{protocol}.json")
        if os.path.exists(ns_path):
            # Namespaced overrides legacy for that seed
            baselines_by_seed[seed] = load_per_fold(ns_path)

    if not baselines_by_seed:
        return None
    return baselines_by_seed


def try_load_ablation(results_dir: str, ablation: str, seed: int,
                       task: str, protocol: str):
    path = os.path.join(results_dir,
                        f"{ablation}_seed{seed}_{task}_{protocol}.json")
    if not os.path.exists(path):
        return None
    return load_per_fold(path)


# --------------------------------------------------------------------------- #
# Stats
# --------------------------------------------------------------------------- #

def cohens_d_paired(a: np.ndarray, b: np.ndarray) -> float:
    """Cohen's d for paired samples (mean of differences / SD of differences).
    Positive d means a > b."""
    diffs = a - b
    if diffs.std(ddof=1) == 0 or len(diffs) < 2:
        return 0.0
    return float(diffs.mean() / diffs.std(ddof=1))


def paired_wilcoxon(a: np.ndarray, b: np.ndarray) -> float:
    """Return p-value from paired Wilcoxon signed-rank test.
    Returns 1.0 if all pairs are equal or sample size too small."""
    if len(a) < 2 or np.array_equal(a, b):
        return 1.0
    try:
        # Filter zero-differences per scipy behavior
        diffs = a - b
        if np.all(diffs == 0):
            return 1.0
        result = wilcoxon(a, b, zero_method="wilcox", alternative="two-sided")
        return float(result.pvalue)
    except ValueError:
        return 1.0


def holm_bonferroni(pvalues: list[float]) -> list[float]:
    """Apply Holm-Bonferroni step-down correction. Preserves input order."""
    if len(pvalues) == 0:
        return []
    m = len(pvalues)
    order = sorted(range(m), key=lambda i: pvalues[i])
    corrected = [None] * m
    running_max = 0.0
    for rank, idx in enumerate(order):
        adj = pvalues[idx] * (m - rank)
        adj = min(adj, 1.0)
        running_max = max(running_max, adj)
        corrected[idx] = running_max
    return corrected


# --------------------------------------------------------------------------- #
# Aggregation
# --------------------------------------------------------------------------- #

def aggregate_experiment(results_dir: str, task: str, protocol: str) -> dict:
    """Aggregate baseline + all ablations for one experiment.

    Returns a dict:
      {
        "baseline_mean_acc": float, "baseline_mean_f1": float,
        "baseline_accs_per_fold": list, "baseline_f1s_per_fold": list,
        "ablations": {
          <name>: {
            "accs_by_seed": {seed: list_per_fold},
            "f1s_by_seed":  {seed: list_per_fold},
            "mean_acc_across_seeds_and_folds": float,
            "mean_f1_across_seeds_and_folds":  float,
            "sd_acc_across_seeds":  float,   # SD of per-seed mean accs
            "sd_f1_across_seeds":   float,
            "n_seeds_available":    int,
            "wilcoxon_p_acc":       float,   # vs baseline, uncorrected
            "wilcoxon_p_f1":        float,
            "cohens_d_acc":         float,
            "cohens_d_f1":          float,
          },
          ...
        },
        "holm_p_acc": {name: float},          # after Holm-Bonferroni
        "holm_p_f1":  {name: float},
      }
    """
    baseline_by_seed = try_load_baseline(results_dir, task, protocol)
    exp_out = {
        "task": task,
        "protocol": protocol,
        "baseline_available": baseline_by_seed is not None,
        "ablations": {},
    }

    # Baseline: compute mean per-fold vector across seeds for paired tests,
    # AND per-seed means for SD across seeds
    b_per_fold_accs = None
    b_per_fold_f1s = None
    if baseline_by_seed is not None:
        # Per-seed lists
        seed_mean_accs = []
        seed_mean_f1s = []
        # Aggregate per-fold across seeds (for paired stats)
        n_folds = None
        per_fold_acc_sum = None
        per_fold_f1_sum = None
        n_seeds_ok = 0
        for seed, (accs, f1s) in baseline_by_seed.items():
            seed_mean_accs.append(float(np.mean(accs)))
            seed_mean_f1s.append(float(np.mean(f1s)))
            if n_folds is None:
                n_folds = len(accs)
                per_fold_acc_sum = np.array(accs, dtype=float)
                per_fold_f1_sum = np.array(f1s, dtype=float)
                n_seeds_ok = 1
            elif len(accs) == n_folds:
                per_fold_acc_sum += np.array(accs)
                per_fold_f1_sum += np.array(f1s)
                n_seeds_ok += 1
        if per_fold_acc_sum is not None and n_seeds_ok > 0:
            b_per_fold_accs = (per_fold_acc_sum / n_seeds_ok).tolist()
            b_per_fold_f1s = (per_fold_f1_sum / n_seeds_ok).tolist()

        exp_out["baseline_seeds_available"] = sorted(baseline_by_seed.keys())
        exp_out["baseline_n_seeds"] = len(baseline_by_seed)
        exp_out["baseline_mean_acc"] = float(np.mean(seed_mean_accs))
        exp_out["baseline_mean_f1"] = float(np.mean(seed_mean_f1s))
        exp_out["baseline_sd_acc"] = (
            float(np.std(seed_mean_accs, ddof=1)) if len(seed_mean_accs) > 1
            else 0.0)
        exp_out["baseline_sd_f1"] = (
            float(np.std(seed_mean_f1s, ddof=1)) if len(seed_mean_f1s) > 1
            else 0.0)
        exp_out["baseline_accs_per_fold"] = b_per_fold_accs
        exp_out["baseline_f1s_per_fold"] = b_per_fold_f1s

    # Collect per-seed per-fold data for each ablation
    p_acc_list, p_f1_list, ablation_names_ordered = [], [], []
    for name in ABLATIONS:
        accs_by_seed = {}
        f1s_by_seed = {}
        for seed in SEEDS:
            r = try_load_ablation(results_dir, name, seed, task, protocol)
            if r is None:
                continue
            a, f = r
            accs_by_seed[seed] = a
            f1s_by_seed[seed] = f

        entry = {
            "accs_by_seed": accs_by_seed,
            "f1s_by_seed": f1s_by_seed,
            "n_seeds_available": len(accs_by_seed),
        }
        if len(accs_by_seed) == 0:
            entry["status"] = "no data"
            exp_out["ablations"][name] = entry
            continue

        # Per-seed means (for SD-across-seeds calculation)
        per_seed_mean_acc = [float(np.mean(v)) for v in accs_by_seed.values()]
        per_seed_mean_f1 = [float(np.mean(v)) for v in f1s_by_seed.values()]
        entry["mean_acc_across_seeds"] = float(np.mean(per_seed_mean_acc))
        entry["mean_f1_across_seeds"] = float(np.mean(per_seed_mean_f1))
        entry["sd_acc_across_seeds"] = float(np.std(per_seed_mean_acc, ddof=1)) if len(per_seed_mean_acc) > 1 else 0.0
        entry["sd_f1_across_seeds"] = float(np.std(per_seed_mean_f1, ddof=1)) if len(per_seed_mean_f1) > 1 else 0.0

        # Flat per-fold across all seeds (for the mean shown in the table)
        all_accs = [a for lst in accs_by_seed.values() for a in lst]
        all_f1s = [a for lst in f1s_by_seed.values() for a in lst]
        entry["mean_acc_across_seeds_and_folds"] = float(np.mean(all_accs))
        entry["mean_f1_across_seeds_and_folds"] = float(np.mean(all_f1s))

        # Paired stats vs baseline (average across seeds → per-fold vector)
        if b_per_fold_accs is not None:
            # For fair pairing: average this ablation's folds across seeds,
            # yielding one vector of length = n_folds. Then paired-Wilcoxon
            # against baseline vector (also averaged across seeds).
            n_folds = len(b_per_fold_accs)
            per_fold_accs = np.zeros(n_folds)
            per_fold_f1s = np.zeros(n_folds)
            n_ok = 0
            for seed_accs in accs_by_seed.values():
                if len(seed_accs) != n_folds:
                    continue
                per_fold_accs += np.array(seed_accs)
                n_ok += 1
            if n_ok > 0:
                per_fold_accs /= n_ok
                for seed_f1s in f1s_by_seed.values():
                    if len(seed_f1s) != n_folds:
                        continue
                    per_fold_f1s += np.array(seed_f1s)
                per_fold_f1s /= n_ok

                b_accs_arr = np.array(b_per_fold_accs)
                b_f1s_arr = np.array(b_per_fold_f1s)
                entry["wilcoxon_p_acc"] = paired_wilcoxon(b_accs_arr, per_fold_accs)
                entry["wilcoxon_p_f1"] = paired_wilcoxon(b_f1s_arr, per_fold_f1s)
                entry["cohens_d_acc"] = cohens_d_paired(b_accs_arr, per_fold_accs)
                entry["cohens_d_f1"] = cohens_d_paired(b_f1s_arr, per_fold_f1s)
                p_acc_list.append(entry["wilcoxon_p_acc"])
                p_f1_list.append(entry["wilcoxon_p_f1"])
                ablation_names_ordered.append(name)
            else:
                entry["status"] = f"fold count mismatch"

        exp_out["ablations"][name] = entry

    # Holm-Bonferroni across ablations within this experiment
    if p_acc_list:
        holm_p_acc = holm_bonferroni(p_acc_list)
        holm_p_f1 = holm_bonferroni(p_f1_list)
        exp_out["holm_p_acc"] = dict(zip(ablation_names_ordered, holm_p_acc))
        exp_out["holm_p_f1"] = dict(zip(ablation_names_ordered, holm_p_f1))

    return exp_out


# --------------------------------------------------------------------------- #
# Output formatting
# --------------------------------------------------------------------------- #

def sig_marker(p: float) -> str:
    """*** p<0.001, ** p<0.01, * p<0.05, "" otherwise."""
    if p is None or math.isnan(p):
        return ""
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return ""


def write_ascii_table(agg: dict, out_path: str):
    lines = []
    lines.append("=" * 100)
    lines.append("ABLATION STUDY — SUMMARY TABLE")
    lines.append("=" * 100)
    lines.append("")
    lines.append("Cells: mean accuracy % (SD across seeds) [Holm-corrected p vs full] [Cohen's d]")
    lines.append("Significance markers: *** p<0.001, ** p<0.01, * p<0.05  (Holm-Bonferroni corrected)")
    lines.append("")

    for (task, protocol), exp_data in agg.items():
        lines.append("-" * 100)
        lines.append(EXPERIMENT_LABELS[(task, protocol)])
        lines.append("-" * 100)

        if not exp_data.get("baseline_available"):
            lines.append("  [baseline results not found — skip]")
            continue

        b_acc = exp_data["baseline_mean_acc"] * 100
        b_f1 = exp_data["baseline_mean_f1"] * 100
        b_sd_acc = exp_data["baseline_sd_acc"] * 100
        b_sd_f1 = exp_data["baseline_sd_f1"] * 100

        lines.append(f"  {'Full model (baseline)':<35s}  "
                     f"Acc {b_acc:6.2f} (SD {b_sd_acc:.2f})     "
                     f"F1 {b_f1:6.2f} (SD {b_sd_f1:.2f})")
        lines.append("")

        for name in ABLATIONS:
            entry = exp_data["ablations"].get(name, {})
            if entry.get("n_seeds_available", 0) == 0:
                lines.append(f"  {ABLATION_LABELS[name]:<35s}  (no data)")
                continue

            acc = entry["mean_acc_across_seeds"] * 100
            f1 = entry["mean_f1_across_seeds"] * 100
            sd_acc = entry.get("sd_acc_across_seeds", 0.0) * 100
            sd_f1 = entry.get("sd_f1_across_seeds", 0.0) * 100
            n_seeds = entry["n_seeds_available"]

            p_acc = exp_data.get("holm_p_acc", {}).get(name)
            p_f1 = exp_data.get("holm_p_f1", {}).get(name)
            d_acc = entry.get("cohens_d_acc")
            d_f1 = entry.get("cohens_d_f1")

            marker_acc = sig_marker(p_acc)
            marker_f1 = sig_marker(p_f1)

            d_delta_acc = acc - b_acc
            d_delta_f1 = f1 - b_f1

            p_acc_s = f"p={p_acc:.3g}" if p_acc is not None else "p=n/a"
            p_f1_s = f"p={p_f1:.3g}" if p_f1 is not None else "p=n/a"
            d_acc_s = f"d={d_acc:+.2f}" if d_acc is not None else ""
            d_f1_s = f"d={d_f1:+.2f}" if d_f1 is not None else ""

            lines.append(f"  {ABLATION_LABELS[name]:<35s}  "
                         f"Acc {acc:6.2f} (SD {sd_acc:.2f}) [{d_delta_acc:+.2f}] "
                         f"{marker_acc:<3s} [{p_acc_s}, {d_acc_s}]  "
                         f"| F1 {f1:6.2f} (SD {sd_f1:.2f}) [{d_delta_f1:+.2f}] {marker_f1}")

            if n_seeds < len(SEEDS):
                lines.append(f"    (note: only {n_seeds}/{len(SEEDS)} seeds available)")

        lines.append("")

    with open(out_path, "w") as f:
        f.write("\n".join(lines))


def write_latex_table(agg: dict, out_path: str):
    """LaTeX-ready ablation table for the paper. Uses booktabs."""
    lines = []
    lines.append(r"\begin{table*}[t]")
    lines.append(r"\centering")
    lines.append(r"\caption{Ablation study on CL-Drive. "
                 r"Values are mean accuracy \% (standard deviation across "
                 r"random seeds). Wilcoxon signed-rank tests vs the full "
                 r"model are corrected via Holm-Bonferroni within each "
                 r"experiment. Markers: *** $p < 0.001$, ** $p < 0.01$, "
                 r"* $p < 0.05$.}")
    lines.append(r"\label{tab:ablation}")
    lines.append(r"\begin{tabular}{lcccc}")
    lines.append(r"\toprule")
    lines.append(r"Configuration & \multicolumn{2}{c}{Binary} & "
                 r"\multicolumn{2}{c}{Ternary} \\")
    lines.append(r"\cmidrule(lr){2-3} \cmidrule(lr){4-5}")
    lines.append(r" & 10-fold & LOSO & 10-fold & LOSO \\")
    lines.append(r"\midrule")

    def cell(exp_data, name):
        if name == "full":
            if not exp_data.get("baseline_available"):
                return "---"
            acc = exp_data["baseline_mean_acc"] * 100
            sd = exp_data["baseline_sd_acc"] * 100
            return f"\\textbf{{{acc:.2f}}} ({sd:.2f})"
        entry = exp_data["ablations"].get(name, {})
        if entry.get("n_seeds_available", 0) == 0:
            return "---"
        acc = entry["mean_acc_across_seeds"] * 100
        sd = entry.get("sd_acc_across_seeds", 0.0) * 100
        p = exp_data.get("holm_p_acc", {}).get(name)
        marker = sig_marker(p) if p is not None else ""
        return f"{acc:.2f} ({sd:.2f}){marker}"

    # Full model row (baseline)
    lines.append(f"Full model (ours) & "
                 f"{cell(agg[('binary', '10fold')], 'full')} & "
                 f"{cell(agg[('binary', 'loso')], 'full')} & "
                 f"{cell(agg[('ternary', '10fold')], 'full')} & "
                 f"{cell(agg[('ternary', 'loso')], 'full')} \\\\")
    lines.append(r"\midrule")

    for name in ABLATIONS:
        label = ABLATION_LABELS[name].replace("_", r"\_")
        lines.append(f"{label} & "
                     f"{cell(agg[('binary', '10fold')], name)} & "
                     f"{cell(agg[('binary', 'loso')], name)} & "
                     f"{cell(agg[('ternary', '10fold')], name)} & "
                     f"{cell(agg[('ternary', 'loso')], name)} \\\\")

    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table*}")

    with open(out_path, "w") as f:
        f.write("\n".join(lines))


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_dir", default="results")
    parser.add_argument("--out_json", default="results/ablation_summary.json")
    parser.add_argument("--out_txt", default="results/ablation_table.txt")
    parser.add_argument("--out_tex", default="results/ablation_table.tex")
    args = parser.parse_args()

    if not os.path.isdir(args.results_dir):
        print(f"[fatal] results dir not found: {args.results_dir}")
        sys.exit(1)

    agg = {}
    for (task, protocol) in EXPERIMENTS:
        agg[(task, protocol)] = aggregate_experiment(args.results_dir, task, protocol)

    # JSON is keyed by "task_protocol" strings (JSON can't use tuple keys)
    json_out = {f"{t}_{p}": v for (t, p), v in agg.items()}
    with open(args.out_json, "w") as f:
        json.dump(json_out, f, indent=2)
    print(f"Wrote {args.out_json}")

    write_ascii_table(agg, args.out_txt)
    print(f"Wrote {args.out_txt}")

    write_latex_table(agg, args.out_tex)
    print(f"Wrote {args.out_tex}")

    # Print the ASCII table to stdout too
    print()
    with open(args.out_txt) as f:
        print(f.read())


if __name__ == "__main__":
    main()
