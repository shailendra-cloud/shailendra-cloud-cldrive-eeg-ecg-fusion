"""
Per-class LOSO analysis.

Reviewer-strict answer to: "Is the model achieving high LOSO accuracy by
biasing toward the majority class?"

Reads result files that contain per-fold y_true and y_pred (produced by
train_ablation.py, and by the seed=123 baseline run). Aggregates confusion
matrices across LOSO folds, then computes:

  Per-class metrics:
    - Precision, recall, F1 per class
    - Support per class
    - Aggregated confusion matrix

  Per-subject breakdown (LOSO only):
    - Accuracy per held-out subject
    - Best and worst subjects
    - Standard deviation across subjects

Outputs:
  results/per_class_summary.json
  results/per_class_report.txt         (ASCII, human-readable)
  results/confusion_matrices.tex       (LaTeX)
  results/per_subject_accuracy.tex     (LaTeX bar chart data)

Usage:
  python per_class_analysis.py
  python per_class_analysis.py --results_dir results
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)


# --------------------------------------------------------------------------- #
# Constants
# --------------------------------------------------------------------------- #

EXPERIMENTS = [
    ("binary",  "10fold", 2),
    ("binary",  "loso",   2),
    ("ternary", "10fold", 3),
    ("ternary", "loso",   3),
]
SEEDS = [42, 123]

CLASS_NAMES = {
    2: ["low", "high"],
    3: ["low", "medium", "high"],
}


# --------------------------------------------------------------------------- #
# I/O
# --------------------------------------------------------------------------- #

def find_result_files(results_dir: str, task: str, protocol: str) -> list[str]:
    """Return all result file paths for this experiment (baseline + ablations,
    all seeds). Only returns files that contain per-fold y_true/y_pred."""
    paths = []
    # Legacy baseline (seed=42, pre-refactor)
    legacy = os.path.join(results_dir, f"{task}_{protocol}.json")
    if os.path.exists(legacy):
        paths.append(("baseline_seed42_legacy", legacy))
    # Namespaced files
    for entry in sorted(os.listdir(results_dir)):
        if not entry.endswith(f"_{task}_{protocol}.json"):
            continue
        if "_checkpoint" in entry:
            continue
        # Skip aggregation output files
        if entry in ("ablation_summary.json", "per_class_summary.json"):
            continue
        # Skip file if it matches legacy pattern (already added)
        if entry == f"{task}_{protocol}.json":
            continue
        tag = entry.replace(f"_{task}_{protocol}.json", "")
        paths.append((tag, os.path.join(results_dir, entry)))
    return paths


def load_predictions(path: str):
    """Return list of (fold_id, y_true, y_pred) tuples. Skip folds without
    predictions (legacy pre-refactor results)."""
    with open(path) as f:
        data = json.load(f)
    out = []
    for r in data["per_fold"]:
        if "y_true" not in r or "y_pred" not in r:
            continue
        fold_id = r.get("fold", r.get("subject", None))
        out.append((fold_id, r["y_true"], r["y_pred"]))
    return out


# --------------------------------------------------------------------------- #
# Analysis
# --------------------------------------------------------------------------- #

def per_class_metrics(y_true: np.ndarray, y_pred: np.ndarray,
                       num_classes: int) -> dict:
    """Compute precision/recall/F1/support per class."""
    labels = list(range(num_classes))
    p, r, f, s = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average=None, zero_division=0)
    return {
        "precision": p.tolist(),
        "recall": r.tolist(),
        "f1": f.tolist(),
        "support": s.tolist(),
    }


def aggregated_confusion_matrix(fold_predictions: list, num_classes: int) -> np.ndarray:
    """Sum confusion matrices across all folds."""
    cm_total = np.zeros((num_classes, num_classes), dtype=int)
    for _, y_true, y_pred in fold_predictions:
        y_true = np.array(y_true)
        y_pred = np.array(y_pred)
        cm = confusion_matrix(y_true, y_pred, labels=list(range(num_classes)))
        cm_total += cm
    return cm_total


def per_subject_accuracy(fold_predictions: list) -> dict:
    """For LOSO only. Returns {subject_id: accuracy}."""
    out = {}
    for fold_id, y_true, y_pred in fold_predictions:
        acc = accuracy_score(y_true, y_pred)
        out[int(fold_id)] = float(acc)
    return out


def analyze_one_file(tag: str, path: str, num_classes: int) -> dict:
    """Analyze one result file. Return dict of metrics."""
    fold_preds = load_predictions(path)
    if not fold_preds:
        return {"has_predictions": False, "tag": tag}

    # Aggregate across all folds
    all_true = []
    all_pred = []
    for _, yt, yp in fold_preds:
        all_true.extend(yt)
        all_pred.extend(yp)
    all_true = np.array(all_true)
    all_pred = np.array(all_pred)

    metrics = per_class_metrics(all_true, all_pred, num_classes)
    cm = aggregated_confusion_matrix(fold_preds, num_classes)

    per_subj = None
    # LOSO folds are keyed by subject_id (int); 10-fold uses fold numbers 1-10
    fold_ids = [f for f, _, _ in fold_preds]
    is_loso = any(f is not None and f > 100 for f in fold_ids)  # subject IDs are 4-digit
    if is_loso:
        per_subj = per_subject_accuracy(fold_preds)

    return {
        "has_predictions": True,
        "tag": tag,
        "n_folds": len(fold_preds),
        "overall_accuracy": float(accuracy_score(all_true, all_pred)),
        "overall_f1_macro": float(f1_score(all_true, all_pred,
                                             average="macro", zero_division=0)),
        "per_class": metrics,
        "confusion_matrix": cm.tolist(),
        "per_subject_accuracy": per_subj,
    }


# --------------------------------------------------------------------------- #
# Output formatting
# --------------------------------------------------------------------------- #

def write_ascii_report(analysis: dict, out_path: str):
    lines = []
    lines.append("=" * 80)
    lines.append("PER-CLASS LOSO ANALYSIS")
    lines.append("=" * 80)
    lines.append("")
    lines.append("Reviewer-strict answer to: Are LOSO gains inflated by")
    lines.append("majority-class prediction? See per-class F1 columns below.")
    lines.append("")

    for exp_key, exp_data in analysis.items():
        task, protocol = exp_key.split("_", 1)
        lines.append("-" * 80)
        lines.append(f"Experiment: {task} / {protocol}")
        lines.append("-" * 80)

        if not exp_data.get("files"):
            lines.append("  (no result files found)")
            continue

        for tag, m in exp_data["files"].items():
            if not m.get("has_predictions"):
                lines.append(f"  [{tag}] — no per-fold predictions available")
                continue

            lines.append(f"\n  ┌── {tag} ({m['n_folds']} folds)")
            lines.append(f"  │   Overall: acc {m['overall_accuracy']*100:.2f}%, "
                         f"macro-F1 {m['overall_f1_macro']*100:.2f}%")
            lines.append(f"  │")
            lines.append(f"  │   Per-class metrics:")

            pc = m["per_class"]
            num_classes = len(pc["precision"])
            names = CLASS_NAMES.get(num_classes, [str(i) for i in range(num_classes)])
            lines.append(f"  │      {'Class':<10s} {'Precision':<12s} {'Recall':<10s} "
                         f"{'F1':<10s} {'Support':<8s}")
            for i, name in enumerate(names):
                lines.append(f"  │      {name:<10s} "
                             f"{pc['precision'][i]*100:>8.2f}%   "
                             f"{pc['recall'][i]*100:>6.2f}%    "
                             f"{pc['f1'][i]*100:>6.2f}%    "
                             f"{pc['support'][i]:>6d}")

            cm = np.array(m["confusion_matrix"])
            lines.append(f"  │")
            lines.append(f"  │   Confusion matrix (rows: true, cols: predicted):")
            header = "  │        " + "  ".join(f"{n:>7s}" for n in names)
            lines.append(header)
            for i, name in enumerate(names):
                row = "  │      " + f"{name:<6s}" + "  ".join(f"{cm[i,j]:>7d}"
                                                                for j in range(num_classes))
                lines.append(row)

            if m.get("per_subject_accuracy"):
                accs = list(m["per_subject_accuracy"].values())
                lines.append(f"  │")
                lines.append(f"  │   Per-subject accuracy (LOSO):")
                lines.append(f"  │      Mean {np.mean(accs)*100:.2f}%  "
                             f"SD {np.std(accs)*100:.2f}  "
                             f"Min {min(accs)*100:.2f}%  "
                             f"Max {max(accs)*100:.2f}%")
                sorted_subs = sorted(m["per_subject_accuracy"].items(),
                                      key=lambda x: x[1])
                worst = sorted_subs[:3]
                best = sorted_subs[-3:]
                lines.append(f"  │      Worst 3: " +
                             ", ".join(f"S{s}={a*100:.1f}%" for s, a in worst))
                lines.append(f"  │      Best 3:  " +
                             ", ".join(f"S{s}={a*100:.1f}%" for s, a in best))

            lines.append("  └" + "─" * 60)

        lines.append("")

    with open(out_path, "w") as f:
        f.write("\n".join(lines))


def write_latex_confusion_matrices(analysis: dict, out_path: str):
    """LaTeX confusion matrix tables for the paper (LOSO baseline only)."""
    lines = []
    lines.append(r"% Confusion matrices for LOSO experiments")
    lines.append(r"% Generated by per_class_analysis.py")

    for exp_key in ("binary_loso", "ternary_loso"):
        exp_data = analysis.get(exp_key)
        if not exp_data or not exp_data.get("files"):
            continue

        # Prefer the legacy baseline (seed=42) if available, otherwise pick
        # the first file with predictions
        baseline_tag = None
        for tag, m in exp_data["files"].items():
            if not m.get("has_predictions"):
                continue
            if "baseline" in tag or tag.startswith("full_"):
                baseline_tag = tag
                break
        if baseline_tag is None:
            for tag, m in exp_data["files"].items():
                if m.get("has_predictions"):
                    baseline_tag = tag
                    break

        if baseline_tag is None:
            continue

        m = exp_data["files"][baseline_tag]
        cm = np.array(m["confusion_matrix"])
        num_classes = cm.shape[0]
        names = CLASS_NAMES.get(num_classes, [str(i) for i in range(num_classes)])

        task_label = "Binary" if num_classes == 2 else "Ternary"
        lines.append("")
        lines.append(r"\begin{table}[t]")
        lines.append(r"\centering")
        lines.append(f"\\caption{{Confusion matrix for {task_label} LOSO "
                     f"(baseline model, aggregated across all held-out "
                     f"subjects).}}")
        lines.append(f"\\label{{tab:cm_{exp_key}}}")

        col_spec = "l" + "c" * num_classes
        lines.append(f"\\begin{{tabular}}{{{col_spec}}}")
        lines.append(r"\toprule")
        header = "True $\\backslash$ Pred & " + " & ".join(names) + " \\\\"
        lines.append(header)
        lines.append(r"\midrule")
        for i, name in enumerate(names):
            row = f"{name} & " + " & ".join(f"{cm[i,j]}" for j in range(num_classes))
            lines.append(row + r" \\")
        lines.append(r"\bottomrule")
        lines.append(r"\end{tabular}")
        lines.append(r"\end{table}")

    with open(out_path, "w") as f:
        f.write("\n".join(lines))


def write_latex_per_subject_data(analysis: dict, out_path: str):
    """Per-subject accuracy data for LaTeX bar charts (pgfplots-ready)."""
    lines = []
    lines.append(r"% Per-subject LOSO accuracy data")
    lines.append(r"% Format: one line per experiment, tab-separated: subject accuracy")
    lines.append(r"% Import into pgfplots via \\pgfplotstableread{}")
    lines.append("")

    for exp_key in ("binary_loso", "ternary_loso"):
        exp_data = analysis.get(exp_key)
        if not exp_data or not exp_data.get("files"):
            continue

        # Baseline preferred; otherwise first file
        baseline_tag = None
        for tag, m in exp_data["files"].items():
            if not m.get("has_predictions") or not m.get("per_subject_accuracy"):
                continue
            if "baseline" in tag or tag.startswith("full_"):
                baseline_tag = tag
                break
        if baseline_tag is None:
            for tag, m in exp_data["files"].items():
                if m.get("has_predictions") and m.get("per_subject_accuracy"):
                    baseline_tag = tag
                    break

        if baseline_tag is None:
            continue

        m = exp_data["files"][baseline_tag]
        lines.append(f"% {exp_key} — {baseline_tag}")
        lines.append(f"% subject_id\taccuracy")
        for subj, acc in sorted(m["per_subject_accuracy"].items()):
            lines.append(f"{subj}\t{acc:.4f}")
        lines.append("")

    with open(out_path, "w") as f:
        f.write("\n".join(lines))


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_dir", default="results")
    parser.add_argument("--out_json", default="results/per_class_summary.json")
    parser.add_argument("--out_txt", default="results/per_class_report.txt")
    parser.add_argument("--out_cm_tex",
                        default="results/confusion_matrices.tex")
    parser.add_argument("--out_persubj_tex",
                        default="results/per_subject_accuracy.tex")
    args = parser.parse_args()

    if not os.path.isdir(args.results_dir):
        print(f"[fatal] results dir not found: {args.results_dir}")
        sys.exit(1)

    analysis = {}
    for task, protocol, num_classes in EXPERIMENTS:
        exp_key = f"{task}_{protocol}"
        files = find_result_files(args.results_dir, task, protocol)
        exp_out = {"num_classes": num_classes, "files": {}}
        for tag, path in files:
            exp_out["files"][tag] = analyze_one_file(tag, path, num_classes)
        analysis[exp_key] = exp_out

    with open(args.out_json, "w") as f:
        json.dump(analysis, f, indent=2)
    print(f"Wrote {args.out_json}")

    write_ascii_report(analysis, args.out_txt)
    print(f"Wrote {args.out_txt}")

    write_latex_confusion_matrices(analysis, args.out_cm_tex)
    print(f"Wrote {args.out_cm_tex}")

    write_latex_per_subject_data(analysis, args.out_persubj_tex)
    print(f"Wrote {args.out_persubj_tex}")

    # Print report to stdout
    print()
    with open(args.out_txt) as f:
        print(f.read())


if __name__ == "__main__":
    main()
