"""
aggregate_baselines.py
======================
Builds the published-baseline comparison table for the paper.

Reuses the statistics helpers from aggregate_ablations.py (paired Wilcoxon
signed-rank, Holm-Bonferroni step-down, paired Cohen's d) so the baseline table
and the ablation table are computed by the same code.

For each of the four experiments (binary/ternary x 10fold/LOSO):

  * loads every  results/bl_{name}_seed{seed}_{task}_{protocol}.json
  * loads the proposed model's per-fold results as the reference
  * pairs by fold index (10-fold) or subject id (LOSO)
  * runs paired Wilcoxon of proposed vs each baseline
  * applies Holm-Bonferroni within each experiment
  * emits ASCII, LaTeX and JSON

Usage
-----
    python aggregate_baselines.py
    python aggregate_baselines.py --results_dir results --seeds 42 123
    python aggregate_baselines.py --out_prefix results/baseline

Outputs
-------
    results/baseline_table.txt
    results/baseline_table.tex
    results/baseline_summary.json
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
from collections import defaultdict

import numpy as np

from aggregate_ablations import (
    cohens_d_paired,
    paired_wilcoxon,
    holm_bonferroni,
    sig_marker,
)
from model_baselines import (
    BASELINE_REGISTRY, BASELINE_CITATION, BASELINE_YEAR,
    baseline_modality, is_fusion_baseline, FUSION_NAMES,
)

EXPERIMENTS = [("binary", "10fold"), ("binary", "loso"),
               ("ternary", "10fold"), ("ternary", "loso")]

EXP_LABEL = {("binary", "10fold"): "Binary 10-fold",
             ("binary", "loso"): "Binary LOSO",
             ("ternary", "10fold"): "Ternary 10-fold",
             ("ternary", "loso"): "Ternary LOSO"}

# Display order: unimodal oldest-to-newest, then fusion, matching the paper.
DISPLAY_ORDER = [
    "shallowconvnet_eeg", "shallowconvnet_ecg",
    "deep4net_eeg", "deep4net_ecg",
    "eegnet_eeg", "eegnet_ecg",
    "eegtcnet_eeg", "eegtcnet_ecg",
    "atcnet_eeg", "atcnet_ecg",
    "eegconformer_eeg", "eegconformer_ecg",
    "early_fusion", "late_fusion", "gmu_fusion", "mult_fusion",
]

PRETTY = {
    "shallowconvnet": "ShallowConvNet", "deep4net": "DeepConvNet",
    "eegnet": "EEGNet", "eegtcnet": "EEGTCNet",
    "atcnet": "ATCNet", "eegconformer": "EEG Conformer",
    "early_fusion": "Early fusion (concat)",
    "late_fusion": "Late fusion (logit avg.)",
    "gmu_fusion": "GMU gated fusion",
    "mult_fusion": "MulT cross-modal",
}


def pretty_name(name: str) -> str:
    if name in FUSION_NAMES:
        return PRETTY[name]
    arch, mod = name.rsplit("_", 1)
    return f"{PRETTY[arch]} ({mod.upper()})"


def _load(path: str):
    if not os.path.exists(path):
        return None
    try:
        with open(path) as f:
            return json.load(f)
    except Exception:
        return None


def _per_fold(d: dict) -> tuple[np.ndarray, np.ndarray, list]:
    """Return (acc, f1, key) arrays. key is fold index or subject id."""
    pf = d.get("per_fold", [])
    acc = np.array([r["accuracy"] for r in pf], dtype=float)
    f1 = np.array([r["f1"] for r in pf], dtype=float)
    key = [r.get("fold", r.get("subject")) for r in pf]
    return acc, f1, key


def load_proposed(results_dir: str, task: str, protocol: str, seeds):
    """Proposed-model reference. Tries the ablation 'full' files first, then
    the plain train.py output."""
    for seed in seeds:
        d = _load(os.path.join(results_dir, f"full_seed{seed}_{task}_{protocol}.json"))
        if d:
            return d, f"full_seed{seed}"
    d = _load(os.path.join(results_dir, f"{task}_{protocol}.json"))
    if d:
        return d, "train.py"
    return None, None


def load_baseline(results_dir: str, name: str, task: str, protocol: str, seeds):
    """Average across available seeds; return per-seed per-fold arrays too."""
    runs = []
    for seed in seeds:
        d = _load(os.path.join(
            results_dir, f"bl_{name}_seed{seed}_{task}_{protocol}.json"))
        if d:
            runs.append((seed, d))
    if not runs:
        return None
    accs, f1s, keys, n_params = [], [], None, None
    for seed, d in runs:
        a, f, k = _per_fold(d)
        accs.append(a); f1s.append(f); keys = k
        n_params = d.get("n_params", n_params)
    L = min(len(a) for a in accs)
    acc_mean = np.mean([a[:L] for a in accs], axis=0)
    f1_mean = np.mean([f[:L] for f in f1s], axis=0)
    return dict(name=name, seeds=[s for s, _ in runs], keys=keys[:L],
                per_fold_acc=acc_mean, per_fold_f1=f1_mean,
                n_params=n_params)


def aggregate(results_dir: str, seeds) -> dict:
    out = {"experiments": {}, "seeds": list(seeds)}
    for task, protocol in EXPERIMENTS:
        key = f"{task}_{protocol}"
        prop, prop_src = load_proposed(results_dir, task, protocol, seeds)
        exp = {"task": task, "protocol": protocol,
               "proposed_source": prop_src, "baselines": {}}

        if prop is not None:
            p_acc, p_f1, p_keys = _per_fold(prop)
            exp["proposed"] = {
                "mean_accuracy": float(np.mean(p_acc)),
                "std_accuracy": float(np.std(p_acc)),
                "mean_f1": float(np.mean(p_f1)),
                "std_f1": float(np.std(p_f1)),
                "n_folds": int(len(p_acc)),
            }
        else:
            p_acc = p_f1 = None
            exp["proposed"] = None

        names, p_acc_list, p_f1_list = [], [], []
        for name in DISPLAY_ORDER:
            b = load_baseline(results_dir, name, task, protocol, seeds)
            if b is None:
                continue
            entry = {
                "mean_accuracy": float(np.mean(b["per_fold_acc"])),
                "std_accuracy": float(np.std(b["per_fold_acc"])),
                "mean_f1": float(np.mean(b["per_fold_f1"])),
                "std_f1": float(np.std(b["per_fold_f1"])),
                "n_params": b["n_params"],
                "seeds": b["seeds"],
                "n_folds": int(len(b["per_fold_acc"])),
            }
            if p_acc is not None:
                L = min(len(p_acc), len(b["per_fold_acc"]))
                pa, ba = p_acc[:L], b["per_fold_acc"][:L]
                pf, bf = p_f1[:L], b["per_fold_f1"][:L]
                entry["delta_acc"] = float(np.mean(ba) - np.mean(pa))
                entry["delta_f1"] = float(np.mean(bf) - np.mean(pf))
                entry["wilcoxon_p_acc"] = paired_wilcoxon(pa, ba)
                entry["wilcoxon_p_f1"] = paired_wilcoxon(pf, bf)
                entry["cohens_d_acc"] = cohens_d_paired(pa, ba)
                entry["cohens_d_f1"] = cohens_d_paired(pf, bf)
                p_acc_list.append(entry["wilcoxon_p_acc"])
                p_f1_list.append(entry["wilcoxon_p_f1"])
                names.append(name)
            exp["baselines"][name] = entry

        if names:
            exp["holm_p_acc"] = dict(zip(names, holm_bonferroni(p_acc_list)))
            exp["holm_p_f1"] = dict(zip(names, holm_bonferroni(p_f1_list)))
        out["experiments"][key] = exp
    return out


def write_ascii(agg: dict, path: str):
    lines = []
    lines.append("=" * 108)
    lines.append("PUBLISHED-BASELINE COMPARISON  (CL-Drive)")
    lines.append("Significance: proposed vs baseline, paired Wilcoxon, "
                 "Holm-Bonferroni within experiment")
    lines.append("*** p<0.001   ** p<0.01   * p<0.05")
    lines.append("=" * 108)
    for (task, protocol) in EXPERIMENTS:
        exp = agg["experiments"].get(f"{task}_{protocol}")
        if not exp or not exp["baselines"]:
            continue
        lines.append("")
        lines.append(f"--- {EXP_LABEL[(task, protocol)]} ---")
        lines.append(f"{'Method':<28}{'Year':>6}{'Mod.':>7}{'Params':>12}"
                     f"{'Acc %':>10}{'F1 %':>9}{'dAcc':>9}{'sig':>6}")
        lines.append("-" * 108)
        for name, e in exp["baselines"].items():
            arch = name if name in FUSION_NAMES else name.rsplit("_", 1)[0]
            yr = BASELINE_YEAR.get(name)
            p = exp.get("holm_p_acc", {}).get(name)
            npar_s = "{:,}".format(e["n_params"]) if e.get("n_params") else "-"
            sig_s = sig_marker(p) if p is not None else ""
            dacc = e.get("delta_acc", 0.0) * 100
            lines.append(
                "{:<28}{:>6}{:>7}{:>12}{:>10.2f}{:>9.2f}{:>9.2f}{:>6}".format(
                    pretty_name(name), str(yr or "-"), baseline_modality(name),
                    npar_s, e["mean_accuracy"] * 100, e["mean_f1"] * 100,
                    dacc, sig_s))
        if exp.get("proposed"):
            pr = exp["proposed"]
            lines.append("-" * 108)
            lines.append(f"{'PROPOSED':<28}{'2026':>6}{'both':>7}{'2,169,712':>12}"
                         f"{pr['mean_accuracy']*100:>10.2f}"
                         f"{pr['mean_f1']*100:>9.2f}{'':>9}{'':>6}")
    lines.append("")
    lines.append("=" * 108)
    txt = "\n".join(lines)
    with open(path, "w") as f:
        f.write(txt + "\n")
    print(txt)


def write_latex(agg: dict, path: str):
    rows = []
    rows.append(r"\begin{table*}[t]")
    rows.append(r"\centering")
    rows.append(r"\caption{Comparison against published baselines on the "
                r"CL-Drive dataset. All methods are trained and evaluated with "
                r"identical folds, fold seeds, per-subject normalization, "
                r"augmentation and loss. Significance markers denote paired "
                r"Wilcoxon signed-rank tests of the proposed model against each "
                r"baseline, Holm-Bonferroni corrected within each experiment "
                r"(*** $p<0.001$, ** $p<0.01$, * $p<0.05$).}")
    rows.append(r"\label{tab:baselines}")
    rows.append(r"\begin{tabular}{llrr rrrr}")
    rows.append(r"\toprule")
    rows.append(r"Method & Mod. & Year & Params & "
                r"Bin. 10-fold & Bin. LOSO & Tern. 10-fold & Tern. LOSO \\")
    rows.append(r"\midrule")

    present = [n for n in DISPLAY_ORDER
               if any(n in agg["experiments"].get(f"{t}_{p}", {}).get("baselines", {})
                      for t, p in EXPERIMENTS)]
    for name in present:
        cells = []
        for task, protocol in EXPERIMENTS:
            exp = agg["experiments"].get(f"{task}_{protocol}", {})
            e = exp.get("baselines", {}).get(name)
            if not e:
                cells.append("--")
                continue
            p = exp.get("holm_p_acc", {}).get(name)
            mark = sig_marker(p) if p is not None else ""
            cells.append(f"{e['mean_accuracy']*100:.2f}{mark}")
        yr = BASELINE_YEAR.get(name)
        npar = None
        for task, protocol in EXPERIMENTS:
            e = agg["experiments"].get(f"{task}_{protocol}", {}) \
                                  .get("baselines", {}).get(name)
            if e and e.get("n_params"):
                npar = e["n_params"]; break
        npar_tex = "{:,}".format(npar).replace(",", "{,}") if npar else "--"
        rows.append("{} & {} & {} & {} & ".format(
            pretty_name(name), baseline_modality(name).upper(),
            yr or "--", npar_tex) + " & ".join(cells) + r" \\")
    rows.append(r"\midrule")
    prop_cells = []
    for task, protocol in EXPERIMENTS:
        pr = agg["experiments"].get(f"{task}_{protocol}", {}).get("proposed")
        prop_cells.append(f"\\textbf{{{pr['mean_accuracy']*100:.2f}}}" if pr else "--")
    rows.append(r"\textbf{Proposed} & EEG+ECG & 2026 & 2{,}169{,}712 & "
                + " & ".join(prop_cells) + r" \\")
    rows.append(r"\bottomrule")
    rows.append(r"\end{tabular}")
    rows.append(r"\end{table*}")
    with open(path, "w") as f:
        f.write("\n".join(rows) + "\n")
    print(f"\nLaTeX table written to {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results_dir", default="results")
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 123])
    ap.add_argument("--out_prefix", default=None)
    args = ap.parse_args()

    prefix = args.out_prefix or os.path.join(args.results_dir, "baseline")
    agg = aggregate(args.results_dir, args.seeds)

    found = sum(len(e["baselines"]) for e in agg["experiments"].values())
    if found == 0:
        print(f"[warn] no bl_*.json files found in {args.results_dir}/ — "
              f"run train_baseline.py first.")
        return

    write_ascii(agg, prefix + "_table.txt")
    write_latex(agg, prefix + "_table.tex")
    with open(prefix + "_summary.json", "w") as f:
        json.dump(agg, f, indent=2, default=float)
    print(f"Summary JSON written to {prefix}_summary.json")


if __name__ == "__main__":
    main()
