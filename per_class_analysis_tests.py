"""
Killer test suite for per_class_analysis.py.

T01  imports
T02  find_result_files identifies namespaced and legacy files, excludes
     checkpoint files and aggregation outputs
T03  load_predictions returns empty list for pre-refactor files (no y_true/
     y_pred), and populated list for new files
T04  per_class_metrics computes correct precision/recall/F1/support on a
     known toy example
T05  aggregated_confusion_matrix sums per-fold matrices correctly
T06  per_subject_accuracy returns per-fold accuracies keyed by subject
T07  analyze_one_file end-to-end on a synthetic file with 3 folds
T08  analyze_one_file on a file with no predictions returns
     has_predictions=False
T09  ASCII report writes on a full synthetic analysis
T10  LaTeX confusion-matrix table writes on synthetic LOSO data
T11  Per-subject LaTeX data writes on synthetic LOSO data
T12  All output writers handle empty/missing experiments gracefully
"""

from __future__ import annotations

import io
import json
import os
import sys
import tempfile
import time
import traceback

import numpy as np

sys.path.insert(0, ".")


PASS = "\033[92mPASS\033[0m"
FAIL = "\033[91mFAIL\033[0m"


class KillerTester:
    def __init__(self):
        self.results = []

    def run(self, name, fn):
        t0 = time.time()
        try:
            fn()
            dt = time.time() - t0
            print(f"  [{PASS}] {name}  ({dt*1000:.0f} ms)")
            self.results.append((name, True, None))
        except Exception as e:
            dt = time.time() - t0
            print(f"  [{FAIL}] {name}  ({dt*1000:.0f} ms)")
            print(f"         {e.__class__.__name__}: {e}")
            traceback.print_exc()
            self.results.append((name, False, str(e)))

    def report(self):
        total = len(self.results)
        passed = sum(1 for _, ok, _ in self.results if ok)
        print()
        print("=" * 60)
        print(f"  {passed}/{total} tests passed")
        print("=" * 60)
        if passed != total:
            for name, ok, err in self.results:
                if not ok:
                    print(f"  - {name}: {err}")
            sys.exit(1)


# --------------------------------------------------------------------------- #
# Fixtures
# --------------------------------------------------------------------------- #

def write_result_file(path, per_fold):
    with open(path, "w") as f:
        json.dump({"per_fold": per_fold}, f)


# --------------------------------------------------------------------------- #
# Tests
# --------------------------------------------------------------------------- #

def t01_imports():
    import per_class_analysis
    assert hasattr(per_class_analysis, "analyze_one_file")
    assert hasattr(per_class_analysis, "per_class_metrics")
    assert hasattr(per_class_analysis, "aggregated_confusion_matrix")
    assert hasattr(per_class_analysis, "per_subject_accuracy")


def t02_find_result_files_filters():
    import per_class_analysis as pca

    with tempfile.TemporaryDirectory() as d:
        # Legacy baseline
        write_result_file(os.path.join(d, "binary_10fold.json"),
                          [{"fold": 1, "accuracy": 0.8, "f1": 0.75}])
        # Namespaced ablation
        write_result_file(os.path.join(d, "eeg_only_seed42_binary_10fold.json"),
                          [{"fold": 1, "accuracy": 0.7, "f1": 0.65}])
        # Checkpoint (should be excluded)
        write_result_file(os.path.join(d, "eeg_only_seed42_binary_10fold_checkpoint.json"),
                          [{"fold": 1, "accuracy": 0.7, "f1": 0.65}])
        # Wrong experiment
        write_result_file(os.path.join(d, "ternary_10fold.json"),
                          [{"fold": 1, "accuracy": 0.6, "f1": 0.55}])
        # Aggregation output (should be excluded)
        with open(os.path.join(d, "ablation_summary.json"), "w") as f:
            json.dump({"foo": "bar"}, f)

        files = pca.find_result_files(d, "binary", "10fold")
        tags = [t for t, _ in files]
        assert "baseline_seed42_legacy" in tags
        assert "eeg_only_seed42" in tags
        assert not any("checkpoint" in t for t in tags), \
            f"checkpoint file leaked into results: {tags}"
        assert not any("ternary" in p for _, p in files), \
            f"wrong-experiment file leaked: {files}"


def t03_load_predictions_new_vs_legacy():
    import per_class_analysis as pca

    with tempfile.TemporaryDirectory() as d:
        legacy_path = os.path.join(d, "legacy.json")
        write_result_file(legacy_path,
                          [{"fold": 1, "accuracy": 0.8, "f1": 0.75}])
        new_path = os.path.join(d, "new.json")
        write_result_file(new_path,
                          [{"fold": 1, "accuracy": 0.8, "f1": 0.75,
                            "y_true": [0, 1, 0, 1], "y_pred": [0, 1, 1, 1]}])

        assert pca.load_predictions(legacy_path) == []
        pred = pca.load_predictions(new_path)
        assert len(pred) == 1
        fold_id, yt, yp = pred[0]
        assert fold_id == 1
        assert yt == [0, 1, 0, 1]
        assert yp == [0, 1, 1, 1]


def t04_per_class_metrics_known():
    import per_class_analysis as pca

    # Ternary example: predictions are perfect for class 0, mixed for others
    y_true = np.array([0, 0, 0, 1, 1, 1, 2, 2, 2])
    y_pred = np.array([0, 0, 0, 1, 1, 2, 2, 0, 2])
    m = pca.per_class_metrics(y_true, y_pred, 3)

    # Class 0: TP=3, FP=1 (from class 2), FN=0 → precision 3/4=0.75, recall 3/3=1.0
    # Class 1: TP=2, FP=0, FN=1 → precision 2/2=1.0, recall 2/3=0.667
    # Class 2: TP=2, FP=1 (from class 1), FN=1 → precision 2/3=0.667, recall 2/3=0.667
    assert abs(m["precision"][0] - 0.75) < 1e-6
    assert abs(m["recall"][0] - 1.0) < 1e-6
    assert abs(m["precision"][1] - 1.0) < 1e-6
    assert abs(m["recall"][1] - 2/3) < 1e-6
    assert abs(m["precision"][2] - 2/3) < 1e-6
    assert abs(m["recall"][2] - 2/3) < 1e-6
    assert m["support"] == [3, 3, 3]


def t05_confusion_matrix_summing():
    import per_class_analysis as pca

    # Two folds each with a small confusion pattern
    fold_a = (1, [0, 0, 1], [0, 1, 1])   # 1 correct, 1 mislabeled 0→1, 1 correct
    fold_b = (2, [0, 1, 1], [0, 0, 1])   # 1 correct, 1 mislabeled 1→0, 1 correct
    cm = pca.aggregated_confusion_matrix([fold_a, fold_b], 2)
    # Fold A: [[1,1],[0,1]]
    # Fold B: [[1,0],[1,1]]
    # Sum:    [[2,1],[1,2]]
    assert cm.tolist() == [[2, 1], [1, 2]]


def t06_per_subject_accuracy():
    import per_class_analysis as pca

    # Three "subjects" (LOSO folds)
    folds = [
        (1030, [0, 0, 1, 1], [0, 0, 1, 1]),   # 100%
        (1031, [0, 0, 1, 1], [0, 1, 1, 1]),   # 75%
        (1032, [0, 0, 1, 1], [1, 1, 0, 0]),   # 0%
    ]
    ps = pca.per_subject_accuracy(folds)
    assert abs(ps[1030] - 1.0) < 1e-6
    assert abs(ps[1031] - 0.75) < 1e-6
    assert abs(ps[1032] - 0.0) < 1e-6


def t07_analyze_one_file_end_to_end():
    import per_class_analysis as pca

    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "eeg_only_seed42_binary_loso.json")
        per_fold = [
            {"subject": 1030, "accuracy": 1.0, "f1": 1.0,
             "y_true": [0, 0, 1, 1], "y_pred": [0, 0, 1, 1]},
            {"subject": 1031, "accuracy": 0.5, "f1": 0.5,
             "y_true": [0, 0, 1, 1], "y_pred": [0, 1, 0, 1]},
        ]
        write_result_file(path, per_fold)

        m = pca.analyze_one_file("eeg_only_seed42", path, 2)
        assert m["has_predictions"]
        assert m["n_folds"] == 2
        # Overall: 8 samples, 6 correct → 0.75
        assert abs(m["overall_accuracy"] - 0.75) < 1e-6
        # Per-subject
        assert m["per_subject_accuracy"][1030] == 1.0
        assert m["per_subject_accuracy"][1031] == 0.5
        # Confusion matrix
        assert m["confusion_matrix"] == [[3, 1], [1, 3]]


def t08_analyze_one_file_no_predictions():
    import per_class_analysis as pca

    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "legacy_binary_10fold.json")
        write_result_file(path,
                          [{"fold": 1, "accuracy": 0.8, "f1": 0.75}])
        m = pca.analyze_one_file("legacy", path, 2)
        assert m["has_predictions"] is False


def t09_ascii_report_writes():
    import per_class_analysis as pca

    with tempfile.TemporaryDirectory() as d:
        analysis = {
            "binary_loso": {
                "num_classes": 2,
                "files": {
                    "full_seed42": {
                        "has_predictions": True,
                        "tag": "full_seed42",
                        "n_folds": 2,
                        "overall_accuracy": 0.78,
                        "overall_f1_macro": 0.65,
                        "per_class": {
                            "precision": [0.85, 0.6],
                            "recall": [0.9, 0.5],
                            "f1": [0.87, 0.55],
                            "support": [100, 50],
                        },
                        "confusion_matrix": [[90, 10], [25, 25]],
                        "per_subject_accuracy": {1030: 0.85, 1031: 0.71},
                    },
                },
            },
            "binary_10fold": {"num_classes": 2, "files": {}},
            "ternary_loso": {"num_classes": 3, "files": {}},
            "ternary_10fold": {"num_classes": 3, "files": {}},
        }
        out = os.path.join(d, "report.txt")
        pca.write_ascii_report(analysis, out)
        content = open(out).read()
        assert "PER-CLASS LOSO ANALYSIS" in content
        assert "full_seed42" in content
        assert "Confusion matrix" in content
        assert "Per-subject accuracy" in content


def t10_latex_confusion_writes():
    import per_class_analysis as pca

    with tempfile.TemporaryDirectory() as d:
        analysis = {
            "binary_loso": {
                "num_classes": 2,
                "files": {
                    "full_seed42": {
                        "has_predictions": True,
                        "n_folds": 21,
                        "confusion_matrix": [[500, 100], [80, 300]],
                        "per_class": {"precision": [], "recall": [], "f1": [], "support": []},
                    },
                },
            },
            "binary_10fold": {"num_classes": 2, "files": {}},
            "ternary_loso": {"num_classes": 3, "files": {}},
            "ternary_10fold": {"num_classes": 3, "files": {}},
        }
        out = os.path.join(d, "cm.tex")
        pca.write_latex_confusion_matrices(analysis, out)
        content = open(out).read()
        assert r"\begin{table}" in content
        assert r"\end{table}" in content
        assert r"\toprule" in content


def t11_per_subject_latex_writes():
    import per_class_analysis as pca

    with tempfile.TemporaryDirectory() as d:
        analysis = {
            "binary_loso": {
                "num_classes": 2,
                "files": {
                    "full_seed42": {
                        "has_predictions": True,
                        "per_subject_accuracy": {1030: 0.85, 1031: 0.71, 1032: 0.90},
                        "confusion_matrix": [[10, 2], [3, 8]],
                        "per_class": {"precision": [], "recall": [], "f1": [], "support": []},
                    },
                },
            },
            "binary_10fold": {"num_classes": 2, "files": {}},
            "ternary_loso": {"num_classes": 3, "files": {}},
            "ternary_10fold": {"num_classes": 3, "files": {}},
        }
        out = os.path.join(d, "per_subj.tex")
        pca.write_latex_per_subject_data(analysis, out)
        content = open(out).read()
        assert "1030" in content and "1031" in content and "1032" in content
        assert "0.8500" in content or "0.85" in content


def t12_empty_analysis_no_crash():
    """All writers must handle a completely empty analysis (no files)
    without crashing."""
    import per_class_analysis as pca

    empty = {
        "binary_10fold": {"num_classes": 2, "files": {}},
        "binary_loso": {"num_classes": 2, "files": {}},
        "ternary_10fold": {"num_classes": 3, "files": {}},
        "ternary_loso": {"num_classes": 3, "files": {}},
    }
    with tempfile.TemporaryDirectory() as d:
        pca.write_ascii_report(empty, os.path.join(d, "a.txt"))
        pca.write_latex_confusion_matrices(empty, os.path.join(d, "b.tex"))
        pca.write_latex_per_subject_data(empty, os.path.join(d, "c.tex"))
        # No crash = pass


# --------------------------------------------------------------------------- #
# Runner
# --------------------------------------------------------------------------- #

def main():
    print("=" * 60)
    print("  KILLER TEST SUITE — per_class_analysis")
    print("=" * 60)
    tester = KillerTester()

    tests = [
        ("T01 imports",                            t01_imports),
        ("T02 find_result_files filters",          t02_find_result_files_filters),
        ("T03 load_predictions new vs legacy",     t03_load_predictions_new_vs_legacy),
        ("T04 per_class_metrics known",            t04_per_class_metrics_known),
        ("T05 confusion matrix summing",           t05_confusion_matrix_summing),
        ("T06 per_subject_accuracy",               t06_per_subject_accuracy),
        ("T07 analyze_one_file end-to-end",        t07_analyze_one_file_end_to_end),
        ("T08 analyze_one_file no predictions",    t08_analyze_one_file_no_predictions),
        ("T09 ASCII report writes",                t09_ascii_report_writes),
        ("T10 LaTeX confusion table writes",       t10_latex_confusion_writes),
        ("T11 LaTeX per-subject data writes",      t11_per_subject_latex_writes),
        ("T12 empty analysis no crash",            t12_empty_analysis_no_crash),
    ]
    for name, fn in tests:
        tester.run(name, fn)
    tester.report()


if __name__ == "__main__":
    main()
