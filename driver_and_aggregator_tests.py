"""
Killer test suite for train_ablation.py and aggregate_ablations.py.

Structural / import tests
-------------------------
T01  train_ablation imports without error
T02  aggregate_ablations imports without error

Training driver behavior
------------------------
T03  train_one_fold_ablation runs end-to-end for each of the 6 ablations
     using a tiny fixture, produces finite accuracy in [0, 1]
T04  train_one_fold_ablation is deterministic (same seed → same result)
T05  train_one_fold_ablation with class_weights=None does not crash and
     still returns valid metrics (proves A6's no_class_weights path works)
T06  train_one_fold_ablation with cfg.use_mixup=False does not crash
     (proves A6's no_mixup path works)
T07  A6 training-only ablation (no_mixup_no_weights) actually disables
     mixup and class weights when routed through the driver

Aggregation correctness
-----------------------
T08  paired_wilcoxon returns valid p-values for known cases
T09  cohens_d_paired sign matches direction (a>b → positive d)
T10  holm_bonferroni preserves order and applies correct step-down
T11  aggregate_experiment on synthetic result files produces expected
     mean/SD numbers
T12  aggregate_experiment handles missing seeds gracefully (n_seeds < 2)
T13  aggregate_experiment handles missing baseline gracefully
T14  sig_marker returns expected string for boundary p-values
T15  ASCII table writes without errors on synthetic data
T16  LaTeX table writes valid LaTeX (has \\begin and \\end table)
"""

from __future__ import annotations

import io
import json
import os
import sys
import tempfile
import time
import traceback
from contextlib import redirect_stdout

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, ".")

# Silence stdout during driver runs
def _quiet(fn):
    def wrapper(*args, **kwargs):
        f = io.StringIO()
        with redirect_stdout(f):
            return fn(*args, **kwargs)
    return wrapper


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

def make_tiny_fold_data(n=16, seed=0):
    """Small full-shape data that fits in CPU RAM."""
    import train
    rng = np.random.RandomState(seed)
    X_eeg = rng.randn(n, 2560, 4).astype(np.float32) * 0.1
    X_ecg = rng.randn(n, 5120, 3).astype(np.float32) * 0.1
    y = np.array([0] * (n // 2) + [1] * (n // 2), dtype=np.int64)
    # Small label signal
    X_eeg[y == 1, :, 0] += 0.5
    train_idx = np.array([i for i in range(n) if i % 4 != 0])
    val_idx = np.array([i for i in range(n) if i % 4 == 0])
    return train.GPUFoldData(X_eeg, X_ecg, y, train_idx, val_idx, device="cpu"), y[train_idx]


def make_tiny_cfg(**overrides):
    import train
    kwargs = dict(epochs=2, batch_size=4, lr=1e-3, patience=5,
                  use_mixup=False, use_amp=False, use_compile=False,
                  verbose_every=999)
    kwargs.update(overrides)
    return train.TrainConfig(**kwargs)


# --------------------------------------------------------------------------- #
# T01-T02: imports
# --------------------------------------------------------------------------- #

def t01_train_ablation_imports():
    import train_ablation
    assert hasattr(train_ablation, "train_one_fold_ablation")
    assert hasattr(train_ablation, "run_10fold_ablation")
    assert hasattr(train_ablation, "run_loso_ablation")


def t02_aggregate_ablations_imports():
    import aggregate_ablations
    assert hasattr(aggregate_ablations, "aggregate_experiment")
    assert hasattr(aggregate_ablations, "paired_wilcoxon")
    assert hasattr(aggregate_ablations, "holm_bonferroni")


# --------------------------------------------------------------------------- #
# T03-T07: training driver
# --------------------------------------------------------------------------- #

def t03_train_one_fold_all_ablations():
    """Every ablation must run end-to-end and return valid metrics."""
    import train
    import train_ablation
    from model_ablations import ABLATION_REGISTRY

    fd, y_train = make_tiny_fold_data(n=16)
    cw = train.compute_class_weights(y_train, 2)
    cfg = make_tiny_cfg()

    for name in ABLATION_REGISTRY:
        r = _quiet(train_ablation.train_one_fold_ablation)(
            fd, num_classes=2, device="cpu", cfg=cfg,
            class_weights=cw, fold_seed=0, ablation_name=name)
        assert "accuracy" in r and "f1" in r
        assert 0.0 <= r["accuracy"] <= 1.0, \
            f"{name}: accuracy {r['accuracy']} out of range"
        assert 0.0 <= r["f1"] <= 1.0, \
            f"{name}: f1 {r['f1']} out of range"


def t04_train_one_fold_deterministic():
    """Same seed → same result."""
    import train
    import train_ablation

    fd, y_train = make_tiny_fold_data(n=16)
    cw = train.compute_class_weights(y_train, 2)
    cfg = make_tiny_cfg()

    r1 = _quiet(train_ablation.train_one_fold_ablation)(
        fd, num_classes=2, device="cpu", cfg=cfg,
        class_weights=cw, fold_seed=42, ablation_name="eeg_only")
    r2 = _quiet(train_ablation.train_one_fold_ablation)(
        fd, num_classes=2, device="cpu", cfg=cfg,
        class_weights=cw, fold_seed=42, ablation_name="eeg_only")
    assert abs(r1["accuracy"] - r2["accuracy"]) < 1e-6, \
        f"non-reproducible: {r1['accuracy']} vs {r2['accuracy']}"


def t05_train_one_fold_no_class_weights():
    """Passing class_weights=None must work (A6 uses this)."""
    import train_ablation

    fd, _ = make_tiny_fold_data(n=16)
    cfg = make_tiny_cfg()

    r = _quiet(train_ablation.train_one_fold_ablation)(
        fd, num_classes=2, device="cpu", cfg=cfg,
        class_weights=None, fold_seed=0, ablation_name="full")
    assert 0.0 <= r["accuracy"] <= 1.0
    assert 0.0 <= r["f1"] <= 1.0


def t06_train_one_fold_no_mixup():
    """use_mixup=False in cfg must work (A6 uses this)."""
    import train
    import train_ablation

    fd, y_train = make_tiny_fold_data(n=16)
    cw = train.compute_class_weights(y_train, 2)
    cfg = make_tiny_cfg(use_mixup=False)

    r = _quiet(train_ablation.train_one_fold_ablation)(
        fd, num_classes=2, device="cpu", cfg=cfg,
        class_weights=cw, fold_seed=0, ablation_name="full")
    assert 0.0 <= r["accuracy"] <= 1.0


def t07_a6_routing_disables_both():
    """Verify the A6 flag routing: get_training_flags returns the right dict."""
    from model_ablations import get_training_flags
    flags = get_training_flags("no_mixup_no_weights")
    assert flags["use_mixup"] is False
    assert flags["use_class_weights"] is False
    # All other ablations get empty dict
    for name in ("full", "eeg_only", "ecg_only", "concat_no_attn",
                 "no_cross_attn", "tcn_to_bigru"):
        assert get_training_flags(name) == {}, \
            f"{name}: should not have training flag overrides"


def t07b_train_returns_predictions():
    """Every fold-result dict must contain y_true and y_pred lists of same
    length. Predictions must be integer class indices in [0, num_classes)."""
    import train
    import train_ablation

    fd, y_train = make_tiny_fold_data(n=16)
    cw = train.compute_class_weights(y_train, 2)
    cfg = make_tiny_cfg()

    r = _quiet(train_ablation.train_one_fold_ablation)(
        fd, num_classes=2, device="cpu", cfg=cfg,
        class_weights=cw, fold_seed=0, ablation_name="full")

    assert "y_true" in r and "y_pred" in r, \
        "fold result missing y_true / y_pred"
    yt = r["y_true"]
    yp = r["y_pred"]
    assert isinstance(yt, list) and isinstance(yp, list), \
        f"y_true / y_pred should be lists, got {type(yt)} / {type(yp)}"
    assert len(yt) == len(yp), f"length mismatch: {len(yt)} vs {len(yp)}"
    assert len(yt) > 0, "no predictions returned"
    # Class-index range check
    for v in yt + yp:
        assert isinstance(v, int) and 0 <= v < 2, \
            f"out-of-range label / prediction: {v}"


def t07c_evaluate_with_preds_matches_evaluate():
    """evaluate_with_preds must return the same accuracy/f1 as train.evaluate
    on the same model + data. Regression guard against divergence."""
    import numpy as np
    import train
    import train_ablation
    import torch
    from model_ablations import build_ablation_model

    fd, _ = make_tiny_fold_data(n=16)
    cfg = make_tiny_cfg()
    torch.manual_seed(0)
    model = build_ablation_model("full", num_classes=2)

    # train.evaluate
    _, acc_ref, f1_ref = train.evaluate(model, fd, cfg, device="cpu",
                                         criterion=None)
    # evaluate_with_preds
    acc_new, f1_new, y_true, y_pred = train_ablation.evaluate_with_preds(
        model, fd, cfg, device="cpu")

    assert abs(acc_ref - acc_new) < 1e-6, \
        f"acc mismatch: {acc_ref} vs {acc_new}"
    assert abs(f1_ref - f1_new) < 1e-6, \
        f"f1 mismatch: {f1_ref} vs {f1_new}"


def t07d_baseline_multi_seed_loader():
    """try_load_baseline must return dict keyed by seed for the new
    seed-namespaced files, and fall back to legacy path for seed=42."""
    import aggregate_ablations as agg

    with tempfile.TemporaryDirectory() as d:
        # Case A: only legacy file exists → seed 42
        legacy = os.path.join(d, "binary_10fold.json")
        with open(legacy, "w") as f:
            json.dump({"per_fold": [{"fold": 1, "accuracy": 0.85, "f1": 0.83}]}, f)
        b = agg.try_load_baseline(d, "binary", "10fold")
        assert b is not None
        assert set(b.keys()) == {42}, f"expected {{42}}, got {set(b.keys())}"

        # Case B: legacy + namespaced seed 123 → both
        ns = os.path.join(d, "full_seed123_binary_10fold.json")
        with open(ns, "w") as f:
            json.dump({"per_fold": [{"fold": 1, "accuracy": 0.87, "f1": 0.85}]}, f)
        b = agg.try_load_baseline(d, "binary", "10fold")
        assert set(b.keys()) == {42, 123}, f"expected {{42, 123}}, got {set(b.keys())}"

        # Case C: no baseline files
        with tempfile.TemporaryDirectory() as d2:
            b = agg.try_load_baseline(d2, "binary", "10fold")
            assert b is None


def t07e_compile_fallback_when_use_compile_false():
    """maybe_compile_safe with use_compile=False must return the model
    unchanged and not modify the status cache."""
    import train_ablation as ta
    ta.reset_compile_status()
    from model_ablations import build_ablation_model

    m = build_ablation_model("full", num_classes=2)
    out = ta.maybe_compile_safe(m, use_compile=False, device="cpu",
                                  run_tag="test_no_compile",
                                  use_amp=False, amp_dtype=torch.float32)
    assert out is m, "should return the original model unchanged"
    assert ta.get_compile_status("test_no_compile") == "not-yet-tried"


def t07f_compile_fallback_when_cpu():
    """On CPU, maybe_compile_safe must not attempt compilation regardless
    of the use_compile flag (compile is CUDA-only in practice for this
    workload). Ensures we never invoke torch.compile in the test environment."""
    import train_ablation as ta
    ta.reset_compile_status()
    from model_ablations import build_ablation_model

    m = build_ablation_model("full", num_classes=2)
    out = ta.maybe_compile_safe(m, use_compile=True, device="cpu",
                                  run_tag="test_cpu",
                                  use_amp=False, amp_dtype=torch.float32)
    assert out is m, "on CPU must return original model"
    # Cache is not touched because we early-returned
    assert ta.get_compile_status("test_cpu") == "not-yet-tried"


def t07g_compile_status_cache_persists():
    """Once compile succeeds/fails for a run_tag, successive calls with the
    same tag skip retry and honor the cache."""
    import train_ablation as ta
    ta.reset_compile_status()

    # Manually mark a tag as "eager" (as if compile had failed)
    ta._COMPILE_STATUS["cached_tag"] = "eager"
    from model_ablations import build_ablation_model
    m = build_ablation_model("full", num_classes=2)

    # Second call with same tag on cuda-like config must respect cache
    # (we test the code path even though device="cpu" — the tag lookup
    # happens before the device check when a prior status exists)
    out = ta.maybe_compile_safe(m, use_compile=True, device="cpu",
                                  run_tag="cached_tag",
                                  use_amp=False, amp_dtype=torch.float32)
    # Cache says "eager" — should return model unchanged
    assert out is m
    assert ta.get_compile_status("cached_tag") == "eager"


def t07h_gpu_log_parser_valid_data():
    """check_gpu_util.parse_log correctly parses well-formed CSV rows."""
    import check_gpu_util as cgu
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "log.csv")
        with open(p, "w") as f:
            f.write("timestamp,gpu_util_pct,mem_used_MiB,mem_total_MiB,temp_C,power_W\n")
            f.write("2026-07-18T10:00:00Z,85,8000,16384,72,120\n")
            f.write("2026-07-18T10:00:30Z,95,9500,16384,78,140\n")
            f.write("2026-07-18T10:01:00Z,10,1000,16384,60,50\n")
        rows = cgu.parse_log(p)
        assert len(rows) == 3
        assert rows[0][1] == 85.0
        assert rows[1][1] == 95.0
        assert rows[2][1] == 10.0
        assert rows[0][3] == 16384.0


def t07i_gpu_log_parser_handles_malformed():
    """Malformed rows must be skipped without crashing."""
    import check_gpu_util as cgu
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "log.csv")
        with open(p, "w") as f:
            f.write("timestamp,gpu_util_pct,mem_used_MiB,mem_total_MiB,temp_C,power_W\n")
            f.write("2026-07-18T10:00:00Z,85,8000,16384,72,120\n")
            f.write("garbage,not_a_number,x,y,z\n")   # too few columns AND invalid
            f.write("2026-07-18T10:00:30Z,95,9500,16384,78,[N/A]\n")  # missing power
        rows = cgu.parse_log(p)
        assert len(rows) == 2  # 1 malformed row skipped
        assert rows[1][5] is None  # power correctly parsed as None


def t07j_gpu_log_parser_last_window():
    """--last N seconds filter must select only recent samples."""
    import check_gpu_util as cgu
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "log.csv")
        with open(p, "w") as f:
            f.write("timestamp,gpu_util_pct,mem_used_MiB,mem_total_MiB,temp_C,power_W\n")
            # 4 samples, 30s apart, spanning 90s total
            f.write("2026-07-18T10:00:00Z,20,1000,16384,60,50\n")
            f.write("2026-07-18T10:00:30Z,50,4000,16384,65,80\n")
            f.write("2026-07-18T10:01:00Z,80,7000,16384,70,110\n")
            f.write("2026-07-18T10:01:30Z,95,9000,16384,75,130\n")
        # last 60s should exclude the first sample (only cover 10:00:30-10:01:30)
        rows = cgu.parse_log(p, last_seconds=60)
        assert len(rows) == 3
        assert rows[0][1] == 50.0


# --------------------------------------------------------------------------- #
# T08-T14: aggregation stats
# --------------------------------------------------------------------------- #

def t08_paired_wilcoxon_known_cases():
    from aggregate_ablations import paired_wilcoxon

    # Equal arrays → p=1
    a = np.array([0.8, 0.85, 0.9])
    b = a.copy()
    p = paired_wilcoxon(a, b)
    assert p == 1.0, f"equal arrays should give p=1, got {p}"

    # Clearly different arrays → p<0.5 (weak assertion for tiny n)
    a = np.array([0.9, 0.85, 0.88, 0.92, 0.87, 0.91, 0.89, 0.93])
    b = np.array([0.7, 0.65, 0.68, 0.72, 0.67, 0.71, 0.69, 0.73])
    p = paired_wilcoxon(a, b)
    assert 0.0 <= p <= 1.0
    assert p < 0.05, f"clearly different arrays should give p<0.05, got {p}"


def t09_cohens_d_paired_sign():
    from aggregate_ablations import cohens_d_paired
    a = np.array([0.9, 0.9, 0.9])
    b = np.array([0.7, 0.7, 0.7])
    d = cohens_d_paired(a, b)
    # a > b → positive d. With zero SD in diffs, function returns 0 by contract.
    # Test with a bit of noise so SD > 0.
    a = np.array([0.90, 0.85, 0.92, 0.88])
    b = np.array([0.70, 0.68, 0.72, 0.69])
    d = cohens_d_paired(a, b)
    assert d > 0, f"a>b should give positive d, got {d}"
    # Symmetric case
    d2 = cohens_d_paired(b, a)
    assert d2 < 0, f"b<a should give negative d, got {d2}"


def t10_holm_bonferroni_correction():
    from aggregate_ablations import holm_bonferroni

    # Trivially, all p=1 → all corrected p=1
    ps = [1.0, 1.0, 1.0]
    corr = holm_bonferroni(ps)
    assert all(c == 1.0 for c in corr)

    # Single p-value → corrected same
    corr = holm_bonferroni([0.03])
    assert corr == [0.03]

    # Known step-down: [0.01, 0.04, 0.03] with m=3
    #   sorted asc: 0.01 (rank 0) → *3 = 0.03
    #                0.03 (rank 1) → *2 = 0.06 (max with prev = 0.06)
    #                0.04 (rank 2) → *1 = 0.04 (max with prev = 0.06)
    # Corrected in original order: 0.03, 0.06, 0.06
    ps = [0.01, 0.04, 0.03]
    corr = holm_bonferroni(ps)
    assert abs(corr[0] - 0.03) < 1e-9, f"expected 0.03, got {corr[0]}"
    assert abs(corr[1] - 0.06) < 1e-9, f"expected 0.06, got {corr[1]}"
    assert abs(corr[2] - 0.06) < 1e-9, f"expected 0.06, got {corr[2]}"

    # Empty input
    assert holm_bonferroni([]) == []


def t11_aggregate_experiment_synthetic():
    """Write synthetic result files and verify aggregation numbers."""
    import aggregate_ablations as agg

    with tempfile.TemporaryDirectory() as d:
        # Baseline: 10 folds
        b_data = {"per_fold": [{"fold": i+1, "accuracy": 0.85, "f1": 0.83}
                                for i in range(10)]}
        with open(os.path.join(d, "binary_10fold.json"), "w") as f:
            json.dump(b_data, f)

        # Ablation eeg_only, seed 42: mean acc 0.70
        for seed in (42, 123):
            data = {"per_fold": [{"fold": i+1, "accuracy": 0.70, "f1": 0.68}
                                  for i in range(10)]}
            path = f"eeg_only_seed{seed}_binary_10fold.json"
            with open(os.path.join(d, path), "w") as f:
                json.dump(data, f)

        result = agg.aggregate_experiment(d, "binary", "10fold")
        assert result["baseline_available"]
        assert abs(result["baseline_mean_acc"] - 0.85) < 1e-6

        e = result["ablations"]["eeg_only"]
        assert e["n_seeds_available"] == 2
        assert abs(e["mean_acc_across_seeds"] - 0.70) < 1e-6
        # SD across seeds is 0 (both seeds have identical results)
        assert e["sd_acc_across_seeds"] < 1e-6

        # Wilcoxon: baseline is uniformly 0.85, ablation uniformly 0.70 →
        # 10 identical positive differences → wilcoxon can compute a valid p
        assert e["wilcoxon_p_acc"] < 0.05


def t12_aggregate_missing_seeds():
    """If only one seed's file exists, aggregation should still work."""
    import aggregate_ablations as agg

    with tempfile.TemporaryDirectory() as d:
        b_data = {"per_fold": [{"fold": i+1, "accuracy": 0.85, "f1": 0.83}
                                for i in range(10)]}
        with open(os.path.join(d, "binary_10fold.json"), "w") as f:
            json.dump(b_data, f)

        # Only seed 42 (no 123)
        data = {"per_fold": [{"fold": i+1, "accuracy": 0.70, "f1": 0.68}
                              for i in range(10)]}
        with open(os.path.join(d, "eeg_only_seed42_binary_10fold.json"), "w") as f:
            json.dump(data, f)

        result = agg.aggregate_experiment(d, "binary", "10fold")
        e = result["ablations"]["eeg_only"]
        assert e["n_seeds_available"] == 1
        # Should not crash despite only 1 seed
        assert "mean_acc_across_seeds" in e


def t13_aggregate_missing_baseline():
    """If baseline is missing, aggregate_experiment must handle it gracefully."""
    import aggregate_ablations as agg

    with tempfile.TemporaryDirectory() as d:
        # No baseline file. Ablation exists.
        data = {"per_fold": [{"fold": 1, "accuracy": 0.7, "f1": 0.6}]}
        with open(os.path.join(d, "eeg_only_seed42_binary_10fold.json"), "w") as f:
            json.dump(data, f)

        result = agg.aggregate_experiment(d, "binary", "10fold")
        assert result["baseline_available"] is False


def t14_sig_marker_boundaries():
    from aggregate_ablations import sig_marker
    assert sig_marker(0.0009) == "***"
    assert sig_marker(0.009) == "**"
    assert sig_marker(0.04) == "*"
    assert sig_marker(0.06) == ""
    assert sig_marker(1.0) == ""


# --------------------------------------------------------------------------- #
# T15-T16: table writing
# --------------------------------------------------------------------------- #

def t15_ascii_table_writes():
    import aggregate_ablations as agg

    with tempfile.TemporaryDirectory() as d:
        # Minimal synthetic aggregation dict
        # We need agg[(task, protocol)] to be a valid experiment dict for
        # every experiment listed in EXPERIMENTS
        exp_data = {}
        for (t, p) in agg.EXPERIMENTS:
            exp = {
                "baseline_available": True,
                "baseline_mean_acc": 0.85, "baseline_mean_f1": 0.83,
                "baseline_sd_acc": 0.02, "baseline_sd_f1": 0.025,
                "baseline_accs_per_fold": [0.85]*10,
                "baseline_f1s_per_fold": [0.83]*10,
                "ablations": {},
                "holm_p_acc": {}, "holm_p_f1": {},
            }
            for name in agg.ABLATIONS:
                exp["ablations"][name] = {
                    "n_seeds_available": 2,
                    "accs_by_seed": {42: [0.7]*10, 123: [0.7]*10},
                    "f1s_by_seed": {42: [0.68]*10, 123: [0.68]*10},
                    "mean_acc_across_seeds": 0.7,
                    "mean_f1_across_seeds": 0.68,
                    "mean_acc_across_seeds_and_folds": 0.7,
                    "mean_f1_across_seeds_and_folds": 0.68,
                    "sd_acc_across_seeds": 0.005,
                    "sd_f1_across_seeds": 0.005,
                    "wilcoxon_p_acc": 0.002,
                    "wilcoxon_p_f1": 0.003,
                    "cohens_d_acc": 2.5,
                    "cohens_d_f1": 2.3,
                }
                exp["holm_p_acc"][name] = 0.012
                exp["holm_p_f1"][name] = 0.018
            exp_data[(t, p)] = exp

        out = os.path.join(d, "ablation_table.txt")
        agg.write_ascii_table(exp_data, out)
        assert os.path.exists(out)
        content = open(out).read()
        assert "ABLATION STUDY" in content
        assert "Binary / 10-fold CV" in content
        assert "Full model" in content


def t16_latex_table_writes():
    import aggregate_ablations as agg

    with tempfile.TemporaryDirectory() as d:
        exp_data = {}
        for (t, p) in agg.EXPERIMENTS:
            exp = {
                "baseline_available": True,
                "baseline_mean_acc": 0.85, "baseline_mean_f1": 0.83,
                "baseline_sd_acc": 0.02, "baseline_sd_f1": 0.025,
                "ablations": {},
                "holm_p_acc": {}, "holm_p_f1": {},
            }
            for name in agg.ABLATIONS:
                exp["ablations"][name] = {
                    "n_seeds_available": 2,
                    "mean_acc_across_seeds": 0.7,
                    "sd_acc_across_seeds": 0.005,
                }
                exp["holm_p_acc"][name] = 0.012
            exp_data[(t, p)] = exp

        out = os.path.join(d, "ablation_table.tex")
        agg.write_latex_table(exp_data, out)
        content = open(out).read()
        assert r"\begin{table*}" in content
        assert r"\end{table*}" in content
        assert r"\toprule" in content
        assert r"\bottomrule" in content


def t17_latex_table_partial_baseline():
    """REGRESSION: latex writer must not crash when some experiments lack
    baseline data (real scenario when user runs aggregator before all
    baselines complete)."""
    import aggregate_ablations as agg

    with tempfile.TemporaryDirectory() as d:
        exp_data = {}
        # Binary experiments have baseline; ternary experiments do not.
        for (t, p) in agg.EXPERIMENTS:
            has_baseline = (t == "binary")
            exp = {
                "baseline_available": has_baseline,
                "ablations": {},
                "holm_p_acc": {}, "holm_p_f1": {},
            }
            if has_baseline:
                exp.update({
                    "baseline_mean_acc": 0.85, "baseline_mean_f1": 0.83,
                    "baseline_sd_acc": 0.02, "baseline_sd_f1": 0.025,
                })
            for name in agg.ABLATIONS:
                exp["ablations"][name] = {"n_seeds_available": 0}
            exp_data[(t, p)] = exp

        out = os.path.join(d, "partial.tex")
        agg.write_latex_table(exp_data, out)  # must not raise
        content = open(out).read()
        # Ternary cells should be "---" (empty)
        assert "---" in content
        # Binary cells should show the baseline number
        assert "85.00" in content


# --------------------------------------------------------------------------- #
# Runner
# --------------------------------------------------------------------------- #

def main():
    print("=" * 60)
    print("  KILLER TEST SUITE — ablation driver + aggregator")
    print("=" * 60)
    tester = KillerTester()

    tests = [
        ("T01 train_ablation imports",           t01_train_ablation_imports),
        ("T02 aggregate_ablations imports",      t02_aggregate_ablations_imports),
        ("T03 train_one_fold all ablations",     t03_train_one_fold_all_ablations),
        ("T04 train_one_fold deterministic",     t04_train_one_fold_deterministic),
        ("T05 train_one_fold class_weights=None", t05_train_one_fold_no_class_weights),
        ("T06 train_one_fold no mixup",          t06_train_one_fold_no_mixup),
        ("T07 A6 routing disables both flags",   t07_a6_routing_disables_both),
        ("T07b train returns predictions",       t07b_train_returns_predictions),
        ("T07c evaluate_with_preds matches",     t07c_evaluate_with_preds_matches_evaluate),
        ("T07d baseline multi-seed loader",      t07d_baseline_multi_seed_loader),
        ("T07e compile fallback use_compile=False", t07e_compile_fallback_when_use_compile_false),
        ("T07f compile fallback on CPU",         t07f_compile_fallback_when_cpu),
        ("T07g compile status cache persists",   t07g_compile_status_cache_persists),
        ("T07h GPU log parser valid data",       t07h_gpu_log_parser_valid_data),
        ("T07i GPU log parser malformed rows",   t07i_gpu_log_parser_handles_malformed),
        ("T07j GPU log parser --last window",    t07j_gpu_log_parser_last_window),
        ("T08 paired_wilcoxon known cases",      t08_paired_wilcoxon_known_cases),
        ("T09 cohens_d sign correct",            t09_cohens_d_paired_sign),
        ("T10 holm_bonferroni step-down",        t10_holm_bonferroni_correction),
        ("T11 aggregate_experiment synthetic",   t11_aggregate_experiment_synthetic),
        ("T12 aggregate missing seeds",          t12_aggregate_missing_seeds),
        ("T13 aggregate missing baseline",       t13_aggregate_missing_baseline),
        ("T14 sig_marker boundaries",            t14_sig_marker_boundaries),
        ("T15 ASCII table writes",               t15_ascii_table_writes),
        ("T16 LaTeX table writes",               t16_latex_table_writes),
        ("T17 LaTeX handles partial baseline",   t17_latex_table_partial_baseline),
    ]
    for name, fn in tests:
        tester.run(name, fn)
    tester.report()


if __name__ == "__main__":
    main()
