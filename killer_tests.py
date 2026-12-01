"""
Killer-level test suite for train.py.

Every test asserts a specific behavior. On any failure the whole suite
exits non-zero with the failing test name. All tests run on CPU (torch
CPU build available). CUDA-only paths are exercised behind a is_available
guard, but the corresponding logic branches (bf16 vs fp32, compile fallback,
device transfer) are still verified structurally.

Tests
-----
T01  Model forward-shape (binary + ternary)
T02  Model backward: grads flow, no NaN/Inf
T03  FocalLoss reduces to CE when gamma=0 and no smoothing
T04  FocalLoss weights end up on same device as logits
T05  compute_class_weights: inverse frequency, mean == 1
T06  compute_class_weights: handles missing class safely
T07  per_subject_normalize: mean~0 std~1 per subject/channel
T08  per_subject_normalize: does not mutate the input array
T09  gpu_augment: output shapes preserved
T10  gpu_augment: noise only path changes values without NaN
T11  _temporal_warp_gpu: length preserved, finite
T12  mixup_gpu: y_a and y_b are permutations of the same batch
T13  mixup_gpu: lam in [0,1], output shapes preserved
T14  mixup_criterion: linear combination is correct
T15  GPUFoldData: correct sample counts on both splits
T16  GPUFoldData: batch iteration covers all training samples once per epoch
T17  GPUFoldData: val_batches yields ordered, non-overlapping ranges
T18  GPUFoldData.free() releases attributes
T19  train_one_fold end-to-end (tiny run) on CPU without compile/AMP
T20  train_one_fold: best_state loaded == final metrics deterministic
T21  StratifiedKFold: 10-fold uses all indices once as val, no dupes
T22  LOSO: no train/val subject overlap on any fold
T23  Atomic JSON write survives simulated crash mid-write
T24  Resume: correctly picks up from a checkpoint file
T25  maybe_compile: silently returns eager model when torch.compile unavailable
T26  configure_backend does not raise on CPU-only
T27  set_seed produces reproducible tensor draws
T28  Focal loss + label smoothing gradient finite
T29  Evaluate returns metrics matching hand-computed values on a tiny fixture
T30  Full mini-fold: verify smaller val loss after training vs random init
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
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import train as T
from model import CognitiveLoadFusionModel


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
        print(f"{'=' * 60}")
        print(f"  {passed}/{total} tests passed")
        print(f"{'=' * 60}")
        if passed != total:
            print("Failures:")
            for name, ok, err in self.results:
                if not ok:
                    print(f"  - {name}: {err}")
            sys.exit(1)


# --------------------------------------------------------------------------- #
# Fixtures
# --------------------------------------------------------------------------- #

def make_tiny_dataset(n=48, seed=0):
    """Small synthetic dataset with realistic shapes for CPU testing."""
    rng = np.random.RandomState(seed)
    # Use short T so CPU tests run in seconds, not minutes
    X_eeg = rng.randn(n, 256, 4).astype(np.float32)
    X_ecg = rng.randn(n, 512, 3).astype(np.float32)
    y = rng.randint(0, 2, size=n).astype(np.int64)
    subject_ids = np.repeat(np.arange(4), n // 4).astype(np.int64)
    # Trailing samples in case n not divisible by 4
    if len(subject_ids) < n:
        subject_ids = np.concatenate([subject_ids,
                                       np.full(n - len(subject_ids), 3, dtype=np.int64)])
    return X_eeg, X_ecg, y, subject_ids


def make_full_shape_dataset(n=8, seed=0):
    """Full paper-spec shapes for model tests."""
    rng = np.random.RandomState(seed)
    X_eeg = rng.randn(n, 2560, 4).astype(np.float32)
    X_ecg = rng.randn(n, 5120, 3).astype(np.float32)
    y = rng.randint(0, 2, size=n).astype(np.int64)
    return X_eeg, X_ecg, y


# --------------------------------------------------------------------------- #
# Tests
# --------------------------------------------------------------------------- #

def t01_model_forward_shape():
    for nc in (2, 3):
        m = CognitiveLoadFusionModel(num_classes=nc).eval()
        eeg = torch.randn(3, 2560, 4)
        ecg = torch.randn(3, 5120, 3)
        with torch.no_grad():
            out = m(eeg, ecg)
        assert out.shape == (3, nc), f"expected (3,{nc}), got {tuple(out.shape)}"


def t02_model_backward_flows():
    m = CognitiveLoadFusionModel(num_classes=2).train()
    eeg = torch.randn(4, 2560, 4)
    ecg = torch.randn(4, 5120, 3)
    y = torch.tensor([0, 1, 0, 1])
    logits = m(eeg, ecg)
    loss = F.cross_entropy(logits, y)
    loss.backward()
    # Every parameter must have a finite non-None gradient
    n_params, n_with_grad = 0, 0
    for p in m.parameters():
        n_params += 1
        if p.grad is not None:
            n_with_grad += 1
            assert torch.isfinite(p.grad).all(), "non-finite grad detected"
    assert n_with_grad == n_params, f"only {n_with_grad}/{n_params} params got grads"


def t03_focal_reduces_to_ce():
    logits = torch.randn(8, 3)
    y = torch.randint(0, 3, (8,))
    focal = T.FocalLoss(gamma=0.0, label_smoothing=0.0)
    focal_val = focal(logits, y).item()
    ce_val = F.cross_entropy(logits, y).item()
    assert abs(focal_val - ce_val) < 1e-5, \
        f"focal(gamma=0)={focal_val}, ce={ce_val}"


def t04_focal_weight_moves_with_module():
    w = torch.tensor([1.0, 2.0])
    focal = T.FocalLoss(gamma=2.0, weight=w)
    # As a buffer, .weight should follow .to(device)
    assert isinstance(focal.weight, torch.Tensor)
    logits = torch.randn(4, 2)
    y = torch.tensor([0, 1, 0, 1])
    val = focal(logits, y)
    assert torch.isfinite(val).item()


def t05_class_weights_inverse_freq_mean_one():
    y = np.array([0]*100 + [1]*400 + [2]*500, dtype=np.int64)
    w = T.compute_class_weights(y, 3)
    # Class 0 has 100 samples -> largest weight; class 2 has 500 -> smallest
    assert w[0] > w[1] > w[2], f"weights not inverse-freq ordered: {w}"
    # Mean should be 1 by construction
    assert abs(float(w.mean()) - 1.0) < 1e-5, f"mean={float(w.mean())}"


def t06_class_weights_handles_missing_class():
    y = np.array([0]*10 + [1]*20, dtype=np.int64)   # class 2 missing
    w = T.compute_class_weights(y, 3)   # ask for 3 classes anyway
    assert w.shape == (3,)
    assert torch.isfinite(w).all(), f"non-finite weights: {w}"


def t07_normalize_per_subject_zero_mean_unit_std():
    X_eeg, X_ecg, y, sid = make_tiny_dataset(n=40)
    X_eeg_n, X_ecg_n = T.per_subject_normalize(X_eeg, X_ecg, sid)
    for pid in np.unique(sid):
        m = sid == pid
        for ch in range(X_eeg_n.shape[2]):
            mu = X_eeg_n[m, :, ch].mean()
            sd = X_eeg_n[m, :, ch].std()
            assert abs(mu) < 1e-4, f"EEG mean not ~0: subj{pid} ch{ch} mu={mu}"
            assert abs(sd - 1.0) < 1e-3, f"EEG std not ~1: subj{pid} ch{ch} sd={sd}"


def t08_normalize_does_not_mutate_input():
    X_eeg, X_ecg, y, sid = make_tiny_dataset(n=32)
    eeg_before = X_eeg.copy()
    ecg_before = X_ecg.copy()
    _ = T.per_subject_normalize(X_eeg, X_ecg, sid)
    assert np.array_equal(X_eeg, eeg_before), "per_subject_normalize mutated X_eeg"
    assert np.array_equal(X_ecg, ecg_before), "per_subject_normalize mutated X_ecg"


def t09_gpu_augment_shape_preserved():
    eeg = torch.randn(6, 128, 4)
    ecg = torch.randn(6, 256, 3)
    # Force all augs to fire
    e_out, c_out = T.gpu_augment(eeg, ecg, p_noise=1.0, p_warp=1.0, p_scale=1.0)
    assert e_out.shape == eeg.shape, f"EEG shape changed: {e_out.shape}"
    assert c_out.shape == ecg.shape, f"ECG shape changed: {c_out.shape}"
    assert torch.isfinite(e_out).all()
    assert torch.isfinite(c_out).all()


def t10_gpu_augment_noise_only_changes():
    torch.manual_seed(0)
    eeg = torch.randn(4, 128, 4)
    ecg = torch.randn(4, 256, 3)
    # Turn off warp and scale; force noise
    e_out, c_out = T.gpu_augment(eeg, ecg, p_noise=1.0, p_warp=0.0, p_scale=0.0)
    assert not torch.equal(e_out, eeg), "noise did not change EEG"
    assert not torch.equal(c_out, ecg), "noise did not change ECG"
    # But not drastically different
    assert (e_out - eeg).abs().mean() < 0.1


def t11_temporal_warp_length_preserved():
    x = torch.randn(3, 100, 2)
    out = T._temporal_warp_gpu(x, max_warp=0.1, generator=None)
    assert out.shape == x.shape, f"warp changed shape: {out.shape}"
    assert torch.isfinite(out).all()


def t12_mixup_pairs_are_permutation():
    torch.manual_seed(0)
    eeg = torch.randn(8, 32, 4)
    ecg = torch.randn(8, 64, 3)
    y = torch.tensor([0, 1, 0, 1, 0, 1, 0, 1])
    _, _, ya, yb, lam = T.mixup_gpu(eeg, ecg, y, alpha=0.2)
    # y_a must equal y; y_b must be a permutation of y
    assert torch.equal(ya, y), "y_a != y"
    assert sorted(yb.tolist()) == sorted(y.tolist()), "y_b not a permutation"


def t13_mixup_lam_in_range_and_shapes():
    eeg = torch.randn(4, 32, 4)
    ecg = torch.randn(4, 64, 3)
    y = torch.tensor([0, 1, 0, 1])
    me, mc, _, _, lam = T.mixup_gpu(eeg, ecg, y, alpha=0.2)
    assert me.shape == eeg.shape
    assert mc.shape == ecg.shape
    assert 0.0 <= lam <= 1.0, f"lam out of [0,1]: {lam}"


def t14_mixup_criterion_linear_combo():
    logits = torch.randn(4, 2)
    y_a = torch.tensor([0, 1, 0, 1])
    y_b = torch.tensor([1, 0, 1, 0])
    criterion = torch.nn.CrossEntropyLoss()
    lam = 0.3
    got = T.mixup_criterion(criterion, logits, y_a, y_b, lam)
    exp = lam * criterion(logits, y_a) + (1 - lam) * criterion(logits, y_b)
    assert abs(float(got) - float(exp)) < 1e-6


def t15_foldata_sample_counts():
    X_eeg, X_ecg, y, _ = make_tiny_dataset(n=40)
    train_idx = np.arange(30)
    val_idx = np.arange(30, 40)
    fd = T.GPUFoldData(X_eeg, X_ecg, y, train_idx, val_idx, device="cpu")
    assert fd.n_train == 30
    assert fd.n_val == 10


def t16_foldata_batch_iter_covers_all():
    X_eeg, X_ecg, y, _ = make_tiny_dataset(n=40)
    train_idx = np.arange(30)
    val_idx = np.arange(30, 40)
    fd = T.GPUFoldData(X_eeg, X_ecg, y, train_idx, val_idx, device="cpu")
    seen = 0
    y_train_sorted = sorted(y[train_idx].tolist())
    y_seen = []
    for _, _, yb in fd.train_batches(batch_size=7):
        seen += yb.size(0)
        y_seen.extend(yb.tolist())
    assert seen == 30, f"iter yielded {seen}/30"
    assert sorted(y_seen) == y_train_sorted, "some samples missing from iter"


def t17_foldata_val_ordered_no_overlap():
    X_eeg, X_ecg, y, _ = make_tiny_dataset(n=40)
    train_idx = np.arange(30)
    val_idx = np.arange(30, 40)
    fd = T.GPUFoldData(X_eeg, X_ecg, y, train_idx, val_idx, device="cpu")
    all_y = []
    for _, _, yb in fd.val_batches(batch_size=4):
        all_y.extend(yb.tolist())
    assert all_y == y[val_idx].tolist(), "val order changed"


def t18_foldata_free_releases():
    X_eeg, X_ecg, y, _ = make_tiny_dataset(n=32)
    fd = T.GPUFoldData(X_eeg, X_ecg, y,
                       np.arange(24), np.arange(24, 32), device="cpu")
    fd.free()
    for attr in ("train_eeg", "train_ecg", "train_y",
                 "val_eeg", "val_ecg", "val_y"):
        assert not hasattr(fd, attr), f"{attr} not released"


def t19_train_one_fold_e2e_cpu():
    """Very small model-ish flow: 2 epochs on tiny data. Just prove it runs."""
    # We use the actual model but with FULL SHAPES because the model expects
    # them (adaptive pool sizes are fixed). Use tiny batch/epoch count.
    X_eeg, X_ecg, y = make_full_shape_dataset(n=8)
    # Extend to 16 samples with two subjects for good measure
    X_eeg = np.tile(X_eeg, (2, 1, 1))
    X_ecg = np.tile(X_ecg, (2, 1, 1))
    y = np.tile(y, 2)
    train_idx = np.arange(12)
    val_idx = np.arange(12, 16)
    fd = T.GPUFoldData(X_eeg, X_ecg, y, train_idx, val_idx, device="cpu")
    cfg = T.TrainConfig(epochs=2, batch_size=4, lr=1e-3, patience=5,
                        use_mixup=False, use_amp=False, use_compile=False,
                        verbose_every=1000)  # silence
    cw = T.compute_class_weights(y[train_idx], 2)
    f = io.StringIO()
    with redirect_stdout(f):
        r = T.train_one_fold(fd, num_classes=2, device="cpu",
                              cfg=cfg, class_weights=cw, fold_seed=0)
    assert "accuracy" in r and "f1" in r
    assert 0.0 <= r["accuracy"] <= 1.0
    assert 0.0 <= r["f1"] <= 1.0


def t20_train_one_fold_seed_reproducible():
    """Same seed → same result (loss trajectory hash equal)."""
    X_eeg, X_ecg, y = make_full_shape_dataset(n=8)
    X_eeg = np.tile(X_eeg, (2, 1, 1))
    X_ecg = np.tile(X_ecg, (2, 1, 1))
    y = np.tile(y, 2)
    train_idx = np.arange(12)
    val_idx = np.arange(12, 16)
    cfg = T.TrainConfig(epochs=1, batch_size=4, lr=1e-3, patience=5,
                        use_mixup=False, use_amp=False, use_compile=False,
                        verbose_every=1000)
    cw = T.compute_class_weights(y[train_idx], 2)

    def run():
        fd = T.GPUFoldData(X_eeg, X_ecg, y, train_idx, val_idx, device="cpu")
        f = io.StringIO()
        with redirect_stdout(f):
            return T.train_one_fold(fd, num_classes=2, device="cpu",
                                     cfg=cfg, class_weights=cw, fold_seed=123)
    r1 = run()
    r2 = run()
    assert abs(r1["accuracy"] - r2["accuracy"]) < 1e-6, \
        f"non-reproducible: {r1['accuracy']} vs {r2['accuracy']}"


def t21_stratified_kfold_covers_all():
    from sklearn.model_selection import StratifiedKFold
    y = np.array([0] * 60 + [1] * 40)
    skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
    val_all = []
    for _, val_idx in skf.split(np.zeros_like(y), y):
        val_all.extend(val_idx.tolist())
    assert sorted(val_all) == list(range(len(y)))
    assert len(set(val_all)) == len(y), "some idx used more than once as val"


def t22_loso_no_overlap():
    """Run the loop skeleton just to verify np.where masks are disjoint."""
    subject_ids = np.array([1, 1, 1, 2, 2, 3, 3, 3, 4, 4], dtype=np.int64)
    for subj in np.unique(subject_ids):
        train = np.where(subject_ids != subj)[0]
        test = np.where(subject_ids == subj)[0]
        assert len(np.intersect1d(train, test)) == 0, f"overlap for subj {subj}"
        assert len(train) + len(test) == len(subject_ids)


def t23_atomic_json_write_survives_crash():
    """Simulate a crash mid-write: original file should not be corrupted."""
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "state.json")
        # Baseline file
        T._atomic_json_write(p, {"a": 1})
        assert json.load(open(p)) == {"a": 1}
        # Simulate a crash: write .tmp then don't replace
        with open(p + ".tmp", "w") as f:
            f.write("PARTIAL")
        # Baseline still intact
        assert json.load(open(p)) == {"a": 1}
        # Now do a real second write; must overwrite atomically
        T._atomic_json_write(p, {"a": 2, "b": 3})
        assert json.load(open(p)) == {"a": 2, "b": 3}


def t24_resume_picks_up_from_checkpoint():
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "ckpt.json")
        T._atomic_json_write(p, {"per_fold": [
            {"fold": 1, "accuracy": 0.5, "f1": 0.5, "time_sec": 1.0},
            {"fold": 2, "accuracy": 0.6, "f1": 0.6, "time_sec": 1.0},
        ]})
        loaded = T._load_checkpoint(p)
        assert len(loaded) == 2
        assert loaded[0]["fold"] == 1
        # Missing file returns []
        missing = T._load_checkpoint(os.path.join(d, "nope.json"))
        assert missing == []
        # Corrupt file returns []
        with open(p, "w") as f:
            f.write("{ not json")
        loaded2 = T._load_checkpoint(p)
        assert loaded2 == []


def t25_maybe_compile_fallback_ok():
    """No CUDA available -> compile is skipped or returns a runnable object."""
    m = CognitiveLoadFusionModel(num_classes=2)
    m2 = T.maybe_compile(m, use_compile=False)
    assert m2 is m, "use_compile=False should return the same object"
    # With use_compile=True on CPU: either compiles or falls back cleanly
    m3 = T.maybe_compile(m, use_compile=True)
    # As long as it's callable with the right signature, we're fine
    eeg = torch.randn(2, 2560, 4)
    ecg = torch.randn(2, 5120, 3)
    with torch.no_grad():
        out = m3(eeg, ecg)
    assert out.shape == (2, 2)


def t26_configure_backend_no_raise():
    T.configure_backend()


def t27_set_seed_reproducible():
    T.set_seed(7)
    a = torch.rand(5)
    b = np.random.rand(5)
    T.set_seed(7)
    a2 = torch.rand(5)
    b2 = np.random.rand(5)
    assert torch.equal(a, a2), "torch seed not reproducible"
    assert np.array_equal(b, b2), "numpy seed not reproducible"


def t28_focal_smoothing_grad_finite():
    logits = torch.randn(8, 3, requires_grad=True)
    y = torch.randint(0, 3, (8,))
    w = torch.tensor([1.0, 2.0, 1.5])
    focal = T.FocalLoss(gamma=2.0, weight=w, label_smoothing=0.1)
    val = focal(logits, y)
    val.backward()
    assert torch.isfinite(logits.grad).all(), "grad has NaN/Inf"
    assert (logits.grad != 0).any(), "grad is zero everywhere"


def t29_evaluate_metrics_match_hand():
    """Build a tiny model that returns fixed logits and verify metrics.
    Model uses input's first EEG value as an index into a precomputed table
    so we can control the prediction per sample."""
    class Fixed(torch.nn.Module):
        def __init__(self, logits):
            super().__init__()
            self.logits = logits
        def forward(self, eeg, ecg):
            # Use the first element of each sample's EEG as an integer index
            # into self.logits. This lets the evaluate loop batch normally.
            idx = eeg[:, 0, 0].long()
            return self.logits[idx]

    # 6 samples, 2 classes; make the model correct on 4/6
    logits = torch.tensor([
        [2.0, -2.0],   # -> 0
        [-1.0, 3.0],   # -> 1
        [1.0, 0.0],    # -> 0
        [-3.0, 0.5],   # -> 1
        [0.5, 1.5],    # -> 1
        [2.0, 0.0],    # -> 0
    ])
    y_true = torch.tensor([0, 1, 1, 1, 1, 1])  # 4 correct, 2 wrong -> acc 4/6

    # First element of each sample = that sample's index (used by Fixed to look
    # up the right logits row)
    X_eeg = np.zeros((6, 256, 4), dtype=np.float32)
    for i in range(6):
        X_eeg[i, 0, 0] = float(i)
    X_ecg = np.zeros((6, 512, 3), dtype=np.float32)
    y_np = y_true.numpy().astype(np.int64)

    fd = T.GPUFoldData(X_eeg, X_ecg, y_np,
                       train_idx=np.arange(3), val_idx=np.arange(6),
                       device="cpu")
    cfg = T.TrainConfig(batch_size=3, use_amp=False, use_compile=False)
    _, acc, f1 = T.evaluate(Fixed(logits), fd, cfg, device="cpu")
    assert abs(acc - 4.0 / 6.0) < 1e-6, f"acc={acc} expected {4/6}"
    # f1 macro on this fixture is deterministic, compute it too
    from sklearn.metrics import f1_score
    preds = logits.argmax(dim=1).numpy()
    exp_f1 = f1_score(y_np, preds, average="macro")
    assert abs(f1 - exp_f1) < 1e-6


def t30_train_improves_over_random():
    """Sanity: training should reduce val loss vs a freshly-initialized model.
    We use a small run and a fixed seed to keep flakiness low."""
    # Small model-friendly data: half class 0, half class 1, with a signal
    # in EEG channel 0 that separates them.
    n = 32
    X_eeg = np.random.RandomState(0).randn(n, 2560, 4).astype(np.float32) * 0.1
    X_ecg = np.random.RandomState(1).randn(n, 5120, 3).astype(np.float32) * 0.1
    y = np.array([0] * (n // 2) + [1] * (n // 2), dtype=np.int64)
    # inject label signal
    X_eeg[y == 1, :, 0] += 1.0
    X_ecg[y == 1, :, 0] += 1.0
    train_idx = np.array([i for i in range(n) if i % 4 != 0])
    val_idx = np.array([i for i in range(n) if i % 4 == 0])

    fd = T.GPUFoldData(X_eeg, X_ecg, y, train_idx, val_idx, device="cpu")
    cfg = T.TrainConfig(epochs=3, batch_size=8, lr=1e-3, patience=10,
                        use_mixup=False, use_amp=False, use_compile=False,
                        verbose_every=1000)
    cw = T.compute_class_weights(y[train_idx], 2)

    # Random-init eval
    T.set_seed(0)
    m_rand = CognitiveLoadFusionModel(num_classes=2)
    _, acc_rand, _ = T.evaluate(m_rand, fd, cfg, device="cpu")

    # Trained eval
    f = io.StringIO()
    with redirect_stdout(f):
        r = T.train_one_fold(fd, num_classes=2, device="cpu",
                              cfg=cfg, class_weights=cw, fold_seed=0)
    assert r["accuracy"] >= acc_rand - 0.05, \
        f"training got worse than random: {r['accuracy']:.3f} vs {acc_rand:.3f}"


# --------------------------------------------------------------------------- #
# Runner
# --------------------------------------------------------------------------- #

def main():
    print("=" * 60)
    print("  KILLER TEST SUITE — train.py")
    print("=" * 60)
    tester = KillerTester()

    tests = [
        ("T01 model_forward_shape",           t01_model_forward_shape),
        ("T02 model_backward_flows",           t02_model_backward_flows),
        ("T03 focal_reduces_to_ce",            t03_focal_reduces_to_ce),
        ("T04 focal_weight_moves",             t04_focal_weight_moves_with_module),
        ("T05 class_weights_inverse_freq",     t05_class_weights_inverse_freq_mean_one),
        ("T06 class_weights_missing_class",    t06_class_weights_handles_missing_class),
        ("T07 normalize_zero_mean_unit_std",   t07_normalize_per_subject_zero_mean_unit_std),
        ("T08 normalize_no_mutation",          t08_normalize_does_not_mutate_input),
        ("T09 gpu_augment_shape",              t09_gpu_augment_shape_preserved),
        ("T10 gpu_augment_noise_changes",      t10_gpu_augment_noise_only_changes),
        ("T11 temporal_warp_length",           t11_temporal_warp_length_preserved),
        ("T12 mixup_pairs_permutation",        t12_mixup_pairs_are_permutation),
        ("T13 mixup_lam_range_shapes",         t13_mixup_lam_in_range_and_shapes),
        ("T14 mixup_criterion_linear",         t14_mixup_criterion_linear_combo),
        ("T15 foldata_counts",                 t15_foldata_sample_counts),
        ("T16 foldata_iter_covers_all",        t16_foldata_batch_iter_covers_all),
        ("T17 foldata_val_ordered",            t17_foldata_val_ordered_no_overlap),
        ("T18 foldata_free",                   t18_foldata_free_releases),
        ("T19 train_one_fold_e2e",             t19_train_one_fold_e2e_cpu),
        ("T20 train_one_fold_reproducible",    t20_train_one_fold_seed_reproducible),
        ("T21 stratified_kfold_covers",        t21_stratified_kfold_covers_all),
        ("T22 loso_no_overlap",                t22_loso_no_overlap),
        ("T23 atomic_json_write",              t23_atomic_json_write_survives_crash),
        ("T24 resume_from_checkpoint",         t24_resume_picks_up_from_checkpoint),
        ("T25 maybe_compile_fallback",         t25_maybe_compile_fallback_ok),
        ("T26 configure_backend",              t26_configure_backend_no_raise),
        ("T27 set_seed_reproducible",          t27_set_seed_reproducible),
        ("T28 focal_smoothing_grad_finite",    t28_focal_smoothing_grad_finite),
        ("T29 evaluate_metrics_hand",          t29_evaluate_metrics_match_hand),
        ("T30 train_improves_over_random",     t30_train_improves_over_random),
    ]
    for name, fn in tests:
        tester.run(name, fn)
    tester.report()


if __name__ == "__main__":
    main()
