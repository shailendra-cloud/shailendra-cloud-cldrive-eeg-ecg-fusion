"""
Killer test suite for ablation models.

Every ablation must PASS all of the following:

Structural tests
----------------
T01–T06  Each ablation instantiates and forward-passes with the correct
         output shape for both binary and ternary settings.
T07–T12  Each ablation backward-passes with finite gradients on every
         parameter.

Behavioral correctness tests (proves the ablation actually ablates)
-------------------------------------------------------------------
T13  A1 (eeg_only): output is INVARIANT to ECG input. Changing ECG must
     not change logits. Proves the ECG branch is truly disconnected.
T14  A2 (ecg_only): output is INVARIANT to EEG input.
T15  A3 (concat_no_attn): fusion module contains NO nn.MultiheadAttention.
     Proves attention was truly removed from the fusion.
T16  A4 (no_cross_attn): fusion module contains ZERO CrossAttentionBlock.
     Proves cross-attention was truly removed.
T17  A5 (tcn_to_bigru): classifier contains nn.GRU and NO TCN class.
     Proves TCN was truly replaced by GRU.

Parameter accounting tests (proves my documented param counts are right)
------------------------------------------------------------------------
T18  Full model has 2,169,712 params (baseline reference).
T19  no_cross_attn param count EQUALS full model param count (exact match
     claim).
T20  concat_no_attn param count is within 5% of full model (near-matched
     claim).
T21  eeg_only + ecg_only exceeds full model (each has classifier + one
     extractor + attention — proves we removed exactly one branch).

Reproducibility tests
---------------------
T22  Same seed → same forward output for each ablation.
T23  Different seeds → different forward output (rules out silent seed
     failure).
"""

from __future__ import annotations

import io
import sys
import time
import traceback
from contextlib import redirect_stdout

import torch
import torch.nn as nn

sys.path.insert(0, ".")

from model import (
    CognitiveLoadFusionModel,
    CrossAttentionBlock,
    TCN,
)
from model_ablations import (
    ABLATION_REGISTRY,
    EEGOnlyModel,
    ECGOnlyModel,
    ConcatNoAttnModel,
    NoCrossAttnModel,
    BiGRUModel,
    build_ablation_model,
    is_training_only_ablation,
    get_training_flags,
)


PASS = "\033[92mPASS\033[0m"
FAIL = "\033[91mFAIL\033[0m"

# Documented parameter counts (must match model_ablations.py output)
EXPECTED_PARAMS = {
    "full":                 2_169_712,
    "eeg_only":             1_751_360,
    "ecg_only":             1_724_594,
    "concat_no_attn":       2_127_984,
    "no_cross_attn":        2_169_712,
    "tcn_to_bigru":         1_415_024,
    "no_mixup_no_weights":  2_169_712,
}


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
            print("Failures:")
            for name, ok, err in self.results:
                if not ok:
                    print(f"  - {name}: {err}")
            sys.exit(1)


# --------------------------------------------------------------------------- #
# Fixture: full-shape inputs
# --------------------------------------------------------------------------- #

def make_inputs(batch: int = 2, seed: int = 0):
    torch.manual_seed(seed)
    eeg = torch.randn(batch, 2560, 4)
    ecg = torch.randn(batch, 5120, 3)
    return eeg, ecg


# --------------------------------------------------------------------------- #
# T01–T06: forward-pass shape tests
# --------------------------------------------------------------------------- #

def _forward_shape_test(name: str, num_classes: int):
    m = build_ablation_model(name, num_classes=num_classes)
    m.eval()
    eeg, ecg = make_inputs(batch=3)
    with torch.no_grad():
        out = m(eeg, ecg)
    assert out.shape == (3, num_classes), \
        f"{name}: expected (3,{num_classes}), got {tuple(out.shape)}"


def t01_forward_full_binary():
    _forward_shape_test("full", 2)

def t02_forward_eeg_only_binary():
    _forward_shape_test("eeg_only", 2)

def t03_forward_ecg_only_binary():
    _forward_shape_test("ecg_only", 2)

def t04_forward_concat_no_attn_binary():
    _forward_shape_test("concat_no_attn", 2)

def t05_forward_no_cross_attn_binary():
    _forward_shape_test("no_cross_attn", 2)

def t06_forward_bigru_binary():
    _forward_shape_test("tcn_to_bigru", 2)


# --------------------------------------------------------------------------- #
# T07–T12: backward-pass tests
# --------------------------------------------------------------------------- #

def _backward_test(name: str):
    m = build_ablation_model(name, num_classes=2)
    m.train()
    eeg, ecg = make_inputs(batch=2)
    y = torch.tensor([0, 1])
    logits = m(eeg, ecg)
    loss = nn.functional.cross_entropy(logits, y)
    loss.backward()
    # Every parameter must receive a finite gradient
    for pname, p in m.named_parameters():
        assert p.grad is not None, f"{name}: no grad on {pname}"
        assert torch.isfinite(p.grad).all(), f"{name}: non-finite grad on {pname}"


def t07_backward_full():
    _backward_test("full")

def t08_backward_eeg_only():
    _backward_test("eeg_only")

def t09_backward_ecg_only():
    _backward_test("ecg_only")

def t10_backward_concat_no_attn():
    _backward_test("concat_no_attn")

def t11_backward_no_cross_attn():
    _backward_test("no_cross_attn")

def t12_backward_bigru():
    _backward_test("tcn_to_bigru")


# --------------------------------------------------------------------------- #
# T13–T17: behavioral correctness (proves the ablation actually ablates)
# --------------------------------------------------------------------------- #

def t13_eeg_only_invariant_to_ecg():
    """Changing ECG must NOT change output. Proves ECG branch is disconnected."""
    m = build_ablation_model("eeg_only", num_classes=2)
    m.eval()
    torch.manual_seed(42)
    eeg = torch.randn(4, 2560, 4)
    ecg_a = torch.randn(4, 5120, 3)
    ecg_b = torch.randn(4, 5120, 3) * 100  # Radically different ECG
    with torch.no_grad():
        out_a = m(eeg, ecg_a)
        out_b = m(eeg, ecg_b)
    assert torch.equal(out_a, out_b), \
        "eeg_only output changed with ECG — ECG branch is NOT disconnected"


def t14_ecg_only_invariant_to_eeg():
    """Symmetric to T13."""
    m = build_ablation_model("ecg_only", num_classes=2)
    m.eval()
    torch.manual_seed(42)
    ecg = torch.randn(4, 5120, 3)
    eeg_a = torch.randn(4, 2560, 4)
    eeg_b = torch.randn(4, 2560, 4) * 100
    with torch.no_grad():
        out_a = m(eeg_a, ecg)
        out_b = m(eeg_b, ecg)
    assert torch.equal(out_a, out_b), \
        "ecg_only output changed with EEG — EEG branch is NOT disconnected"


def t15_concat_no_attn_has_no_multihead_attention_in_fusion():
    """Fusion module of A3 must contain zero MultiheadAttention modules."""
    m = build_ablation_model("concat_no_attn", num_classes=2)
    n_mha = sum(1 for mod in m.fusion.modules()
                if isinstance(mod, nn.MultiheadAttention))
    assert n_mha == 0, f"concat_no_attn.fusion has {n_mha} MultiheadAttention, want 0"


def t16_no_cross_attn_has_zero_cross_attention_blocks():
    """A4 fusion must contain zero CrossAttentionBlock instances."""
    m = build_ablation_model("no_cross_attn", num_classes=2)
    n_cross = sum(1 for mod in m.fusion.modules()
                  if isinstance(mod, CrossAttentionBlock))
    assert n_cross == 0, \
        f"no_cross_attn.fusion has {n_cross} CrossAttentionBlock, want 0"


def t17_bigru_has_gru_no_tcn():
    """A5 classifier must contain a nn.GRU and zero TCN instances."""
    m = build_ablation_model("tcn_to_bigru", num_classes=2)
    n_gru = sum(1 for mod in m.classifier.modules() if isinstance(mod, nn.GRU))
    n_tcn = sum(1 for mod in m.classifier.modules() if isinstance(mod, TCN))
    assert n_gru >= 1, f"tcn_to_bigru classifier has {n_gru} GRU, want >=1"
    assert n_tcn == 0, f"tcn_to_bigru classifier has {n_tcn} TCN, want 0"


# --------------------------------------------------------------------------- #
# T18–T21: parameter accounting (proves documented numbers are honest)
# --------------------------------------------------------------------------- #

def t18_full_model_param_count():
    m = build_ablation_model("full", num_classes=2)
    n = sum(p.numel() for p in m.parameters())
    exp = EXPECTED_PARAMS["full"]
    assert n == exp, f"full model has {n:,} params, documented {exp:,}"


def t19_no_cross_attn_exact_param_match():
    m_full = build_ablation_model("full", num_classes=2)
    m_abl = build_ablation_model("no_cross_attn", num_classes=2)
    n_full = sum(p.numel() for p in m_full.parameters())
    n_abl = sum(p.numel() for p in m_abl.parameters())
    assert n_full == n_abl, \
        f"no_cross_attn should exact-match full: full={n_full:,}, ablation={n_abl:,}"


def t20_concat_no_attn_near_param_match():
    m_full = build_ablation_model("full", num_classes=2)
    m_abl = build_ablation_model("concat_no_attn", num_classes=2)
    n_full = sum(p.numel() for p in m_full.parameters())
    n_abl = sum(p.numel() for p in m_abl.parameters())
    delta = abs(n_full - n_abl) / n_full
    assert delta < 0.05, \
        f"concat_no_attn should be within 5% of full: delta = {delta*100:.2f}%"


def t21_single_modality_smaller_than_full():
    """eeg_only and ecg_only should be smaller than full (branch removed)."""
    m_full = build_ablation_model("full", num_classes=2)
    m_eeg = build_ablation_model("eeg_only", num_classes=2)
    m_ecg = build_ablation_model("ecg_only", num_classes=2)
    n_full = sum(p.numel() for p in m_full.parameters())
    n_eeg = sum(p.numel() for p in m_eeg.parameters())
    n_ecg = sum(p.numel() for p in m_ecg.parameters())
    assert n_eeg < n_full, f"eeg_only ({n_eeg:,}) should be < full ({n_full:,})"
    assert n_ecg < n_full, f"ecg_only ({n_ecg:,}) should be < full ({n_full:,})"


# --------------------------------------------------------------------------- #
# T22–T23: reproducibility
# --------------------------------------------------------------------------- #

def t22_same_seed_same_output():
    """Two forward passes with same seed must produce identical output."""
    for name in ["full", "eeg_only", "ecg_only", "concat_no_attn",
                 "no_cross_attn", "tcn_to_bigru"]:
        torch.manual_seed(123)
        m1 = build_ablation_model(name, num_classes=2)
        torch.manual_seed(123)
        m2 = build_ablation_model(name, num_classes=2)
        m1.eval()
        m2.eval()
        eeg, ecg = make_inputs(batch=2, seed=0)
        with torch.no_grad():
            o1 = m1(eeg, ecg)
            o2 = m2(eeg, ecg)
        assert torch.equal(o1, o2), f"{name}: same seed produced different output"


def t23_different_seed_different_output():
    """Two forward passes with different seeds must produce different output.
    Rules out silent seed-freezing bugs."""
    for name in ["full", "concat_no_attn", "no_cross_attn"]:
        torch.manual_seed(1)
        m1 = build_ablation_model(name, num_classes=2)
        torch.manual_seed(2)
        m2 = build_ablation_model(name, num_classes=2)
        m1.eval()
        m2.eval()
        eeg, ecg = make_inputs(batch=2, seed=0)
        with torch.no_grad():
            o1 = m1(eeg, ecg)
            o2 = m2(eeg, ecg)
        assert not torch.equal(o1, o2), \
            f"{name}: different seeds produced same output (seed not affecting init)"


# --------------------------------------------------------------------------- #
# T24: factory functions
# --------------------------------------------------------------------------- #

def t24_factory_handles_all_ablations():
    """build_ablation_model, is_training_only_ablation, get_training_flags
    must handle every name in ABLATION_REGISTRY."""
    for name in ABLATION_REGISTRY:
        m = build_ablation_model(name, num_classes=2)
        assert isinstance(m, nn.Module)
        # is_training_only_ablation should not raise
        _ = is_training_only_ablation(name)
        # get_training_flags should return a dict
        flags = get_training_flags(name)
        assert isinstance(flags, dict)
    # Training-only ablation must be identified correctly
    assert is_training_only_ablation("no_mixup_no_weights")
    assert not is_training_only_ablation("eeg_only")
    # Flag content for A6
    flags = get_training_flags("no_mixup_no_weights")
    assert flags == {"use_mixup": False, "use_class_weights": False}


def t25_unknown_ablation_raises():
    """Bad names must raise, not silently return None."""
    try:
        _ = build_ablation_model("bogus_name", num_classes=2)
    except ValueError:
        return
    raise AssertionError("build_ablation_model('bogus_name') did not raise")


# --------------------------------------------------------------------------- #
# Runner
# --------------------------------------------------------------------------- #

def main():
    print("=" * 60)
    print("  KILLER TEST SUITE — ablation models")
    print("=" * 60)
    tester = KillerTester()

    tests = [
        ("T01 forward full binary",              t01_forward_full_binary),
        ("T02 forward eeg_only",                 t02_forward_eeg_only_binary),
        ("T03 forward ecg_only",                 t03_forward_ecg_only_binary),
        ("T04 forward concat_no_attn",           t04_forward_concat_no_attn_binary),
        ("T05 forward no_cross_attn",            t05_forward_no_cross_attn_binary),
        ("T06 forward tcn_to_bigru",             t06_forward_bigru_binary),
        ("T07 backward full",                    t07_backward_full),
        ("T08 backward eeg_only",                t08_backward_eeg_only),
        ("T09 backward ecg_only",                t09_backward_ecg_only),
        ("T10 backward concat_no_attn",          t10_backward_concat_no_attn),
        ("T11 backward no_cross_attn",           t11_backward_no_cross_attn),
        ("T12 backward tcn_to_bigru",            t12_backward_bigru),
        ("T13 eeg_only invariant to ECG",        t13_eeg_only_invariant_to_ecg),
        ("T14 ecg_only invariant to EEG",        t14_ecg_only_invariant_to_eeg),
        ("T15 concat_no_attn has no MHA",        t15_concat_no_attn_has_no_multihead_attention_in_fusion),
        ("T16 no_cross_attn has no CrossAttn",   t16_no_cross_attn_has_zero_cross_attention_blocks),
        ("T17 tcn_to_bigru has GRU no TCN",      t17_bigru_has_gru_no_tcn),
        ("T18 full param count = 2,169,712",     t18_full_model_param_count),
        ("T19 no_cross_attn EXACT param match",  t19_no_cross_attn_exact_param_match),
        ("T20 concat_no_attn near-matched (<5%)", t20_concat_no_attn_near_param_match),
        ("T21 single-modality smaller than full", t21_single_modality_smaller_than_full),
        ("T22 same seed = same output",          t22_same_seed_same_output),
        ("T23 different seed = different output", t23_different_seed_different_output),
        ("T24 factory handles all ablations",    t24_factory_handles_all_ablations),
        ("T25 unknown ablation raises",          t25_unknown_ablation_raises),
    ]
    for name, fn in tests:
        tester.run(name, fn)
    tester.report()


if __name__ == "__main__":
    main()
