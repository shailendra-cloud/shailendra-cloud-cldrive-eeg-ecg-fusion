#!/usr/bin/env python
"""
probe_env.py
============
Single self-contained environment report. Depends on nothing but the standard
library (torch/numpy are probed defensively and their absence is reported, not
raised).

Run it on the data centre node and send the whole output. Everything needed to
make the package match that machine exactly is in here.

    python probe_env.py
    python probe_env.py > env_report.txt 2>&1
"""

from __future__ import annotations

import importlib
import os
import platform
import subprocess
import sys


def hr(title: str = ""):
    print("\n" + "=" * 72)
    if title:
        print(title)
        print("=" * 72)


def sh(cmd: list[str]) -> str:
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=20)
        return (r.stdout or r.stderr).strip()
    except Exception as e:
        return f"<{type(e).__name__}: {e}>"


def ver(name: str) -> str:
    try:
        m = importlib.import_module(name)
        return getattr(m, "__version__", "present (no __version__)")
    except Exception as e:
        return f"ABSENT ({type(e).__name__})"


hr("1. INTERPRETER")
print(f"python           : {sys.version.split()[0]}")
print(f"executable       : {sys.executable}")
print(f"prefix           : {sys.prefix}")
print(f"in_venv          : {sys.prefix != getattr(sys, 'base_prefix', sys.prefix)}")
print(f"platform         : {platform.platform()}")
print(f"machine          : {platform.machine()}")
print(f"hostname         : {platform.node()}")
print(f"cwd              : {os.getcwd()}")

hr("2. PACKAGES THIS CODE ACTUALLY NEEDS")
for pkg in ["torch", "numpy", "sklearn", "scipy"]:
    print(f"  {pkg:<14} {ver(pkg)}")

hr("3. PACKAGES THAT MUST NOT BE PULLED IN")
for pkg in ["braindecode", "torchaudio", "mne", "skorch", "matplotlib",
            "pandas", "torchvision"]:
    print(f"  {pkg:<14} {ver(pkg)}")

hr("4. TORCH DETAIL")
try:
    import torch
    print(f"  version            : {torch.__version__}")
    print(f"  built for CUDA     : {torch.version.cuda}")
    print(f"  cudnn              : {torch.backends.cudnn.version()}")
    print(f"  cuda.is_available  : {torch.cuda.is_available()}")
    print(f"  device_count       : {torch.cuda.device_count() if torch.cuda.is_available() else 0}")
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            p = torch.cuda.get_device_properties(i)
            print(f"    [{i}] {p.name}  {p.total_memory/1e9:.1f} GB  SM {p.major}.{p.minor}")
        try:
            print(f"  bf16 supported     : {torch.cuda.is_bf16_supported()}")
        except Exception as e:
            print(f"  bf16 supported     : <{type(e).__name__}>")
    else:
        print("  >>> CUDA UNAVAILABLE — everything would run on CPU <<<")

    print("\n  API availability:")
    checks = [
        ("torch.compile", lambda: hasattr(torch, "compile")),
        ("torch.amp.autocast", lambda: hasattr(torch, "amp") and hasattr(torch.amp, "autocast")),
        ("torch.amp.GradScaler(device=)", lambda: _gs()),
        ("torch.cuda.amp.autocast", lambda: hasattr(torch.cuda, "amp")),
        ("torch.cuda.OutOfMemoryError", lambda: hasattr(torch.cuda, "OutOfMemoryError")),
        ("nn.utils.parametrizations.weight_norm", lambda: _pwn()),
        ("nn.utils.weight_norm", lambda: hasattr(torch.nn.utils, "weight_norm")),
        ("nn.MultiheadAttention(batch_first)", lambda: _mha()),
        ("Conv2d(padding='same')", lambda: _same()),
    ]

    def _gs():
        try:
            torch.amp.GradScaler(device="cuda", enabled=False); return True
        except Exception:
            return False

    def _pwn():
        try:
            torch.nn.utils.parametrizations.weight_norm(torch.nn.Conv1d(2, 2, 1)); return True
        except Exception:
            return False

    def _mha():
        try:
            torch.nn.MultiheadAttention(8, 2, batch_first=True); return True
        except Exception:
            return False

    def _same():
        try:
            torch.nn.Conv2d(1, 1, (1, 4), padding="same"); return True
        except Exception:
            return False

    for label, fn in checks:
        try:
            ok = bool(fn())
        except Exception:
            ok = False
        print(f"    {'yes' if ok else 'NO ':<4} {label}")
except Exception as e:
    print(f"  torch import FAILED: {type(e).__name__}: {e}")

hr("5. DRIVER / GPU")
print(sh(["nvidia-smi"])[:2500] or "<nvidia-smi not available>")

hr("6. COMPAT LAYER RESOLUTION")
try:
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import compat
    for k, v in compat.describe().items():
        print(f"  {k:<20} {v}")
except Exception as e:
    print(f"  compat import failed: {type(e).__name__}: {e}")

hr("7. PACKAGE SELF-TEST")
try:
    from model_baselines import BASELINE_REGISTRY, build_baseline_model
    import torch
    bad = []
    for name in BASELINE_REGISTRY:
        try:
            m = build_baseline_model(name, 3)
            n = sum(p.numel() for p in m.parameters())
            eeg = torch.randn(2, 2560, 4)
            ecg = torch.randn(2, 5120, 3)
            out = m(eeg, ecg)
            assert tuple(out.shape) == (2, 3)
            print(f"  ok    {name:<22} {n:>12,}")
        except Exception as e:
            bad.append(name)
            print(f"  FAIL  {name:<22} {type(e).__name__}: {str(e)[:60]}")
    print(f"\n  {len(BASELINE_REGISTRY) - len(bad)}/{len(BASELINE_REGISTRY)} baselines OK")
except Exception as e:
    print(f"  could not import model_baselines: {type(e).__name__}: {e}")

hr("8. DATA")
d = "data"
files = ["X_eeg.npy", "X_ecg.npy", "y_binary.npy", "y_ternary.npy", "subject_id.npy"]
for f in files:
    p = os.path.join(d, f)
    if os.path.exists(p):
        print(f"  ok    {f:<17} {os.path.getsize(p)/1e6:>9.1f} MB")
    else:
        print(f"  MISS  {f}")

hr("END OF REPORT")
print("Send this entire output.")
