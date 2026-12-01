"""
compat.py
=========
Version-tolerance layer.

The target machine is an NVIDIA NGC container whose torch build must not be
modified: replacing it breaks torchvision, torch-tensorrt and RAPIDS for every
user of the node, and the replacement wheel is usually compiled for a newer CUDA
than the driver supports, which silently disables the GPU.

So this package adapts to whatever torch is present instead of requiring a
particular one. Every API here resolves at import time with a fallback chain,
and `describe()` prints exactly what was selected.

Supported: torch 1.13 through 2.x, Python 3.8+, CPU or CUDA.
Requires nothing outside torch and the standard library.
"""

from __future__ import annotations

import sys
import warnings
from contextlib import contextmanager, nullcontext

import torch
import torch.nn as nn

__all__ = [
    "weight_norm", "WEIGHT_NORM_IMPL",
    "autocast", "AUTOCAST_IMPL",
    "make_grad_scaler", "GRAD_SCALER_IMPL",
    "OOM_ERRORS", "is_oom",
    "TORCH_VERSION", "TORCH_MAJOR_MINOR",
    "describe", "check",
]

TORCH_VERSION = torch.__version__
try:
    _parts = TORCH_VERSION.split("+")[0].split(".")
    TORCH_MAJOR_MINOR = (int(_parts[0]), int(_parts[1]))
except Exception:                                          # pragma: no cover
    TORCH_MAJOR_MINOR = (0, 0)


# --------------------------------------------------------------------------- #
# weight_norm
#   torch >= 2.1 : nn.utils.parametrizations.weight_norm
#   torch <  2.1 : nn.utils.weight_norm  (deprecated but present since 0.4)
#   neither      : identity, plain module returned unchanged
# --------------------------------------------------------------------------- #

def _resolve_weight_norm():
    try:
        fn = nn.utils.parametrizations.weight_norm
        _ = fn(nn.Conv1d(2, 2, 1))
        return fn, "nn.utils.parametrizations.weight_norm"
    except Exception:
        pass
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fn = nn.utils.weight_norm
            _ = fn(nn.Conv1d(2, 2, 1))

        def _legacy(module, *a, **kw):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                return nn.utils.weight_norm(module, *a, **kw)

        return _legacy, "nn.utils.weight_norm (legacy)"
    except Exception:
        pass

    def _identity(module, *a, **kw):
        return module

    return _identity, "disabled (plain Conv1d)"


weight_norm, WEIGHT_NORM_IMPL = _resolve_weight_norm()


# --------------------------------------------------------------------------- #
# autocast
#   torch >= 2.0 : torch.amp.autocast(device_type=..., dtype=...)
#   torch <  2.0 : torch.cuda.amp.autocast(dtype=...)
# --------------------------------------------------------------------------- #

def _resolve_autocast():
    try:
        with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16,
                                enabled=False):
            pass

        @contextmanager
        def _new(device_type="cuda", dtype=torch.bfloat16, enabled=True):
            if not enabled:
                yield
                return
            with torch.amp.autocast(device_type=device_type, dtype=dtype):
                yield

        return _new, "torch.amp.autocast"
    except Exception:
        pass

    @contextmanager
    def _old(device_type="cuda", dtype=torch.bfloat16, enabled=True):
        if not enabled or device_type != "cuda":
            yield
            return
        with torch.cuda.amp.autocast(dtype=dtype):
            yield

    return _old, "torch.cuda.amp.autocast (legacy)"


autocast, AUTOCAST_IMPL = _resolve_autocast()


# --------------------------------------------------------------------------- #
# GradScaler
#   torch >= 2.3 : torch.amp.GradScaler(device="cuda", enabled=...)
#   torch <  2.3 : torch.cuda.amp.GradScaler(enabled=...)
# Only needed for fp16. This pipeline uses bf16, so the scaler is normally
# disabled; the shim exists so nothing explodes if someone switches dtype.
# --------------------------------------------------------------------------- #

def _resolve_grad_scaler():
    try:
        torch.amp.GradScaler(device="cuda", enabled=False)
        return (lambda enabled=False: torch.amp.GradScaler(device="cuda",
                                                           enabled=enabled),
                "torch.amp.GradScaler(device=...)")
    except Exception:
        pass
    try:
        torch.cuda.amp.GradScaler(enabled=False)
        return (lambda enabled=False: torch.cuda.amp.GradScaler(enabled=enabled),
                "torch.cuda.amp.GradScaler (legacy)")
    except Exception:
        pass

    class _NoScaler:
        def __init__(self, enabled=False): self.enabled = False
        def scale(self, loss): return loss
        def step(self, opt): opt.step()
        def update(self): pass

    return (lambda enabled=False: _NoScaler()), "disabled (no scaler)"


make_grad_scaler, GRAD_SCALER_IMPL = _resolve_grad_scaler()


# --------------------------------------------------------------------------- #
# OOM detection
#   torch >= 2.0 : torch.cuda.OutOfMemoryError
#   torch <  2.0 : RuntimeError with "out of memory" in the message
# --------------------------------------------------------------------------- #

_oom = [RuntimeError]
if hasattr(torch.cuda, "OutOfMemoryError"):
    _oom.insert(0, torch.cuda.OutOfMemoryError)
OOM_ERRORS = tuple(_oom)


def is_oom(exc: BaseException) -> bool:
    """True if the exception is a CUDA out-of-memory condition."""
    if hasattr(torch.cuda, "OutOfMemoryError") and isinstance(
            exc, torch.cuda.OutOfMemoryError):
        return True
    return isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower()


# --------------------------------------------------------------------------- #
# reporting
# --------------------------------------------------------------------------- #

def describe() -> dict:
    info = {
        "python": ".".join(str(v) for v in sys.version_info[:3]),
        "torch": TORCH_VERSION,
        "torch_cuda_build": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "weight_norm": WEIGHT_NORM_IMPL,
        "autocast": AUTOCAST_IMPL,
        "grad_scaler": GRAD_SCALER_IMPL,
        "has_compile": hasattr(torch, "compile"),
    }
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        info["device"] = p.name
        info["vram_gb"] = round(p.total_memory / 1e9, 1)
        info["sm"] = f"{p.major}.{p.minor}"
        try:
            info["bf16"] = torch.cuda.is_bf16_supported()
        except Exception:
            info["bf16"] = None
    return info


def check(verbose: bool = True) -> bool:
    """Print the resolved backend and return True if the package can run."""
    info = describe()
    if verbose:
        print("compat layer")
        print("-" * 52)
        for k, v in info.items():
            print(f"  {k:<18} {v}")
        print("-" * 52)
    ok = True
    if not info["cuda_available"]:
        if verbose:
            print("  WARNING: CUDA unavailable — everything will run on CPU")
        ok = False
    return ok


if __name__ == "__main__":
    check()
