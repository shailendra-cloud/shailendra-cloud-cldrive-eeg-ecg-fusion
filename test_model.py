"""
Smoke test — verifies the model + AMP + compile paths run correctly on your
specific machine before you start real training.

    python test_model.py

Checks
------
1. Model builds
2. Forward pass shape (binary + ternary)
3. Backward pass produces finite gradients on every parameter
4. Runs under BF16 autocast on CUDA (Ampere)
5. Optional torch.compile with reduce-overhead mode
6. Reports peak VRAM at batch sizes 32, 64, 128, 256, 512 (CUDA only)
"""

import argparse
import time

import torch

from model import CognitiveLoadFusionModel


def _report_vram():
    if torch.cuda.is_available():
        peak_mb = torch.cuda.max_memory_allocated() / 1e6
        alloc_mb = torch.cuda.memory_allocated() / 1e6
        return f"peak {peak_mb:.0f} MB, current {alloc_mb:.0f} MB"
    return "n/a (cpu)"


def smoke_forward_backward(num_classes: int, device: str,
                           batch_size: int = 8, use_amp: bool = True):
    print(f"\n[smoke] num_classes={num_classes}, batch_size={batch_size}, device={device}")
    model = CognitiveLoadFusionModel(num_classes=num_classes).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"  total params: {n_params:,}")

    eeg = torch.randn(batch_size, 2560, 4, device=device)
    ecg = torch.randn(batch_size, 5120, 3, device=device)
    labels = torch.randint(0, num_classes, (batch_size,), device=device)

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    if use_amp and device == "cuda":
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            logits = model(eeg, ecg)
    else:
        logits = model(eeg, ecg)
    assert logits.shape == (batch_size, num_classes), \
        f"expected ({batch_size},{num_classes}) got {tuple(logits.shape)}"
    print(f"  forward OK  logits shape {tuple(logits.shape)}  {_report_vram()}")

    loss_fn = torch.nn.CrossEntropyLoss()
    loss = loss_fn(logits, labels)
    loss.backward()

    n_ok = sum(1 for p in model.parameters() if p.grad is not None)
    n_total = sum(1 for _ in model.parameters())
    n_finite = sum(1 for p in model.parameters()
                   if p.grad is not None and torch.isfinite(p.grad).all())
    print(f"  backward OK  loss {loss.item():.4f}  "
          f"grads {n_ok}/{n_total}, finite {n_finite}/{n_ok}  {_report_vram()}")
    assert n_ok == n_total, "some parameters received no gradient"
    assert n_finite == n_ok, "some gradient tensor contained NaN/Inf"


def batch_headroom_test(device: str, num_classes: int = 2):
    """Try increasing batch sizes and report peak VRAM. Stops on OOM."""
    print("\n[headroom] measuring peak VRAM at batch sizes 32, 64, 128, 256, 512")
    for bs in (32, 64, 128, 256, 512):
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        try:
            model = CognitiveLoadFusionModel(num_classes=num_classes).to(device)
            model.train()
            eeg = torch.randn(bs, 2560, 4, device=device)
            ecg = torch.randn(bs, 5120, 3, device=device)
            y = torch.randint(0, num_classes, (bs,), device=device)
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
            with torch.amp.autocast(device_type="cuda",
                                     dtype=torch.bfloat16,
                                     enabled=(device == "cuda")):
                logits = model(eeg, ecg)
                loss = torch.nn.functional.cross_entropy(logits, y)
            loss.backward()
            print(f"  bs={bs:4d}  {_report_vram()}")
            del model, eeg, ecg, y, logits, loss
        except torch.cuda.OutOfMemoryError:
            print(f"  bs={bs:4d}  OOM")
            break


def compile_smoke(device: str):
    print("\n[compile] torch.compile(mode='reduce-overhead') smoke test")
    if not hasattr(torch, "compile"):
        print("  torch.compile unavailable, skipping")
        return
    m = CognitiveLoadFusionModel(num_classes=2).to(device)
    try:
        mc = torch.compile(m, mode="reduce-overhead", fullgraph=False, dynamic=False)
    except Exception as e:
        print(f"  compile raised {e.__class__.__name__}: {e}. Fallback to eager will kick in.")
        return
    eeg = torch.randn(8, 2560, 4, device=device)
    ecg = torch.randn(8, 5120, 3, device=device)
    t0 = time.time()
    with torch.amp.autocast(device_type=device, dtype=torch.bfloat16,
                             enabled=(device == "cuda")):
        with torch.no_grad():
            _ = mc(eeg, ecg)
    print(f"  first call (with compile overhead): {time.time() - t0:.1f}s")
    t0 = time.time()
    with torch.amp.autocast(device_type=device, dtype=torch.bfloat16,
                             enabled=(device == "cuda")):
        with torch.no_grad():
            for _ in range(5):
                _ = mc(eeg, ecg)
    print(f"  next 5 calls: {(time.time() - t0) * 1000:.0f} ms total   {_report_vram()}")
    print("  compile OK")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no_compile", action="store_true")
    parser.add_argument("--no_headroom", action="store_true")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        p = torch.cuda.get_device_properties(0)
        print(f"Device: cuda  {p.name}  {p.total_memory / 1e9:.1f}GB  SM {p.major}.{p.minor}")
    else:
        print("Device: cpu (no CUDA)")

    smoke_forward_backward(2, device)
    smoke_forward_backward(3, device)

    if not args.no_headroom and device == "cuda":
        batch_headroom_test(device)

    if not args.no_compile:
        compile_smoke(device)

    print("\nAll smoke tests passed.")


if __name__ == "__main__":
    main()
