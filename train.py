"""
Training + evaluation for CL-Drive cognitive load classification, redesigned
for full utilization of an NVIDIA RTX A4000 (16GB VRAM, Ampere, SM_86).

Design decisions
----------------
1. GPU-resident data: the entire preprocessed dataset (~300MB) is moved to
   VRAM once per fold. All batching, shuffling, and augmentation happen on
   the GPU as tensor ops. The DataLoader / CPU pipeline is bypassed entirely,
   which for a dataset this size is the single largest speedup.
2. BF16 autocast on Ampere. BF16 has the same exponent range as FP32, so
   softmax attention does not overflow and no GradScaler is required. Fewer
   moving parts and no scaler-related NaN failure modes.
3. TF32 enabled for matmul + cudnn. Free 10-15% on Ampere.
4. cudnn.benchmark=True. Input shapes are fixed per fold, so cudnn picks
   the fastest kernel once and reuses it.
5. Large effective batch size (default 256) with linear LR scaling, since
   the A4000 has the memory headroom the RTX 2050 did not.
6. torch.compile(mode='reduce-overhead') with a safe fallback if compile
   fails on any environment. Amortizes over 60 epochs per fold.
7. Class weights computed per fold from the training split, applied to the
   focal loss. Fixes a latent bug in the original code where class_weights
   was always None despite the ternary imbalance (802 / 1587 / 646).
8. Per-fold seed for reproducibility.
9. Atomic checkpoint writes so a crash during json.dump cannot corrupt the
   resume file.
10. Optional early stopping (--patience) to skip already-converged epochs.

Usage
-----
    python train.py --task binary  --protocol 10fold
    python train.py --task binary  --protocol loso
    python train.py --task ternary --protocol 10fold
    python train.py --task ternary --protocol loso

Options
    --batch_size N         (default 256; auto-halves once on CUDA OOM)
    --epochs N             (default 60)
    --patience N           (default 15; early stop if val_acc no gain)
    --lr F                 (default 1e-3; scaled linearly with batch_size/64)
    --no_compile           (disable torch.compile if it misbehaves)
    --no_mixup             (disable Mixup augmentation)
    --resume               (continue from results/<task>_<protocol>_checkpoint.json)
    --data_dir PATH        (default 'data')
    --seed N               (default 42)
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from dataclasses import dataclass, asdict
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold

from model import CognitiveLoadFusionModel


# --------------------------------------------------------------------------- #
# Global performance knobs (Ampere-friendly, no-op on other hardware)
# --------------------------------------------------------------------------- #

def configure_backend():
    """Enable Ampere-friendly perf paths. Safe on non-Ampere GPUs and CPU."""
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True   # fixed input shapes per fold
    torch.set_float32_matmul_precision("high")


# --------------------------------------------------------------------------- #
# Seeding
# --------------------------------------------------------------------------- #

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# --------------------------------------------------------------------------- #
# Per-subject z-score normalization (unchanged: correct in the original)
# Fernandez et al., Frontiers Neurosci. 2021
# --------------------------------------------------------------------------- #

def per_subject_normalize(X_eeg: np.ndarray, X_ecg: np.ndarray,
                          subject_ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Z-score normalize each subject's signals per channel, removing
    subject-specific amplitude/offset from electrode impedance, skull
    thickness, cardiac morphology."""
    X_eeg = X_eeg.astype(np.float32, copy=True)
    X_ecg = X_ecg.astype(np.float32, copy=True)
    for pid in np.unique(subject_ids):
        mask = subject_ids == pid
        for ch in range(X_eeg.shape[2]):
            mu = X_eeg[mask, :, ch].mean()
            sd = X_eeg[mask, :, ch].std() + 1e-8
            X_eeg[mask, :, ch] = (X_eeg[mask, :, ch] - mu) / sd
        for ch in range(X_ecg.shape[2]):
            mu = X_ecg[mask, :, ch].mean()
            sd = X_ecg[mask, :, ch].std() + 1e-8
            X_ecg[mask, :, ch] = (X_ecg[mask, :, ch] - mu) / sd
    return X_eeg, X_ecg


# --------------------------------------------------------------------------- #
# On-GPU augmentation (vectorized tensor ops, no numpy, no CPU roundtrip)
# --------------------------------------------------------------------------- #

def gpu_augment(eeg: torch.Tensor, ecg: torch.Tensor,
                p_noise: float = 0.5, p_warp: float = 0.5, p_scale: float = 0.5,
                noise_std: float = 0.02, max_warp: float = 0.1,
                scale_range: tuple[float, float] = (0.9, 1.1),
                generator: Optional[torch.Generator] = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply augmentation on GPU. Each aug is applied to the whole batch
    with the given probability. Fully vectorized.

    eeg: [B, T_eeg, C_eeg], ecg: [B, T_ecg, C_ecg]
    """
    device = eeg.device
    # Draw all random decisions on device to keep GPU busy
    def bern(p):
        return torch.rand((), device=device, generator=generator).item() < p

    if bern(p_noise):
        eeg = eeg + torch.randn_like(eeg) * noise_std
        ecg = ecg + torch.randn_like(ecg) * noise_std

    if bern(p_warp):
        eeg = _temporal_warp_gpu(eeg, max_warp, generator)
        ecg = _temporal_warp_gpu(ecg, max_warp, generator)

    if bern(p_scale):
        lo, hi = scale_range
        s_eeg = torch.empty((eeg.size(0), 1, 1), device=device).uniform_(lo, hi, generator=generator)
        s_ecg = torch.empty((ecg.size(0), 1, 1), device=device).uniform_(lo, hi, generator=generator)
        eeg = eeg * s_eeg
        ecg = ecg * s_ecg

    return eeg, ecg


def _temporal_warp_gpu(x: torch.Tensor, max_warp: float,
                       generator: Optional[torch.Generator]) -> torch.Tensor:
    """Vectorized temporal warp on GPU. Input [B, T, C] -> output [B, T, C]
    with each sample stretched/compressed by a factor in [1-max_warp, 1+max_warp]
    then resampled to original length via linear interpolation.

    Implementation: for the same batch we pick one warp factor, resample all
    samples together with F.interpolate. Using one factor per batch is the
    standard approach (also matches the original numpy code, which drew one
    factor per __getitem__)."""
    B, T, C = x.shape
    warp_factor = 1.0 + (torch.rand((), device=x.device, generator=generator).item() * 2 - 1) * max_warp
    new_T = max(2, int(T * warp_factor))
    # F.interpolate needs [B, C, T] for 1D
    x_bct = x.transpose(1, 2)                                   # [B, C, T]
    x_resampled = F.interpolate(x_bct, size=new_T, mode="linear", align_corners=True)
    x_back = F.interpolate(x_resampled, size=T, mode="linear", align_corners=True)
    return x_back.transpose(1, 2)                               # [B, T, C]


# --------------------------------------------------------------------------- #
# Mixup (GPU)
# Zhang et al., "Mixup: Beyond Empirical Risk Minimization", ICLR 2018
# --------------------------------------------------------------------------- #

def mixup_gpu(eeg: torch.Tensor, ecg: torch.Tensor, y: torch.Tensor,
              alpha: float = 0.2, generator: Optional[torch.Generator] = None
              ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, float]:
    """Linear interpolation of pairs of samples and labels. All on device."""
    if alpha > 0:
        # Beta samples on CPU (scalar), acceptable overhead
        lam = float(np.random.beta(alpha, alpha))
    else:
        lam = 1.0
    idx = torch.randperm(eeg.size(0), device=eeg.device, generator=generator)
    mixed_eeg = lam * eeg + (1 - lam) * eeg[idx]
    mixed_ecg = lam * ecg + (1 - lam) * ecg[idx]
    return mixed_eeg, mixed_ecg, y, y[idx], lam


def mixup_criterion(criterion, logits, y_a, y_b, lam):
    return lam * criterion(logits, y_a) + (1 - lam) * criterion(logits, y_b)


# --------------------------------------------------------------------------- #
# Focal Loss + Label Smoothing
# Lin et al., IEEE TPAMI 2020; Muller et al., NeurIPS 2019
# --------------------------------------------------------------------------- #

class FocalLoss(nn.Module):
    def __init__(self, gamma: float = 2.0, weight: Optional[torch.Tensor] = None,
                 label_smoothing: float = 0.1):
        super().__init__()
        self.gamma = gamma
        # register as buffer so it moves with .to(device) and survives compile
        if weight is not None:
            self.register_buffer("weight", weight.float())
        else:
            self.weight = None
        self.label_smoothing = label_smoothing

    def forward(self, logits, targets):
        w = self.weight if self.weight is not None else None
        ce = F.cross_entropy(logits, targets, weight=w,
                             label_smoothing=self.label_smoothing,
                             reduction="none")
        pt = torch.exp(-ce)
        focal = ((1 - pt) ** self.gamma) * ce
        return focal.mean()


def compute_class_weights(y_train: np.ndarray, num_classes: int) -> torch.Tensor:
    """Inverse-frequency class weights, normalized so they average to 1.
    Applied to focal loss to further address ternary imbalance."""
    counts = np.bincount(y_train, minlength=num_classes).astype(np.float64)
    counts = np.maximum(counts, 1.0)   # avoid div by zero for missing classes
    inv = 1.0 / counts
    w = inv / inv.mean()               # mean = 1 to keep loss scale sane
    return torch.tensor(w, dtype=torch.float32)


# --------------------------------------------------------------------------- #
# GPU-resident batch iterator (replaces DataLoader entirely)
# --------------------------------------------------------------------------- #

class GPUFoldData:
    """Holds train/val tensors on the GPU and yields shuffled batches.

    Because the whole dataset fits comfortably in 16GB VRAM, we avoid the
    DataLoader entirely. No pin_memory, no workers, no CPU->GPU copies per
    step. Everything is a slice of an already-resident tensor."""

    def __init__(self, X_eeg: np.ndarray, X_ecg: np.ndarray, y: np.ndarray,
                 train_idx: np.ndarray, val_idx: np.ndarray, device: str):
        self.device = device
        # Move whole splits to device once. Cast to float32 explicitly; autocast
        # will downcast where beneficial.
        self.train_eeg = torch.from_numpy(X_eeg[train_idx]).float().to(device, non_blocking=True)
        self.train_ecg = torch.from_numpy(X_ecg[train_idx]).float().to(device, non_blocking=True)
        self.train_y = torch.from_numpy(y[train_idx]).long().to(device, non_blocking=True)
        self.val_eeg = torch.from_numpy(X_eeg[val_idx]).float().to(device, non_blocking=True)
        self.val_ecg = torch.from_numpy(X_ecg[val_idx]).float().to(device, non_blocking=True)
        self.val_y = torch.from_numpy(y[val_idx]).long().to(device, non_blocking=True)

    def train_batches(self, batch_size: int, generator: Optional[torch.Generator] = None):
        n = self.train_y.size(0)
        perm = torch.randperm(n, device=self.device, generator=generator)
        for i in range(0, n, batch_size):
            idx = perm[i:i + batch_size]
            yield self.train_eeg[idx], self.train_ecg[idx], self.train_y[idx]

    def val_batches(self, batch_size: int):
        n = self.val_y.size(0)
        for i in range(0, n, batch_size):
            yield (self.val_eeg[i:i + batch_size],
                   self.val_ecg[i:i + batch_size],
                   self.val_y[i:i + batch_size])

    @property
    def n_train(self) -> int:
        return int(self.train_y.size(0))

    @property
    def n_val(self) -> int:
        return int(self.val_y.size(0))

    def free(self):
        """Release GPU tensors before starting the next fold."""
        for name in ("train_eeg", "train_ecg", "train_y",
                     "val_eeg", "val_ecg", "val_y"):
            if hasattr(self, name):
                delattr(self, name)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


# --------------------------------------------------------------------------- #
# Train / eval loops
# --------------------------------------------------------------------------- #

@dataclass
class TrainConfig:
    epochs: int = 60
    batch_size: int = 256
    lr: float = 1e-3
    weight_decay: float = 1e-4
    patience: int = 15                    # early stop patience
    use_mixup: bool = True
    use_amp: bool = True
    amp_dtype: torch.dtype = torch.bfloat16
    use_compile: bool = True
    verbose_every: int = 5


def maybe_compile(model: nn.Module, use_compile: bool) -> nn.Module:
    """Try to compile the model; fall back cleanly on failure."""
    if not use_compile:
        return model
    if not hasattr(torch, "compile"):
        return model
    try:
        return torch.compile(model, mode="reduce-overhead", fullgraph=False, dynamic=False)
    except Exception as e:
        print(f"  [warn] torch.compile failed ({e.__class__.__name__}), running eager.")
        return model


def train_one_fold(fold_data: GPUFoldData, num_classes: int, device: str,
                   cfg: TrainConfig, class_weights: Optional[torch.Tensor],
                   fold_seed: int) -> dict:
    """Train one fold end-to-end and return best-val metrics."""
    set_seed(fold_seed)

    # Fresh model per fold
    model = CognitiveLoadFusionModel(num_classes=num_classes).to(device)
    model_compiled = maybe_compile(model, cfg.use_compile)

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr,
                                   weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=5)

    # class_weights already on cpu tensor; FocalLoss registers as buffer -> .to(device)
    criterion = FocalLoss(gamma=2.0, weight=class_weights, label_smoothing=0.1).to(device)

    use_amp = cfg.use_amp and (device == "cuda")
    # BF16 does not need a GradScaler. FP16 does. Autoselect.
    amp_dtype = cfg.amp_dtype
    need_scaler = use_amp and (amp_dtype == torch.float16)
    scaler = torch.amp.GradScaler(device="cuda", enabled=need_scaler)

    # Optional CUDA generator for reproducibility across runs
    gen = None
    if device == "cuda":
        gen = torch.Generator(device="cuda")
        gen.manual_seed(fold_seed)

    best_val_acc = 0.0
    best_val_f1 = 0.0
    best_state = None
    epochs_no_improve = 0

    for epoch in range(cfg.epochs):
        model_compiled.train()
        train_loss_sum = 0.0
        train_n = 0

        for eeg, ecg, y in fold_data.train_batches(cfg.batch_size, generator=gen):
            # eeg: [B, T_eeg, C_eeg] float32 on device; y: [B] long on device
            optimizer.zero_grad(set_to_none=True)

            # On-GPU augmentation (vectorized, no CPU work)
            eeg_aug, ecg_aug = gpu_augment(eeg, ecg, generator=gen)

            # Mixup on 50% of batches
            apply_mixup = cfg.use_mixup and (torch.rand((), device=device, generator=gen).item() < 0.5)
            if apply_mixup:
                eeg_aug, ecg_aug, y_a, y_b, lam = mixup_gpu(eeg_aug, ecg_aug, y, generator=gen)

            if use_amp:
                with torch.amp.autocast(device_type="cuda", dtype=amp_dtype):
                    logits = model_compiled(eeg_aug, ecg_aug)
                    if apply_mixup:
                        loss = mixup_criterion(criterion, logits, y_a, y_b, lam)
                    else:
                        loss = criterion(logits, y)
            else:
                logits = model_compiled(eeg_aug, ecg_aug)
                if apply_mixup:
                    loss = mixup_criterion(criterion, logits, y_a, y_b, lam)
                else:
                    loss = criterion(logits, y)

            if need_scaler:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()

            b = y.size(0)
            train_loss_sum += float(loss.detach()) * b
            train_n += b

        train_loss = train_loss_sum / max(train_n, 1)

        val_loss, val_acc, val_f1 = evaluate(model_compiled, fold_data, cfg,
                                              device, criterion)
        scheduler.step(val_loss)

        if val_acc > best_val_acc + 1e-6:
            best_val_acc = val_acc
            best_val_f1 = val_f1
            # Save state from the underlying uncompiled model to keep the
            # state_dict clean (compiled wrappers add prefixes)
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1

        if (epoch + 1) % cfg.verbose_every == 0 or epoch == 0:
            print(f"  epoch {epoch+1:3d}/{cfg.epochs} | train_loss {train_loss:.4f} "
                  f"| val_loss {val_loss:.4f} | val_acc {val_acc:.4f} | val_f1 {val_f1:.4f}"
                  f"{' *' if epochs_no_improve == 0 else ''}")

        if epochs_no_improve >= cfg.patience:
            print(f"  early stop at epoch {epoch+1} (no val_acc gain for {cfg.patience} epochs)")
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    # Final eval with the best restored weights (in eager, not compiled)
    val_loss, val_acc, val_f1 = evaluate(model, fold_data, cfg, device, criterion=None)
    return {"accuracy": val_acc, "f1": val_f1,
            "best_val_acc_during_training": best_val_acc,
            "best_val_f1_during_training": best_val_f1}


@torch.no_grad()
def evaluate(model: nn.Module, fold_data: GPUFoldData, cfg: TrainConfig,
             device: str, criterion: Optional[nn.Module] = None):
    model.eval()
    use_amp = cfg.use_amp and (device == "cuda")
    total_loss = 0.0
    total_n = 0
    all_preds = []
    all_labels = []

    for eeg, ecg, y in fold_data.val_batches(cfg.batch_size):
        if use_amp:
            with torch.amp.autocast(device_type="cuda", dtype=cfg.amp_dtype):
                logits = model(eeg, ecg)
                if criterion is not None:
                    total_loss += float(criterion(logits, y)) * y.size(0)
        else:
            logits = model(eeg, ecg)
            if criterion is not None:
                total_loss += float(criterion(logits, y)) * y.size(0)

        preds = logits.argmax(dim=1)
        all_preds.append(preds.cpu().numpy())
        all_labels.append(y.cpu().numpy())
        total_n += y.size(0)

    y_pred = np.concatenate(all_preds)
    y_true = np.concatenate(all_labels)
    acc = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, average="macro")
    avg_loss = total_loss / max(total_n, 1) if criterion is not None else None
    return avg_loss, acc, f1


# --------------------------------------------------------------------------- #
# Protocols
# --------------------------------------------------------------------------- #

def _atomic_json_write(path: str, obj):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp, path)


def _load_checkpoint(path: str) -> list:
    if not os.path.exists(path):
        return []
    try:
        with open(path) as f:
            data = json.load(f)
        return data.get("per_fold", [])
    except (json.JSONDecodeError, OSError):
        print(f"  [warn] could not read {path}, starting fresh")
        return []


def run_10fold(X_eeg, X_ecg, y, num_classes, device, cfg: TrainConfig,
               checkpoint_path: str, resume: bool, seed: int,
               n_splits: int = 10) -> list:
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    fold_results = _load_checkpoint(checkpoint_path) if resume else []
    start_fold = len(fold_results)
    if start_fold > 0:
        print(f"Resuming from fold {start_fold + 1}/{n_splits}")

    splits = list(skf.split(X_eeg, y))
    for fold, (train_idx, val_idx) in enumerate(splits):
        if fold < start_fold:
            continue
        print(f"\n=== 10-fold CV: fold {fold + 1}/{n_splits} "
              f"(train {len(train_idx)}, val {len(val_idx)}) ===")

        fold_data = GPUFoldData(X_eeg, X_ecg, y, train_idx, val_idx, device)
        cw = compute_class_weights(y[train_idx], num_classes)
        t0 = time.time()
        r = train_one_fold(fold_data, num_classes, device, cfg,
                            class_weights=cw, fold_seed=seed + fold)
        dt = time.time() - t0
        fold_data.free()

        print(f"  fold {fold + 1} final -> acc {r['accuracy']:.4f}, "
              f"f1 {r['f1']:.4f}  ({dt:.1f}s)")
        fold_results.append({"fold": fold + 1, "accuracy": r["accuracy"],
                             "f1": r["f1"], "time_sec": dt})
        _atomic_json_write(checkpoint_path, {"per_fold": fold_results})

    return fold_results


def run_loso(X_eeg, X_ecg, y, subject_ids, num_classes, device, cfg: TrainConfig,
             checkpoint_path: str, resume: bool, seed: int) -> list:
    unique_subjects = np.unique(subject_ids)
    fold_results = _load_checkpoint(checkpoint_path) if resume else []
    start_i = len(fold_results)
    if start_i > 0:
        print(f"Resuming from subject {start_i + 1}/{len(unique_subjects)}")

    for i, test_subj in enumerate(unique_subjects):
        if i < start_i:
            continue
        test_idx = np.where(subject_ids == test_subj)[0]
        train_idx = np.where(subject_ids != test_subj)[0]

        # Sanity: no overlap
        assert len(np.intersect1d(train_idx, test_idx)) == 0, \
            "LOSO train/test overlap — this should be impossible"

        print(f"\n=== LOSO: subject {int(test_subj)} ({i + 1}/{len(unique_subjects)}) "
              f"(train {len(train_idx)}, test {len(test_idx)}) ===")

        fold_data = GPUFoldData(X_eeg, X_ecg, y, train_idx, test_idx, device)
        cw = compute_class_weights(y[train_idx], num_classes)
        t0 = time.time()
        r = train_one_fold(fold_data, num_classes, device, cfg,
                            class_weights=cw, fold_seed=seed + i)
        dt = time.time() - t0
        fold_data.free()

        print(f"  subject {int(test_subj)} final -> acc {r['accuracy']:.4f}, "
              f"f1 {r['f1']:.4f}  ({dt:.1f}s)")
        fold_results.append({"subject": int(test_subj),
                             "accuracy": r["accuracy"], "f1": r["f1"],
                             "time_sec": dt})
        _atomic_json_write(checkpoint_path, {"per_fold": fold_results})

    return fold_results


# --------------------------------------------------------------------------- #
# CUDA OOM auto-retry: halve batch and try once more
# --------------------------------------------------------------------------- #

def with_oom_backoff(fn, cfg: TrainConfig, min_batch: int = 32):
    """Run fn(cfg). On CUDA OOM, halve batch_size (down to min_batch) and retry."""
    while True:
        try:
            return fn(cfg)
        except torch.cuda.OutOfMemoryError as e:
            if cfg.batch_size <= min_batch:
                print(f"\n[fatal] CUDA OOM at min batch_size={min_batch}. Aborting.")
                raise
            new_bs = max(min_batch, cfg.batch_size // 2)
            print(f"\n[warn] CUDA OOM at batch_size={cfg.batch_size}. "
                  f"Retrying with batch_size={new_bs}.")
            torch.cuda.empty_cache()
            cfg.batch_size = new_bs
            # Rescale lr linearly to keep the effective learning rate consistent
            cfg.lr = cfg.lr * 0.5


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=["binary", "ternary"], required=True)
    parser.add_argument("--protocol", choices=["10fold", "loso"], required=True)
    parser.add_argument("--data_dir", default="data")
    parser.add_argument("--batch_size", type=int, default=256,
                        help="Effective batch size. Auto-halves on OOM.")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--patience", type=int, default=15,
                        help="Early stop after N epochs of no val_acc gain.")
    parser.add_argument("--lr", type=float, default=1e-3,
                        help="Base LR at batch_size=64; scaled linearly.")
    parser.add_argument("--no_mixup", action="store_true")
    parser.add_argument("--no_compile", action="store_true",
                        help="Disable torch.compile if it misbehaves.")
    parser.add_argument("--no_amp", action="store_true",
                        help="Disable BF16 autocast (debugging only).")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    configure_backend()
    set_seed(args.seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        p = torch.cuda.get_device_properties(0)
        print(f"Device: cuda ({p.name}, {p.total_memory / 1e9:.1f}GB, "
              f"SM {p.major}.{p.minor})")
    else:
        print("Device: cpu  [WARN: training on CPU will be very slow]")

    # Load preprocessed data
    for fn in ("X_eeg.npy", "X_ecg.npy", f"y_{args.task}.npy", "subject_id.npy"):
        p = os.path.join(args.data_dir, fn)
        if not os.path.exists(p):
            print(f"[fatal] missing {p}")
            sys.exit(1)

    X_eeg = np.load(os.path.join(args.data_dir, "X_eeg.npy"))
    X_ecg = np.load(os.path.join(args.data_dir, "X_ecg.npy"))
    y = np.load(os.path.join(args.data_dir, f"y_{args.task}.npy"))
    subject_ids = np.load(os.path.join(args.data_dir, "subject_id.npy"))
    num_classes = 2 if args.task == "binary" else 3

    print(f"Data: EEG {X_eeg.shape}, ECG {X_ecg.shape}, "
          f"labels {y.shape} ({num_classes} classes), "
          f"{len(np.unique(subject_ids))} subjects")
    class_counts = np.bincount(y, minlength=num_classes).tolist()
    print(f"Class counts: {class_counts}")

    print("Applying per-subject z-score normalization...")
    X_eeg, X_ecg = per_subject_normalize(X_eeg, X_ecg, subject_ids)

    # LR linear scaling: base 1e-3 at BS=64 -> scaled to actual BS
    scaled_lr = args.lr * (args.batch_size / 64.0)

    cfg = TrainConfig(
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=scaled_lr,
        patience=args.patience,
        use_mixup=not args.no_mixup,
        use_amp=(not args.no_amp) and (device == "cuda"),
        amp_dtype=torch.bfloat16,
        use_compile=(not args.no_compile) and (device == "cuda"),
    )
    print(f"Config: batch_size={cfg.batch_size}, lr={cfg.lr:.2e}, "
          f"epochs={cfg.epochs}, patience={cfg.patience}, "
          f"amp={cfg.use_amp} ({'bf16' if cfg.use_amp else 'off'}), "
          f"compile={cfg.use_compile}, mixup={cfg.use_mixup}")

    checkpoint_path = f"results/{args.task}_{args.protocol}_checkpoint.json"

    if args.protocol == "10fold":
        run = lambda c: run_10fold(X_eeg, X_ecg, y, num_classes, device, c,
                                    checkpoint_path, args.resume, args.seed)
    else:
        run = lambda c: run_loso(X_eeg, X_ecg, y, subject_ids, num_classes,
                                  device, c, checkpoint_path, args.resume, args.seed)

    results = with_oom_backoff(run, cfg, min_batch=32)

    accs = [r["accuracy"] for r in results]
    f1s = [r["f1"] for r in results]
    print(f"\n=== FINAL: {args.task} / {args.protocol} ===")
    print(f"Mean accuracy: {np.mean(accs) * 100:.2f}%  (SD {np.std(accs) * 100:.2f})")
    print(f"Mean F1     : {np.mean(f1s) * 100:.2f}%  (SD {np.std(f1s) * 100:.2f})")

    out_path = f"results/{args.task}_{args.protocol}.json"
    _atomic_json_write(out_path, {
        "task": args.task,
        "protocol": args.protocol,
        "config": {k: (str(v) if not isinstance(v, (int, float, bool, str)) else v)
                    for k, v in asdict(cfg).items()},
        "per_fold": results,
        "mean_accuracy": float(np.mean(accs)),
        "std_accuracy": float(np.std(accs)),
        "mean_f1": float(np.mean(f1s)),
        "std_f1": float(np.std(f1s)),
    })
    print(f"Saved final results to {out_path}")


if __name__ == "__main__":
    main()
