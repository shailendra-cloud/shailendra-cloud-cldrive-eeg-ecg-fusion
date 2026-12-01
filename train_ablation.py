"""
Ablation training driver.

Imports everything from train.py and overrides only:
  1. Model instantiation — uses build_ablation_model() instead of the full
     CognitiveLoadFusionModel.
  2. Class weights — accepts --no_class_weights flag (baseline train.py
     always computes them).
  3. Config plumbing — cfg.use_class_weights routed through to fold runner.

Usage:
    python train_ablation.py --ablation eeg_only --task binary --protocol 10fold \
        --batch_size 128 --epochs 40 --patience 10 --seed 42 --no_compile

Checkpoint and result files are namespaced by ablation and seed:
    results/{ablation}_seed{seed}_{task}_{protocol}_checkpoint.json
    results/{ablation}_seed{seed}_{task}_{protocol}.json

Any of the 4 experiments can be re-run with --resume without affecting the
others. Same conventions as train.py.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from dataclasses import asdict

import numpy as np
import torch
import torch.nn as nn

# Import everything from train.py
import train as T
from train import (
    configure_backend,
    set_seed,
    per_subject_normalize,
    FocalLoss,
    compute_class_weights,
    GPUFoldData,
    TrainConfig,
    evaluate,
    _atomic_json_write,
    _load_checkpoint,
    with_oom_backoff,
    maybe_compile,
    gpu_augment,
    mixup_gpu,
    mixup_criterion,
)
from sklearn.model_selection import StratifiedKFold

from model_ablations import (
    build_ablation_model,
    is_training_only_ablation,
    get_training_flags,
    ABLATION_REGISTRY,
)


# --------------------------------------------------------------------------- #
# torch.compile with safe fallback
# --------------------------------------------------------------------------- #
# Compilation is attempted once per (ablation, task, protocol) run. If the
# warmup forward pass fails (dynamo error, CUDA OOM during compilation, etc.)
# we fall back to eager execution for the entire run. This avoids burning
# hours of training only to hit a compile error mid-fold.
#
# The status is stored in a module-level dict so successive folds within the
# same run share the same compile decision.

_COMPILE_STATUS = {}   # key: run_tag → "compiled" | "eager" | not-yet-tried


def _make_dummy_input(device, batch=2):
    """Fake data for compile warmup — full CL-Drive input shapes."""
    eeg = torch.randn(batch, 2560, 4, device=device)
    ecg = torch.randn(batch, 5120, 3, device=device)
    return eeg, ecg


def maybe_compile_safe(model: nn.Module, use_compile: bool, device: str,
                        run_tag: str, use_amp: bool,
                        amp_dtype: torch.dtype) -> nn.Module:
    """Wrap maybe_compile with a warmup forward pass + eager fallback.

    Uses module-level cache so once compilation is proven working (or failing)
    for a given run, we don't repeat the try/except overhead for every fold.
    """
    if not use_compile or device != "cuda":
        return model

    prior = _COMPILE_STATUS.get(run_tag)
    if prior == "eager":
        # Compilation already failed once for this run — don't retry
        return model
    if prior == "compiled":
        # Already proven to work — trust the cache
        return maybe_compile(model, use_compile=True)

    # First-fold attempt: compile and warmup
    print(f"  [compile] attempting torch.compile for {run_tag}...")
    try:
        compiled = maybe_compile(model, use_compile=True)
        model.eval()
        with torch.no_grad():
            eeg, ecg = _make_dummy_input(device)
            if use_amp:
                with torch.amp.autocast(device_type="cuda", dtype=amp_dtype):
                    _ = compiled(eeg, ecg)
            else:
                _ = compiled(eeg, ecg)
        model.train()
        _COMPILE_STATUS[run_tag] = "compiled"
        print(f"  [compile] SUCCESS — using compiled model")
        return compiled
    except Exception as e:
        _COMPILE_STATUS[run_tag] = "eager"
        print(f"  [compile] FAILED ({e.__class__.__name__}: "
              f"{str(e)[:120]}...) — falling back to eager")
        model.train()
        return model


def get_compile_status(run_tag: str) -> str:
    """Public accessor for compile status (used by tests)."""
    return _COMPILE_STATUS.get(run_tag, "not-yet-tried")


def reset_compile_status():
    """Test-only helper to clear the cache."""
    _COMPILE_STATUS.clear()


# --------------------------------------------------------------------------- #
# Prediction-preserving evaluator (needed for per-class analysis later)
# --------------------------------------------------------------------------- #

@torch.no_grad()
def evaluate_with_preds(model, fold_data, cfg, device):
    """Same as train.evaluate but also returns y_true and y_pred arrays.
    Used only at the end of each fold to save predictions for later analysis."""
    from sklearn.metrics import accuracy_score, f1_score
    model.eval()
    use_amp = cfg.use_amp and (device == "cuda")
    all_preds = []
    all_labels = []
    for eeg, ecg, y in fold_data.val_batches(cfg.batch_size):
        if use_amp:
            with torch.amp.autocast(device_type="cuda", dtype=cfg.amp_dtype):
                logits = model(eeg, ecg)
        else:
            logits = model(eeg, ecg)
        preds = logits.argmax(dim=1)
        all_preds.append(preds.cpu().numpy())
        all_labels.append(y.cpu().numpy())
    y_pred = np.concatenate(all_preds)
    y_true = np.concatenate(all_labels)
    acc = float(accuracy_score(y_true, y_pred))
    f1 = float(f1_score(y_true, y_pred, average="macro"))
    return acc, f1, y_true.tolist(), y_pred.tolist()


# --------------------------------------------------------------------------- #
# Overridden fold trainer — supports ablation model + optional class weights
# --------------------------------------------------------------------------- #

def train_one_fold_ablation(fold_data: GPUFoldData, num_classes: int,
                             device: str, cfg: TrainConfig,
                             class_weights, fold_seed: int,
                             ablation_name: str,
                             run_tag: str = None) -> dict:
    """Train one fold with the specified ablation model.

    Same logic as train.train_one_fold but instantiates the ablation model
    instead of CognitiveLoadFusionModel.

    run_tag identifies the ablation+experiment+seed combination for the
    torch.compile status cache. If None, uses ablation_name as fallback.
    """
    set_seed(fold_seed)

    if run_tag is None:
        run_tag = ablation_name

    # KEY CHANGE: build ablation model instead of hardcoded full model
    model = build_ablation_model(ablation_name, num_classes=num_classes).to(device)

    use_amp = cfg.use_amp and (device == "cuda")
    amp_dtype = cfg.amp_dtype

    # Safe compile: try once per run, cache result, fall back to eager on error
    model_compiled = maybe_compile_safe(
        model, cfg.use_compile, device, run_tag, use_amp, amp_dtype)

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr,
                                   weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=5)

    criterion = FocalLoss(gamma=2.0, weight=class_weights,
                           label_smoothing=0.1).to(device)

    need_scaler = use_amp and (amp_dtype == torch.float16)
    scaler = torch.amp.GradScaler(device="cuda", enabled=need_scaler)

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

        for eeg, ecg, y in fold_data.train_batches(cfg.batch_size,
                                                     generator=gen):
            optimizer.zero_grad(set_to_none=True)
            eeg_aug, ecg_aug = gpu_augment(eeg, ecg, generator=gen)

            apply_mixup = cfg.use_mixup and (
                torch.rand((), device=device, generator=gen).item() < 0.5)
            if apply_mixup:
                eeg_aug, ecg_aug, y_a, y_b, lam = mixup_gpu(
                    eeg_aug, ecg_aug, y, generator=gen)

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
            best_state = {k: v.detach().cpu().clone()
                          for k, v in model.state_dict().items()}
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1

        if (epoch + 1) % cfg.verbose_every == 0 or epoch == 0:
            print(f"  epoch {epoch+1:3d}/{cfg.epochs} | train_loss {train_loss:.4f} "
                  f"| val_loss {val_loss:.4f} | val_acc {val_acc:.4f} | val_f1 {val_f1:.4f}"
                  f"{' *' if epochs_no_improve == 0 else ''}")

        if epochs_no_improve >= cfg.patience:
            print(f"  early stop at epoch {epoch+1} "
                  f"(no val_acc gain for {cfg.patience} epochs)")
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    # Evaluate with predictions preserved (for later per-class analysis)
    val_acc, val_f1, y_true, y_pred = evaluate_with_preds(model, fold_data, cfg, device)
    return {"accuracy": val_acc, "f1": val_f1,
            "best_val_acc_during_training": best_val_acc,
            "best_val_f1_during_training": best_val_f1,
            "y_true": y_true, "y_pred": y_pred}


# --------------------------------------------------------------------------- #
# Overridden protocol runners — call our fold trainer
# --------------------------------------------------------------------------- #

def run_10fold_ablation(X_eeg, X_ecg, y, num_classes, device, cfg,
                         checkpoint_path, resume, seed, ablation_name,
                         use_class_weights: bool, n_splits: int = 10,
                         run_tag: str = None) -> list:
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    fold_results = _load_checkpoint(checkpoint_path) if resume else []
    start_fold = len(fold_results)
    if start_fold > 0:
        print(f"Resuming from fold {start_fold + 1}/{n_splits}")

    splits = list(skf.split(X_eeg, y))
    for fold, (train_idx, val_idx) in enumerate(splits):
        if fold < start_fold:
            continue
        print(f"\n=== [{ablation_name}] 10-fold CV: fold {fold+1}/{n_splits} "
              f"(train {len(train_idx)}, val {len(val_idx)}) ===")

        fold_data = GPUFoldData(X_eeg, X_ecg, y, train_idx, val_idx, device)
        cw = compute_class_weights(y[train_idx], num_classes) if use_class_weights else None
        t0 = time.time()
        r = train_one_fold_ablation(fold_data, num_classes, device, cfg,
                                      class_weights=cw,
                                      fold_seed=seed + fold,
                                      ablation_name=ablation_name,
                                      run_tag=run_tag)
        dt = time.time() - t0
        fold_data.free()

        print(f"  fold {fold+1} final -> acc {r['accuracy']:.4f}, "
              f"f1 {r['f1']:.4f}  ({dt:.1f}s)")
        fold_results.append({"fold": fold + 1, "accuracy": r["accuracy"],
                              "f1": r["f1"], "time_sec": dt,
                              "y_true": r["y_true"], "y_pred": r["y_pred"]})
        _atomic_json_write(checkpoint_path, {"per_fold": fold_results})

    return fold_results


def run_loso_ablation(X_eeg, X_ecg, y, subject_ids, num_classes, device, cfg,
                       checkpoint_path, resume, seed, ablation_name,
                       use_class_weights: bool,
                       run_tag: str = None) -> list:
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
        assert len(np.intersect1d(train_idx, test_idx)) == 0, "LOSO overlap"

        print(f"\n=== [{ablation_name}] LOSO: subject {int(test_subj)} "
              f"({i+1}/{len(unique_subjects)}) "
              f"(train {len(train_idx)}, test {len(test_idx)}) ===")

        fold_data = GPUFoldData(X_eeg, X_ecg, y, train_idx, test_idx, device)
        cw = compute_class_weights(y[train_idx], num_classes) if use_class_weights else None
        t0 = time.time()
        r = train_one_fold_ablation(fold_data, num_classes, device, cfg,
                                      class_weights=cw,
                                      fold_seed=seed + i,
                                      ablation_name=ablation_name,
                                      run_tag=run_tag)
        dt = time.time() - t0
        fold_data.free()

        print(f"  subject {int(test_subj)} final -> acc {r['accuracy']:.4f}, "
              f"f1 {r['f1']:.4f}  ({dt:.1f}s)")
        fold_results.append({"subject": int(test_subj),
                              "accuracy": r["accuracy"], "f1": r["f1"],
                              "time_sec": dt,
                              "y_true": r["y_true"], "y_pred": r["y_pred"]})
        _atomic_json_write(checkpoint_path, {"per_fold": fold_results})

    return fold_results


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ablation", required=True,
                        choices=list(ABLATION_REGISTRY.keys()),
                        help="Which ablation to run.")
    parser.add_argument("--task", choices=["binary", "ternary"], required=True)
    parser.add_argument("--protocol", choices=["10fold", "loso"], required=True)
    parser.add_argument("--data_dir", default="data")
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=40,
                        help="Reduced from baseline's 60 for ablations.")
    parser.add_argument("--patience", type=int, default=10,
                        help="Reduced from baseline's 15 for ablations.")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--no_mixup", action="store_true")
    parser.add_argument("--no_class_weights", action="store_true",
                        help="Disable per-fold class weights (A6 ablation).")
    parser.add_argument("--no_compile", action="store_true",
                        help="Disable torch.compile entirely. Default is "
                             "compile-with-fallback: try compile once, fall "
                             "back to eager if it fails.")
    parser.add_argument("--no_amp", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    # Apply training-flag overrides for A6 (no_mixup_no_weights)
    training_flags = get_training_flags(args.ablation)
    if training_flags.get("use_mixup") is False:
        args.no_mixup = True
    if training_flags.get("use_class_weights") is False:
        args.no_class_weights = True

    configure_backend()
    set_seed(args.seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        p = torch.cuda.get_device_properties(0)
        print(f"Device: cuda ({p.name}, {p.total_memory / 1e9:.1f}GB, "
              f"SM {p.major}.{p.minor})")
    else:
        print("Device: cpu")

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

    print(f"Ablation: {args.ablation}  |  Seed: {args.seed}")
    print(f"Data: EEG {X_eeg.shape}, ECG {X_ecg.shape}, "
          f"labels {y.shape} ({num_classes} classes), "
          f"{len(np.unique(subject_ids))} subjects")
    print(f"Class counts: {np.bincount(y, minlength=num_classes).tolist()}")

    print("Applying per-subject z-score normalization...")
    X_eeg, X_ecg = per_subject_normalize(X_eeg, X_ecg, subject_ids)

    scaled_lr = args.lr * (args.batch_size / 64.0)
    use_class_weights = not args.no_class_weights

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
    print(f"Config: batch={cfg.batch_size}, lr={cfg.lr:.2e}, "
          f"epochs={cfg.epochs}, patience={cfg.patience}, "
          f"mixup={cfg.use_mixup}, class_weights={use_class_weights}, "
          f"amp={cfg.use_amp}, compile={cfg.use_compile}")

    # Namespaced checkpoint and result paths
    tag = f"{args.ablation}_seed{args.seed}"
    checkpoint_path = f"results/{tag}_{args.task}_{args.protocol}_checkpoint.json"
    run_tag = f"{tag}_{args.task}_{args.protocol}"

    if args.protocol == "10fold":
        run = lambda c: run_10fold_ablation(
            X_eeg, X_ecg, y, num_classes, device, c,
            checkpoint_path, args.resume, args.seed,
            args.ablation, use_class_weights, run_tag=run_tag)
    else:
        run = lambda c: run_loso_ablation(
            X_eeg, X_ecg, y, subject_ids, num_classes, device, c,
            checkpoint_path, args.resume, args.seed,
            args.ablation, use_class_weights, run_tag=run_tag)

    results = with_oom_backoff(run, cfg, min_batch=32)

    accs = [r["accuracy"] for r in results]
    f1s = [r["f1"] for r in results]
    print(f"\n=== FINAL: {args.ablation} / seed{args.seed} / "
          f"{args.task} / {args.protocol} ===")
    print(f"Mean accuracy: {np.mean(accs) * 100:.2f}%  "
          f"(SD {np.std(accs) * 100:.2f})")
    print(f"Mean F1     : {np.mean(f1s) * 100:.2f}%  "
          f"(SD {np.std(f1s) * 100:.2f})")

    out_path = f"results/{tag}_{args.task}_{args.protocol}.json"
    _atomic_json_write(out_path, {
        "ablation": args.ablation,
        "seed": args.seed,
        "task": args.task,
        "protocol": args.protocol,
        "config": {k: (str(v) if not isinstance(v, (int, float, bool, str)) else v)
                    for k, v in asdict(cfg).items()},
        "use_class_weights": use_class_weights,
        "per_fold": results,
        "mean_accuracy": float(np.mean(accs)),
        "std_accuracy": float(np.std(accs)),
        "mean_f1": float(np.mean(f1s)),
        "std_f1": float(np.std(f1s)),
    })
    print(f"Saved results to {out_path}")


if __name__ == "__main__":
    main()
