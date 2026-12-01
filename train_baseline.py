"""
train_baseline.py
=================
Published-baseline training driver.

Imports everything from train.py and overrides ONLY model instantiation, in
exactly the way train_ablation.py does. Everything that determines the
comparison -- fold construction, fold seeds, per-subject normalization, GPU
augmentation, mixup, focal loss, class weights, early stopping, evaluation --
is the untouched code path shared with the full model and the ablations.

That is the whole point. If a reviewer asks whether the baselines were given
the same treatment as the proposed model, the answer is that they run through
the same functions, from the same file, with the same seeds.

Usage
-----
    python train_baseline.py --baseline eegnet_eeg --task binary \
        --protocol 10fold --batch_size 128 --epochs 40 --patience 10 --seed 42

Outputs (namespaced so nothing collides with existing ablation results):
    results/bl_{baseline}_seed{seed}_{task}_{protocol}_checkpoint.json
    results/bl_{baseline}_seed{seed}_{task}_{protocol}.json

FAIRNESS NOTE
-------------
Keep --batch_size, --epochs and --patience identical to whatever the proposed
model and the ablations used. Changing them for baselines only would make the
table indefensible. On 80 GB the temptation is to raise the batch size; do not
do it for one row of the table only. Use the spare VRAM for parallel runs
instead (see run_all_baselines.sh), which changes nothing numerically.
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
    gpu_augment,
    mixup_gpu,
    mixup_criterion,
)
from sklearn.model_selection import StratifiedKFold

import compat
from compat import autocast as _autocast, make_grad_scaler, is_oom

from model_baselines import (
    BASELINE_REGISTRY,
    build_baseline_model,
    baseline_modality,
    is_fusion_baseline,
)

# Reuse the ablation driver's hardened compile-with-fallback and
# prediction-preserving evaluator so behaviour is bit-for-bit the same.
from train_ablation import (
    maybe_compile_safe,
    evaluate_with_preds,
    reset_compile_status,
)


# --------------------------------------------------------------------------- #
# OOM policy
# --------------------------------------------------------------------------- #

class BatchSizeChanged(RuntimeError):
    """Raised when OOM would silently alter the batch size mid-sweep."""


def strict_or_backoff(fn, cfg: TrainConfig, strict: bool, min_batch: int = 32):
    """Run fn(cfg), controlling what happens on CUDA OOM.

    strict=True  (default for baselines)
        Do NOT silently halve the batch size. Abort with a clear message.

        Rationale: train.with_oom_backoff halves batch_size AND lr, then
        retries. Combined with --resume that means folds completed before the
        OOM stay at the original batch size while the rest run at half, inside
        a single result file. Worse, under concurrent execution whether a run
        OOMs depends on what else happened to be on the GPU at that moment, so
        the same command can produce different numbers on different days.

        A baseline table where one row was trained at a different batch size
        than the others is not defensible, and the only evidence would be a
        warning line in a log nobody reads. Failing loudly is correct.

    strict=False
        Fall back to train.with_oom_backoff (the original behaviour). Use only
        for exploratory runs whose numbers will not enter the paper.
    """
    if not strict:
        return with_oom_backoff(fn, cfg, min_batch=min_batch)
    try:
        return fn(cfg)
    except Exception as _exc:
        if not is_oom(_exc):
            raise
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        raise BatchSizeChanged(
            f"CUDA OOM at batch_size={cfg.batch_size}.\n"
            f"  Refusing to auto-halve the batch size: that would make this "
            f"baseline non-comparable with the rest of the table.\n"
            f"  Fix one of these instead, then re-run (--resume is safe):\n"
            f"    1. lower JOBS in run_all_baselines.sh (fewer concurrent runs)\n"
            f"    2. run this baseline alone\n"
            f"    3. if you genuinely must lower the batch size, lower it for "
            f"EVERY baseline AND re-run the proposed model at the same size\n"
            f"  Override (exploratory runs only): --allow_oom_backoff"
        ) from None


# --------------------------------------------------------------------------- #
# Fold trainer -- identical to train_one_fold_ablation except for the model
# --------------------------------------------------------------------------- #

def train_one_fold_baseline(fold_data: GPUFoldData, num_classes: int,
                            device: str, cfg: TrainConfig,
                            class_weights, fold_seed: int,
                            baseline_name: str,
                            run_tag: str = None) -> dict:
    """Train one fold with the specified baseline model."""
    set_seed(fold_seed)

    if run_tag is None:
        run_tag = baseline_name

    # KEY CHANGE: build baseline model instead of the full fusion model
    model = build_baseline_model(baseline_name, num_classes=num_classes).to(device)

    use_amp = cfg.use_amp and (device == "cuda")
    amp_dtype = cfg.amp_dtype

    model_compiled = maybe_compile_safe(
        model, cfg.use_compile, device, run_tag, use_amp, amp_dtype)

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr,
                                  weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=5)

    criterion = FocalLoss(gamma=2.0, weight=class_weights,
                          label_smoothing=0.1).to(device)

    need_scaler = use_amp and (amp_dtype == torch.float16)
    scaler = make_grad_scaler(enabled=need_scaler)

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
            optimizer.zero_grad(set_to_none=True)
            eeg_aug, ecg_aug = gpu_augment(eeg, ecg, generator=gen)

            apply_mixup = cfg.use_mixup and (
                torch.rand((), device=device, generator=gen).item() < 0.5)
            if apply_mixup:
                eeg_aug, ecg_aug, y_a, y_b, lam = mixup_gpu(
                    eeg_aug, ecg_aug, y, generator=gen)

            if use_amp:
                with _autocast(device_type="cuda", dtype=amp_dtype):
                    logits = model_compiled(eeg_aug, ecg_aug)
                    loss = (mixup_criterion(criterion, logits, y_a, y_b, lam)
                            if apply_mixup else criterion(logits, y))
            else:
                logits = model_compiled(eeg_aug, ecg_aug)
                loss = (mixup_criterion(criterion, logits, y_a, y_b, lam)
                        if apply_mixup else criterion(logits, y))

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
                  f"| val_loss {val_loss:.4f} | val_acc {val_acc:.4f} "
                  f"| val_f1 {val_f1:.4f}{' *' if epochs_no_improve == 0 else ''}")

        if epochs_no_improve >= cfg.patience:
            print(f"  early stop at epoch {epoch+1} "
                  f"(no val_acc gain for {cfg.patience} epochs)")
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    val_acc, val_f1, y_true, y_pred = evaluate_with_preds(model, fold_data, cfg, device)
    return {"accuracy": val_acc, "f1": val_f1,
            "best_val_acc_during_training": best_val_acc,
            "best_val_f1_during_training": best_val_f1,
            "y_true": y_true, "y_pred": y_pred}


# --------------------------------------------------------------------------- #
# Protocol runners -- fold construction identical to train_ablation.py
# --------------------------------------------------------------------------- #

def run_10fold_baseline(X_eeg, X_ecg, y, num_classes, device, cfg,
                        checkpoint_path, resume, seed, baseline_name,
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
        print(f"\n=== [{baseline_name}] 10-fold CV: fold {fold+1}/{n_splits} "
              f"(train {len(train_idx)}, val {len(val_idx)}) ===")

        fold_data = GPUFoldData(X_eeg, X_ecg, y, train_idx, val_idx, device)
        cw = compute_class_weights(y[train_idx], num_classes) if use_class_weights else None
        t0 = time.time()
        r = train_one_fold_baseline(fold_data, num_classes, device, cfg,
                                    class_weights=cw,
                                    fold_seed=seed + fold,
                                    baseline_name=baseline_name,
                                    run_tag=run_tag)
        dt = time.time() - t0
        fold_data.free()

        print(f"  fold {fold+1} final -> acc {r['accuracy']:.4f}, "
              f"f1 {r['f1']:.4f}  ({dt:.1f}s)")
        fold_results.append({"fold": fold + 1, "accuracy": r["accuracy"],
                             "f1": r["f1"], "time_sec": dt,
                             "y_true": r["y_true"], "y_pred": r["y_pred"],
                             "batch_size": int(cfg.batch_size)})
        _atomic_json_write(checkpoint_path, {"per_fold": fold_results})

    return fold_results


def run_loso_baseline(X_eeg, X_ecg, y, subject_ids, num_classes, device, cfg,
                      checkpoint_path, resume, seed, baseline_name,
                      use_class_weights: bool, run_tag: str = None) -> list:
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

        print(f"\n=== [{baseline_name}] LOSO: subject {int(test_subj)} "
              f"({i+1}/{len(unique_subjects)}) "
              f"(train {len(train_idx)}, test {len(test_idx)}) ===")

        fold_data = GPUFoldData(X_eeg, X_ecg, y, train_idx, test_idx, device)
        cw = compute_class_weights(y[train_idx], num_classes) if use_class_weights else None
        t0 = time.time()
        r = train_one_fold_baseline(fold_data, num_classes, device, cfg,
                                    class_weights=cw,
                                    fold_seed=seed + i,
                                    baseline_name=baseline_name,
                                    run_tag=run_tag)
        dt = time.time() - t0
        fold_data.free()

        print(f"  subject {int(test_subj)} final -> acc {r['accuracy']:.4f}, "
              f"f1 {r['f1']:.4f}  ({dt:.1f}s)")
        fold_results.append({"subject": int(test_subj),
                             "accuracy": r["accuracy"], "f1": r["f1"],
                             "time_sec": dt,
                             "y_true": r["y_true"], "y_pred": r["y_pred"],
                             "batch_size": int(cfg.batch_size)})
        _atomic_json_write(checkpoint_path, {"per_fold": fold_results})

    return fold_results


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", required=True,
                        choices=sorted(BASELINE_REGISTRY.keys()),
                        help="Which published baseline to run.")
    parser.add_argument("--task", choices=["binary", "ternary"], required=True)
    parser.add_argument("--protocol", choices=["10fold", "loso"], required=True)
    parser.add_argument("--data_dir", default="data")
    parser.add_argument("--batch_size", type=int, default=128,
                        help="MUST match the proposed model / ablation setting.")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--no_mixup", action="store_true")
    parser.add_argument("--no_class_weights", action="store_true")
    parser.add_argument("--no_compile", action="store_true")
    parser.add_argument("--no_amp", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--results_dir", default="results")
    parser.add_argument("--allow_oom_backoff", action="store_true",
                        help="Permit silent batch-size halving on CUDA OOM. "
                             "OFF by default: a silently rescaled batch size "
                             "makes the baseline table non-comparable. Use only "
                             "for exploratory runs.")
    args = parser.parse_args()

    configure_backend()
    set_seed(args.seed)
    reset_compile_status()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        p = torch.cuda.get_device_properties(0)
        print(f"Device: cuda ({p.name}, {p.total_memory / 1e9:.1f}GB, "
              f"SM {p.major}.{p.minor})")
    else:
        print("Device: cpu")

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

    print(f"Baseline: {args.baseline}  ({baseline_modality(args.baseline)})  "
          f"|  Seed: {args.seed}")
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
    n_params = sum(p.numel() for p in
                   build_baseline_model(args.baseline, num_classes).parameters())
    print(f"Config: batch={cfg.batch_size}, lr={cfg.lr:.2e}, "
          f"epochs={cfg.epochs}, patience={cfg.patience}, "
          f"mixup={cfg.use_mixup}, class_weights={use_class_weights}, "
          f"amp={cfg.use_amp}, compile={cfg.use_compile}")
    print(f"Params: {n_params:,}")

    os.makedirs(args.results_dir, exist_ok=True)
    tag = f"bl_{args.baseline}_seed{args.seed}"
    checkpoint_path = os.path.join(
        args.results_dir, f"{tag}_{args.task}_{args.protocol}_checkpoint.json")
    run_tag = f"{tag}_{args.task}_{args.protocol}"

    if args.protocol == "10fold":
        run = lambda c: run_10fold_baseline(
            X_eeg, X_ecg, y, num_classes, device, c,
            checkpoint_path, args.resume, args.seed,
            args.baseline, use_class_weights, run_tag=run_tag)
    else:
        run = lambda c: run_loso_baseline(
            X_eeg, X_ecg, y, subject_ids, num_classes, device, c,
            checkpoint_path, args.resume, args.seed,
            args.baseline, use_class_weights, run_tag=run_tag)

    requested_bs = cfg.batch_size
    results = strict_or_backoff(run, cfg, strict=not args.allow_oom_backoff,
                                min_batch=32)

    # Guard: a single result file must not mix batch sizes across folds.
    seen_bs = sorted({r.get("batch_size") for r in results
                      if r.get("batch_size") is not None})
    if len(seen_bs) > 1:
        print(f"\n[FATAL] this run mixes batch sizes across folds: {seen_bs}")
        print( "        the result file is not usable for the paper table.")
        print(f"        delete results/bl_{args.baseline}_seed{args.seed}_"
              f"{args.task}_{args.protocol}*.json and re-run.")
        sys.exit(2)
    if seen_bs and seen_bs[0] != requested_bs:
        print(f"\n[warn] folds ran at batch_size={seen_bs[0]}, "
              f"requested {requested_bs}")

    accs = [r["accuracy"] for r in results]
    f1s = [r["f1"] for r in results]
    print(f"\n=== FINAL: {args.baseline} / seed{args.seed} / "
          f"{args.task} / {args.protocol} ===")
    print(f"Mean accuracy: {np.mean(accs) * 100:.2f}%  (SD {np.std(accs) * 100:.2f})")
    print(f"Mean F1     : {np.mean(f1s) * 100:.2f}%  (SD {np.std(f1s) * 100:.2f})")

    out_path = os.path.join(args.results_dir, f"{tag}_{args.task}_{args.protocol}.json")
    _atomic_json_write(out_path, {
        "baseline": args.baseline,
        "modality": baseline_modality(args.baseline),
        "is_fusion": is_fusion_baseline(args.baseline),
        "n_params": int(n_params),
        "batch_size": int(seen_bs[0]) if seen_bs else int(requested_bs),
        "oom_backoff_allowed": bool(args.allow_oom_backoff),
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
