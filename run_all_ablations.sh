#!/usr/bin/env bash
#
# Complete ablation study runner with GPU utilization logging.
#
# Phase 1: Baseline (full model) at seed=123 to match ablation seeds
#          The user's existing baseline files (binary_10fold.json etc.) are
#          treated as seed=42 results and NOT overwritten. Phase 1 produces
#          full_seed123_{task}_{protocol}.json files so paired stat tests
#          in aggregate_ablations.py have matched-seed baseline data.
#
# Phase 2: 5 model ablations + 1 training-only ablation, each with 2 seeds
#          (42, 123), each across 4 experiments = 48 runs.
#
# torch.compile: enabled by default with per-run eager fallback. If compile
#                fails on a given ablation, that run silently uses eager
#                execution and prints a [compile] FAILED notice. Set
#                NO_COMPILE=1 to disable compile entirely.
#
# GPU utilization: sampled every 30s via nvidia-smi into logs/gpu_util.log.
#                  Header written once. Killed cleanly on runner exit.
#
# Stops on first failure so a broken run cannot taint subsequent numbers.
# Every train_ablation.py call uses --resume so re-invoking picks up where
# the previous crash occurred (per-fold granularity via namespaced checkpoint
# files).
#
# Usage:                 bash run_all_ablations.sh
# Override defaults:     BATCH=96 EPOCHS=30 bash run_all_ablations.sh
# Disable compile:       NO_COMPILE=1 bash run_all_ablations.sh
# Change poll interval:  GPU_LOG_INTERVAL=60 bash run_all_ablations.sh
#
# ETA on RTX A4000 (BF16, batch=128):
#   With compile enabled:  ~7-8 days
#   Without compile:       ~8-9 days

set -euo pipefail

BATCH="${BATCH:-128}"
EPOCHS="${EPOCHS:-40}"
PATIENCE="${PATIENCE:-10}"
SEEDS=(42 123)
GPU_LOG_INTERVAL="${GPU_LOG_INTERVAL:-30}"

# Phase 1: baseline seed=123 to match ablation seeds
BASELINE_ABLATION="full"
BASELINE_SEED=123

# Phase 2: ablation configurations
ABLATIONS=(
    eeg_only
    ecg_only
    concat_no_attn
    no_cross_attn
    tcn_to_bigru
    no_mixup_no_weights
)

# Experiments to run per ablation per seed
EXPERIMENTS=(
    "binary 10fold"
    "binary loso"
    "ternary 10fold"
    "ternary loso"
)

PHASE1_RUNS=${#EXPERIMENTS[@]}
PHASE2_RUNS=$(( ${#ABLATIONS[@]} * ${#EXPERIMENTS[@]} * ${#SEEDS[@]} ))
TOTAL_RUNS=$(( PHASE1_RUNS + PHASE2_RUNS ))
CURRENT_RUN=0

# --------------------------------------------------------------------------- #
# GPU utilization logger (background process)
# --------------------------------------------------------------------------- #
mkdir -p logs
GPU_LOG="logs/gpu_util.log"
GPU_LOG_PID=""

start_gpu_logger() {
    if ! command -v nvidia-smi >/dev/null 2>&1; then
        echo "  [gpu-log] nvidia-smi not found; skipping GPU logger"
        return
    fi
    # Write header only if file doesn't exist or is empty
    if [ ! -s "$GPU_LOG" ]; then
        echo "timestamp,gpu_util_pct,mem_used_MiB,mem_total_MiB,temp_C,power_W" > "$GPU_LOG"
    fi
    # Background loop: sample every GPU_LOG_INTERVAL seconds
    (
        while true; do
            TS=$(date -u +"%Y-%m-%dT%H:%M:%SZ")
            LINE=$(nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw --format=csv,noheader,nounits 2>/dev/null | head -1)
            if [ -n "$LINE" ]; then
                echo "$TS,$LINE" >> "$GPU_LOG"
            fi
            sleep "$GPU_LOG_INTERVAL"
        done
    ) &
    GPU_LOG_PID=$!
    echo "  [gpu-log] logging to $GPU_LOG every ${GPU_LOG_INTERVAL}s (pid $GPU_LOG_PID)"
}

stop_gpu_logger() {
    if [ -n "$GPU_LOG_PID" ] && kill -0 "$GPU_LOG_PID" 2>/dev/null; then
        kill "$GPU_LOG_PID" 2>/dev/null || true
        wait "$GPU_LOG_PID" 2>/dev/null || true
        echo "  [gpu-log] stopped (log: $GPU_LOG)"
    fi
}

# Ensure logger is killed even on ctrl-C or error
trap stop_gpu_logger EXIT

echo "============================================================"
echo "  Ablation study — sequential runner"
echo "============================================================"
echo "  Phase 1: baseline seed=$BASELINE_SEED  ($PHASE1_RUNS runs)"
echo "  Phase 2: $((${#ABLATIONS[@]})) ablations × ${#EXPERIMENTS[@]} experiments × ${#SEEDS[@]} seeds  ($PHASE2_RUNS runs)"
echo "  Total runs : $TOTAL_RUNS"
echo "  BATCH=$BATCH  EPOCHS=$EPOCHS  PATIENCE=$PATIENCE"
echo "  torch.compile: ${NO_COMPILE:+DISABLED}${NO_COMPILE:-enabled with eager fallback}"
echo "============================================================"

start_gpu_logger

mkdir -p results
START_TIME=$(date +%s)

# ---------- Phase 1: baseline seed=123 ----------
echo ""
echo "============================================================"
echo "  PHASE 1: baseline (full model) seed=$BASELINE_SEED"
echo "============================================================"

for EXP in "${EXPERIMENTS[@]}"; do
    read -r TASK PROTOCOL <<< "$EXP"
    CURRENT_RUN=$((CURRENT_RUN + 1))

    RESULT_FILE="results/${BASELINE_ABLATION}_seed${BASELINE_SEED}_${TASK}_${PROTOCOL}.json"
    if [ -f "$RESULT_FILE" ]; then
        echo ""
        echo "[$CURRENT_RUN/$TOTAL_RUNS] SKIP (already done): baseline seed$BASELINE_SEED / $TASK / $PROTOCOL"
        continue
    fi

    ELAPSED=$(( $(date +%s) - START_TIME ))
    if [ $CURRENT_RUN -gt 1 ]; then
        AVG=$(( ELAPSED / (CURRENT_RUN - 1) ))
        REMAINING=$(( AVG * (TOTAL_RUNS - CURRENT_RUN + 1) ))
        ETA_HOURS=$(( REMAINING / 3600 ))
        echo ""
        echo "[$CURRENT_RUN/$TOTAL_RUNS] baseline seed$BASELINE_SEED / $TASK / $PROTOCOL  (elapsed ${ELAPSED}s, ETA ${ETA_HOURS}h)"
    else
        echo ""
        echo "[$CURRENT_RUN/$TOTAL_RUNS] baseline seed$BASELINE_SEED / $TASK / $PROTOCOL"
    fi
    echo "---"

    python -u train_ablation.py \
        --ablation "$BASELINE_ABLATION" \
        --task "$TASK" \
        --protocol "$PROTOCOL" \
        --batch_size "$BATCH" \
        --epochs "$EPOCHS" \
        --patience "$PATIENCE" \
        --seed "$BASELINE_SEED" \
        --resume \
        ${NO_COMPILE:+--no_compile}
done

# ---------- Phase 2: ablations ----------
echo ""
echo "============================================================"
echo "  PHASE 2: ablation experiments"
echo "============================================================"

for ABLATION in "${ABLATIONS[@]}"; do
    for SEED in "${SEEDS[@]}"; do
        for EXP in "${EXPERIMENTS[@]}"; do
            read -r TASK PROTOCOL <<< "$EXP"
            CURRENT_RUN=$((CURRENT_RUN + 1))

            RESULT_FILE="results/${ABLATION}_seed${SEED}_${TASK}_${PROTOCOL}.json"
            if [ -f "$RESULT_FILE" ]; then
                echo ""
                echo "[$CURRENT_RUN/$TOTAL_RUNS] SKIP (already done): ${ABLATION} / seed${SEED} / ${TASK} / ${PROTOCOL}"
                continue
            fi

            ELAPSED=$(( $(date +%s) - START_TIME ))
            if [ $CURRENT_RUN -gt 1 ]; then
                AVG=$(( ELAPSED / (CURRENT_RUN - 1) ))
                REMAINING=$(( AVG * (TOTAL_RUNS - CURRENT_RUN + 1) ))
                ETA_HOURS=$(( REMAINING / 3600 ))
                echo ""
                echo "[$CURRENT_RUN/$TOTAL_RUNS] ${ABLATION} / seed${SEED} / ${TASK} / ${PROTOCOL}  (elapsed ${ELAPSED}s, ETA ${ETA_HOURS}h)"
            else
                echo ""
                echo "[$CURRENT_RUN/$TOTAL_RUNS] ${ABLATION} / seed${SEED} / ${TASK} / ${PROTOCOL}"
            fi
            echo "---"

            python -u train_ablation.py \
                --ablation "$ABLATION" \
                --task "$TASK" \
                --protocol "$PROTOCOL" \
                --batch_size "$BATCH" \
                --epochs "$EPOCHS" \
                --patience "$PATIENCE" \
                --seed "$SEED" \
                --resume \
                ${NO_COMPILE:+--no_compile}
        done
    done
done

TOTAL_TIME=$(( $(date +%s) - START_TIME ))
TOTAL_HOURS=$(( TOTAL_TIME / 3600 ))

echo ""
echo "============================================================"
echo "  ALL RUNS COMPLETE"
echo "  Total time: ${TOTAL_HOURS}h"
echo "  Next steps:"
echo "    python aggregate_ablations.py       # produces ablation table"
echo "    python per_class_analysis.py        # produces confusion matrices"
echo "============================================================"
