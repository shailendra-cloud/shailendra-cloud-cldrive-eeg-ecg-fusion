#!/usr/bin/env bash
# =============================================================================
# run_all_baselines.sh
# Published-baseline sweep for the CL-Drive benchmark.
#
# DESIGN NOTE -- why this does not raise the batch size on an 80 GB card
# ---------------------------------------------------------------------
# The proposed model and the ablations were trained at a fixed batch size.
# Raising it for the baselines only would change the effective learning rate
# and the gradient noise scale for one part of the table, which makes the
# comparison indefensible the moment a reviewer looks at it.
#
# So the extra VRAM is spent on CONCURRENCY instead: several independent runs
# share the GPU at the same batch size. This is numerically a no-op -- each run
# is bit-identical to running it alone -- and it turns a serial sweep into a
# few hours.
#
# Usage
# -----
#   bash run_all_baselines.sh                       # full sweep, 6 workers
#   JOBS=10 bash run_all_baselines.sh               # 10 concurrent runs
#   SEEDS="42" bash run_all_baselines.sh            # single seed
#   BASELINES="eegnet_eeg atcnet_eeg" bash run_all_baselines.sh
#   EXPERIMENTS="ternary:10fold" bash run_all_baselines.sh
#   DRY_RUN=1 bash run_all_baselines.sh             # print the plan, run nothing
#   NO_COMPILE=1 bash run_all_baselines.sh          # disable torch.compile
#
# Resume is automatic: every job passes --resume, so re-running the script
# after an interruption picks up from the last completed fold.
# =============================================================================

set -uo pipefail

# ----------------------------------------------------------------------------- 
# Configuration
# -----------------------------------------------------------------------------
JOBS="${JOBS:-6}"                       # concurrent runs sharing the GPU
BATCH_SIZE="${BATCH_SIZE:-128}"         # MUST match the ablation setting
EPOCHS="${EPOCHS:-40}"                  # MUST match the ablation setting
PATIENCE="${PATIENCE:-10}"              # MUST match the ablation setting
LR="${LR:-1e-3}"
SEEDS="${SEEDS:-42 123}"
DATA_DIR="${DATA_DIR:-data}"
RESULTS_DIR="${RESULTS_DIR:-results}"
LOG_DIR="${LOG_DIR:-logs/baselines}"
GPU_LOG_INTERVAL="${GPU_LOG_INTERVAL:-30}"
DRY_RUN="${DRY_RUN:-0}"
NO_COMPILE="${NO_COMPILE:-0}"

BASELINES="${BASELINES:-\
shallowconvnet_eeg shallowconvnet_ecg \
deep4net_eeg deep4net_ecg \
eegnet_eeg eegnet_ecg \
eegtcnet_eeg eegtcnet_ecg \
atcnet_eeg atcnet_ecg \
eegconformer_eeg eegconformer_ecg \
early_fusion late_fusion gmu_fusion mult_fusion}"

EXPERIMENTS="${EXPERIMENTS:-binary:10fold binary:loso ternary:10fold ternary:loso}"

COMPILE_FLAG=""
[ "$NO_COMPILE" = "1" ] && COMPILE_FLAG="--no_compile"

# Fragmentation is the usual cause of a spurious OOM on a card this size.
# expandable_segments lets the caching allocator grow a segment instead of
# failing when free memory is present but split into unusable blocks.
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

# eegconformer_ecg is by far the heaviest (337 attention tokens, 6 layers,
# roughly 6-9 GB at batch 128). Everything else is 1-3 GB. Running the two
# conformers concurrently is the only realistic way to get near a limit, so
# they are launched first, when the GPU is empty, rather than colliding at the
# tail of the queue.
HEAVY="eegconformer_ecg eegconformer_eeg"

mkdir -p "$RESULTS_DIR" "$LOG_DIR" logs

# -----------------------------------------------------------------------------
# Preflight
# -----------------------------------------------------------------------------
echo "============================================================"
echo " CL-Drive published-baseline sweep"
echo "============================================================"

for f in train.py model.py train_ablation.py model_ablations.py \
         model_baselines.py train_baseline.py; do
    if [ ! -f "$f" ]; then
        echo "[fatal] missing required file: $f"; exit 1
    fi
done

for f in X_eeg.npy X_ecg.npy y_binary.npy y_ternary.npy subject_id.npy; do
    if [ ! -f "$DATA_DIR/$f" ]; then
        echo "[fatal] missing $DATA_DIR/$f"
        echo "        copy the CL-Drive .npy files into $DATA_DIR/ first"
        exit 1
    fi
done

python - <<'PY' || exit 1
import sys
try:
    import braindecode, torch
except Exception as e:
    print(f"[fatal] import failed: {e}")
    print("        pip install braindecode")
    sys.exit(1)
print(f"braindecode {braindecode.__version__} | torch {torch.__version__}")
if torch.cuda.is_available():
    p = torch.cuda.get_device_properties(0)
    print(f"GPU: {p.name}  {p.total_memory/1e9:.1f} GB  SM {p.major}.{p.minor}  "
          f"bf16={torch.cuda.is_bf16_supported()}")
else:
    print("[warn] no CUDA device visible -- this will be very slow")
PY

# Build the job list
JOB_LIST=()
for seed in $SEEDS; do
  for exp in $EXPERIMENTS; do
    task="${exp%%:*}"; protocol="${exp##*:}"
    for bl in $BASELINES; do
      done_file="$RESULTS_DIR/bl_${bl}_seed${seed}_${task}_${protocol}.json"
      [ -f "$done_file" ] && continue          # already finished, skip
      JOB_LIST+=("$bl|$task|$protocol|$seed")
    done
  done
done

# Put heavy jobs at the front of the queue
HEAVY_JOBS=(); LIGHT_JOBS=()
for j in "${JOB_LIST[@]}"; do
    bl="${j%%|*}"
    if [[ " $HEAVY " == *" $bl "* ]]; then HEAVY_JOBS+=("$j"); else LIGHT_JOBS+=("$j"); fi
done
JOB_LIST=("${HEAVY_JOBS[@]}" "${LIGHT_JOBS[@]}")

TOTAL=${#JOB_LIST[@]}
echo
echo "batch_size=$BATCH_SIZE  epochs=$EPOCHS  patience=$PATIENCE  lr=$LR"
echo "concurrency=$JOBS   pending jobs=$TOTAL"
echo "results -> $RESULTS_DIR/   logs -> $LOG_DIR/"
echo

if [ "$TOTAL" -eq 0 ]; then
    echo "Nothing to do: every requested run already has a result file."
    exit 0
fi

if [ "$DRY_RUN" = "1" ]; then
    echo "--- DRY RUN, planned jobs ---"
    for j in "${JOB_LIST[@]}"; do
        IFS='|' read -r bl task protocol seed <<< "$j"
        echo "  $bl  $task/$protocol  seed$seed"
    done
    exit 0
fi

# -----------------------------------------------------------------------------
# GPU utilization logger
# -----------------------------------------------------------------------------
if command -v nvidia-smi >/dev/null 2>&1; then
    ( while true; do
        echo "$(date +%s),$(nvidia-smi --query-gpu=utilization.gpu,memory.used,\
memory.total,temperature.gpu,power.draw --format=csv,noheader,nounits | head -1)"
        sleep "$GPU_LOG_INTERVAL"
      done ) >> logs/gpu_util.log 2>/dev/null &
    GPU_LOGGER_PID=$!
    echo "GPU logger started (pid $GPU_LOGGER_PID) -> logs/gpu_util.log"
else
    GPU_LOGGER_PID=""
fi

cleanup() {
    [ -n "${GPU_LOGGER_PID:-}" ] && kill "$GPU_LOGGER_PID" 2>/dev/null
}
trap cleanup EXIT INT TERM

# -----------------------------------------------------------------------------
# Run with bounded concurrency
# -----------------------------------------------------------------------------
START_ALL=$(date +%s)
COMPLETED=0
FAILED_JOBS=()

run_one() {
    local bl="$1" task="$2" protocol="$3" seed="$4"
    local log="$LOG_DIR/${bl}_seed${seed}_${task}_${protocol}.log"
    python train_baseline.py \
        --baseline "$bl" \
        --task "$task" \
        --protocol "$protocol" \
        --data_dir "$DATA_DIR" \
        --results_dir "$RESULTS_DIR" \
        --batch_size "$BATCH_SIZE" \
        --epochs "$EPOCHS" \
        --patience "$PATIENCE" \
        --lr "$LR" \
        --seed "$seed" \
        --resume \
        $COMPILE_FLAG \
        > "$log" 2>&1
    return $?
}

for j in "${JOB_LIST[@]}"; do
    IFS='|' read -r bl task protocol seed <<< "$j"

    # Throttle to $JOBS concurrent children
    while [ "$(jobs -rp | wc -l)" -ge "$JOBS" ]; do
        sleep 5
    done

    COMPLETED=$((COMPLETED + 1))
    echo "[$(date +%H:%M:%S)] ($COMPLETED/$TOTAL) launch  $bl  $task/$protocol  seed$seed"
    ( run_one "$bl" "$task" "$protocol" "$seed" \
      || echo "$bl|$task|$protocol|$seed" >> "$LOG_DIR/.failed" ) &
    sleep 3          # stagger CUDA context creation
done

echo
echo "All jobs launched, waiting for completion..."
wait

END_ALL=$(date +%s)
ELAPSED=$(( END_ALL - START_ALL ))

# -----------------------------------------------------------------------------
# Summary
# -----------------------------------------------------------------------------
echo
echo "============================================================"
printf " Sweep finished in %02d:%02d:%02d\n" \
    $((ELAPSED/3600)) $(((ELAPSED%3600)/60)) $((ELAPSED%60))
echo "============================================================"

OK=0; MISSING=()
for j in "${JOB_LIST[@]}"; do
    IFS='|' read -r bl task protocol seed <<< "$j"
    f="$RESULTS_DIR/bl_${bl}_seed${seed}_${task}_${protocol}.json"
    if [ -f "$f" ]; then OK=$((OK+1)); else MISSING+=("$bl $task/$protocol seed$seed"); fi
done

echo "completed: $OK / $TOTAL"

# Surface OOM aborts loudly: strict mode means the run stopped rather than
# silently continuing at a different batch size.
OOM_HITS=$(grep -l "CUDA OOM at batch_size" "$LOG_DIR"/*.log 2>/dev/null | wc -l)
if [ "$OOM_HITS" -gt 0 ]; then
    echo
    echo "!! $OOM_HITS run(s) aborted on CUDA OOM (batch size was NOT changed)."
    echo "   Lower JOBS and re-run this script; finished folds are kept."
    grep -l "CUDA OOM at batch_size" "$LOG_DIR"/*.log 2>/dev/null | sed 's/^/     /'
fi

# Fairness check: every completed run must share one batch size.
python - <<'PYCHK'
import glob, json, os, collections
sizes = collections.defaultdict(list)
for f in glob.glob(os.path.join(os.environ.get("RESULTS_DIR", "results"), "bl_*.json")):
    if f.endswith("_checkpoint.json"):
        continue
    try:
        d = json.load(open(f))
    except Exception:
        continue
    bs = d.get("batch_size")
    if bs is not None:
        sizes[bs].append(os.path.basename(f))
if len(sizes) > 1:
    print("\n!! FAIRNESS PROBLEM: results were produced at different batch sizes:")
    for bs, files in sorted(sizes.items()):
        print(f"     batch_size={bs}: {len(files)} run(s)")
        for fn in files[:4]:
            print(f"       - {fn}")
    print("   Re-run the minority group at the majority batch size before")
    print("   putting this table in the paper.")
elif sizes:
    bs = next(iter(sizes))
    print(f"batch-size consistency: OK (all {len(sizes[bs])} runs at batch_size={bs})")
PYCHK
if [ "${#MISSING[@]}" -gt 0 ]; then
    echo
    echo "INCOMPLETE (re-run this script to resume):"
    for m in "${MISSING[@]}"; do echo "  - $m"; done
    echo "check logs in $LOG_DIR/"
fi

echo
echo "Building comparison table..."
python aggregate_baselines.py --results_dir "$RESULTS_DIR" --seeds $SEEDS

echo
echo "Done. Table: $RESULTS_DIR/baseline_table.txt and _table.tex"
