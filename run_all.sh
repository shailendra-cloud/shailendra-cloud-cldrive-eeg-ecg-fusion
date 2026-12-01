#!/usr/bin/env bash
#
# Run every experiment sequentially. Stops on the first failure so a broken
# fold does not silently taint the next run's numbers. Passes --resume so a
# manual re-invocation continues from wherever the previous crash was.
#
# Usage:   bash run_all.sh
# Options: BATCH=128 EPOCHS=60 bash run_all.sh
#

set -euo pipefail

BATCH="${BATCH:-256}"
EPOCHS="${EPOCHS:-60}"
PATIENCE="${PATIENCE:-15}"

echo "============================================"
echo "  CL-Drive Enhanced — sequential run"
echo "  BATCH=$BATCH  EPOCHS=$EPOCHS  PATIENCE=$PATIENCE"
echo "============================================"

echo ""
echo "[1/6] Installing dependencies..."
pip install -r requirements.txt

echo ""
echo "[2/6] Smoke test..."
python test_model.py --no_compile --no_headroom

mkdir -p results

echo ""
echo "[3/6] Binary 10-fold CV"
python train.py --task binary --protocol 10fold \
    --batch_size "$BATCH" --epochs "$EPOCHS" --patience "$PATIENCE" --resume --no_compile

echo ""
echo "[4/6] Binary LOSO"
python train.py --task binary --protocol loso \
    --batch_size "$BATCH" --epochs "$EPOCHS" --patience "$PATIENCE" --resume --no_compile

echo ""
echo "[5/6] Ternary 10-fold CV"
python train.py --task ternary --protocol 10fold \
    --batch_size "$BATCH" --epochs "$EPOCHS" --patience "$PATIENCE" --resume --no_compile

echo ""
echo "[6/6] Ternary LOSO"
python train.py --task ternary --protocol loso \
    --batch_size "$BATCH" --epochs "$EPOCHS" --patience "$PATIENCE" --resume --no_compile

echo ""
echo "============================================"
echo "  ALL EXPERIMENTS COMPLETE"
echo "  Results in results/"
echo "============================================"
