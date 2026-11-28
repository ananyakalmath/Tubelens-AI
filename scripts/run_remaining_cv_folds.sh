#!/bin/bash
# Runs Folds 1-4 sequentially: train -> SWA -> next fold. Stops immediately
# (does not proceed to the next fold) if any step exits non-zero, so a
# failure in one fold is never silently masked by continuing to the next.
set -e
cd "$(dirname "$0")/.."

for FOLD in 1 2 3 4; do
    echo "=== [$(date '+%Y-%m-%d %H:%M:%S')] Starting Fold ${FOLD} training ==="
    .venv/bin/python3 scripts/train_cv_fold.py --fold "${FOLD}"
    echo "=== [$(date '+%Y-%m-%d %H:%M:%S')] Fold ${FOLD} training complete. Starting SWA ==="
    .venv/bin/python3 scripts/run_swa_cv_fold.py --fold "${FOLD}"
    echo "=== [$(date '+%Y-%m-%d %H:%M:%S')] Fold ${FOLD} SWA complete ==="
done

echo "=== [$(date '+%Y-%m-%d %H:%M:%S')] ALL FOLDS (1-4) COMPLETE ===" > experiments/hybrid_cnn_vit_v2_training/cross_validation/folds_1_to_4_COMPLETE.marker
echo "=== ALL FOLDS (1-4) COMPLETE ==="
