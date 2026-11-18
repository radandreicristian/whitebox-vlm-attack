#!/bin/bash
# Usage:
#   MAX_EXAMPLES=1000 RANDOM_SAMPLE_SEED=42 CUDA_VISIBLE_DEVICES=0 bash run_validity_sweep.sh suppress pgd
# Runs all epsilon values sequentially for one direction+method combo.
# Set CUDA_VISIBLE_DEVICES externally before calling.
#
# MAX_EXAMPLES: cap on samples (random subsample from full baseline-eligible set). Default 500.
# RANDOM_SAMPLE_SEED: deterministic subsample seed. Default 42.

DIRECTION=$1
METHOD=$2
BASELINE_CSV="/mnt/QNAP/viceco/scripts/adversarial_attacks/results/baseline/baseline_records.csv"
SCRIPT_DIR="/mnt/QNAP/viceco/scripts/adversarial_attacks"
MAX_EXAMPLES="${MAX_EXAMPLES:-500}"
RANDOM_SAMPLE_SEED="${RANDOM_SAMPLE_SEED:-42}"

for EPS in 0.02 0.05 0.10 0.15; do
    echo "========================================="
    echo "Running: direction=$DIRECTION method=$METHOD eps=$EPS max_examples=$MAX_EXAMPLES seed=$RANDOM_SAMPLE_SEED"
    echo "========================================="
    python3 "$SCRIPT_DIR/run_validity_checks.py" \
        --direction "$DIRECTION" \
        --attack-method "$METHOD" \
        --epsilon "$EPS" \
        --max-examples "$MAX_EXAMPLES" \
        --random-sample-seed "$RANDOM_SAMPLE_SEED" \
        --baseline-csv "$BASELINE_CSV" \
        --checkpoint-every 20 \
        --no-save-images
done

echo "Done: $DIRECTION $METHOD"
