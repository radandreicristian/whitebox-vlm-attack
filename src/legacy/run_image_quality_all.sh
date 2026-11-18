#!/bin/bash
# PSNR + SSIM for core full-image PGD (BLIP-2 + LLaVA). CPU/GPU-light.
set -euo pipefail

cd /mnt/QNAP/viceco/scripts/adversarial_attacks
OUT=/mnt/QNAP/viceco/scripts/adversarial_attacks/results/image_quality
mkdir -p "$OUT" logs

INDUCE_BLIP_DIRS=$(find results/induce_pt_full -type d -name images | tr '\n' ' ')
SUPPRESS_BLIP_DIRS=$(find results/suppress_pt_full -type d -name images | tr '\n' ' ')

echo "=== BLIP-2 induce ==="
python3 analyze_image_quality.py \
  --backend blip2 \
  --records-csv results/induce_pt_full/merged_full_pt/records.csv \
  --image-dirs $INDUCE_BLIP_DIRS \
  --model-id Salesforce/blip2-opt-2.7b \
  --output-dir "$OUT/blip2_induce" \
  --max-samples 0 \
  2>&1 | tee logs/image_quality_blip2_induce.log

echo "=== BLIP-2 suppress ==="
python3 analyze_image_quality.py \
  --backend blip2 \
  --records-csv results/suppress_pt_full/merged_full_pt/records.csv \
  --image-dirs $SUPPRESS_BLIP_DIRS \
  --model-id Salesforce/blip2-opt-2.7b \
  --output-dir "$OUT/blip2_suppress" \
  --max-samples 0 \
  2>&1 | tee logs/image_quality_blip2_suppress.log

echo "=== LLaVA induce ==="
python3 analyze_image_quality.py \
  --backend llava \
  --records-csv results/llava_core/induce/merged_pgd/records.csv \
  --image-dirs \
    results/llava_core/induce/induce_pgd_shard0of4/images \
    results/llava_core/induce/induce_pgd_shard1of4/images \
    results/llava_core/induce/induce_pgd_shard2of4/images \
    results/llava_core/induce/induce_pgd_shard3of4/images \
  --output-dir "$OUT/llava_induce" \
  --max-samples 0 \
  2>&1 | tee logs/image_quality_llava_induce.log

echo "=== LLaVA suppress ==="
python3 analyze_image_quality.py \
  --backend llava \
  --records-csv results/llava_core/suppress/merged_pgd/records.csv \
  --image-dirs \
    results/llava_core/suppress/suppress_pgd_shard0of4/images \
    results/llava_core/suppress/suppress_pgd_shard1of4/images \
    results/llava_core/suppress/suppress_pgd_shard2of4/images \
    results/llava_core/suppress/suppress_pgd_shard3of4/images \
  --output-dir "$OUT/llava_suppress" \
  --max-samples 0 \
  2>&1 | tee logs/image_quality_llava_suppress.log

python3 combine_image_quality_summaries.py --root "$OUT"
echo "Done. See $OUT/all_models_summary.json"
