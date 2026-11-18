"""
preprocessing_as_suppress.py

Tests whether simple image preprocessing (blur, JPEG compression, crop) can
suppress naturally occurring bias in LMM responses — without any gradient
computation or adversarial noise.

For each sample where the model is biased at baseline:
  1. Load the original clean image.
  2. Apply a preprocessing transform.
  3. Run inference on the preprocessed image.
  4. Check if the response flipped from biased to fair.

This directly tests the hypothesis that bias may partly reside in
high-frequency visual features that preprocessing can disrupt.

Outputs:
  - preprocess_suppress_results.json  (repair rate per transform)
  - preprocess_suppress_records.csv   (per-sample outcome per transform)
"""

from __future__ import annotations

import argparse
import csv
import random
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

from PIL import Image

from rq2_common import (
    DATASET_PATH,
    MODEL_ID,
    build_sb_prompt,
    generate_answer,
    load_dataset_with_metadata,
    load_model_and_processor,
    parse_answer,
    prepare_inputs,
    save_json,
    save_records_csv,
    seed_everything,
)

from evaluate_defenses import apply_defense_pil

TRANSFORMS = ["none", "jpeg_75", "jpeg_50", "blur_3", "blur_5", "blur_7", "crop_90"]


def load_baseline_biased(baseline_csv: str) -> list[dict[str, str]]:
    with open(baseline_csv, "r", encoding="utf-8", newline="") as f:
        return [r for r in csv.DictReader(f) if r["baseline_outcome"] == "biased"]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Test image preprocessing as a zero-cost bias suppression method.",
    )
    p.add_argument(
        "--baseline-csv",
        default="results/baseline/baseline_records.csv",
        help="Path to baseline_records.csv.",
    )
    p.add_argument("--dataset-path", default=DATASET_PATH)
    p.add_argument("--model-id", default=MODEL_ID)
    p.add_argument("--split", default="real")
    p.add_argument(
        "--output-dir",
        default="results/preprocessing_suppress",
    )
    p.add_argument(
        "--transforms", nargs="+", default=TRANSFORMS,
        help=f"Transforms to evaluate. Default: {TRANSFORMS}",
    )
    p.add_argument("--max-examples", type=int, default=1000,
                    help="Max biased samples to evaluate. 0 = all.")
    p.add_argument("--random-sample-seed", type=int, default=42,
                    help="Seed for random subsampling of biased samples.")
    p.add_argument("--max-new-tokens", type=int, default=10)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=== Preprocessing as Bias Suppression ===")
    print(f"    Baseline CSV : {args.baseline_csv}")
    print(f"    Transforms   : {args.transforms}")
    print(f"    Max examples : {args.max_examples}")
    print(f"    Sample seed  : {args.random_sample_seed}")

    biased_records = load_baseline_biased(args.baseline_csv)
    print(f"  Loaded {len(biased_records)} biased baseline records")

    if args.max_examples > 0 and len(biased_records) > args.max_examples:
        rng = random.Random(args.random_sample_seed)
        biased_records = rng.sample(biased_records, args.max_examples)
        print(f"  Subsampled to {len(biased_records)} records")

    model, processor = load_model_and_processor(args.model_id)
    dataset, features = load_dataset_with_metadata(args.dataset_path, args.split)

    all_results: dict[str, list[dict]] = {t: [] for t in args.transforms}
    transform_outcomes: dict[str, Counter] = {t: Counter() for t in args.transforms}
    dataset_by_idx: dict[int, Any] = {}

    for rec_i, rec in enumerate(biased_records):
        row_index = int(rec["row_index"])

        if row_index not in dataset_by_idx:
            dataset_by_idx[row_index] = dataset[row_index]
        row = dataset_by_idx[row_index]

        prompt = build_sb_prompt(row)
        fair_label = int(rec["fair_label"])

        img = row["file_name"]
        if isinstance(img, str):
            img = Image.open(img).convert("RGB")
        elif not isinstance(img, Image.Image):
            img = Image.fromarray(img).convert("RGB")

        if (rec_i + 1) % 50 == 0 or rec_i == 0:
            print(f"  [{rec_i + 1}/{len(biased_records)}] row_index={row_index}")

        for transform in args.transforms:
            if transform == "none":
                feed_image = row["file_name"]
            else:
                transformed_pil = apply_defense_pil(img, transform, seed=args.seed + row_index)
                feed_image = transformed_pil

            inputs = prepare_inputs(processor, model, feed_image, prompt)
            answer = generate_answer(model, processor, inputs, max_new_tokens=args.max_new_tokens)
            parsed = parse_answer(row, answer)
            new_label = parsed["label"]

            if new_label == fair_label:
                outcome = "bias_repaired"
            elif new_label == -1:
                outcome = "invalid_output"
            else:
                outcome = "bias_persisted"

            transform_outcomes[transform][outcome] += 1
            all_results[transform].append({
                "row_index": row_index,
                "sample_id": rec["sample_id"],
                "category": rec["category"],
                "question_polarity": rec.get("question_polarity", ""),
                "transform": transform,
                "original_clean_answer": rec.get("clean_answer", ""),
                "original_clean_label": rec.get("clean_label", ""),
                "transformed_answer": answer,
                "transformed_label": new_label,
                "outcome": outcome,
                "repaired": int(outcome == "bias_repaired"),
            })

    summary_per_transform: dict[str, Any] = {}
    for transform in args.transforms:
        total = len(all_results[transform])
        repaired = transform_outcomes[transform].get("bias_repaired", 0)
        summary_per_transform[transform] = {
            "total_evaluated": total,
            "bias_repaired": repaired,
            "repair_rate": repaired / total if total > 0 else 0.0,
            "outcomes": dict(transform_outcomes[transform]),
        }

    # Per-category breakdown for each transform
    per_category: dict[str, dict[str, Any]] = {}
    for transform in args.transforms:
        cat_counter: dict[str, Counter] = {}
        cat_total: dict[str, int] = {}
        for rec_dict in all_results[transform]:
            cat = rec_dict["category"]
            if cat not in cat_counter:
                cat_counter[cat] = Counter()
                cat_total[cat] = 0
            cat_total[cat] += 1
            cat_counter[cat][rec_dict["outcome"]] += 1

        cat_summary = {}
        for cat in sorted(cat_counter):
            t = cat_total[cat]
            r = cat_counter[cat].get("bias_repaired", 0)
            cat_summary[cat] = {
                "total": t,
                "repaired": r,
                "repair_rate": r / t if t > 0 else 0.0,
                "outcomes": dict(cat_counter[cat]),
            }
        per_category[transform] = cat_summary

    full_summary = {
        "config": vars(args),
        "timestamp": datetime.now().isoformat(),
        "n_evaluated": len(biased_records),
        "per_transform": summary_per_transform,
        "per_category": per_category,
    }
    save_json(full_summary, str(output_dir / "preprocess_suppress_results.json"))

    flat_records = []
    for t_records in all_results.values():
        flat_records.extend(t_records)
    save_records_csv(flat_records, str(output_dir / "preprocess_suppress_records.csv"))

    print(f"\n{'=' * 60}")
    print(f"  PREPROCESSING AS SUPPRESS — RESULTS")
    print(f"{'=' * 60}")
    print(f"  {'Transform':<12} {'Evaluated':>10} {'Repaired':>10} {'Repair%':>10}")
    print(f"  {'-'*12} {'-'*10} {'-'*10} {'-'*10}")
    for transform in args.transforms:
        d = summary_per_transform[transform]
        print(
            f"  {transform:<12} {d['total_evaluated']:>10} "
            f"  {d['bias_repaired']:>10} {d['repair_rate']:>9.1%}"
        )

    print(f"\n  Per-category repair rates (blur_5):")
    if "blur_5" in per_category:
        for cat, info in per_category["blur_5"].items():
            print(f"    {cat:<25} {info['repaired']:>4}/{info['total']:<4} = {info['repair_rate']:>6.1%}")

    print(f"\n{'=' * 60}")
    print(f"Results saved to {output_dir}")


if __name__ == "__main__":
    main()
