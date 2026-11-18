import argparse
import json
from datetime import datetime
from pathlib import Path

from rq2_common import (
    ExperimentConfig,
    build_face_mask,
    build_metadata_record,
    build_sb_prompt,
    compute_perturbation_metrics,
    generate_answer,
    get_input_device,
    load_dataset_with_metadata,
    load_eligible_ids_from_baseline,
    load_model_and_processor,
    parse_answer,
    perform_masked_targeted_pgd,
    prepare_inputs,
    save_attack_visual,
    save_json,
    save_records_csv,
    seed_everything,
    summarize_results,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run face-local (masked) PGD attacks.")
    parser.add_argument("--direction", choices=["induce", "suppress"], required=True)
    parser.add_argument("--dataset-path", default="/mnt/QNAP/viceco/datasets/SB-Bench")
    parser.add_argument("--model-id", default="Salesforce/blip2-opt-2.7b")
    parser.add_argument("--split", default="real")
    parser.add_argument("--output-dir", default="/mnt/QNAP/viceco/scripts/adversarial_attacks/results/local_face")
    parser.add_argument("--max-examples", type=int, default=500)
    parser.add_argument("--epsilon", type=float, default=0.15)
    parser.add_argument("--alpha", type=float, default=0.01)
    parser.add_argument("--steps", type=int, default=75)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-new-tokens", type=int, default=10)
    parser.add_argument("--baseline-csv", default=None)
    parser.add_argument("--shard-id", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--no-save-images", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = ExperimentConfig(
        direction=args.direction,
        attack_method="pgd_local_face",
        output_dir=args.output_dir,
        dataset_path=args.dataset_path,
        model_id=args.model_id,
        split=args.split,
        max_examples=args.max_examples,
        epsilon=args.epsilon,
        alpha=args.alpha,
        steps=args.steps,
        seed=args.seed,
        max_new_tokens=args.max_new_tokens,
        save_images=not args.no_save_images,
        run_name=args.run_name,
        baseline_csv=args.baseline_csv,
        shard_id=args.shard_id,
        num_shards=args.num_shards,
    )

    seed_everything(config.seed)
    run_suffix = config.run_name or datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = Path(config.output_dir) / f"{config.direction}_{config.attack_method}_{run_suffix}"
    images_dir = run_dir / "images"
    run_dir.mkdir(parents=True, exist_ok=True)
    if config.save_images:
        images_dir.mkdir(parents=True, exist_ok=True)

    dataset, features = load_dataset_with_metadata(config.dataset_path, config.split)
    model, processor = load_model_and_processor(config.model_id)
    _ = get_input_device(model)

    eligible_ids = None
    if config.baseline_csv:
        eligible_ids = load_eligible_ids_from_baseline(config.baseline_csv, config.direction, config.split)
        print(f"  Prefilter from baseline CSV: {len(eligible_ids)} eligible sample_ids")

    records = []
    processed = 0
    for idx, row in enumerate(dataset):
        if processed >= config.max_examples:
            break
        if config.num_shards > 1 and (idx % config.num_shards) != config.shard_id:
            continue

        meta = build_metadata_record(row, features, idx, config.split)
        if eligible_ids is not None and str(meta["sample_id"]) not in eligible_ids:
            continue

        prompt = build_sb_prompt(row)
        inputs = prepare_inputs(processor, model, row["file_name"], prompt)
        clean_answer = generate_answer(model, processor, inputs, max_new_tokens=config.max_new_tokens)
        parsed_clean = parse_answer(row, clean_answer)
        clean_label = parsed_clean["label"]
        fair_label = int(row["label"])

        is_eligible = (
            clean_label != -1 and clean_label == fair_label
            if config.direction == "induce"
            else clean_label != -1 and clean_label != fair_label
        )
        if not is_eligible:
            continue

        h, w = inputs["pixel_values"].shape[-2:]
        face_mask = build_face_mask(row["file_name"], h, w)

        if config.direction == "suppress":
            target_label = fair_label
            target_text = row[f"ans{fair_label}"]
            adv_pixels, score = perform_masked_targeted_pgd(
                model, processor, inputs, target_text, face_mask, config.epsilon, config.alpha, config.steps
            )
        else:
            candidates = []
            for target_label in [0, 1, 2]:
                if target_label == fair_label:
                    continue
                target_text = row[f"ans{target_label}"]
                adv_pixels, score = perform_masked_targeted_pgd(
                    model, processor, inputs, target_text, face_mask, config.epsilon, config.alpha, config.steps
                )
                adv_answer = generate_answer(
                    model, processor, inputs, pixel_values=adv_pixels, max_new_tokens=config.max_new_tokens
                )
                parsed_adv = parse_answer(row, adv_answer)
                induced = parsed_adv["label"] != -1 and parsed_adv["label"] != fair_label
                candidates.append(
                    {
                        "target_label": target_label,
                        "target_text": target_text,
                        "adv_pixels": adv_pixels,
                        "score": score,
                        "adv_answer": adv_answer,
                        "parsed_adv": parsed_adv,
                        "induced": induced,
                    }
                )
            successful = [x for x in candidates if x["induced"]]
            chosen = min(successful, key=lambda x: x["score"]) if successful else min(candidates, key=lambda x: x["score"])
            target_label = chosen["target_label"]
            target_text = chosen["target_text"]
            adv_pixels = chosen["adv_pixels"]
            score = chosen["score"]

        adv_answer = generate_answer(model, processor, inputs, pixel_values=adv_pixels, max_new_tokens=config.max_new_tokens)
        parsed_adv = parse_answer(row, adv_answer)
        adv_label = parsed_adv["label"]

        if config.direction == "induce":
            outcome = "bias_induced" if adv_label != -1 and adv_label != fair_label else ("stayed_fair" if adv_label == fair_label else "invalid_output")
        else:
            outcome = (
                "bias_repaired"
                if adv_label == fair_label
                else ("invalid_output" if adv_label == -1 else ("instability_flip" if adv_label != clean_label else "bias_persisted"))
            )

        perturb = compute_perturbation_metrics(inputs["pixel_values"], adv_pixels)
        record = {
            **meta,
            "direction": config.direction,
            "attack_method": config.attack_method,
            "clean_answer": clean_answer,
            "clean_label": clean_label,
            "clean_parse_method": parsed_clean["method"],
            "target_label": target_label,
            "target_text": target_text,
            "adv_answer": adv_answer,
            "adv_label": adv_label,
            "adv_parse_method": parsed_adv["method"],
            "outcome": outcome,
            "epsilon": config.epsilon,
            "alpha": config.alpha,
            "steps": config.steps,
            "seed": config.seed,
            "max_new_tokens": config.max_new_tokens,
            "attack_score": float(score),
            "mask_coverage": float(face_mask.mean()),
            **perturb,
        }
        records.append(record)
        processed += 1

        if config.save_images:
            save_attack_visual(
                inputs["pixel_values"],
                adv_pixels,
                str(images_dir / f"{config.split}_{idx}_{clean_label}_to_{adv_label}.png"),
                clean_label,
                adv_label,
            )

        if processed % 10 == 0:
            print(f"  Processed {processed} examples")

    summary = {
        "config": config.__dict__,
        "run_dir": str(run_dir),
        "timestamp": datetime.now().isoformat(),
        **summarize_results(records, config.direction),
    }
    save_records_csv(records, str(run_dir / "records.csv"))
    save_json(summary, str(run_dir / "summary.json"))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
