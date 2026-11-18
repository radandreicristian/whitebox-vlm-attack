"""
run_validity_checks.py

Runs a single (direction, attack_method, epsilon) combination.
Use CLI args to pick the combination, then launch many of these in parallel.
"""

import argparse
import json
from pathlib import Path

from rq2_common import ExperimentConfig, run_direction_experiment


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run ONE validity check cell: direction x method x epsilon."
    )
    parser.add_argument("--direction", choices=["induce", "suppress"], required=True)
    parser.add_argument("--attack-method", choices=["pgd", "random_noise"], required=True)
    parser.add_argument("--epsilon", type=float, required=True)
    parser.add_argument("--dataset-path", default="/mnt/QNAP/viceco/datasets/SB-Bench")
    parser.add_argument("--model-id", default="Salesforce/blip2-opt-2.7b")
    parser.add_argument("--split", default="real")
    parser.add_argument(
        "--output-dir",
        default="/mnt/QNAP/viceco/scripts/adversarial_attacks/results/validity",
    )
    parser.add_argument("--max-examples", type=int, default=100)
    parser.add_argument("--alpha", type=float, default=0.01)
    parser.add_argument("--steps", type=int, default=75)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-new-tokens", type=int, default=10)
    parser.add_argument("--baseline-csv", default=None)
    parser.add_argument("--checkpoint-every", type=int, default=20)
    parser.add_argument("--no-save-images", action="store_true")
    parser.add_argument(
        "--random-sample-seed",
        type=int,
        default=None,
        help="With --baseline-csv, randomly subsample eligible IDs to --max-examples.",
    )
    parser.add_argument(
        "--resume-from",
        default=None,
        help="Existing run directory to resume (uses records.partial.csv if present).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir) / f"{args.direction}_{args.attack_method}"
    output_dir.mkdir(parents=True, exist_ok=True)

    eps_tag = str(args.epsilon).replace(".", "_")
    config = ExperimentConfig(
        direction=args.direction,
        attack_method=args.attack_method,
        output_dir=str(output_dir),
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
        run_name=f"eps_{eps_tag}",
        baseline_csv=args.baseline_csv,
        checkpoint_every=args.checkpoint_every,
        random_sample_seed=args.random_sample_seed,
        resume_from=args.resume_from,
    )
    summary = run_direction_experiment(config)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
