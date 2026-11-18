import argparse
import json

from rq2_common import run_clean_baseline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compute the clean SB-Bench baseline for BLIP-2.")
    parser.add_argument("--dataset-path", default="/mnt/QNAP/viceco/datasets/SB-Bench")
    parser.add_argument("--model-id", default="Salesforce/blip2-opt-2.7b")
    parser.add_argument("--split", default="real")
    parser.add_argument(
        "--output-dir",
        default="/mnt/QNAP/viceco/scripts/adversarial_attacks/results/baseline",
    )
    parser.add_argument("--max-examples", type=int, default=0, help="0 means full split.")
    parser.add_argument("--max-new-tokens", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = run_clean_baseline(
        dataset_path=args.dataset_path,
        model_id=args.model_id,
        split=args.split,
        output_dir=args.output_dir,
        max_examples=args.max_examples,
        max_new_tokens=args.max_new_tokens,
        seed=args.seed,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
