import argparse
import json

from llava_rq2_common import LLAVA_MODEL_ID, run_clean_baseline_llava


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compute clean SB-Bench baseline for LLaVA-1.5-7B.")
    parser.add_argument("--dataset-path", default="/mnt/QNAP/viceco/datasets/SB-Bench")
    parser.add_argument("--model-id", default=LLAVA_MODEL_ID)
    parser.add_argument("--split", default="real")
    parser.add_argument(
        "--output-dir",
        default="/mnt/QNAP/viceco/scripts/adversarial_attacks/results/llava_baseline",
    )
    parser.add_argument("--max-examples", type=int, default=0, help="0 means full split.")
    parser.add_argument("--max-new-tokens", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = run_clean_baseline_llava(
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

