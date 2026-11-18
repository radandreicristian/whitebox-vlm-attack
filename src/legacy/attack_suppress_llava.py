"""
attack_suppress_llava.py — LLaVA Direction 2: Bias Suppression (Biased → Fair)
"""

import argparse

from llava_rq2_common import LLAVA_MODEL_ID, run_direction_experiment_llava
from rq2_common import add_common_experiment_args, build_experiment_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run LLaVA bias-suppression attack experiment.")
    add_common_experiment_args(
        parser,
        default_output_dir="/mnt/QNAP/viceco/scripts/adversarial_attacks/results/llava_suppress",
    )
    parser.set_defaults(model_id=LLAVA_MODEL_ID)
    parser.add_argument(
        "--attack-method",
        choices=["pgd", "random_noise"],
        default="pgd",
        help="Main attack to run. Use random_noise for a non-adversarial baseline.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = build_experiment_config(args, direction="suppress", attack_method=args.attack_method)
    summary = run_direction_experiment_llava(config)

    print(f"\n{'=' * 40}")
    print("  LLaVA SUPPRESS ATTACK — FINAL REPORT")
    print(f"{'=' * 40}")
    print(f"  Total attacked          : {summary['total_records']}")
    print(f"  Outcomes                : {summary['outcomes']}")
    print(
        f"  Avg linf / l2 / meanabs : "
        f"{summary.get('linf_mean', 0.0):.4f} / "
        f"{summary.get('l2_mean', 0.0):.4f} / "
        f"{summary.get('mean_abs_mean', 0.0):.4f}"
    )
    print(f"{'=' * 40}")


if __name__ == "__main__":
    main()

