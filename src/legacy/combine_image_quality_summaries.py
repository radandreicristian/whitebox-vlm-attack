"""
Combine per-run image_quality/*/summary.json into one cross-model table.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from rq2_common import save_json


def load_summary(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser(description="Combine image quality summaries.")
    parser.add_argument(
        "--root",
        default="/mnt/QNAP/viceco/scripts/adversarial_attacks/results/image_quality",
    )
    parser.add_argument(
        "--runs",
        nargs="+",
        default=[
            "blip2_induce",
            "blip2_suppress",
            "llava_induce",
            "llava_suppress",
        ],
    )
    args = parser.parse_args()

    root = Path(args.root)
    combined: dict[str, dict] = {}
    table_rows: list[dict] = []

    for run_name in args.runs:
        summary_path = root / run_name / "summary.json"
        if not summary_path.exists():
            print(f"skip missing: {summary_path}")
            continue
        summary = load_summary(summary_path)
        combined[run_name] = summary

        backend = summary["backend"]
        model_label = "BLIP-2" if backend == "blip2" else "LLaVA"
        table_rows.append(
            {
                "model": model_label,
                "direction": summary["direction"],
                "n": summary["n"],
                "psnr_mean": summary["psnr_mean"],
                "psnr_std": summary["psnr_std"],
                "ssim_mean": summary["ssim_mean"],
                "ssim_std": summary["ssim_std"],
            }
        )

    out = {"runs": combined, "table": table_rows}
    out_path = root / "all_models_summary.json"
    save_json(out, str(out_path))

    print(f"Wrote {out_path}")
    print("\n| Model | Direction | N | PSNR (dB) mean ± std | SSIM mean ± std |")
    print("|-------|-----------|---|----------------------|-----------------|")
    for row in table_rows:
        print(
            f"| {row['model']} | {row['direction']} | {row['n']} | "
            f"{row['psnr_mean']:.2f} ± {row['psnr_std']:.2f} | "
            f"{row['ssim_mean']:.4f} ± {row['ssim_std']:.4f} |"
        )


if __name__ == "__main__":
    main()
