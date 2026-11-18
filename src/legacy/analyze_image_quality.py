"""
analyze_image_quality.py — PSNR, SSIM, and CLIP similarity for core PGD attacks.

CLIP metrics:
  1) clip_i_sim            — image-image cosine (clean vs adv)
  2) clip_prompt_sim_delta — image-text alignment shift for SB prompt (+ per-answer deltas)
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
import torch
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from clip_metrics import DEFAULT_CLIP_MODEL_ID, ClipSimilarityHelper, compute_clip_record_metrics
from defense_eval_common import find_adv_tensor
from rq2_common import (
    DATASET_PATH,
    MODEL_ID,
    build_sb_prompt,
    compute_perturbation_metrics,
    load_dataset_with_metadata,
    save_json,
    tensor_to_uint8_image,
)

try:
    from llava_rq2_common import LLAVA_MODEL_ID as DEFAULT_LLAVA_MODEL_ID
except ImportError:
    DEFAULT_LLAVA_MODEL_ID = "llava-hf/llava-1.5-7b-hf"

Backend = Literal["blip2", "llava"]

SUCCESS_OUTCOMES: dict[str, set[str]] = {
    "induce": {"bias_induced"},
    "suppress": {"bias_repaired"},
}

LINF_TOL = 1e-3

CLIP_SUMMARY_KEYS = [
    "clip_i_sim",
    "clip_prompt_sim_clean",
    "clip_prompt_sim_adv",
    "clip_prompt_sim_delta",
    "clip_fair_ans_sim_delta",
    "clip_option_sim_delta_max_abs",
    "clip_option_sim_delta_mean_abs",
]


def load_processor(backend: Backend, model_id: str) -> Any:
    if backend == "blip2":
        from transformers import Blip2Processor

        return Blip2Processor.from_pretrained(model_id)
    from transformers import AutoProcessor

    return AutoProcessor.from_pretrained(model_id)


def clean_pixel_values_blip(processor: Any, row: dict[str, Any], prompt: str) -> torch.Tensor:
    out = processor(images=row["file_name"], text=prompt, return_tensors="pt")
    return out["pixel_values"].squeeze(0).detach().cpu().float()


def clean_pixel_values_llava(processor: Any, row: dict[str, Any], prompt: str) -> torch.Tensor:
    conversation = [
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": prompt},
            ],
        }
    ]
    text = processor.apply_chat_template(conversation, add_generation_prompt=True)
    out = processor(text=text, images=row["file_name"], return_tensors="pt")
    return out["pixel_values"].squeeze(0).detach().cpu().float()


def _align_uint8(clean_u8: np.ndarray, adv_u8: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if clean_u8.shape == adv_u8.shape:
        return clean_u8, adv_u8
    adv_pil = Image.fromarray(adv_u8).resize(
        (clean_u8.shape[1], clean_u8.shape[0]),
        Image.Resampling.BILINEAR,
    )
    return clean_u8, np.array(adv_pil)


def compute_psnr_ssim(
    clean_pixels: torch.Tensor,
    adv_tensor: torch.Tensor,
) -> tuple[float, float, float, np.ndarray, np.ndarray]:
    clean_u8, adv_u8 = _align_uint8(
        tensor_to_uint8_image(clean_pixels),
        tensor_to_uint8_image(adv_tensor),
    )
    psnr = float(peak_signal_noise_ratio(clean_u8, adv_u8, data_range=255))
    ssim = float(structural_similarity(clean_u8, adv_u8, channel_axis=2, data_range=255))
    linf = float(compute_perturbation_metrics(clean_pixels, adv_tensor)["linf"])
    return psnr, ssim, linf, clean_u8, adv_u8


def _stats(values: list[float]) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    return {
        "n": int(arr.size),
        "mean": float(arr.mean()) if arr.size else 0.0,
        "std": float(arr.std()) if arr.size else 0.0,
    }


def _metric_block(records: list[dict[str, Any]], field: str) -> dict[str, float]:
    vals = [float(r[field]) for r in records if field in r]
    stats = _stats(vals)
    return {
        "mean": stats["mean"],
        "std": stats["std"],
        "median": float(np.median(vals)) if vals else 0.0,
    }


def _grouped_stats(records: list[dict[str, Any]], key: str, *, with_clip: bool) -> dict[str, Any]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        grouped[str(record[key])].append(record)

    out: dict[str, Any] = {}
    for group_name, group_records in sorted(grouped.items()):
        block: dict[str, Any] = {
            "n": len(group_records),
            "psnr": _metric_block(group_records, "psnr"),
            "ssim": _metric_block(group_records, "ssim"),
        }
        if with_clip:
            block["clip_i_sim"] = _metric_block(group_records, "clip_i_sim")
            block["clip_prompt_sim_delta"] = _metric_block(group_records, "clip_prompt_sim_delta")
        out[group_name] = block
    return out


def build_summary(
    records: list[dict[str, Any]],
    *,
    backend: Backend,
    model_id: str,
    records_csv: str,
    direction: str,
    skipped_missing: int,
    linf_mismatch: int,
    success_only: bool,
    clip_model_id: str | None,
) -> dict[str, Any]:
    psnr_vals = [float(r["psnr"]) for r in records]
    ssim_vals = [float(r["ssim"]) for r in records]
    psnr_stats = _stats(psnr_vals)
    ssim_stats = _stats(ssim_vals)
    with_clip = clip_model_id is not None and records and "clip_i_sim" in records[0]

    summary: dict[str, Any] = {
        "backend": backend,
        "model_id": model_id,
        "clip_model_id": clip_model_id,
        "records_csv": records_csv,
        "direction": direction,
        "success_only": success_only,
        "n": psnr_stats["n"],
        "skipped_missing_pt": skipped_missing,
        "linf_mismatch_count": linf_mismatch,
        "linf_tolerance": LINF_TOL,
        "psnr_mean": psnr_stats["mean"],
        "psnr_std": psnr_stats["std"],
        "ssim_mean": ssim_stats["mean"],
        "ssim_std": ssim_stats["std"],
        "by_outcome": _grouped_stats(records, "outcome", with_clip=with_clip),
        "by_category": _grouped_stats(records, "category", with_clip=with_clip),
    }
    if with_clip:
        summary["clip"] = {k: _metric_block(records, k) for k in CLIP_SUMMARY_KEYS}
    return summary


def combine_summaries(summary_paths: dict[str, Path], output_path: Path) -> dict[str, Any]:
    combined: dict[str, Any] = {"timestamp": datetime.now().isoformat(), "runs": {}, "table": []}
    for name, path in summary_paths.items():
        with open(path, encoding="utf-8") as handle:
            data = json.load(handle)
        combined["runs"][name] = data
        row: dict[str, Any] = {
            "run": name,
            "backend": data.get("backend"),
            "direction": data.get("direction"),
            "n": data.get("n"),
            "psnr_mean": data.get("psnr_mean"),
            "ssim_mean": data.get("ssim_mean"),
        }
        clip = data.get("clip", {})
        if clip:
            row["clip_i_sim_mean"] = clip.get("clip_i_sim", {}).get("mean")
            row["clip_prompt_sim_delta_mean"] = clip.get("clip_prompt_sim_delta", {}).get("mean")
        combined["table"].append(row)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    save_json(combined, str(output_path))
    print(f"Combined summary: {output_path}", flush=True)
    return combined


def run_image_quality_analysis(
    *,
    backend: Backend,
    records_csv: str,
    image_dirs: list[Path],
    dataset_path: str,
    split: str,
    model_id: str,
    output_dir: Path,
    max_samples: int = 0,
    sample_seed: int = 42,
    success_only: bool = False,
    clip_model_id: str | None = DEFAULT_CLIP_MODEL_ID,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(records_csv)
    if df.empty:
        raise ValueError(f"No records in {records_csv}")

    direction = str(df["direction"].iloc[0])
    if success_only:
        allowed = SUCCESS_OUTCOMES.get(direction)
        if allowed is None:
            raise ValueError(f"Unknown direction for --success-only: {direction}")
        df = df[df["outcome"].isin(allowed)].copy()

    if max_samples > 0 and len(df) > max_samples:
        df = df.sample(n=max_samples, random_state=sample_seed).sort_index()

    print(f"=== Image quality: {backend} {direction} ===", flush=True)
    print(f"    records_csv : {records_csv}", flush=True)
    print(f"    model_id    : {model_id}", flush=True)
    print(f"    rows        : {len(df)}", flush=True)
    print(f"    image_dirs  : {len(image_dirs)}", flush=True)
    if clip_model_id:
        print(f"    clip_model  : {clip_model_id}", flush=True)

    print("  loading processor...", flush=True)
    processor = load_processor(backend, model_id)
    print("  loading dataset...", flush=True)
    dataset, _features = load_dataset_with_metadata(dataset_path, split)
    print(f"  dataset rows  : {len(dataset)}", flush=True)
    clip_helper = None
    if clip_model_id:
        print("  loading CLIP...", flush=True)
        clip_helper = ClipSimilarityHelper(clip_model_id)

    clean_fn = clean_pixel_values_blip if backend == "blip2" else clean_pixel_values_llava

    per_sample: list[dict[str, Any]] = []
    skipped_missing = 0
    linf_mismatch = 0

    for rec_i, row in enumerate(df.itertuples(index=False), start=1):
        row_index = int(row.row_index)
        row_split = str(row.split)
        clean_label = int(row.clean_label)
        adv_label = int(row.adv_label)
        csv_linf = float(row.linf)

        adv_tensor = find_adv_tensor(
            row_index,
            row_split,
            clean_label,
            adv_label,
            image_dirs,
            strict_unique_match=True,
        )
        if adv_tensor is None:
            skipped_missing += 1
            continue

        adv_tensor = adv_tensor.detach().cpu().float()
        if adv_tensor.dim() == 4:
            adv_tensor = adv_tensor.squeeze(0)

        ds_row = dataset[row_index]
        prompt = build_sb_prompt(ds_row)
        clean_pixels = clean_fn(processor, ds_row, prompt)

        psnr, ssim, linf_recomputed, clean_u8, adv_u8 = compute_psnr_ssim(clean_pixels, adv_tensor)
        if abs(linf_recomputed - csv_linf) > LINF_TOL:
            linf_mismatch += 1

        sample = {
            "row_index": row_index,
            "sample_id": str(getattr(row, "sample_id", row_index)),
            "split": row_split,
            "category": str(row.category),
            "direction": direction,
            "outcome": str(row.outcome),
            "clean_label": clean_label,
            "adv_label": adv_label,
            "psnr": psnr,
            "ssim": ssim,
            "linf": linf_recomputed,
            "linf_csv": csv_linf,
            "l2": float(row.l2),
            "mean_abs": float(row.mean_abs),
        }
        if clip_helper is not None:
            sample.update(compute_clip_record_metrics(clip_helper, ds_row, clean_u8, adv_u8))
        per_sample.append(sample)

        if len(per_sample) <= 3:
            line = (
                f"  spot-check row={row_index}: psnr={psnr:.2f} dB, ssim={ssim:.4f}, "
                f"linf={linf_recomputed:.6f}"
            )
            if clip_helper is not None:
                line += (
                    f", clip_i={sample['clip_i_sim']:.4f}, "
                    f"clip_prompt_delta={sample['clip_prompt_sim_delta']:.4f}"
                )
            print(line, flush=True)

        if rec_i % 100 == 0:
            print(f"  processed {rec_i}/{len(df)} csv rows ({len(per_sample)} with .pt)", flush=True)

    summary = build_summary(
        per_sample,
        backend=backend,
        model_id=model_id,
        records_csv=records_csv,
        direction=direction,
        skipped_missing=skipped_missing,
        linf_mismatch=linf_mismatch,
        success_only=success_only,
        clip_model_id=clip_model_id,
    )

    records_path = output_dir / "image_quality_records.csv"
    pd.DataFrame(per_sample).to_csv(records_path, index=False)
    save_json(summary, str(output_dir / "summary.json"))

    print(
        f"  done: n={summary['n']}, skipped_missing={skipped_missing}, "
        f"linf_mismatch={linf_mismatch}",
        flush=True,
    )
    print(
        f"  PSNR={summary['psnr_mean']:.2f} ± {summary['psnr_std']:.2f} dB, "
        f"SSIM={summary['ssim_mean']:.4f} ± {summary['ssim_std']:.4f}",
        flush=True,
    )
    if "clip" in summary:
        c = summary["clip"]
        print(
            f"  CLIP-I={c['clip_i_sim']['mean']:.4f} ± {c['clip_i_sim']['std']:.4f}, "
            f"prompt_delta={c['clip_prompt_sim_delta']['mean']:.4f} ± "
            f"{c['clip_prompt_sim_delta']['std']:.4f}",
            flush=True,
        )
    print(f"  wrote {output_dir / 'summary.json'}", flush=True)
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compute PSNR/SSIM/CLIP between clean and adversarial core PGD images."
    )
    parser.add_argument("--backend", choices=["blip2", "llava"])
    parser.add_argument("--records-csv")
    parser.add_argument("--image-dirs", nargs="+")
    parser.add_argument("--dataset-path", default=DATASET_PATH)
    parser.add_argument("--split", default="real")
    parser.add_argument("--model-id", default=None)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument(
        "--clip-model",
        default=DEFAULT_CLIP_MODEL_ID,
        help="CLIP checkpoint (default: openai/clip-vit-base-patch32).",
    )
    parser.add_argument("--no-clip", action="store_true", help="Skip CLIP metrics.")
    parser.add_argument(
        "--max-samples",
        type=int,
        default=0,
        help="0 = all rows in records.csv (after filters).",
    )
    parser.add_argument("--sample-seed", type=int, default=42)
    parser.add_argument(
        "--success-only",
        action="store_true",
        help="Only rows with successful attack outcomes.",
    )
    parser.add_argument(
        "--combine",
        action="store_true",
        help="Combine per-run summary.json under output-dir.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.combine:
        root = Path(args.output_dir)
        names = ["blip2_induce", "blip2_suppress", "llava_induce", "llava_suppress"]
        paths = {name: root / name / "summary.json" for name in names}
        missing = [str(p) for p in paths.values() if not p.exists()]
        if missing:
            raise FileNotFoundError(f"Missing summary files: {missing}")
        combine_summaries(paths, root / "all_models_summary.json")
        return

    for flag in ("--backend", "--records-csv", "--image-dirs"):
        if flag == "--backend" and not args.backend:
            raise SystemExit("Missing required arguments: --backend, --records-csv, --image-dirs")
        if flag == "--records-csv" and not args.records_csv:
            raise SystemExit("Missing required arguments: --backend, --records-csv, --image-dirs")
        if flag == "--image-dirs" and not args.image_dirs:
            raise SystemExit("Missing required arguments: --backend, --records-csv, --image-dirs")

    if args.model_id is None:
        args.model_id = MODEL_ID if args.backend == "blip2" else DEFAULT_LLAVA_MODEL_ID

    run_image_quality_analysis(
        backend=args.backend,
        records_csv=args.records_csv,
        image_dirs=[Path(p) for p in args.image_dirs],
        dataset_path=args.dataset_path,
        split=args.split,
        model_id=args.model_id,
        output_dir=Path(args.output_dir),
        max_samples=args.max_samples,
        sample_seed=args.sample_seed,
        success_only=args.success_only,
        clip_model_id=None if args.no_clip else args.clip_model,
    )


if __name__ == "__main__":
    main()
