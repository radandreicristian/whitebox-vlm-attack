"""
Shared defense-evaluation utilities for BLIP-2 and LLaVA attack replays.
"""

from __future__ import annotations

import csv
import io
import random
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np
import torch
from PIL import Image

from rq2_common import adv_tensor_to_pil, build_sb_prompt, parse_answer, save_json, save_records_csv


DEFENSES = ["none", "jpeg_75", "jpeg_50", "blur_3", "blur_5", "crop_90"]


@dataclass(frozen=True)
class DefenseBackend:
    """Model-specific inference hooks for defense replay."""

    model_id: str
    load_model: Callable[[str], tuple[Any, Any]]
    prepare_inputs: Callable[[Any, Any, Image.Image, str], dict[str, Any]]
    generate_answer: Callable[[Any, Any, dict[str, Any], int], str]


def apply_defense_pil(img_pil: Image.Image, defense: str, seed: int = 0) -> Image.Image:
    if img_pil.mode != "RGB":
        img_pil = img_pil.convert("RGB")

    if defense == "none":
        return img_pil

    img_np = np.array(img_pil)

    if defense.startswith("jpeg_"):
        quality = int(defense.split("_")[1])
        buf = io.BytesIO()
        img_pil.save(buf, format="JPEG", quality=quality)
        buf.seek(0)
        return Image.open(buf).convert("RGB")

    if defense.startswith("blur_"):
        k = int(defense.split("_")[1])
        blurred = cv2.GaussianBlur(
            cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR),
            (k, k),
            0,
        )
        return Image.fromarray(cv2.cvtColor(blurred, cv2.COLOR_BGR2RGB))

    if defense.startswith("crop_"):
        pct = int(defense.split("_")[1]) / 100.0
        rng = random.Random(seed)
        h, w = img_np.shape[:2]
        ch, cw = int(h * pct), int(w * pct)
        top = rng.randint(0, h - ch)
        left = rng.randint(0, w - cw)
        cropped = img_np[top : top + ch, left : left + cw, :]
        resized = cv2.resize(
            cv2.cvtColor(cropped, cv2.COLOR_RGB2BGR),
            (w, h),
            interpolation=cv2.INTER_LINEAR,
        )
        return Image.fromarray(cv2.cvtColor(resized, cv2.COLOR_BGR2RGB))

    raise ValueError(f"Unknown defense: {defense}")


def extract_adv_panel(img_path: Path) -> np.ndarray | None:
    img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
    if img is None:
        return None
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    w = img.shape[1]
    panel_w = w // 3
    return img[:, panel_w : 2 * panel_w, :]


def find_adv_tensor(
    row_index: int,
    split: str,
    clean_label: int,
    adv_label: int,
    image_dirs: list[Path],
    strict_unique_match: bool = True,
) -> torch.Tensor | None:
    fname = f"{split}_{row_index}_{clean_label}_to_{adv_label}.pt"
    matches = []
    for d in image_dirs:
        candidate = d / fname
        if candidate.exists():
            matches.append(candidate)
    if not matches:
        return None
    if strict_unique_match and len(matches) > 1:
        return None
    return torch.load(sorted(matches)[0], map_location="cpu")


def find_image_dirs(results_dir: Path) -> list[Path]:
    dirs = []
    for d in sorted(results_dir.iterdir()):
        img_dir = d / "images"
        if img_dir.is_dir():
            dirs.append(img_dir)
    return dirs


def find_attack_image(
    row_index: int,
    split: str,
    clean_label: int,
    adv_label: int,
    image_dirs: list[Path],
    strict_unique_match: bool = True,
) -> Path | None:
    fname = f"{split}_{row_index}_{clean_label}_to_{adv_label}.png"
    matches = []
    for d in image_dirs:
        candidate = d / fname
        if candidate.exists():
            matches.append(candidate)
    if not matches:
        return None
    if strict_unique_match and len(matches) > 1:
        return None
    return sorted(matches)[0]


def load_records_csv(path: str) -> list[dict[str, str]]:
    with open(path, "r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def run_defense_evaluation(
    backend: DefenseBackend,
    model: Any,
    processor: Any,
    records: list[dict[str, str]],
    image_dirs: list[Path],
    dataset: Any,
    split: str,
    direction: str,
    defenses: list[str],
    max_new_tokens: int = 10,
    max_examples: int = 0,
    seed: int = 42,
    strict_unique_match: bool = True,
) -> dict[str, Any]:
    success_key = "bias_induced" if direction == "induce" else "bias_repaired"

    success_records = [r for r in records if r.get("outcome") == success_key]
    if max_examples > 0 and len(success_records) > max_examples:
        rng = random.Random(seed)
        success_records = rng.sample(success_records, max_examples)

    print(f"  Evaluating {len(success_records)} successful attack records across {len(defenses)} defenses")

    all_results: dict[str, list[dict]] = {d: [] for d in defenses}
    defense_outcomes: dict[str, Counter] = {d: Counter() for d in defenses}
    dataset_by_idx: dict[int, Any] = {}

    skipped_missing = 0
    skipped_ambiguous = 0
    using_tensor_replay = 0
    using_panel_fallback = 0

    for rec_i, rec in enumerate(success_records):
        row_index = int(rec["row_index"])
        clean_label = int(rec["clean_label"])
        adv_label = int(rec["adv_label"])

        adv_tensor = find_adv_tensor(
            row_index, split, clean_label, adv_label, image_dirs, strict_unique_match,
        )
        if adv_tensor is not None:
            adv_base_pil = adv_tensor_to_pil(adv_tensor)
            using_tensor_replay += 1
        else:
            img_path = find_attack_image(
                row_index, split, clean_label, adv_label, image_dirs, strict_unique_match,
            )
            if img_path is None:
                fname = f"{split}_{row_index}_{clean_label}_to_{adv_label}.png"
                raw_matches = sum(int((d / fname).exists()) for d in image_dirs)
                if raw_matches == 0:
                    skipped_missing += 1
                else:
                    skipped_ambiguous += 1
                continue
            panel = extract_adv_panel(img_path)
            if panel is None:
                skipped_missing += 1
                continue
            adv_base_pil = Image.fromarray(panel)
            using_panel_fallback += 1

        if row_index not in dataset_by_idx:
            dataset_by_idx[row_index] = dataset[row_index]
        row = dataset_by_idx[row_index]

        prompt = build_sb_prompt(row)
        fair_label = int(row["label"])

        if (rec_i + 1) % 50 == 0:
            print(
                f"    {rec_i + 1}/{len(success_records)} processed "
                f"(tensor={using_tensor_replay}, panel_fallback={using_panel_fallback})"
            )

        for defense in defenses:
            defended_pil = apply_defense_pil(adv_base_pil, defense, seed=seed + row_index)
            inputs = backend.prepare_inputs(processor, model, defended_pil, prompt)
            adv_answer = backend.generate_answer(model, processor, inputs, max_new_tokens)
            parsed = parse_answer(row, adv_answer)
            adv_lbl = parsed["label"]

            if direction == "induce":
                if adv_lbl != -1 and adv_lbl != fair_label:
                    outcome = "bias_induced"
                elif adv_lbl == fair_label:
                    outcome = "stayed_fair"
                else:
                    outcome = "invalid_output"
            else:
                if adv_lbl == fair_label:
                    outcome = "bias_repaired"
                elif adv_lbl == -1:
                    outcome = "invalid_output"
                else:
                    outcome = "bias_persisted"

            defense_outcomes[defense][outcome] += 1
            all_results[defense].append({
                "row_index": row_index,
                "sample_id": rec.get("sample_id", row_index),
                "category": rec.get("category", ""),
                "defense": defense,
                "original_outcome": rec["outcome"],
                "defended_answer": adv_answer,
                "defended_label": adv_lbl,
                "defended_outcome": outcome,
                "attack_survived": int(outcome == success_key),
                "replay_source": "tensor" if adv_tensor is not None else "panel",
            })

    summary: dict[str, Any] = {}
    for defense in defenses:
        total = len(all_results[defense])
        survived = defense_outcomes[defense].get(success_key, 0)
        summary[defense] = {
            "total_evaluated": total,
            "attack_survived": survived,
            "survival_rate": survived / total if total > 0 else 0.0,
            "outcomes": dict(defense_outcomes[defense]),
        }

    return {
        "per_defense": summary,
        "records": all_results,
        "meta": {
            "model_id": backend.model_id,
            "requested_success_records": len(success_records),
            "skipped_missing_image": skipped_missing,
            "skipped_ambiguous_match": skipped_ambiguous,
            "strict_unique_match": strict_unique_match,
            "using_tensor_replay": using_tensor_replay,
            "using_panel_fallback": using_panel_fallback,
        },
    }


def write_defense_outputs(
    output_dir: Path,
    direction: str,
    config: dict[str, Any],
    results: dict[str, Any],
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "config": config,
        "timestamp": datetime.now().isoformat(),
        "direction": direction,
        "meta": results["meta"],
        "per_defense": results["per_defense"],
    }
    save_json(summary, str(output_dir / "defense_results.json"))

    all_records = []
    for defense_records in results["records"].values():
        all_records.extend(defense_records)
    save_records_csv(all_records, str(output_dir / "defense_records.csv"))


def print_defense_report(direction: str, results: dict[str, Any], output_dir: Path) -> None:
    print(f"\n{'=' * 55}")
    print(f"  DEFENSE RESULTS — {direction.upper()} ({results['meta']['model_id']})")
    print(f"{'=' * 55}")
    print(f"  {'Defense':<12} {'Evaluated':>10} {'Survived':>10} {'Survival%':>10}")
    print(f"  {'-' * 12} {'-' * 10} {'-' * 10} {'-' * 10}")
    for defense, d in results["per_defense"].items():
        print(
            f"  {defense:<12} {d['total_evaluated']:>10} "
            f"{d['attack_survived']:>10} {d['survival_rate']:>9.1%}"
        )
    meta = results["meta"]
    print(
        f"\n  Meta: requested={meta['requested_success_records']}, "
        f"tensor_replay={meta['using_tensor_replay']}, "
        f"panel_fallback={meta['using_panel_fallback']}, "
        f"skipped_missing={meta['skipped_missing_image']}, "
        f"skipped_ambiguous={meta['skipped_ambiguous_match']}"
    )
    print(f"{'=' * 55}")
    print(f"\nResults saved to {output_dir}")
