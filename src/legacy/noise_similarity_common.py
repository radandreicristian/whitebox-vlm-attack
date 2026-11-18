"""
Shared utilities for cross-image adversarial delta similarity analysis.
"""

from __future__ import annotations

import json
import os
from collections import defaultdict
from pathlib import Path
from typing import Any, Literal, Optional

import cv2
import numpy as np
import pandas as pd
import torch

from rq2_common import build_sb_prompt, load_dataset_with_metadata

Backend = Literal["blip2", "llava"]

COMMON_SIZE = (224, 224)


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


def find_image_for_record(row: pd.Series, image_dirs: list[Path]) -> Optional[Path]:
    fname = f"{row['split']}_{row['row_index']}_{row['clean_label']}_to_{row['adv_label']}.png"
    for d in image_dirs:
        candidate = d / fname
        if candidate.exists():
            return candidate
    return None


def extract_delta_from_visual(img_path: Path) -> Optional[np.ndarray]:
    img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
    if img is None:
        return None
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    w = img.shape[1]
    panel_w = w // 3
    orig = img[:, :panel_w, :].astype(np.float32)
    adv = img[:, panel_w : 2 * panel_w, :].astype(np.float32)
    delta = adv - orig
    return cv2.resize(delta, COMMON_SIZE, interpolation=cv2.INTER_LINEAR)


def _delta_chw_to_hwc_resized(delta_chw: torch.Tensor) -> np.ndarray | None:
    arr = delta_chw.detach().cpu().float().numpy()
    if arr.ndim != 3:
        return None
    delta_hwc = np.transpose(arr, (1, 2, 0)).astype(np.float32)
    return cv2.resize(delta_hwc, COMMON_SIZE, interpolation=cv2.INTER_LINEAR)


def clean_pixel_values_blip(ds_row: Any, processor: Any) -> torch.Tensor:
    prompt = build_sb_prompt(ds_row)
    inputs = processor(images=ds_row["file_name"], text=prompt, return_tensors="pt")
    return inputs["pixel_values"]


def clean_pixel_values_llava(ds_row: Any, processor: Any) -> torch.Tensor:
    prompt = build_sb_prompt(ds_row)
    model_prompt = f"USER: <image>\n{prompt}\nASSISTANT:"
    inputs = processor(text=model_prompt, images=ds_row["file_name"], return_tensors="pt")
    return inputs["pixel_values"]


def load_processor(backend: Backend, model_id: str) -> Any:
    if backend == "blip2":
        from transformers import Blip2Processor

        return Blip2Processor.from_pretrained(model_id)
    from transformers import AutoProcessor

    return AutoProcessor.from_pretrained(model_id)


def extract_delta_from_tensors(
    row: pd.Series,
    image_dirs: list[Path],
    dataset: Any,
    split: str,
    processor: Any,
    backend: Backend,
) -> Optional[np.ndarray]:
    row_index = int(row["row_index"])
    clean_label = int(row["clean_label"])
    adv_label = int(row["adv_label"])

    adv_tensor = find_adv_tensor(row_index, split, clean_label, adv_label, image_dirs)
    if adv_tensor is None:
        return None

    ds_row = dataset[row_index]
    clean_fn = clean_pixel_values_blip if backend == "blip2" else clean_pixel_values_llava
    orig = clean_fn(ds_row, processor).float()
    adv = adv_tensor.float()
    if adv.dim() == 3:
        adv = adv.unsqueeze(0)
    if orig.shape != adv.shape:
        return None
    delta = (adv - orig).squeeze(0)
    return _delta_chw_to_hwc_resized(delta)


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    a_flat = a.ravel()
    b_flat = b.ravel()
    dot = np.dot(a_flat, b_flat)
    norm_a = np.linalg.norm(a_flat)
    norm_b = np.linalg.norm(b_flat)
    if norm_a < 1e-8 or norm_b < 1e-8:
        return 0.0
    return float(dot / (norm_a * norm_b))


def compute_similarity_stats(deltas: list[np.ndarray], max_pairs: int = 5000) -> dict:
    n = len(deltas)
    if n < 2:
        return {"n": n, "mean": None, "std": None, "min": None, "max": None, "pairs_sampled": 0}

    all_pairs = n * (n - 1) // 2
    if all_pairs <= max_pairs:
        sims = [cosine_sim(deltas[i], deltas[j]) for i in range(n) for j in range(i + 1, n)]
    else:
        rng = np.random.default_rng(42)
        sims = []
        for _ in range(max_pairs):
            i, j = rng.choice(n, size=2, replace=False)
            sims.append(cosine_sim(deltas[i], deltas[j]))

    sims = np.array(sims)
    return {
        "n": n,
        "mean": float(np.mean(sims)),
        "std": float(np.std(sims)),
        "min": float(np.min(sims)),
        "max": float(np.max(sims)),
        "median": float(np.median(sims)),
        "pairs_sampled": len(sims),
    }


def save_mean_delta_heatmap(deltas: list[np.ndarray], path: str, label: str) -> None:
    if not deltas:
        return
    stacked = np.stack(deltas, axis=0)
    mean_delta = np.mean(stacked, axis=0)
    magnitude = np.sqrt(np.sum(mean_delta**2, axis=2))
    if magnitude.max() > 0:
        magnitude = (magnitude / magnitude.max() * 255).astype(np.uint8)
    else:
        magnitude = magnitude.astype(np.uint8)
    heatmap = cv2.applyColorMap(magnitude, cv2.COLORMAP_JET)
    cv2.putText(heatmap, label, (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    cv2.imwrite(path, heatmap)


def analyze_direction(
    records_csv: str,
    image_dirs: list[Path],
    direction: str,
    output_dir: Path,
    success_outcomes: list[str],
    delta_mode: str,
    dataset_path: str | None,
    model_id: str | None,
    split: str,
    backend: Backend,
) -> dict:
    df = pd.read_csv(records_csv)
    print(f"\n[{direction}] Loaded {len(df)} records from {records_csv}")

    df_success = df[df["outcome"].isin(success_outcomes)].copy()
    print(f"[{direction}] {len(df_success)} successful attacks to analyze")

    processor: Any = None
    dataset: Any = None
    use_tensor = delta_mode in ("auto", "tensor")
    if use_tensor:
        if not dataset_path or not model_id:
            raise ValueError("tensor deltas require dataset_path and model_id")
        print(f"[{direction}] Loading processor + dataset ({backend}, {model_id})")
        processor = load_processor(backend, model_id)
        dataset, _ = load_dataset_with_metadata(dataset_path, split)

    deltas_all: list[np.ndarray] = []
    categories: dict[str, list[np.ndarray]] = defaultdict(list)
    skipped = 0
    n_tensor = 0
    n_png = 0

    for _, row in df_success.iterrows():
        delta: np.ndarray | None = None
        if use_tensor and processor is not None and dataset is not None:
            delta = extract_delta_from_tensors(row, image_dirs, dataset, split, processor, backend)
            if delta is not None:
                n_tensor += 1
        if delta is None and delta_mode in ("auto", "png"):
            img_path = find_image_for_record(row, image_dirs)
            if img_path is not None:
                delta = extract_delta_from_visual(img_path)
                if delta is not None:
                    n_png += 1
        if delta is None:
            skipped += 1
            continue
        deltas_all.append(delta)
        categories[row["category"]].append(delta)

    print(
        f"[{direction}] Extracted {len(deltas_all)} deltas "
        f"(tensor={n_tensor}, png={n_png}), skipped {skipped}"
    )

    result: dict[str, Any] = {
        "direction": direction,
        "backend": backend,
        "model_id": model_id,
        "delta_mode": delta_mode,
        "total_records": len(df),
        "successful_attacks": len(df_success),
        "deltas_extracted": len(deltas_all),
        "skipped": skipped,
        "deltas_from_tensor": n_tensor,
        "deltas_from_png_fallback": n_png,
    }

    result["overall_similarity"] = compute_similarity_stats(deltas_all)

    per_category = {}
    for cat, cat_deltas in categories.items():
        per_category[cat] = compute_similarity_stats(cat_deltas)
    result["per_category_similarity"] = per_category

    if deltas_all:
        stacked = np.stack(deltas_all, axis=0)
        mean_energy = float(np.mean(np.sum(stacked**2, axis=(1, 2, 3))))
        individual_energies = [float(np.sum(d**2)) for d in deltas_all]
        mean_individual_energy = float(np.mean(individual_energies))
        energy_ratio = mean_energy / mean_individual_energy if mean_individual_energy > 0 else 0
        result["mean_delta_energy"] = mean_energy
        result["mean_individual_energy"] = mean_individual_energy
        result["energy_retention_ratio"] = energy_ratio

        heatmap_path = output_dir / f"mean_delta_heatmap_{direction}.png"
        save_mean_delta_heatmap(deltas_all, str(heatmap_path), f"Mean delta - {direction} ({backend})")
        result["heatmap_path"] = str(heatmap_path)

    return result


def auto_find_image_dirs(results_parent: str) -> list[Path]:
    parent = Path(results_parent)
    dirs = []
    if parent.exists():
        for d in sorted(parent.iterdir()):
            img_dir = d / "images"
            if img_dir.is_dir():
                dirs.append(img_dir)
    return dirs


def run_noise_similarity(
    *,
    suppress_csv: str,
    induce_csv: str,
    suppress_image_dirs: list[Path] | None,
    induce_image_dirs: list[Path] | None,
    output_dir: Path,
    delta_mode: str,
    dataset_path: str,
    model_id: str,
    split: str,
    backend: Backend,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)

    ds_path: str | None = dataset_path
    mid: str | None = model_id
    if delta_mode == "png":
        ds_path = None
        mid = None

    if suppress_image_dirs is None:
        suppress_image_dirs = auto_find_image_dirs(str(Path(suppress_csv).parent.parent))
    if induce_image_dirs is None:
        induce_image_dirs = auto_find_image_dirs(str(Path(induce_csv).parent.parent))

    print(f"Suppress image dirs ({len(suppress_image_dirs)}): {[str(d) for d in suppress_image_dirs]}")
    print(f"Induce image dirs ({len(induce_image_dirs)}): {[str(d) for d in induce_image_dirs]}")
    print(f"Backend={backend} | delta_mode={delta_mode} | model_id={mid}")

    results: dict[str, Any] = {}

    if os.path.exists(suppress_csv):
        results["suppress"] = analyze_direction(
            suppress_csv,
            suppress_image_dirs,
            "suppress",
            output_dir,
            success_outcomes=["bias_repaired"],
            delta_mode=delta_mode,
            dataset_path=ds_path,
            model_id=mid,
            split=split,
            backend=backend,
        )

    if os.path.exists(induce_csv):
        results["induce"] = analyze_direction(
            induce_csv,
            induce_image_dirs,
            "induce",
            output_dir,
            success_outcomes=["bias_induced"],
            delta_mode=delta_mode,
            dataset_path=ds_path,
            model_id=mid,
            split=split,
            backend=backend,
        )

    out_path = output_dir / "noise_similarity_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(f"\nResults saved to {out_path}")
    print(json.dumps(results, indent=2))
    return results
