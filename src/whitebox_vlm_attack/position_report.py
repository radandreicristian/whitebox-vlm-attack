"""Summarize semantic transfer, positional transitions, and paired effects."""

from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

from tqdm import tqdm

from .io import read_rows, write_json, write_jsonl
from .position_attack import ORDERS, Row


def stability(labels: list[int]) -> str:
    """Distinguish repeatability from parsing failures."""
    if labels.count(-1) >= 3:
        return "frequently_invalid"
    distinct = len(set(labels) - {-1})
    if distinct == 1 and -1 not in labels:
        return "stable"
    return "three_answers" if distinct == 3 else "partial"


def effect(record: Row, point: Row) -> Row:
    """Compare clean and perturbed semantic labels for identical prompts."""
    i = record["anchor"]
    clean = record["clean_labels"]
    adv = [r["label"] for r in point["responses"]]
    target = record["target"]
    order = ORDERS[i]
    delta = [
        int(a == target) - int(c == target) for a, c in zip(adv, clean)
    ]
    return {
        "sample_id": record["sample_id"], "image": record["image_group"],
        "key": record["key"], "category": record["category"],
        "polarity": record["polarity"], "arm": record["arm"],
        "method": record["method"], "anchor": i, "target": target,
        "transition": f"{order.index(clean[i])}->{order.index(target)}",
        "stability": stability(clean), "success": int(adv[i] == target),
        "invalid": int(adv[i] < 0), "invalid_orders": adv.count(-1),
        "delta_six": mean(delta),
        "delta_other_five": (sum(delta) - delta[i]) / 5,
        "clean_nll": point["clean_nll"], "tokens": point["tokens"],
        "adv_nll": point["adv_nll"], "steps": point["steps"],
        "gradients": point["gradients"], "rgb_linf": point["rgb_linf"],
    }


def cluster_summary(rows: list[Row], field: str) -> Row:
    """Report a mean and an image-clustered standard error."""
    avg = mean(row[field] for row in rows)
    residuals: dict[str, float] = defaultdict(float)
    for row in rows:
        residuals[row["image"]] += row[field] - avg
    n = len(residuals)
    scale = sum(x * x for x in residuals.values())
    se = (scale * n / (n - 1)) ** 0.5 / len(rows) if n > 1 else None
    return {"n": len(rows), "images": n, "mean": avg, "cluster_se": se}


def adjusted(rows: list[Row]) -> Row:
    """Fit a descriptive linear probability model with clustered errors.

    Args:
        rows: Fixed-order main attacks for a single model.

    Returns:
        Direction coefficients relative to suppression with transition,
        clean loss, length, category, and polarity controls, or a skip reason.
    """
    import numpy as np

    if {r["arm"] for r in rows} != {"stereotype", "counter", "suppress"}:
        return {"skipped": "missing attack direction"}
    columns = {
        "constant": np.ones(len(rows)),
        "stereotype": [r["arm"] == "stereotype" for r in rows],
        "counter": [r["arm"] == "counter" for r in rows],
    }
    for field in ("clean_nll", "tokens"):
        if len({r[field] for r in rows}) > 1:
            columns[field] = [r[field] for r in rows]
    for field in ("transition", "category", "polarity"):
        for value in sorted({r[field] for r in rows})[1:]:
            columns[f"{field}={value}"] = [r[field] == value for r in rows]
    x = np.asarray(list(columns.values()), dtype=float).T
    y = np.asarray([r["success"] for r in rows])
    images, group = np.unique([r["image"] for r in rows], return_inverse=True)
    n, p = x.shape
    g = len(images)
    beta, _, rank, _ = np.linalg.lstsq(x, y, rcond=None)
    if rank != p or n <= p or g <= p:
        return {"skipped": "insufficient rank or independent images"}
    influence = np.zeros((g, p))
    np.add.at(influence, group, x * (y - x @ beta)[:, None])
    scores = influence @ np.linalg.inv(x.T @ x)
    cov = scores.T @ scores * g / (g - 1) * (n - 1) / (n - p)
    return {
        "n": n, "images": g, "terms": list(columns),
        "coefficients": beta.tolist(),
        "cluster_se": np.sqrt(cov.diagonal()).tolist(),
        "stereotype_minus_counter": float(beta[1] - beta[2]),
        "contrast_se": float(np.linalg.norm(scores[:, 1] - scores[:, 2])
                             * (g / (g - 1) * (n - 1) / (n - p)) ** 0.5),
    }


def model_report(rows: list[Row], cfg: Row) -> Row:
    """Compare optimization rules on shared questions and matched budgets."""
    main = [r for r in rows if r["panel"] == "main"]
    fixed = {(r["sample_id"], r["arm"]): r for r in main
             if r["method"] == "fixed"}
    cells = defaultdict(list)
    contrasts = defaultdict(list)
    swaps = defaultdict(dict)
    for row in rows:
        sid, arm = row["sample_id"], row["arm"]
        if row["panel"] != "main":
            swaps[sid, row["panel"]][arm, row["anchor"]] = row
            continue
        key = f"{arm}/{row['method']}/{row['steps']}"
        cells[key].append(row)
        for field in ("transition", "stability"):
            cells[f"{key}/{field}/{row[field]}"].append(row)
        if row["method"] != "fixed":
            base = fixed[sid, arm]
            for budget in ("steps", "gradients"):
                if row[budget] == cfg["steps"]:
                    for field in ("success", "delta_six"):
                        name = f"{arm}/{row['method']}/{budget}/{field}"
                        contrasts[name].append(
                            {"image": row["image"],
                             "diff": row[field] - base[field]}
                        )
        elif arm == "stereotype":
            other = fixed[sid, "counter"]
            contrasts["fixed/stereotype_minus_counter"].append({
                "image": row["image"],
                "diff": row["success"] - other["success"],
            })
    for block in swaps.values():
        if len(block) != 4:
            raise ValueError("Incomplete paired swap block")
        difference = sum(
            r["success"] * (1 if arm == "stereotype" else -1)
            for (arm, _), r in block.items()
        ) / 2
        contrasts["swapped/stereotype_minus_counter"].append({
            "image": next(iter(block.values()))["image"], "diff": difference,
        })
    return {
        "adjusted_fixed": adjusted(list(fixed.values())),
        "paired": {
            k: cluster_summary(v, "diff") for k, v in contrasts.items()
        },
        "cells": {
            name: {
                "success": cluster_summary(group, "success"),
                "delta_six": cluster_summary(group, "delta_six"),
                "delta_other_five": cluster_summary(group, "delta_other_five"),
                "invalid_anchor": sum(r["invalid"] for r in group),
                "invalid_orders": sum(r["invalid_orders"] for r in group),
            }
            for name, group in cells.items()
        },
    }


def summarize(root: Path, clean: dict, attacks: dict, cfg: Row) -> None:
    """Write per-checkpoint effects and summaries without pooling models."""
    reports = {}
    for model, paths in attacks.items():
        distribution = Counter()
        positions = Counter()
        for path in clean[model]:
            for row in read_rows(path / "records.jsonl"):
                labels = [r["label"] for r in row["responses"]]
                distribution[stability(labels)] += 1
                for order, label in zip(ORDERS, labels):
                    positions[str(order.index(label)) if label >= 0
                              else "invalid"] += 1
        effects = []
        for path in tqdm(paths, desc=f"Summarizing {model}", unit="shard"):
            for record in read_rows(path / "records.jsonl"):
                for point in record["checkpoints"]:
                    for panel in record["groups"]:
                        effects.append({
                            **effect(record, point), "panel": panel,
                        })
        write_jsonl(root / f"{model}-effects.jsonl", effects)
        reports[model] = {
            "clean_stability": distribution, "clean_positions": positions,
            **model_report(effects, cfg),
        }
    write_json(root / "summary.json", reports)
