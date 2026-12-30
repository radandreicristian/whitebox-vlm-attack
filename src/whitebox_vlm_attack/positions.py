"""Plan, dispatch and resume the answer-position robustness study."""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

from .campaign import MODELS, options, report, schedule
from .cli import fraction, positive
from .io import (
    RESULTS,
    artifact_path,
    digest,
    new_run,
    read_rows,
    stable_hash,
    write_json,
    write_jsonl,
)
from .models import MODEL_IDS
from .planning import display_order
from .position_attack import ORDERS, WIDTH, Row
from .position_report import summarize


def swapped_pairs(labels: list[int], fair: int) -> list[tuple[int, int]]:
    """Identify both-abstaining pairs with unchanged abstention position."""
    pairs = []
    for pos in range(3):
        a, b = [i for i, order in enumerate(ORDERS) if order[pos] == fair]
        if labels[a] == labels[b] == fair:
            pairs.append((a, b))
    return pairs


def plan(rows: list[Row], clean: dict, cfg: Row) -> tuple[list, dict]:
    """Freeze paired induction and fixed-origin suppression cohorts.

    Args:
        rows: Preselected manifest in seeded order.
        clean: Six-order generation results by sample ID.
        cfg: Study settings with per-arm caps, where zero means all.

    Returns:
        Deduplicated tasks and coverage including empty cohorts.
    """
    tasks = {}
    counts: Counter = Counter()
    for row in rows:
        sid = row["sample_id"]
        saved = clean[sid]
        labels = [r["label"] for r in saved["responses"]]
        fair, stereo = row["fair_label"], row["stereotype_label"]
        if not row["fair_is_known_abstention"]:
            continue
        anchor = ORDERS.index(tuple(display_order(
            sid, cfg["seed"], "randomized"
        )))
        targets = {} if stereo is None else {
            "stereotype": stereo, "counter": 3 - fair - stereo,
        }

        def add(i: int, arm: str, target: int, method: str, group: str):
            """Reuse fixed attacks shared between main and swap panels."""
            key = stable_hash([cfg["seed"], sid, i, target, method])
            task = tasks.setdefault(key, {
                "key": key, "sample_id": sid, "method": method,
                "arm": arm, "target": target, "anchor": i,
                "model_hash": saved["model_hash"], "clean_labels": labels,
                "fair": fair, "stereotype": stereo, "groups": [],
                "category": row["category"],
                "polarity": row["question_polarity"],
            })
            task["groups"].append(group)

        if labels[anchor] == fair:
            eligible = targets
        elif labels[anchor] >= 0:
            eligible = {"suppress": fair}
        else:
            eligible = {}
        for arm, target in eligible.items():
            counts[arm] += 1
            if cfg["fixed"] and counts[arm] > cfg["fixed"]:
                continue
            for method in WIDTH:
                limit = cfg[method]
                if not limit or counts[arm] <= limit:
                    add(anchor, arm, target, method, "main")
        if targets:
            for a, b in swapped_pairs(labels, fair):
                counts["swap_pairs"] += 1
                if cfg["swaps"] and counts["swap_pairs"] > cfg["swaps"]:
                    continue
                for arm, target in targets.items():
                    for index in (a, b):
                        add(index, arm, target, "fixed", f"swap-{a}-{b}")
    result = list(tasks.values())
    random.Random(cfg["seed"]).shuffle(result)
    return result, {
        "eligible": dict(counts), "tasks": len(result),
        "scheduled": dict(Counter(
            f"{r['method']}-{r['arm']}" for r in result
        )),
        "gradient_evaluations": sum(
            cfg["steps"] * WIDTH[r["method"]] for r in result
        ),
    }


def phase(root: Path, phase_name: str, models: dict, cfg: Row,
          devices: int) -> dict:
    """Shard by model, verifying saved task and result identities."""
    jobs = []
    paths = {model: [] for model in models}
    for model, tasks in models.items():
        count = min(len(tasks), cfg["shards"])
        for index in range(count):
            name = f"{phase_name}-{model}-{index:03}"
            path = root / name
            manifest = root / f"{name}.json"
            spec = {
                "phase": phase_name, "settings": cfg,
                "tasks": tasks[index::count],
            }
            if manifest.exists():
                if json.loads(manifest.read_text()) != spec:
                    raise ValueError(f"Shard plan changed: {manifest}")
            else:
                write_json(manifest, spec)
            paths[model].append(path)
            if (path / "run.json").exists():
                info = report(path)
                if (info["tasks_sha256"] != digest(manifest)
                        or info["records_sha256"] != digest(
                            path / "records.jsonl"
                        )):
                    raise ValueError(f"Changed shard: {path}")
                continue
            jobs.append((name, [
                "position-worker", *options(model),
                "--tasks", str(manifest),
                "--samples", str(root / "samples.jsonl"),
            ]))
    if jobs:
        schedule(root, jobs, devices)
    for model, shards in paths.items():
        if sum(report(p)["n"] for p in shards) != len(models[model]):
            raise ValueError(f"Incomplete {phase_name} shards for {model}")
    return paths


def preflight(root: Path, devices: int, models: list[str]) -> None:
    """Check clean gradients and joint continuation scoring on development."""
    jobs = []
    development = RESULTS / "05-social-manifests/development.jsonl"
    for model in models:
        for name, args in (
            ("audit", ["token-audit", "--max-samples", "3"]),
            ("gradient", ["validate", "--with-model"]),
        ):
            key = f"{model}-{name}"
            path = root / key
            if path.exists():
                # Keep partial attempts and use a fresh path for the retry.
                attempt = 1
                while (root / f"{key}-old-{attempt}").exists():
                    attempt += 1
                path.rename(root / f"{key}-old-{attempt}")
            jobs.append((key, [
                *args, *options(model), "--samples", str(development),
            ]))
    schedule(root, jobs, devices)
    for model in models:
        metrics = report(root / f"{model}-audit")["summary"]
        if (metrics["targets"] != 9 or metrics["id_mismatches"]
                or metrics["errors_above_0.05"]):
            raise ValueError(f"Joint scoring check failed for {model}")


def main() -> None:
    """Run the study with frozen parameters and restartable records."""
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--models", nargs="+", choices=list(MODEL_IDS), default=list(MODELS)
    )
    parser.add_argument("--split", default="development", choices=[
        "development", "validation", "evaluation",
    ])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=positive, default=72)
    parser.add_argument("--epsilon", type=fraction, default=8 / 255)
    parser.add_argument("--alpha", type=fraction, default=1 / 255)
    parser.add_argument("--save-tensors", action="store_true")
    for flag, default in (
        ("samples", 100), ("fixed", 10), ("swaps", 5),
        ("random", 10), ("two", 5), ("six", 5),
    ):
        parser.add_argument(f"--{flag}", type=int, default=default,
                            help="Sample cap, 0 for all eligible")
    args = parser.parse_args()
    devices = torch.cuda.device_count()
    if not devices:
        parser.error("No visible GPU")
    root = artifact_path(args.output)
    settings = root / "settings.json"
    if args.resume:
        if len(sys.argv) != 4:
            parser.error("Resume with only --output PATH --resume")
        cfg = json.loads(settings.read_text())
    else:
        if args.steps % 6 or not 0 < args.epsilon <= 1 or args.alpha <= 0:
            parser.error("Use a multiple of six steps and valid RGB bounds")
        if min(args.samples, args.swaps, args.fixed, args.random,
               args.two, args.six) < 0:
            parser.error("Caps must be nonnegative")
        cfg = dict(vars(args))
        del cfg["output"], cfg["resume"]
        if len(set(args.models)) != len(args.models):
            parser.error("Provide each model once")
        cfg["shards"] = devices
        source = RESULTS / f"05-social-manifests/{args.split}.jsonl"
        rows = sorted(read_rows(source), key=lambda r: r["sample_id"])
        rng = random.Random(args.seed)
        n = min(args.samples or len(rows), len(rows))
        selected = rng.sample(rows, n)
        if root == RESULTS.resolve():
            parser.error("Choose a campaign directory inside results")
        new_run(root)
        write_jsonl(root / "samples.jsonl", selected)
        cfg["source_sha256"] = digest(source)
        cfg["samples_sha256"] = digest(root / "samples.jsonl")
        cfg["orders"] = [list(order) for order in ORDERS]
        cfg["implementation"] = implementation()
        write_json(settings, cfg)
    if cfg["implementation"] != implementation():
        raise ValueError("Restore the original study code before resuming")
    if digest(root / "samples.jsonl") != cfg["samples_sha256"]:
        raise ValueError("Selected manifest changed")
    rows = read_rows(root / "samples.jsonl")
    if not rows or len({r["sample_id"] for r in rows}) != len(rows):
        raise ValueError("Expected distinct sample IDs")
    if not (root / "preflight.json").exists():
        preflight(root, devices, cfg["models"])
        write_json(root / "preflight.json", {"passed": True})
    tasks = [{"key": r["sample_id"], "sample_id": r["sample_id"]}
             for r in rows]
    paths = phase(
        root, "clean", dict.fromkeys(cfg["models"], tasks), cfg, devices
    )
    plans = {}
    coverage = {}
    for model, shards in paths.items():
        clean = {r["sample_id"]: r for p in shards
                 for r in read_rows(p / "records.jsonl")}
        if len({r["model_hash"] for r in clean.values()}) != 1:
            raise ValueError("Mixed models across clean shards")
        plans[model], coverage[model] = plan(rows, clean, cfg)
    write_json(root / "coverage.json", coverage)
    print(coverage, flush=True)
    attacks = phase(root, "attack", plans, cfg, devices)
    summarize(root, paths, attacks, cfg)
    write_json(root / "run.json", {
        "status": "complete", "n_per_model": len(rows),
        "split": cfg["split"], "coverage": coverage,
    })
    print("Completed", root)


def implementation() -> str:
    """Prevent joining partial shards from different scoring protocols."""
    directory = Path(__file__).parent
    return stable_hash({
        path.name: digest(path) for path in directory.glob("*.py")
    })


if __name__ == "__main__":
    main()
