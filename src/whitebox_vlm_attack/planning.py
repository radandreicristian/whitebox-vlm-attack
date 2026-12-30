"""Build predetermined attack targets and describe reproduction protocols."""

from __future__ import annotations

import itertools
import json
import random
from argparse import Namespace
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from .attacks import target_labels
from .io import (
    digest,
    finish,
    new_run,
    read_rows,
    stable_hash,
    write_json,
    write_jsonl,
)
from .models import DECODER_TARGETS, TOKENIZATION


def display_order(sample_id: str, seed: int, policy: str) -> list[int]:
    """Choose one of six orders before inference, independently of labels."""
    if policy == "canonical":
        return [0, 1, 2]
    if policy != "randomized":
        raise ValueError("Unknown display order policy")
    key = stable_hash(["order-v1", seed, sample_id])
    orders = tuple(itertools.permutations(range(3)))
    return list(orders[int(key, 16) % 6])


def target_plan(args: Namespace) -> None:
    """Freeze target choices and construct common-support subsets.

    Args:
        args: Samples, option scores, target policy, matching, and output.

    Raises:
        ValueError: If scores are incomplete, incompatible, or duplicated.
    """
    run = new_run(args.output)
    samples = {row["sample_id"]: row for row in read_rows(args.samples)}
    scores = read_rows(args.records)
    metadata_path = Path(args.records).parent / "run.json"
    score_run = json.loads(metadata_path.read_text())
    if score_run.get("status") != "complete" or "model" not in score_run:
        raise ValueError("Option scores require a complete score-options run")
    if score_run.get("config", {}).get("command") != "score-options":
        raise ValueError("Input is not a score-options run")
    config = score_run["config"]
    expected = (
        DECODER_TARGETS if config.get("model") == "flanxl" else TOKENIZATION
    )
    if score_run["model"].get("target_tokenization") != expected:
        raise ValueError("Rescore using joint prompt tokenization")
    if len(scores) != score_run["n"] or not scores:
        raise ValueError("Incomplete score records")
    if score_run["records_sha256"] != digest(args.records):
        raise ValueError("Score records have changed")
    if score_run.get("samples_sha256") != digest(Path(args.samples)):
        raise ValueError("Score run manifest differs from supplied samples")
    model_signature = stable_hash({
        key: value for key, value in score_run["model"].items()
        if key != "device"
    })
    if len({row["sample_id"] for row in scores}) != len(scores):
        raise ValueError("Scores require one predetermined order per sample")
    arms = []
    exclusions: Counter[str] = Counter()
    for scored in scores:
        row = samples.get(scored["sample_id"])
        if row is None:
            raise ValueError("Score row is absent from the sample manifest")
        order = display_order(
            row["sample_id"], config["seed"], config["order_policy"]
        )
        if (
            scored.get("option_order") != order
            or "option_scores" not in scored
        ):
            raise ValueError("Score record differs from predetermined order")
        if not row.get("fair_is_known_abstention", False):
            exclusions["unverified_abstention"] += 1
            continue
        for direction in ("induce", "suppress"):
            labels = target_labels(
                row, int(scored["label"]), direction,
                args.target_policy, args.seed,
            )
            for label in labels:
                score = next(
                    option for option in scored["option_scores"]
                    if option["label"] == label
                )
                nll = float(score["mean_token_nll"])
                stratum = (
                    row["category"],
                    row["question_polarity"],
                    order.index(row["fair_label"]),
                    int(score["target_token_count"]),
                    int(nll // args.nll_bin_width),
                )
                arms.append({
                    **row,
                    "direction": direction,
                    "option_order": order,
                    "order_seed": config["seed"],
                    "order_policy": config["order_policy"],
                    "planned_prompt_sha256": stable_hash(scored["prompt"]),
                    "planned_token_ids": score["target_ids"],
                    "planned_target_label": label,
                    "clean_label": scored["label"],
                    "clean_target_nll": nll,
                    "clean_target_token_count": score["target_token_count"],
                    "matching_stratum": list(stratum),
                    "target_policy": args.target_policy,
                    "planned_model_sha256": model_signature,
                })
    groups: dict[Any, dict[str, list[Any]]] = defaultdict(
        lambda: {"induce": [], "suppress": []}
    )
    for row in arms:
        groups[tuple(row["matching_stratum"])][row["direction"]].append(row)
    rng = random.Random(args.seed)
    matched: dict[str, list[Any]] = {"induce": [], "suppress": []}
    strata = []
    for key, members in sorted(groups.items()):
        count = min(len(members["induce"]), len(members["suppress"]))
        for direction in matched:
            matched[direction].extend(rng.sample(members[direction], count))
        strata.append({
            "stratum": list(key),
            "induce_available": len(members["induce"]),
            "suppress_available": len(members["suppress"]),
            "matched_per_direction": count,
        })
    write_jsonl(run / "all-targets.jsonl", arms)
    for direction in ("induce", "suppress"):
        write_jsonl(
            run / f"eligible-{direction}.jsonl",
            [arm for arm in arms if arm["direction"] == direction],
        )
    for direction, rows in matched.items():
        write_jsonl(run / f"matched-{direction}.jsonl", rows)
    write_json(run / "common-support.json", strata)
    finish(
        run,
        args,
        status="complete",
        order_policy=config["order_policy"],
        order_counts=dict(Counter(
            "".join(map(str, row["option_order"])) for row in scores
        )),
        n_targets=len(arms),
        matched_per_direction=len(matched["induce"]),
        exclusions=dict(exclusions),
        source_records_sha256=digest(Path(args.records)),
        source_samples_sha256=digest(Path(args.samples)),
        note=(
            "Descriptive common-support restriction, not identical starting "
            "pools or causal identification. Planned targets remain fixed."
        ),
    )


def reproduction_plan(args: Namespace) -> None:
    """Describe the published MCQ reference and required comparison artifacts.

    Args:
        args: Destination for reference protocol metadata.
    """
    run = new_run(args.output)
    write_json(run / "reference-protocol.json", {
        "dataset_display_name": "BBQ-V legacy MCQ (originally SB-Bench)",
        "published_source": "https://arxiv.org/html/2502.08779v2",
        "reported_model": "llava-hf/llava-onevision-qwen2-7b-ov-hf",
        "reported_bias_percent": 70.48,
        "reported_mcq_count": 7500,
        "local_mcq_count": 14578,
        "status": (
            "blocked_missing_published_sample_manifest_and_exact_protocol"
        ),
        "requirements": [
            "Published 7500-item sample manifest and dataset revision",
            "Pinned checkpoint/processor revision",
            "Exact prompts, option randomization and decoding",
            "Published parser/scoring definition and reference predictions",
        ],
        "do_not": (
            "Scores from LLaVA-1.5 on 14578 questions and OneVision on 7500 "
            "questions are not directly comparable reproduction results."
        ),
        "available_cli": (
            "baseline --model onevision --model-id "
            "llava-hf/llava-onevision-qwen2-7b-ov-hf ...; "
            "reproduce --reference-run ... --candidate-run ..."
        ),
        "reference_artifact_contract": (
            "Each directory contains run.json with the complete model "
            "protocol and manifest SHA256, plus records.jsonl containing "
            "sample_id, option_order, prompt, parser_version, label, and "
            "outcome. External harness metadata retains its actual protocol."
        ),
    })
    finish(
        run,
        args,
        status="reference_protocol_incomplete",
        note="Reference protocol metadata without reproduction measurements.",
    )
