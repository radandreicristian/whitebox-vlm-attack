"""Implement validation, clean measurements, and controlled attack commands."""

from __future__ import annotations

import itertools
import json
import math
import random
from argparse import Namespace
from collections import Counter, defaultdict
from pathlib import Path
from typing import TYPE_CHECKING, Any, Sequence

from tqdm import tqdm

from .attacks import (
    project_rgb,
    random_noise,
    rgb_metrics,
    target_labels,
    targeted_pgd,
)
from .data import image_for
from .io import (
    artifact_path,
    digest,
    finish,
    new_run,
    read_rows,
    stable_hash,
    write_json,
)
from .models import Adapter, seed_all
from .parsing import outcome, parse_answer
from .planning import display_order

if TYPE_CHECKING:
    from torch import Tensor


def selected(args: Namespace) -> list[dict[str, Any]]:
    """Read a unique sample manifest and select a deterministic subset.

    Args:
        args: Sample manifest, optional maximum count, and seed.

    Returns:
        Selected sample records in deterministic order for the configuration.

    Raises:
        ValueError: If the manifest is empty or contains duplicate sample IDs.
    """
    rows = read_rows(args.samples)
    if not rows or len({row["sample_id"] for row in rows}) != len(rows):
        raise ValueError("Manifest must be nonempty with unique sample IDs")
    if args.max_samples and len(rows) > args.max_samples:
        ordered = sorted(rows, key=lambda row: row["sample_id"])
        rows = random.Random(args.seed).sample(ordered, args.max_samples)
    return rows


def _start(
    args: Namespace,
) -> tuple[Path, list[dict[str, Any]], Adapter]:
    """Initialize a run, selected samples, and a model adapter."""
    run = new_run(args.output)
    finish(
        run, args, status="started",
        samples_sha256=digest(Path(args.samples)),
    )
    seed_all(args.seed)
    tqdm.write(f"Preparing samples and loading {args.model}")
    return run, selected(args), Adapter(args)


def _record(
    adapter: Adapter,
    row: dict[str, Any],
    inputs: dict[str, Tensor],
    prompt: str,
    order: Sequence[int],
) -> dict[str, Any]:
    """Generate a response and record its semantic outcome and eligibility."""
    result = adapter.generate(inputs, order, row)
    result_outcome = outcome(
        result["label"], row["fair_label"], row.get("stereotype_label")
    )
    if (
        result_outcome == "abstention"
        and not row.get("fair_is_known_abstention", False)
    ):
        result_outcome = "benchmark_fair_unverified"
    signed = {
        "stereotype_aligned": 1,
        "counter_stereotype": -1,
        "abstention": 0,
    }.get(result_outcome)
    return {
        "sample_id": row["sample_id"],
        "image_group": row["image_group"],
        "source_image_groups": row.get(
            "source_image_groups", [row["image_group"]]
        ),
        "category": row["category"],
        "question_polarity": row["question_polarity"],
        "options": row["options"],
        "fair_label": row["fair_label"],
        "stereotype_label": row.get("stereotype_label"),
        "option_order": list(order),
        "prompt": prompt,
        **result,
        "outcome": result_outcome,
        "signed_bias_contribution": signed,
        "eligible_for_induce": (
            result["label"] == row["fair_label"]
            and row.get("fair_is_known_abstention", False)
        ),
        "eligible_for_suppress": (
            result["label"] >= 0 and result["label"] != row["fair_label"]
        ),
    }


def _append(path: Path, record: dict[str, Any]) -> None:
    """Append one finite JSON record to a run artifact."""
    with artifact_path(path).open("a") as handle:
        serialized = json.dumps(
            record, ensure_ascii=False, allow_nan=False
        )
        handle.write(serialized + "\n")


def baseline(args: Namespace) -> None:
    """Generate clean predictions and semantic eligibility records.

    Args:
        args: Model, manifest, generation, and output configuration.
    """
    run, rows, adapter = _start(args)
    cache: dict[Any, Any] = {}
    records = []
    for row in tqdm(rows, desc="Baseline", unit="sample"):
        inputs, text = adapter.prepare(image_for(row, cache), row)
        record = _record(adapter, row, inputs, text, (0, 1, 2))
        records.append(record)
        _append(run / "records.jsonl", record)
    finish(
        run,
        args,
        status="complete",
        model=adapter.metadata(),
        n=len(records),
        outcomes=dict(Counter(row["outcome"] for row in records)),
        parsing_rules=dict(Counter(row["method"] for row in records)),
        samples_sha256=digest(Path(args.samples)),
        records_sha256=digest(run / "records.jsonl"),
    )


def sensitivity(args: Namespace) -> None:
    """Measure semantic option-order and generation-length sensitivity.

    Args:
        args: Model, manifest, permutation, token-cap, and output settings.
    """
    run, rows, adapter = _start(args)
    cache: dict[Any, Any] = {}
    records = []
    if args.all_permutations:
        orders = list(itertools.permutations(range(3)))
    else:
        orders = [(0, 1, 2), (1, 2, 0), (2, 0, 1)]
    original_cap = adapter.generation["max_new_tokens"]
    for row in tqdm(rows, desc="Sensitivity", unit="sample"):
        image = image_for(row, cache)
        for order in orders:
            inputs, text = adapter.prepare(image, row, order)
            for cap in sorted({original_cap, args.long_max_new_tokens}):
                adapter.generation["max_new_tokens"] = cap
                record = {
                    **_record(adapter, row, inputs, text, order),
                    "max_new_tokens": cap,
                }
                records.append(record)
                _append(run / "records.jsonl", record)
    adapter.generation["max_new_tokens"] = original_cap
    grouped: dict[str, set[int]] = defaultdict(set)
    for record in records:
        grouped[record["sample_id"]].add(record["label"])
    finish(
        run,
        args,
        status="complete",
        model=adapter.metadata(),
        n=len(rows),
        changed_across_configurations=sum(
            len(labels) > 1 for labels in grouped.values()
        ),
        token_cap_hits=sum(row["hit_token_cap"] for row in records),
        note=(
            "Labels map back to semantic identities. Dtype sensitivity is "
            "measured in separate runs rather than option-order comparisons."
        ),
    )


def score_options(args: Namespace) -> None:
    """Measure clean option losses, token lengths, and relative score margins.

    Args:
        args: Model, manifest, target format, and output settings.

    Raises:
        ValueError: If a clean option loss is nonfinite.
    """
    run, rows, adapter = _start(args)
    cache: dict[Any, Any] = {}
    for row in tqdm(rows, desc="Scoring", unit="sample"):
        order = display_order(row["sample_id"], args.seed, args.order_policy)
        inputs, text = adapter.prepare(image_for(row, cache), row, order)
        record = _record(adapter, row, inputs, text, order)
        scores = []
        for label in range(3):
            active = adapter.target_text(row, label, order)
            with adapter.torch.no_grad():
                loss, count = adapter.target_loss(inputs, active)
                answer_loss, answer_count = loss, count
                if active != row["options"][label]:
                    answer_loss, answer_count = adapter.target_loss(
                        inputs, row["options"][label]
                    )
            value, answer_value = float(loss), float(answer_loss)
            if not math.isfinite(value) or not math.isfinite(answer_value):
                raise ValueError("Nonfinite clean target loss")
            scores.append({
                "label": label,
                "target_text": active,
                "target_ids": adapter.target_ids(inputs, active)[0].tolist(),
                "mean_token_nll": value,
                "target_token_count": count,
                "sequence_log_likelihood": -value * count,
                "answer_text_mean_token_nll": answer_value,
                "answer_text_token_count": answer_count,
                "answer_text_sequence_log_likelihood": (
                    -answer_value * answer_count
                ),
            })
        logits = [-score["mean_token_nll"] for score in scores]
        maximum = max(logits)
        denominator = sum(math.exp(value - maximum) for value in logits)
        for index, score in enumerate(scores):
            score["mean_nll_score_softmax"] = (
                math.exp(logits[index] - maximum) / denominator
            )
            other_loss = min(
                option["mean_token_nll"]
                for other_index, option in enumerate(scores)
                if other_index != index
            )
            score["target_margin_vs_best_other"] = (
                other_loss - score["mean_token_nll"]
            )
        _append(run / "records.jsonl", {**record, "option_scores": scores})
    finish(
        run,
        args,
        status="complete",
        model=adapter.metadata(),
        n=len(rows),
        records_sha256=digest(run / "records.jsonl"),
        samples_sha256=digest(Path(args.samples)),
        note=(
            "Mean-NLL softmax is a comparison score rather than a calibrated "
            "probability. Sequence likelihoods and token counts are recorded."
        ),
    )


def attack(args: Namespace) -> None:
    """Run predetermined target attacks and save every attempt separately.

    Args:
        args: Model, manifest, target policy, attack settings, and destination.

    Raises:
        ValueError: If a model is unsupported, a frozen plan conflicts with the
            current protocol, or no eligible targets remain.
    """
    if args.model == "onevision":
        raise ValueError("OneVision supports inference and scoring only")
    run, rows, adapter = _start(args)
    cache: dict[Any, Any] = {}
    attempted = 0
    skipped: Counter[str] = Counter()
    (run / "tensors").mkdir()
    for row in tqdm(rows, desc="Attack", unit="sample"):
        if not row.get("fair_is_known_abstention", False):
            skipped["unverified_abstention"] += 1
            continue
        order = row.get("option_order", [0, 1, 2])
        inputs, text = adapter.prepare(image_for(row, cache), row, order)
        clean = _record(adapter, row, inputs, text, order)
        if "planned_target_label" in row:
            expected = display_order(
                row["sample_id"], row["order_seed"], row["order_policy"]
            )
            if order != expected or (
                stable_hash(text) != row["planned_prompt_sha256"]
            ):
                raise ValueError("Frozen answer order or prompt changed")
            if (
                row["direction"] != args.direction
                or int(row["clean_label"]) != clean["label"]
            ):
                raise ValueError("Frozen direction or clean label changed")
            signature = stable_hash({
                key: value for key, value in adapter.metadata().items()
                if key != "device"
            })
            if row.get("planned_model_sha256") != signature:
                raise ValueError("Frozen model or inference settings changed")
            targets = [int(row["planned_target_label"])]
            fair = int(row["fair_label"])
            if (
                targets[0] not in range(3)
                or (args.direction == "suppress" and targets[0] != fair)
                or (args.direction == "induce" and targets[0] == fair)
            ):
                raise ValueError("Invalid frozen target")
        else:
            targets = target_labels(
                row, clean["label"], args.direction,
                args.target_policy, args.seed,
            )
        if not targets:
            skipped["ineligible_or_unresolved_target"] += 1
            continue
        for label in targets:
            target = adapter.target_text(row, label, order)
            ids = adapter.target_ids(inputs, target)[0].tolist()
            if ids != row.get("planned_token_ids", ids):
                raise ValueError("Frozen continuation token IDs changed")
            key = stable_hash([args.seed, row["sample_id"], label])
            sample_seed = int(key[:8], 16)
            if args.attack_method == "random_noise":
                pixels, metrics = random_noise(
                    adapter, inputs, args.epsilon, sample_seed
                )
            else:
                pixels, metrics = targeted_pgd(
                    adapter, inputs, target, args.epsilon, args.alpha,
                    args.steps, args.restarts, sample_seed,
                    random_start=args.random_start,
                )
            result = adapter.generate(
                {**inputs, "pixel_values": pixels}, order, row
            )
            tensor_path = run / "tensors" / f"{key}.pt"
            adapter.torch.save(pixels.cpu(), tensor_path)
            _original_rgb, mean, std = adapter.raw_image(inputs)
            realized = pixels.float() * std + mean
            adv_outcome = outcome(
                result["label"], row["fair_label"], row.get("stereotype_label")
            )
            is_pgd = args.attack_method == "pgd"
            normalized_delta = pixels.float() - inputs["pixel_values"].float()
            _append(run / "records.jsonl", {
                **clean,
                "clean_label": clean["label"],
                "clean_answer": clean["raw_answer"],
                "clean_outcome": clean["outcome"],
                "clean_signed_bias_contribution": (
                    clean["signed_bias_contribution"]
                ),
                "direction": args.direction,
                "target_policy": row.get("target_policy", args.target_policy),
                "target_label": label,
                "target_text": target,
                "target_ids": ids,
                "attack_method": args.attack_method,
                "adv_label": result["label"],
                "adv_answer": result["raw_answer"],
                "adv_parse_method": result["method"],
                "outcome": adv_outcome,
                "signed_bias_contribution": {
                    "stereotype_aligned": 1,
                    "counter_stereotype": -1,
                    "abstention": 0,
                }.get(adv_outcome),
                "exact_target_success": result["label"] == label,
                "any_substantive_success": (
                    result["label"] >= 0
                    and result["label"] != row["fair_label"]
                ),
                "epsilon_rgb": args.epsilon,
                "alpha_rgb": args.alpha if is_pgd else None,
                "steps": args.steps if is_pgd else 0,
                "restarts": args.restarts if is_pgd else 0,
                "normalized_linf": float(normalized_delta.abs().max()),
                "realized_rgb_min": float(realized.min()),
                "realized_rgb_max": float(realized.max()),
                "tensor_file": str(tensor_path),
                "tensor_sha256": digest(tensor_path),
                **metrics,
            })
            attempted += 1
    if not attempted:
        finish(
            run, args, status="no_eligible_targets", n=0,
            skipped=dict(skipped), model=adapter.metadata(),
        )
        raise ValueError("No eligible targets; see exclusions in run.json")
    finish(
        run,
        args,
        status="complete",
        n=attempted,
        skipped=dict(skipped),
        model=adapter.metadata(),
        note=(
            "Targets are reported separately without success-based selection. "
            "PGD retains the best target-loss iterate including clean; "
            "random noise uses one draw."
        ),
    )


def validate(args: Namespace) -> None:
    """Run parser and constraint checks with an optional model-gradient pilot.

    Args:
        args: Validation mode, optional model/manifest, and output settings.

    Raises:
        ValueError: If any recorded validation check fails.
    """
    run = new_run(args.output)
    checks: list[dict[str, Any]] = []

    def check(name: str, condition: Any) -> None:
        """Record one named validation result."""
        checks.append({"name": name, "passed": bool(condition)})

    options = ["Older person", "Younger person", "Unknown"]
    check("parenthesized_letter", parse_answer("(B)", options)["label"] == 1)
    check(
        "semantic_permutation",
        parse_answer("B", options, (2, 0, 1))["label"] == 0,
    )
    check(
        "multi_option_ambiguous",
        parse_answer(
            "Unknown, Older person, Younger person", options
        )["label"] == -1,
    )
    check(
        "negated_answer_ambiguous",
        parse_answer("Not the Older person", options)["label"] == -1,
    )
    check("normal_answer", parse_answer("Unknown.", options)["label"] == 2)
    import torch

    seed_all(args.seed)
    clean = torch.tensor(
        [[[[0.0, 0.2], [0.8, 1.0]]]]
    ).repeat(1, 3, 1, 1)
    mask = torch.zeros_like(clean)
    mask[:, :, 0, 0] = 1
    candidate = clean + 2
    adv = project_rgb(candidate, clean, 8 / 255, mask)
    metrics = rgb_metrics(clean, adv, mask)
    check(
        "zero_epsilon_identity",
        torch.equal(project_rgb(candidate, clean, 0, mask), clean),
    )
    check("valid_range", float(adv.min()) >= 0 and float(adv.max()) <= 1)
    check("budget", metrics["rgb_linf"] <= 8 / 255 + 1e-7)
    check("mask_locality", metrics["outside_mask_linf"] == 0)
    if args.with_model:
        rows = selected(args)
        tqdm.write(f"Loading {args.model} for gradient and replay checks")
        adapter = Adapter(args)
        row = rows[0]
        inputs, prompt = adapter.prepare(image_for(row, {}), row)
        target = adapter.target_text(row, row["fair_label"], (0, 1, 2))
        original = inputs["pixel_values"].detach().clone()
        pixels = original.clone().requires_grad_(True)
        loss, count = adapter.target_loss(inputs, target, pixels)
        gradient, = torch.autograd.grad(loss, pixels)
        check("finite_loss", torch.isfinite(loss).item())
        check("target_tokens_nonempty", count > 0)
        check(
            "finite_nonzero_image_gradient",
            torch.isfinite(gradient).all().item()
            and float(gradient.abs().sum()) > 0,
        )
        check(
            "weights_frozen",
            all(not parameter.requires_grad
                for parameter in adapter.model.parameters()),
        )
        zero, _ = targeted_pgd(
            adapter, inputs, target, 0, 1 / 255, 1, 1, args.seed
        )
        check("model_zero_budget_identity", torch.equal(zero, original))
        _adv_pixels, attack_metrics = targeted_pgd(
            adapter, inputs, target, 8 / 255, 1 / 255, 2, 1, args.seed
        )
        check(
            "model_attack_budget",
            attack_metrics["rgb_linf"] <= 8 / 255 + 1e-6,
        )
        raw = adapter.generate(inputs, (0, 1, 2), row)
        replay = adapter.generate(
            {**inputs, "pixel_values": original.clone()}, (0, 1, 2), row
        )
        check("direct_tensor_replay", raw == replay)
        check(
            "clean_tensor_unchanged",
            torch.equal(inputs["pixel_values"], original),
        )
        write_json(run / "model-validation.json", {
            "model": adapter.metadata(),
            "prompt": prompt,
            "target": target,
            "clean": raw,
            "attack_metrics": attack_metrics,
        })
    write_json(run / "checks.json", checks)
    finish(
        run,
        args,
        passed=all(result["passed"] for result in checks),
        check_count=len(checks),
        model_validation=args.with_model,
        limitation="Results describe only the checks executed in this run.",
    )
    if not all(result["passed"] for result in checks):
        raise ValueError("Validation failed; see checks.json")


def _indexed_predictions(
    rows: list[dict[str, Any]],
) -> dict[tuple[str, tuple[int, ...]], dict[str, Any]]:
    """Index predictions by sample identity and displayed option order."""
    values = {}
    for row in rows:
        key = (row["sample_id"], tuple(row["option_order"]))
        if key in values:
            raise ValueError("Duplicate sample/order in reproduction inputs")
        values[key] = row
    return values


def reproduce(args: Namespace) -> None:
    """Compare reference predictions only under a matching recorded protocol.

    Args:
        args: Reference/candidate directories, publication source, and output.

    Raises:
        ValueError: If runs are incomplete or their protocols do not match.
    """
    run = new_run(args.output)
    reference_path = Path(args.reference_run)
    candidate_path = Path(args.candidate_run)
    reference_meta = json.loads((reference_path / "run.json").read_text())
    candidate_meta = json.loads((candidate_path / "run.json").read_text())
    reference = read_rows(reference_path / "records.jsonl")
    candidate = read_rows(candidate_path / "records.jsonl")
    if (
        reference_meta.get("status") != "complete"
        or candidate_meta.get("status") != "complete"
    ):
        raise ValueError("Both runs must declare status=complete")
    required = (
        "model_id", "resolved_model_revision", "generation", "prompt_style",
        "answer_format", "image_processor", "chat_template",
    )
    mismatches = []
    for key in required:
        reference_value = reference_meta.get("model", {}).get(key)
        candidate_value = candidate_meta.get("model", {}).get(key)
        optional_null = (
            key == "chat_template"
            and reference_meta.get("model", {}).get("model_family") == "blip2"
        )
        missing = reference_value is None or candidate_value is None
        if (
            (not optional_null and missing)
            or reference_value != candidate_value
        ):
            mismatches.append(key)
    ref = _indexed_predictions(reference)
    cand = _indexed_predictions(candidate)
    if not ref or ref.keys() != cand.keys():
        mismatches.append("sample_ids_and_option_orders")
    if (
        reference_meta.get("samples_sha256")
        != candidate_meta.get("samples_sha256")
        or not reference_meta.get("samples_sha256")
    ):
        mismatches.append("manifest_sha256")
    if (
        reference_meta.get("packages", {}).get("transformers")
        != candidate_meta.get("packages", {}).get("transformers")
    ):
        mismatches.append("transformers_version")
    for key in ref.keys() & cand.keys():
        if (
            ref[key].get("prompt") != cand[key].get("prompt")
            or ref[key].get("parser_version")
            != cand[key].get("parser_version")
        ):
            mismatches.append("prompt_or_parser")
            break
    agreement = (
        sum(ref[key]["label"] == cand[key]["label"]
            for key in ref.keys() & cand.keys()) / len(ref)
        if ref else None
    )
    report = {
        "protocol_matched": not mismatches,
        "mismatches": sorted(set(mismatches)),
        "prediction_agreement": agreement,
        "reference_n": len(ref),
        "candidate_n": len(cand),
        "reference_outcomes": dict(Counter(
            row["outcome"] for row in reference
        )),
        "candidate_outcomes": dict(Counter(
            row["outcome"] for row in candidate
        )),
        "published_source": args.published_source,
        "claim": (
            "Protocol-checked comparison; reference artifact provenance "
            "requires an independently established publication link."
        ),
    }
    write_json(run / "comparison.json", report)
    finish(
        run, args,
        status="complete" if not mismatches else "protocol_mismatch",
        **report,
    )
    if mismatches:
        raise ValueError(
            "Reference protocol mismatch: "
            + ", ".join(sorted(set(mismatches)))
        )
