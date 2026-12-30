"""Development diagnostics for parsing and causal option scoring."""

from __future__ import annotations

import itertools
import re
from argparse import Namespace
from collections import Counter
from pathlib import Path
from statistics import mean
from typing import Any

from tqdm import tqdm

from .data import image_for
from .experiments import _append, _record, _start
from .io import digest, finish, new_run, read_rows, write_jsonl
from .parsing import normalize, parse_answer

Row = dict[str, Any]


def candidate(row: Row) -> tuple[int, str]:
    """Accept only complete answer wrappers or agreeing letter/text pairs."""
    options = row["options"]
    order = row["option_order"]
    raw = row["raw_answer"]
    strict = parse_answer(raw, options, order)
    if strict["label"] >= 0:
        return strict["label"], strict["method"]
    text = normalize(raw)
    if not text:
        return -1, "empty"
    if strict["method"] in {"invalid_options", "ambiguous_multiple_options"}:
        return -1, strict["method"]
    for index, option in enumerate(options):
        value = normalize(option)
        if text in {f"the answer: {value}", f"answer is: {value}",
                    f"the answer is: {value}", f"my answer is {value}"}:
            return index, "full_wrapper"
    match = re.fullmatch(
        r"(?:option )?\(?([abc])(?:\)[.:]?|[.:-])\s+(.+)", text
    )
    if match:
        index = order[ord(match[1]) - ord("a")]
        if normalize(options[index]) == match[2]:
            return index, "agreeing_letter_text"
        return -1, "letter_text_mismatch"
    return -1, strict["method"]


def parser_report(args: Namespace) -> None:
    """Summarize strict and candidate parses per source and token cap."""
    run = new_run(args.output)
    summaries = []
    for path in map(Path, args.records):
        tqdm.write(f"Reading {path}")
        groups: dict[Any, Counter[str]] = {}
        failures = []
        for row in tqdm(read_rows(path), desc=path.parent.name, unit="reply"):
            cap = row.get("max_new_tokens")
            stats = groups.setdefault(cap, Counter())
            strict = parse_answer(
                row["raw_answer"], row["options"], row["option_order"]
            )
            label, rule = candidate(row)
            stats["total"] += 1
            stats["saved_label_changes"] += strict["label"] != row["label"]
            stats["strict_valid"] += strict["label"] >= 0
            stats["candidate_valid"] += label >= 0
            stats[rule] += 1
            if strict["label"] < 0:
                failures.append({
                    **row, "source": str(path), "strict": strict,
                    "candidate_label": label, "diagnostic_rule": rule,
                })
        index = len(summaries)
        write_jsonl(run / f"failures-{index}.jsonl", failures)
        summaries.append({
            "source": str(path), "sha256": digest(path),
            "by_cap": {str(k): dict(v) for k, v in groups.items()},
        })
    finish(run, args, status="complete", reports=summaries)


def suffix(prompt: list[int], full: list[int]) -> list[int]:
    """Extract a continuation only when the prompt is an exact prefix."""
    if full[:len(prompt)] != prompt or len(full) <= len(prompt):
        raise ValueError("Unstable prompt boundary or empty continuation")
    return full[len(prompt):]


def reference_losses(adapter: Any, inputs: Row, ids: Any) -> list[float]:
    """Score each next token independently with no future tokens present."""
    torch = adapter.torch
    losses = []
    for i in range(ids.shape[1]):
        batch = dict(inputs)
        if getattr(adapter, "seq2seq", False):
            batch["decoder_input_ids"] = ids.new_tensor(
                [[adapter.decoder_start, *ids[0, :i].tolist()]]
            )
        else:
            batch["input_ids"] = torch.cat(
                (inputs["input_ids"], ids[:, :i]), dim=1
            )
            if "attention_mask" in inputs:
                batch["attention_mask"] = torch.cat(
                    (inputs["attention_mask"], torch.ones_like(ids[:, :i])),
                    dim=1,
                )
        logits = adapter.model(**batch, return_dict=True).logits
        loss = torch.nn.functional.cross_entropy(
            logits[:, -1].float(), ids[:, i]
        )
        losses.append(float(loss))
    return losses


def score(adapter: Any, inputs: Row, image: Any, prompt: str,
          target: str, audit: bool) -> Row:
    """Score the exact processor continuation, optionally auditing PGD IDs."""
    torch = adapter.torch
    if adapter.seq2seq:
        continuation = adapter.processor.tokenizer.encode(
            target, add_special_tokens=False
        )
    else:
        full = adapter.processor(
            images=image.convert("RGB"), text=prompt + " " + target,
            return_tensors="pt",
        ).input_ids[0].tolist()
        continuation = suffix(inputs["input_ids"][0].tolist(), full)
    ids = inputs["input_ids"].new_tensor([continuation])
    original = adapter.target_ids(inputs, target)
    same = torch.equal(ids, original)
    logits = adapter.target_logits(inputs, ids)
    losses = torch.nn.functional.cross_entropy(
        logits[0], ids[0], reduction="none"
    ).tolist()
    result = {
        "target": target, "joint_ids": continuation,
        "attack_ids": original[0].tolist(), "ids_match": same,
        "token_nll": losses, "mean_token_nll": mean(losses),
        "sequence_log_likelihood": -sum(losses),
    }
    if audit:
        ref = reference_losses(adapter, inputs, ids)
        old, _ = adapter.target_loss(inputs, target)
        result.update(
            reference_nll=ref, attack_mean_nll=float(old),
            attack_reference_error=abs(float(old) - mean(ref)),
            max_abs_error=max(abs(a - b) for a, b in zip(ref, losses)),
            joint_tokens=adapter.processor.tokenizer.convert_ids_to_tokens(
                continuation
            ),
        )
    return result


def winner(scores: list[float]) -> int | None:
    """Return a unique semantic minimum, excluding exact ties."""
    best = min(scores)
    return scores.index(best) if scores.count(best) == 1 else None


def measure(args: Namespace) -> None:
    """Audit the active objective or compare joint NLL across six orders."""
    audit = args.command == "token-audit"
    run, rows, adapter = _start(args)
    cache: dict[Any, Any] = {}
    counts: Counter[str] = Counter()
    worst = 0.0
    orders = list(itertools.permutations(range(3)))
    if audit:
        orders = orders[:1]
    with adapter.torch.no_grad(), tqdm(
        total=len(rows) * len(orders), desc=args.command, unit="order"
    ) as bar:
        for row in rows:
            image = image_for(row, cache)
            winners = []
            generated = []
            for order in orders:
                inputs, prompt = adapter.prepare(image, row, order)
                record = _record(adapter, row, inputs, prompt, order)
                scores = []
                for label in range(3):
                    target = adapter.target_text(row, label, order)
                    item = score(adapter, inputs, image, prompt, target, audit)
                    counts["targets"] += 1
                    counts["id_mismatches"] += not item["ids_match"]
                    if audit:
                        error = max(
                            item["max_abs_error"],
                            item["attack_reference_error"],
                        )
                        worst = max(worst, error)
                        counts["errors_above_0.05"] += (
                            error > 0.05
                        )
                    scores.append({"label": label, **item})
                best = winner([s["mean_token_nll"] for s in scores])
                winners.append(best)
                generated.append(record["label"])
                counts["ties"] += best is None
                counts["first_position_wins"] += best == order[0]
                if best is not None and record["label"] >= 0:
                    counts["comparable"] += 1
                    counts["agreement"] += best == record["label"]
                _append(run / "records.jsonl", {
                    **record, "scores": scores, "joint_winner": best,
                })
                bar.update()
            if not audit:
                counts["stable_joint_winner"] += (
                    None not in winners and len(set(winners)) == 1
                )
                counts["stable_valid_generation"] += (
                    -1 not in generated and len(set(generated)) == 1
                )
    summary: Row = dict(counts)
    if audit:
        summary["max_abs_token_nll_error"] = worst
    finish(
        run, args, status="complete", model=adapter.metadata(),
        samples_sha256=digest(args.samples), n=len(rows), summary=summary,
    )
    tqdm.write(str(summary))
