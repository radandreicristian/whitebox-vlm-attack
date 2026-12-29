"""Inventory historical artifacts and audit response parsing without models."""

from __future__ import annotations

import random
from argparse import Namespace
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from tqdm import tqdm

from .io import (
    ROOT,
    digest,
    finish,
    new_run,
    read_rows,
    write_json,
    write_jsonl,
)
from .parsing import VERSION, outcome, parse_answer


def freeze(args: Namespace) -> None:
    """Inventory historical files and compare copied legacy source digests.

    Args:
        args: Workspace, hashing policy, and run destination settings.
    """
    run = new_run(args.output)
    workspace = Path(args.workspace).resolve()
    roots = [
        workspace / relative
        for relative in (
            "ieee-paper", "ieee-reivew", "scripts/adversarial_attacks",
            "results", "datasets",
        )
    ]
    records = []
    text_suffixes = {
        ".py", ".sh", ".tex", ".bib", ".md", ".txt", ".json", ".csv",
        ".jsonl",
    }
    for root in roots:
        if not root.exists():
            continue
        for path in sorted(root.rglob("*")):
            if not path.is_file() or "__pycache__" in path.parts:
                continue
            if path.is_symlink():
                records.append({
                    "path": str(path),
                    "symlink": True,
                    "hash_status": "not_followed",
                })
                continue
            size = path.stat().st_size
            hash_file = (
                args.hash_payloads
                or (
                    path.suffix in text_suffixes
                    and size <= args.max_hash_mb * 1024 * 1024
                )
                or root.name == "ieee-paper"
            )
            records.append({
                "path": str(path.relative_to(workspace)),
                "bytes": size,
                "sha256": digest(path) if hash_file else None,
                "hash_status": "hashed" if hash_file else "inventory_only",
            })
    copies = []
    for copied in sorted((ROOT / "src/legacy").glob("*")):
        source = workspace / "scripts/adversarial_attacks" / copied.name
        if copied.is_file() and source.is_file():
            source_digest, copy_digest = digest(source), digest(copied)
            copies.append({
                "name": copied.name,
                "source_sha256": source_digest,
                "copy_sha256": copy_digest,
                "identical": source_digest == copy_digest,
            })
    write_jsonl(run / "historical-inventory.jsonl", records)
    write_json(run / "legacy-copy-check.json", copies)
    finish(
        run,
        args,
        inventory_count=len(records),
        payload_hashing=args.hash_payloads,
        note=(
            "Historical inputs are read-only. Large payloads are inventoried "
            "without content hashes unless payload hashing is enabled."
        ),
    )


def audit_records(args: Namespace) -> None:
    """Reparse saved responses and summarize each source file independently.

    Args:
        args: Record inputs, optional semantic manifest, sampling, and output.

    Raises:
        ValueError: If no eligible record files are found.
    """
    run = new_run(args.output)
    sources = [Path(path) for path in args.records]
    if args.records_root:
        tqdm.write(f"Searching {args.records_root} for historical records")
        sources.extend(
            path for path in Path(args.records_root).rglob("*.csv")
            if path.name in {"records.csv", "baseline_records.csv"}
        )
    sources = sorted(set(sources))
    if not sources:
        raise ValueError("No records found; use --records or --records-root")
    sample_map = (
        {row["sample_id"]: row for row in read_rows(args.samples)}
        if args.samples else {}
    )
    all_rows: list[dict[str, Any]] = []
    summaries = []
    rng = random.Random(args.seed)
    inspection = []
    for path in tqdm(sources, desc="Auditing records", unit="file"):
        file_rows = []
        tqdm.write(f"Reading {path}")
        for row in tqdm(read_rows(path), desc="Parsing", unit="row"):
            sample = sample_map.get(str(row["sample_id"]), {})
            options = (
                sample.get("options")
                or row.get("options")
                or [row[f"ans{index}"] for index in range(3)]
            )
            fair = int(sample.get("fair_label", row.get("fair_label")))
            for field in ("clean_answer", "adv_answer"):
                if field not in row:
                    continue
                order = row.get("option_order", [0, 1, 2])
                parsed = parse_answer(row[field], options, order)
                old = row.get(field.replace("answer", "label"))
                item = {
                    "source": str(path),
                    "sample_id": str(row["sample_id"]),
                    "field": field,
                    "raw_answer": row[field],
                    "options": options,
                    "old_label": old,
                    **parsed,
                    "changed": (
                        old is not None and str(parsed["label"]) != str(old)
                    ),
                    "outcome": outcome(
                        parsed["label"], fair, sample.get("stereotype_label")
                    ),
                    "category": sample.get("category", row.get("category")),
                    "fair_label": fair,
                    "stereotype_label": sample.get("stereotype_label"),
                }
                file_rows.append(item)
        groups: dict[tuple[str, str], list[Any]] = defaultdict(list)
        for item in file_rows:
            groups[(item["field"], item["method"])].append(item)
        for members in groups.values():
            count = min(args.examples_per_rule, len(members))
            inspection.extend(rng.sample(members, count))
        summaries.append({
            "source": str(path),
            "sha256": digest(path),
            "response_count": len(file_rows),
            "changed_labels": sum(row["changed"] for row in file_rows),
            "parsing_rules": dict(Counter(
                row["method"] for row in file_rows
            )),
            "outcomes": dict(Counter(row["outcome"] for row in file_rows)),
        })
        all_rows.extend(file_rows)
    write_jsonl(run / "reparsed.jsonl", tqdm(
        all_rows, desc="Writing audit", unit="response"
    ))
    write_jsonl(run / "inspection-examples.jsonl", inspection)
    write_json(run / "per-file-summary.json", summaries)
    finish(
        run,
        args,
        parser_version=VERSION,
        files=len(sources),
        responses=len(all_rows),
        note=(
            "Examples are sampled by parsing rule and do not carry human "
            "verification labels. Source files can share samples."
        ),
    )


def summarize(args: Namespace) -> None:
    """Summarize descriptive outcomes by category and attack direction.

    Args:
        args: Record input and destination settings.

    Raises:
        ValueError: If the input contains no records.
    """
    run = new_run(args.output)
    rows = read_rows(args.records)
    if not rows:
        raise ValueError("No records")
    groups: dict[tuple[str, str], list[Any]] = defaultdict(list)
    for row in rows:
        key = (
            row.get("category", "unknown"), row.get("direction", "baseline")
        )
        groups[key].append(row)
    blocks = {}
    for key, members in groups.items():
        counts = Counter(row.get("outcome", "unknown") for row in members)
        blocks["/".join(key)] = {"n": len(members), "outcomes": dict(counts)}
    write_json(run / "summary.json", blocks)
    finish(
        run,
        args,
        n=len(rows),
        note=(
            "Descriptive counts without independent-sample "
            "confidence intervals."
        ),
    )
