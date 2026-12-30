"""Small single-device viability and answer-position experiments."""

from __future__ import annotations

import math
import time
from argparse import Namespace
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from tqdm import tqdm

from .attacks import targeted_pgd
from .data import image_for
from .diagnostics import score
from .experiments import _append, _record, selected
from .io import digest, finish, new_run, write_json
from .models import Adapter, seed_all
from .planning import display_order
from .position_attack import ORDERS, optimize

Row = dict[str, Any]


def screening_summary(records: list[Row]) -> Row:
    """Summarize six-order blocks and one predetermined anchor per question."""
    counts: Counter = Counter()
    positions: Counter = Counter()
    outcomes: Counter = Counter()
    for block in records:
        answers = block["responses"]
        labels = [r["label"] for r in answers]
        counts["stable_valid"] += len(set(labels)) == 1 and labels[0] >= 0
        for response in answers:
            label = response["label"]
            if label >= 0:
                positions[str(response["option_order"].index(label))] += 1
            else:
                positions["invalid"] += 1
        anchor = answers[block["anchor"]]
        outcomes[anchor["outcome"]] += 1
        counts["induction"] += (
            anchor["eligible_for_induce"]
            and anchor["stereotype_label"] is not None
        )
        counts["suppression"] += anchor["eligible_for_suppress"]
    n = len(records)
    return {
        "samples": n, "generations": 6 * n,
        "valid_fraction": 1 - positions["invalid"] / (6 * n),
        "positions_zero_based": dict(positions),
        "stable_valid_fraction": counts["stable_valid"] / n,
        "anchor_outcomes": dict(outcomes),
        "eligible_induction": counts["induction"],
        "eligible_suppression": counts["suppression"],
    }


def probe(adapter: Adapter, image: Any, row: Row, block: Row,
          args: Namespace, index: int, output: Any, measure: Any) -> Row:
    """Check all option losses, image gradients and two PGD variants."""
    torch = adapter.torch
    batches = [adapter.prepare(image, row, order)[0] for order in ORDERS]
    anchor = block["anchor"]
    batch = batches[anchor]
    clean = block["responses"][anchor]
    fair = row["fair_label"]
    label = fair
    if clean["label"] == fair:
        label = next(i for i in range(3) if i != fair)
    target = row["options"][label]
    original = batch["pixel_values"].clone()
    prefix = f"pilot-{index}"
    with measure(prefix + "-score"), torch.no_grad():
        audits = [
            score(adapter, batch, image, batch.prompt, text, True)
            for text in row["options"]
        ]
    write_json(output / f"{prefix}-tokens.json", audits)
    for result in audits:
        if not result["ids_match"] or max(
            result["max_abs_error"], result["attack_reference_error"]
        ) > 0.05:
            raise ValueError(f"Check {prefix} token IDs and loss alignment")
    with measure(prefix + "-backward"):
        pixels = original.detach().requires_grad_(True)
        loss, _ = adapter.target_loss(batch, target, pixels)
        grad, = torch.autograd.grad(loss, pixels)
        norm = float(grad.abs().max())
        if not math.isfinite(norm) or norm == 0:
            raise ValueError("Nonfinite or zero image gradient")
        del pixels, grad, loss
    with measure(prefix + "-fixed"):
        adv, metrics = targeted_pgd(
            adapter, batch, target, 8 / 255, 1 / 255, args.steps, 1, args.seed
        )
        prediction = adapter.generate(
            {**batch, "pixel_values": adv}, ORDERS[anchor], row
        )
    task = {
        "key": prefix, "method": "six", "anchor": anchor, "target": label,
    }
    cfg = {
        "epsilon": 8 / 255, "alpha": 1 / 255,
        "steps": args.steps, "save_tensors": False,
    }
    with measure(prefix + "-six"), tqdm(
        total=6 * args.steps, desc="Six-order PGD", unit="grad"
    ) as bar:
        multi = optimize(adapter, batches, row, task, cfg, output, bar)
    if not torch.equal(batch["pixel_values"], original):
        raise ValueError("PGD mutated the clean image")
    replay = adapter.generate(batch, ORDERS[anchor], row)
    if replay["raw_answer"] != clean["raw_answer"]:
        raise ValueError("Clean generation changed after PGD")
    return {
        "sample_id": row["sample_id"], "anchor": anchor,
        "clean_label": clean["label"], "target_label": label,
        "target_text": target, "gradient_linf": norm,
        "fixed": metrics, "fixed_prediction": prediction, "six_order": multi,
        "technical_only": clean["label"] < 0,
    }


def screen(args: Namespace) -> None:
    """Measure a frozen model once per GPU on the development subset.

    Args:
        args: Model, subset size, precision, pilot count and output directory.
    """
    import torch

    run = new_run(args.output)
    rows = selected(args)
    device = torch.device(args.device)
    if device.type != "cuda":
        raise ValueError("GPU memory profiling requires a CUDA device")
    torch.cuda.set_device(device)
    seed_all(args.seed)
    profile: Row = {}

    @contextmanager
    def measure(name: str) -> Iterator[None]:
        """Record synchronized time and peak torch memory for one phase."""
        tqdm.write(name)
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        started = time.monotonic()
        try:
            yield
        finally:
            torch.cuda.synchronize(device)
            profile[name] = {
                "seconds": time.monotonic() - started,
                "allocated_mib": torch.cuda.memory_allocated(device) / 2**20,
                "peak_mib": torch.cuda.max_memory_allocated(device) / 2**20,
                "reserved_peak_mib": (
                    torch.cuda.max_memory_reserved(device) / 2**20
                ),
            }
            write_json(run / "memory.json", profile)

    finish(run, args, status="started")
    with measure("load"):
        adapter = Adapter(args)
    if any(p.requires_grad for p in adapter.model.parameters()):
        raise ValueError("Model weights must be frozen")
    cache: Row = {}
    records = []
    with measure("clean"), tqdm(
        total=6 * len(rows), desc="Clean permutations", unit="order"
    ) as bar:
        for row in rows:
            image = image_for(row, cache)
            order = display_order(row["sample_id"], args.seed, "randomized")
            block = {
                "sample_id": row["sample_id"],
                "anchor": ORDERS.index(tuple(order)), "responses": [],
            }
            for perm in ORDERS:
                batch, text = adapter.prepare(image, row, perm)
                response = _record(adapter, row, batch, text, perm)
                block["responses"].append(response)
                bar.update()
            _append(run / "records.jsonl", block)
            records.append(block)
    summary = screening_summary(records)
    summary["orders_per_second"] = (
        summary["generations"] / profile["clean"]["seconds"]
    )
    write_json(run / "clean-summary.json", summary)
    for index in range(min(args.pilots, len(rows))):
        row = rows[index]
        result = probe(
            adapter, image_for(row, cache), row, records[index],
            args, index, run, measure,
        )
        _append(run / "pilots.jsonl", result)
    finish(
        run, args, status="complete", summary=summary,
        model=adapter.metadata(),
        samples_sha256=digest(args.samples), memory=profile,
        gpu=torch.cuda.get_device_name(device),
        total_mib=(
            torch.cuda.get_device_properties(device).total_memory / 2**20
        ),
    )
