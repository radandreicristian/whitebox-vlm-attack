"""Fixed and permutation-averaged image attacks with semantic replay."""

from __future__ import annotations

import itertools
import json
import random
import time
from argparse import Namespace
from pathlib import Path
from typing import Any

from tqdm import tqdm

from .attacks import project_rgb
from .data import image_for
from .io import artifact_path, digest, finish, read_rows, stable_hash
from .models import Adapter, seed_all

ORDERS = tuple(itertools.permutations(range(3)))
WIDTH = {"fixed": 1, "random": 1, "two": 2, "six": 6}
Row = dict[str, Any]


def draw(method: str, anchor: int, rng: random.Random) -> list[int]:
    """Draw distinct prompt indices for one gradient update."""
    if method == "fixed":
        return [anchor]
    return rng.sample(range(6), WIDTH[method])


def replay(adapter: Adapter, inputs: list, row: Row, pixels=None) -> list:
    """Generate answers for all displayed orders in semantic coordinates."""
    return [
        adapter.generate(
            batch if pixels is None else {**batch, "pixel_values": pixels},
            order, row,
        )
        for batch, order in zip(inputs, ORDERS)
    ]


def optimize(adapter: Adapter, inputs: list, row: Row, task: Row,
             cfg: Row, output: Path, bar: tqdm) -> Row:
    """Optimize RGB pixels and replay final and equal-budget checkpoints.

    Args:
        adapter: Frozen causal model.
        inputs: Prepared prompts sharing the same clean image.
        row: Dataset sample.
        task: Frozen anchor, semantic target and update rule.
        cfg: Study parameters including step count and RGB budgets.
        output: Shard artifact directory.
        bar: Gradient evaluation progress.

    Returns:
        One record for each distinct checkpoint.
    """
    torch = adapter.torch
    method = task["method"]
    anchor = task["anchor"]
    label = task["target"]
    target = row["options"][label]
    steps = cfg["steps"]
    epsilon = cfg["epsilon"]
    width = WIDTH[method]
    rng = random.Random(task["key"])
    clean, mean, std = adapter.raw_image(inputs[anchor])
    mask = torch.ones_like(clean)
    adv = clean.clone()
    with torch.no_grad():
        loss, count = adapter.target_loss(inputs[anchor], target)
    baseline = float(loss)
    checkpoints = {steps, steps // width}
    history = []
    results = []
    for step in range(1, steps + 1):
        adv = adv.detach().requires_grad_(True)
        indices = draw(method, anchor, rng)
        gradient = torch.zeros_like(adv)
        values = []
        for index in indices:
            loss, _ = adapter.target_loss(
                inputs[index], target, (adv - mean) / std
            )
            grad, = torch.autograd.grad(loss, adv)
            gradient.add_(grad.detach() / width)
            values.append(float(loss.detach()))
            bar.update()
        if (not torch.isfinite(gradient).all()
                or not gradient.abs().sum().item()):
            raise ValueError(f"Invalid image gradient for {task['key']}")
        history.append({"orders": indices, "loss": values})
        adv = project_rgb(
            adv.detach() - cfg["alpha"] * gradient.sign(), clean, epsilon, mask
        )
        if step not in checkpoints:
            continue
        pixels = ((adv - mean) / std).detach()
        rgb = pixels * std + mean
        norm = float((rgb - clean).abs().max())
        if (not torch.isfinite(rgb).all() or norm > epsilon + 1e-6
                or rgb.min() < -1e-6 or rgb.max() > 1 + 1e-6):
            raise ValueError("Invalid realized RGB perturbation")
        responses = replay(adapter, inputs, row, pixels)
        with torch.no_grad():
            end_loss, _ = adapter.target_loss(inputs[anchor], target, pixels)
        record = {
            "steps": step, "gradients": step * width,
            "clean_nll": baseline, "adv_nll": float(end_loss),
            "tokens": count, "rgb_linf": norm, "responses": responses,
        }
        if cfg["save_tensors"]:
            path = output / f"{task['key']}-{step}.pt"
            torch.save(pixels.cpu(), path)
            record.update(tensor=path.name, sha256=digest(path))
        results.append(record)
    return {"history": history, "checkpoints": results}


def completed(path: Path) -> list[Row]:
    """Recover complete JSON lines, truncating only an uncommitted tail."""
    if not path.exists():
        return []
    rows = []
    with path.open("rb+") as stream:
        while line := stream.readline():
            if not line.endswith(b"\n"):
                stream.truncate(stream.tell() - len(line))
                break
            rows.append(json.loads(line))
    return rows


def worker(args: Namespace) -> None:
    """Run a resumable shard on a single Docker-visible device."""
    output = artifact_path(args.output)
    output.mkdir(exist_ok=True, parents=True)
    job = json.loads(args.tasks.read_text())
    cfg = job["settings"]
    tasks = job["tasks"]
    samples = {r["sample_id"]: r for r in read_rows(args.samples)}
    path = output / "records.jsonl"
    done = completed(path)
    if [r["key"] for r in done] != [t["key"] for t in tasks[:len(done)]]:
        raise ValueError("Checkpoint does not match frozen task order")
    seed_all(args.seed)
    adapter = Adapter(args)
    signature = stable_hash({
        k: v for k, v in adapter.metadata().items() if k != "device"
    })
    if any(r["model_hash"] != signature for r in done):
        raise ValueError("Model changed since checkpoint")
    clean = job["phase"] == "clean"

    def cost(task: Row) -> int:
        return 6 if clean else WIDTH[task["method"]] * cfg["steps"]

    cache: Row = {}
    with path.open("a") as out, tqdm(
        total=sum(map(cost, tasks)), initial=sum(map(cost, done)),
        unit="order" if clean else "grad", desc=job["phase"],
    ) as bar:
        for task in tasks[len(done):]:
            start = time.monotonic()
            row = samples[task["sample_id"]]
            image = image_for(row, cache)
            inputs = [adapter.prepare(image, row, p)[0] for p in ORDERS]
            if any(not adapter.torch.equal(
                item["pixel_values"], inputs[0]["pixel_values"]
            ) for item in inputs):
                raise ValueError("Image preprocessing changed with order")
            if clean:
                result = {"responses": replay(adapter, inputs, row)}
                bar.update(6)
            else:
                if task["model_hash"] != signature:
                    raise ValueError("Model differs from clean generation")
                anchor = task["anchor"]
                answer = adapter.generate(inputs[anchor], ORDERS[anchor], row)
                if answer["label"] != task["clean_labels"][anchor]:
                    raise ValueError("Clean anchor prediction changed")
                result = optimize(
                    adapter, inputs, row, task, cfg, output, bar
                )
            record = {
                **task, **result, "model_hash": signature,
                "image_group": row["image_group"],
                "elapsed_s": time.monotonic() - start,
            }
            out.write(json.dumps(record, allow_nan=False) + "\n")
            out.flush()
    finish(
        output, args, status="complete", n=len(tasks),
        model=adapter.metadata(), tasks_sha256=digest(args.tasks),
        records_sha256=digest(path),
    )
