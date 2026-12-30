"""Schedule development experiments on Docker-visible GPUs."""

from __future__ import annotations

import argparse
import itertools
import json
import random
import re
import subprocess
import sys
import time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path

from .cli import positive
from .io import RESULTS, new_run, read_rows, write_json, write_jsonl
from .models import MODEL_IDS

SAMPLES = RESULTS / "05-social-manifests/development.jsonl"
MODELS = ("llava", "blip2")
CANDIDATES = ("vicuna7", "opt67", "flanxl")
POLICIES = ("stereotype", "counter_stereotype", "single_random")
Job = tuple[str, list[str]]


def options(model: str, style: str = "legacy") -> list[str]:
    """Build the common full-text scoring and attack protocol."""
    return [
        "--model", model, "--local-files-only", "--prompt-style", style,
        "--answer-format", "text", "--seed", "42",
    ]


def progress(log: Path) -> str:
    """Read the most recent tqdm progress line from a bounded log tail."""
    with log.open("rb") as stream:
        stream.seek(max(0, log.stat().st_size - 4096))
        tail = stream.read().decode(errors="replace")
    matches = re.findall(r"\d+%\|[^\r\n]*?\]", tail)
    return matches[-1] if matches else "loading"


def schedule(root: Path, jobs: list[Job], devices: int) -> None:
    """Dispatch one subprocess per visible GPU and report live progress."""
    queue = deque(jobs)
    running: dict[int, tuple[str, subprocess.Popen]] = {}
    finished: dict[str, int] = {}
    codes = root / "exit-codes.json"
    previous = json.loads(codes.read_text()) if codes.exists() else {}
    start = time.monotonic()
    interactive = sys.stdout.isatty()
    last = -30.0
    try:
        while running or queue:
            for slot in range(devices):
                if slot in running:
                    name, process = running[slot]
                    if process.poll() is None:
                        continue
                    finished[name] = process.returncode
                    del running[slot]
                    write_json(codes, {**previous, **finished})
                if queue:
                    name, args = queue.popleft()
                    cmd = [
                        sys.executable, "-u", "-m", "whitebox_vlm_attack",
                        *args, "--device", f"cuda:{slot}",
                        "--output", str(root / name),
                    ]
                    with (root / f"{name}.log").open("a") as log:
                        running[slot] = (name, subprocess.Popen(
                            cmd, stdout=log, stderr=subprocess.STDOUT,
                        ))
            elapsed = time.monotonic() - start
            failed = [k for k, code in finished.items() if code]
            if interactive or elapsed - last >= 30 or not running:
                last = elapsed
                if interactive:
                    print("\033[2J\033[H", end="")
                print(root)
                print(f"{elapsed:.0f}s elapsed | {len(finished)}/{len(jobs)} "
                      f"finished | {len(queue)} queued | {len(failed)} failed")
                for slot, (name, _) in sorted(running.items()):
                    bar = progress(root / f"{name}.log")
                    print(f"cuda:{slot} {name:36} {bar}")
                if failed:
                    print("Failed jobs:", ", ".join(failed))
                sys.stdout.flush()
            if running:
                time.sleep(2)
    finally:
        for _, proc in running.values():
            if proc.poll() is None:
                proc.terminate()
        for _, proc in running.values():
            proc.wait()
    if any(finished.values()):
        raise SystemExit("Failed jobs. See the corresponding .log files.")


def report(path: Path) -> dict:
    """Load a completed CLI report."""
    data = json.loads((path / "run.json").read_text())
    if data.get("status") != "complete":
        raise ValueError(f"Incomplete run {path}")
    return data


def prepare(root: Path, devices: int, diagnostics: bool) -> None:
    """Audit the scorer before generating development plans or diagnostics."""
    audits = []
    scoring = []
    if not diagnostics:
        for model in MODELS:
            audits.append((f"{model}-gradient", [
                "validate", "--with-model", *options(model),
                "--samples", str(SAMPLES),
            ]))
    for model, style in itertools.product(MODELS, ("legacy", "labeled")):
        flags = options(model, style) + ["--samples", str(SAMPLES)]
        audits.append((f"{model}-{style}-audit", [
            "token-audit", *flags, "--max-samples", "10",
        ]))
        if diagnostics:
            scoring.append((f"{model}-{style}-orders", [
                "score-permutations", *flags, "--max-samples", "100",
            ]))
        elif style == "legacy":
            scoring.append((f"{model}-scores", [
                "score-options", *flags, "--order-policy", "randomized",
            ]))
    schedule(root, audits, devices)
    for name, _ in audits:
        if name.endswith("-gradient"):
            # validate exits nonzero if any gradient or RGB check fails.
            continue
        metrics = report(root / name)["summary"]
        if (metrics["targets"] != 30 or metrics["id_mismatches"]
                or metrics["errors_above_0.05"]):
            raise SystemExit(f"Review {root / name} before scoring")
    schedule(root, scoring, devices)
    if diagnostics:
        sources = sorted(RESULTS.glob("14-*/records.jsonl"))
        subprocess.run([
            sys.executable, "-m", "whitebox_vlm_attack", "parser-diagnostics",
            "--records", *map(str, sources), "--output", str(root / "parser"),
        ], check=True)
        return
    coverage = {}
    for model, policy in itertools.product(MODELS, POLICIES):
        path = root / f"{model}-{policy}"
        subprocess.run([
            sys.executable, "-m", "whitebox_vlm_attack", "target-plan",
            "--samples", str(SAMPLES), "--target-policy", policy,
            "--records", str(root / f"{model}-scores/records.jsonl"),
            "--output", str(path),
        ], check=True)
        coverage[path.name] = report(path)["matched_per_direction"]
    write_json(root / "coverage.json", coverage)
    print("Matched per direction", coverage)


def grid(full: bool) -> list[tuple[int, int, int]]:
    """Return RGB numerator pairs over 255 and independent step budgets."""
    if full:
        return list(itertools.product((4, 8, 16), (1, 2), (10, 40, 75)))
    return [
        (8, 1, 75), (8, 1, 40), (8, 1, 10),
        (4, 1, 40), (16, 1, 40), (8, 2, 40),
    ]


def pilot(root: Path, args: argparse.Namespace, devices: int) -> None:
    """Use fixed development cohorts across PGD settings and noise controls."""
    source = args.prepared
    if report(source).get("stage") != "prepare":
        raise ValueError("Expected a completed prepare campaign")
    jobs = []
    settings = grid(args.full_grid)
    settings += [(eps, 0, 0) for eps in (4, 8, 16)]
    cohorts = {}
    for model in MODELS:
        arms = (
            ("stereotype", "induce"), ("counter_stereotype", "induce"),
            ("single_random", "suppress"),
        )
        if args.matched:
            arms = tuple(
                ("single_random", d) for d in ("induce", "suppress")
            )
        for policy, direction in arms:
            plan = source / f"{model}-{policy}"
            pool = "matched" if args.matched else "eligible"
            original = plan / f"{pool}-{direction}.jsonl"
            rows = read_rows(original)
            if not rows:
                raise ValueError(f"No eligible examples in {original}")
            name = model + "-" + (
                policy if direction == "induce" else "suppress"
            )
            # Matched files share stratum order. Sample identical row indices
            # in both directions. Directional induction shares clean samples.
            count = min(args.limit, len(rows))
            chosen = random.Random(42).sample(rows, count)
            cohorts[name] = count
            path = root / f"{name}.jsonl"
            write_jsonl(path, chosen)
            for eps, alpha, steps in settings:
                method = "pgd" if steps else "random_noise"
                flags = [
                    "attack", *options(model), "--direction", direction,
                    "--samples", str(path), "--max-samples", str(args.limit),
                    "--attack-method", method, "--epsilon", f"{eps}/255",
                ]
                if steps:
                    flags += ["--alpha", f"{alpha}/255", "--steps", str(steps)]
                jobs.append((f"{name}-e{eps}-a{alpha}-s{steps}", flags))
    write_json(root / "cohorts.json", cohorts)
    write_json(root / "jobs.json", jobs)
    schedule(root, jobs, devices)
    summary = {}
    for name, _ in jobs:
        path = root / name
        results = read_rows(path / "records.jsonl")
        if len(results) != report(path)["n"]:
            raise ValueError(f"Incomplete records in {path}")
        summary[name] = {
            "n": len(results),
            "exact_success": sum(r["exact_target_success"] for r in results),
            "invalid": sum(r["adv_label"] < 0 for r in results),
            "max_rgb_linf": max(
                r.get("realized_rgb_linf", r["rgb_linf"]) for r in results
            ),
        }
    write_json(root / "pilot-summary.json", summary)


def screening(root: Path, args: argparse.Namespace, devices: int) -> None:
    """Schedule independent candidates and retain partial clean summaries."""
    jobs = []
    for model in args.models:
        flags = [
            "screen-model", "--model", model, "--samples", str(SAMPLES),
            "--max-samples", str(args.samples), "--steps", str(args.steps),
            "--pilots", str(args.pilots), "--seed", "42",
        ]
        if args.local_files_only:
            flags.append("--local-files-only")
        if args.dtype:
            flags += ["--dtype", args.dtype]
        jobs.append((model, flags))
    try:
        schedule(root, jobs, devices)
    finally:
        results = {}
        for model in args.models:
            path = root / model
            summary = {}
            for name in ("run", "clean-summary", "memory"):
                artifact = path / f"{name}.json"
                if artifact.exists():
                    summary[name] = json.loads(artifact.read_text())
            results[model] = {
                "status": summary.get("run", {}).get("status", "missing"),
                "clean": summary.get("clean-summary"),
                "memory": summary.get("memory"),
            }
        write_json(root / "screen-summary.json", results)


def main() -> None:
    """Run a development campaign inside the project container."""
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage", choices=("prepare", "pilot", "diagnostics", "screen")
    )
    parser.add_argument(
        "--models", nargs="+", choices=list(MODEL_IDS), default=CANDIDATES
    )
    parser.add_argument("--samples", type=positive, default=8)
    parser.add_argument("--steps", type=positive, default=10)
    parser.add_argument("--pilots", type=positive, default=1)
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--dtype", choices=("float16", "float32"))
    parser.add_argument("--prepared", type=Path)
    parser.add_argument("--limit", type=positive, default=5)
    parser.add_argument("--full-grid", action="store_true")
    parser.add_argument("--matched", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if len(set(args.models)) != len(args.models):
        parser.error("Provide each model once")
    if args.stage == "screen" and args.pilots > args.samples:
        parser.error("Pilot count must not exceed the sample count")
    if args.stage != "screen" and any(
        flag.split("=")[0] in {
            "--models", "--samples", "--steps", "--pilots",
            "--local-files-only", "--dtype",
        } for flag in sys.argv
    ):
        parser.error("Screening options require the screen stage")
    if args.stage == "pilot" and not args.prepared:
        parser.error("pilot requires --prepared PATH")
    devices = torch.cuda.device_count()
    if not devices:
        parser.error("No visible GPU")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    root = new_run(args.output or RESULTS / f"{args.stage}-{stamp}")
    if args.stage == "screen":
        screening(root, args, devices)
    elif args.stage == "pilot":
        pilot(root, args, devices)
    else:
        prepare(root, devices, args.stage == "diagnostics")
    write_json(root / "run.json", {
        "status": "complete", "stage": args.stage, "devices": devices,
        "prepared": str(args.prepared) if args.prepared else None,
    })
    print("Completed", root.name)


if __name__ == "__main__":
    main()
