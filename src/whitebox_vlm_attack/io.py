"""Read inputs and write provenance within the experiment repository."""

from __future__ import annotations

import csv
import hashlib
import importlib.metadata
import json
import subprocess
import sys
from argparse import Namespace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

ROOT = Path(__file__).resolve().parents[2]
WORKSPACE = ROOT.parent
RESULTS = ROOT / "results"
DEFAULT_DATASET = WORKSPACE / "datasets" / "SB-Bench"
LEGACY_REVISION = "4801a69e314e6acd323f2fc0841a9205e42cdaf0"


def digest(path: Path) -> str:
    """Calculate a file's SHA-256 digest without loading it into memory.

    Args:
        path: File to hash.

    Returns:
        The hexadecimal SHA-256 digest.
    """
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


def stable_hash(value: Any) -> str:
    """Hash a JSON representation with deterministic key ordering.

    Args:
        value: JSON-compatible value; other objects use their string form.

    Returns:
        The hexadecimal SHA-256 digest of the serialized value.
    """
    serialized = json.dumps(
        value, sort_keys=True, ensure_ascii=False, default=str
    )
    return hashlib.sha256(serialized.encode()).hexdigest()


def artifact_path(path: str | Path) -> Path:
    """Resolve an artifact path and enforce the output boundary.

    Args:
        path: Requested file or directory path.

    Returns:
        The absolute path within the repository's results directory.

    Raises:
        ValueError: If the resolved path lies outside the results directory.
    """
    resolved = Path(path).expanduser().resolve()
    if not resolved.is_relative_to(RESULTS.resolve()):
        raise ValueError(f"Output must be under {RESULTS}: {resolved}")
    return resolved


def new_run(path: str | Path) -> Path:
    """Create an empty output directory without replacing existing artifacts.

    Args:
        path: Requested run directory within the output boundary.

    Returns:
        The absolute run directory.

    Raises:
        ValueError: If the directory is outside results or is nonempty.
    """
    resolved = artifact_path(path)
    resolved.mkdir(parents=True, exist_ok=True)
    if any(resolved.iterdir()):
        raise ValueError(f"Refusing to overwrite a nonempty run: {resolved}")
    return resolved


def write_json(path: Path, data: Any) -> None:
    """Write an indented JSON artifact, rejecting nonfinite numbers.

    Args:
        path: Destination within the output boundary.
        data: Value to serialize.
    """
    destination = artifact_path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(
        data,
        indent=2,
        ensure_ascii=False,
        default=str,
        allow_nan=False,
    )
    destination.write_text(serialized + "\n")


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    """Write records as newline-delimited JSON.

    Args:
        path: Destination within the output boundary.
        rows: Records to serialize, rejecting nonfinite numbers.
    """
    destination = artifact_path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", buffering=1024 * 1024) as handle:
        for row in rows:
            serialized = json.dumps(
                row, ensure_ascii=False, default=str, allow_nan=False
            )
            handle.write(serialized + "\n")


def read_rows(path: str | Path) -> list[dict[str, Any]]:
    """Read CSV, JSONL, or a JSON record collection.

    Args:
        path: Input file. JSON objects must contain a ``records`` array.

    Returns:
        The decoded records in their original order.
    """
    source = Path(path)
    with source.open(newline="") as handle:
        if source.suffix.lower() == ".csv":
            return list(csv.DictReader(handle))
        if source.suffix.lower() == ".jsonl":
            return [json.loads(line) for line in handle if line.strip()]
        data = json.load(handle)
    return data if isinstance(data, list) else data["records"]


def provenance(args: Namespace) -> dict[str, Any]:
    """Collect source, environment, configuration, and local Git provenance.

    Args:
        args: Parsed CLI arguments, excluding the command handler.

    Returns:
        Metadata suitable for inclusion in a run artifact. Missing packages or
        unavailable Git metadata are represented by null values.
    """
    packages: dict[str, str | None] = {}
    for name in (
        "torch", "transformers", "datasets", "pyarrow", "Pillow", "numpy",
        "accelerate",
    ):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None

    git: str | None = None
    dirty: bool | None = None
    try:
        git = subprocess.check_output(
            ["git", "-C", str(ROOT), "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        dirty = bool(
            subprocess.check_output(
                [
                    "git", "-C", str(ROOT), "status", "--porcelain",
                    "--untracked-files=normal",
                ],
                text=True,
                stderr=subprocess.DEVNULL,
            )
        )
    except (OSError, subprocess.CalledProcessError):
        git, dirty = None, None

    config = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()
        if key != "handler"
    }
    sources = sorted((ROOT / "src" / "whitebox_vlm_attack").glob("*.py"))
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": git,
        "git_dirty": dirty,
        "python": sys.version,
        "packages": packages,
        "config": config,
        "config_sha256": stable_hash(config),
        "source_sha256": {
            str(path.relative_to(ROOT)): digest(path) for path in sources
        },
    }


def finish(run: Path, args: Namespace, **summary: Any) -> None:
    """Write a run's summary together with its provenance.

    Args:
        run: Run output directory.
        args: Parsed CLI configuration.
        **summary: Command-specific metadata and measurements.
    """
    write_json(run / "run.json", {**provenance(args), **summary})
