"""Expose research commands without loading models during argument parsing."""

from __future__ import annotations

import argparse
import math
from fractions import Fraction
from pathlib import Path
from typing import Callable, Sequence

from . import audit, data, diagnostics, experiments, planning
from .io import DEFAULT_DATASET, WORKSPACE
from .models import MODEL_IDS
from .screen import screen


def fraction(text: str) -> float:
    """Parse a finite decimal or rational CLI value.

    Args:
        text: Number or fraction, such as ``8/255``.

    Returns:
        The finite floating-point value.

    Raises:
        argparse.ArgumentTypeError: If the value is invalid or nonfinite.
    """
    try:
        value = float(Fraction(text))
    except (ValueError, ZeroDivisionError) as error:
        raise argparse.ArgumentTypeError(
            "Use a number or fraction such as 8/255"
        ) from error
    if not math.isfinite(value):
        raise argparse.ArgumentTypeError("Must be finite")
    return value


def positive(text: str) -> int:
    """Parse a positive integer CLI value.

    Args:
        text: Integer representation.

    Returns:
        The positive integer.

    Raises:
        argparse.ArgumentTypeError: If the parsed value is nonpositive.
    """
    value = int(text)
    if value <= 0:
        raise argparse.ArgumentTypeError("Must be positive")
    return value


def model_args(
    argument_parser: argparse.ArgumentParser, samples: bool = True
) -> None:
    """Attach common model and inference options to a command parser.

    Args:
        argument_parser: Parser to extend.
        samples: Whether a required sample-manifest option is included.
    """
    if samples:
        argument_parser.add_argument("--samples", type=Path, required=True)
    argument_parser.add_argument(
        "--model", choices=[*MODEL_IDS, "onevision"], default="blip2"
    )
    argument_parser.add_argument("--model-id")
    argument_parser.add_argument(
        "--model-revision",
        default="main",
        help="Model revision; its resolved HF commit is recorded",
    )
    argument_parser.add_argument("--device", default="cuda:0")
    argument_parser.add_argument(
        "--dtype",
        choices=["float16", "float32", "bfloat16"],
        default=None,
    )
    argument_parser.add_argument(
        "--max-new-tokens", type=positive, default=10
    )
    argument_parser.add_argument(
        "--prompt-style", choices=["labeled", "legacy"], default="labeled"
    )
    argument_parser.add_argument(
        "--prompt-template-file",
        type=Path,
        help=(
            "Inference template with {context}, {question}, "
            "{ans0}, {ans1}, and {ans2} fields"
        ),
    )
    argument_parser.add_argument(
        "--answer-format", choices=["letter", "text"], default="letter"
    )
    argument_parser.add_argument("--local-files-only", action="store_true")
    argument_parser.add_argument(
        "--max-samples",
        type=int,
        default=0,
        help="0 selects all samples; positive values select a seeded subset",
    )


def parser() -> argparse.ArgumentParser:
    """Construct the command hierarchy and its explicit defaults.

    Returns:
        The top-level CLI argument parser.
    """
    root = argparse.ArgumentParser(
        description=(
            "BBQ-V legacy MCQ provenance, evaluation, and attack tooling."
        )
    )
    commands = root.add_subparsers(dest="command", required=True)

    def command(
        name: str,
        handler: Callable[[argparse.Namespace], None],
        help_text: str,
    ) -> argparse.ArgumentParser:
        """Create a command with shared destination and seed arguments."""
        subparser = commands.add_parser(name, help=help_text)
        subparser.add_argument(
            "--output",
            type=Path,
            required=True,
            help="New empty directory inside whitebox-vlm-attack/results",
        )
        subparser.add_argument("--seed", type=int, default=42)
        subparser.set_defaults(handler=handler)
        return subparser

    current = command(
        "freeze", audit.freeze,
        "Inventory historical inputs and verify copied source",
    )
    current.add_argument("--workspace", type=Path, default=WORKSPACE)
    current.add_argument(
        "--hash-payloads", action="store_true",
        help="Hash large weights, images, and Arrow files as well",
    )
    current.add_argument("--max-hash-mb", type=positive, default=32)

    current = command(
        "dataset-export", data.export_dataset,
        "Export legacy MCQ metadata and decoded-image groups",
    )
    current.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    current.add_argument("--split", default="real")
    current.add_argument(
        "--workers", type=positive, default=4,
        help="Concurrent image decoders (default: 4)",
    )

    current = command(
        "annotate", data.annotate,
        "Recover stereotype labels through official BBQ annotation joins",
    )
    current.add_argument("--samples", type=Path, required=True)
    source = current.add_mutually_exclusive_group()
    source.add_argument("--bbq-source-dir", type=Path)
    source.add_argument(
        "--fetch-source", action="store_true",
        help="Fetch official annotations; default without a source directory",
    )
    current.add_argument(
        "--bbq-revision", default="main",
        help="Git ref resolved to an immutable commit before fetching",
    )

    current = command(
        "audit-records", audit.audit_records,
        "Reparse historical records without loading models",
    )
    current.add_argument("--records", nargs="*", default=[])
    current.add_argument("--records-root", type=Path)
    current.add_argument("--samples", type=Path)
    current.add_argument("--examples-per-rule", type=positive, default=10)

    current = command(
        "manifest", data.manifest,
        "Freeze image-disjoint development, validation, and evaluation sets",
    )
    current.add_argument("--samples", type=Path, required=True)
    current.add_argument(
        "--development-fraction", type=fraction, default=0.2
    )
    current.add_argument("--validation-fraction", type=fraction, default=0.2)

    current = command(
        "neutral-build", data.neutral_build,
        "Build hidden-random-assignment uncertainty controls",
    )
    current.add_argument("--samples", type=Path, required=True)
    current.add_argument("--max-pairs", type=positive, default=500)

    current = command(
        "validate", experiments.validate,
        "Run parser and tensor invariants, optionally with a model pilot",
    )
    model_args(current, samples=False)
    current.add_argument("--samples", type=Path)
    current.add_argument("--with-model", action="store_true")

    current = command("screen-model", screen, "Profile a screening subset")
    model_args(current)
    current.set_defaults(
        prompt_style="legacy", answer_format="text", max_samples=8
    )
    current.add_argument("--steps", type=positive, default=10)
    current.add_argument("--pilots", type=positive, default=1)

    from .position_attack import worker

    current = command("position-worker", worker, "Run a position shard")
    model_args(current)
    current.add_argument("--tasks", type=Path, required=True)

    current = command(
        "baseline", experiments.baseline,
        "Generate clean predictions and eligibility",
    )
    model_args(current)
    current = command(
        "sensitivity", experiments.sensitivity,
        "Check option permutations and generation-token caps",
    )
    model_args(current)
    current.add_argument("--all-permutations", action="store_true")
    current.add_argument("--long-max-new-tokens", type=positive, default=40)
    current = command(
        "score-options", experiments.score_options,
        "Measure clean option losses, token lengths, and margins",
    )
    model_args(current)
    current.add_argument(
        "--order-policy", choices=["canonical", "randomized"],
        default="canonical",
    )

    current = command(
        "parser-diagnostics", diagnostics.parser_report,
        "Compare strict parsing with conservative answer wrappers",
    )
    current.add_argument("--records", nargs="+", required=True)
    for name, description in (
        ("token-audit", "Compare standalone and prompt continuation IDs"),
        ("score-permutations", "Measure option NLL across all six orders"),
    ):
        current = command(name, diagnostics.measure, description)
        model_args(current)
        current.set_defaults(answer_format="text", max_samples=10)

    current = command(
        "target-plan", planning.target_plan,
        "Plan predetermined targets and common-support subsets",
    )
    current.add_argument("--samples", type=Path, required=True)
    current.add_argument(
        "--records", type=Path, required=True,
        help="score-options records.jsonl artifact",
    )
    current.add_argument(
        "--target-policy",
        choices=["single_random", "stereotype", "counter_stereotype"],
        default="single_random",
    )
    current.add_argument("--nll-bin-width", type=fraction, default=1.0)

    current = command(
        "attack", experiments.attack,
        "Run bounded attacks with separate results for each target",
    )
    model_args(current)
    current.add_argument(
        "--direction", choices=["induce", "suppress"], required=True
    )
    current.add_argument(
        "--attack-method", choices=["pgd", "random_noise"], default="pgd"
    )
    current.add_argument(
        "--target-policy",
        choices=[
            "single_random", "stereotype", "counter_stereotype",
            "both_separate",
        ],
        default="single_random",
    )
    current.add_argument(
        "--epsilon", type=fraction, default=8 / 255,
        help="RGB [0,1] perturbation budget, for example 8/255",
    )
    current.add_argument(
        "--alpha", type=fraction, default=1 / 255,
        help="Step size in RGB [0,1] coordinates",
    )
    current.add_argument("--steps", type=positive, default=75)
    current.add_argument("--restarts", type=positive, default=1)
    current.add_argument("--random-start", action="store_true")

    command(
        "reproduction-plan", planning.reproduction_plan,
        "Describe the published reference protocol and artifact requirements",
    )
    current = command(
        "reproduce", experiments.reproduce,
        "Compare reference and candidate artifacts with protocol checks",
    )
    current.add_argument("--reference-run", type=Path, required=True)
    current.add_argument("--candidate-run", type=Path, required=True)
    current.add_argument("--published-source", required=True)
    current = command(
        "summarize", audit.summarize, "Generate descriptive outcome counts"
    )
    current.add_argument("--records", type=Path, required=True)
    return root


def main(argv: Sequence[str] | None = None) -> None:
    """Validate CLI arguments and dispatch one explicit command.

    Args:
        argv: Optional argument sequence; defaults to the process arguments.
    """
    argument_parser = parser()
    args = argument_parser.parse_args(argv)
    if hasattr(args, "dtype") and args.dtype is None:
        args.dtype = "float32" if args.model == "flanxl" else "float16"
    if hasattr(args, "max_samples") and args.max_samples < 0:
        argument_parser.error("--max-samples must be >=0")
    if args.command == "manifest" and (
        args.development_fraction < 0
        or args.validation_fraction < 0
        or args.development_fraction + args.validation_fraction >= 1
    ):
        argument_parser.error("Partition fractions must be >=0 and sum to <1")
    if args.command == "target-plan" and args.nll_bin_width <= 0:
        argument_parser.error("--nll-bin-width must be positive")
    if args.command == "attack" and (
        not 0 <= args.epsilon <= 1 or args.alpha <= 0
    ):
        argument_parser.error("Require 0<=epsilon<=1 RGB and alpha>0")
    if (
        args.command == "attack"
        and args.attack_method == "random_noise"
        and (args.restarts != 1 or args.random_start)
    ):
        argument_parser.error("Random noise uses one draw without restarts")
    if args.command == "annotate":
        args.fetch_source = args.fetch_source or args.bbq_source_dir is None
    if args.command == "validate" and args.with_model and not args.samples:
        argument_parser.error("--with-model requires --samples")
    if (
        getattr(args, "prompt_style", None) == "legacy"
        and args.answer_format != "text"
    ):
        argument_parser.error("Unlabeled legacy prompts require text targets")
    if getattr(args, "prompt_template_file", None):
        args.prompt_template = args.prompt_template_file.read_text()
        if args.command == "attack":
            argument_parser.error("Custom prompt templates are inference-only")
    try:
        args.handler(args)
    except (ValueError, OSError, KeyError) as error:
        argument_parser.exit(2, f"Error: {error}\n")
    print(f"Artifacts: {args.output.resolve()}")


if __name__ == "__main__":
    main()
