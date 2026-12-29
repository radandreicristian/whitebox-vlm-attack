# Repository conventions

## Documentation

- Treat README.md and docs/ (except docs/private/) as public research documentation
  for readers, reviewers, and users of the software.
- Describe methods, interfaces, provenance, assumptions, and limitations directly.
  Avoid conversational history, instruction acknowledgments, task reports,
  "checked on" introductions, and recommendations addressed to the author.
- Keep implementation status, work plans, handoff notes, execution logs, and other
  internal work documents in docs/private/. This directory is Git-ignored and must
  never be committed. Public documentation must not link to private files.
- Distinguish scientific limitations from work status. Describe limitations in
  public documents; put progress and validation status in private documents.

## Python standards

- Apply PEP 8 style to src/whitebox_vlm_attack/, using a 79-character line length.
- Write Google-style docstrings with Args, Returns, and Raises sections where
  useful. Document scientific definitions, units, and non-obvious assumptions.
- Add useful parameter and return type hints. Keep optional model dependencies
  lazy; use TYPE_CHECKING imports for annotations that require those dependencies.
- Prefer clear statements, small helpers, and descriptive names over compressed
  expressions. Preserve CLI behavior and scientific semantics during style edits.
- Ruff is configured in pyproject.toml for the active package only. Do not modify
  src/legacy/ as part of formatting, linting, or refactoring.

## Execution and artifacts

- Show progress for long-running commands, including network and output stages.
  Include throughput and ETA when the total workload is known.

- Use Docker for all development and execution. Do not install dependencies or
  create Python environments on the host.

- Do not run project code, tests, models, experiments, formatters, or linters on
  this host until the user explicitly authorizes execution. File inspection,
  editing, and Git operations remain permitted.
- Keep new experiment outputs under results/; historical inputs outside this
  repository remain unchanged. Do not commit datasets, weights, or run outputs.
- Local Git commits and amendments are permitted. Do not push without explicit
  authorization.
