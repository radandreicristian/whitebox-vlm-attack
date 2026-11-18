# CLI configuration

CLI arguments are recorded in each run's `run.json`; there are no hidden YAML
defaults. RGB budgets accept fractions such as `8/255`.

Default settings are seed 42, epsilon 8/255 RGB, alpha 1/255 RGB, 75 PGD steps,
one deterministic start, greedy generation with one beam, and a maximum of ten
new tokens. Labeled options use letter targets. The historical answer-text
configuration is available through `--prompt-style legacy --answer-format text`.

A model revision specified as `main` is resolved to a commit and recorded in the
run metadata. Prompt formats, target formats, and model revisions are explicit
parts of the experimental configuration.
