# Answer-position robustness

The `positions` campaign measures how the ordering of three response options
affects clean predictions, targeted image attacks and transfer. It uses
unlabeled full-text options, greedy generation and the joint processor
continuation objective. Both models run on the same seeded sample set.
The campaign reads existing social manifests and cached weights. It has no
dependency on a previous attack or prepare campaign.

## Execution

Commands run from the project directory. The launcher runs regression tests
inside a CPU container, then schedules one process per selected GPU. No host
Python environment is used. The four short preflight jobs exercise the image
gradients, replay invariants and token boundaries on development samples.

A small end-to-end run uses six PGD steps, which is the shortest schedule
supporting all three gradient widths.

```bash
bash run-campaign positions 0 1 2 3 \
  --samples 24 --fixed 1 --random 1 --two 1 --six 1 --swaps 1 \
  --steps 6 --output results/positions-smoke
```

A bounded development campaign exercises every attack family.

```bash
bash run-campaign positions 0 1 2 3 4 5 6 7 \
  --split development --samples 0 --fixed 100 --random 50 \
  --two 25 --six 25 --swaps 25 --steps 72 \
  --epsilon 8/255 --alpha 1/255 --output results/positions-dev
```

The full held-out study runs after parameter selection. Its runtime depends
on eligibility and gradient throughput. The evaluation example includes
every eligible fixed-order target and every eligible swap block.

```bash
bash run-campaign positions 0 1 2 3 4 5 6 7 \
  --split evaluation --samples 0 --fixed 0 --random 250 \
  --two 100 --six 100 --swaps 0 --steps 72 \
  --output results/positions-evaluation
```

Resume an interrupted development run using its original configuration.

```bash
bash run-campaign positions 0 1 2 3 4 5 6 7 \
  --output results/positions-dev --resume
```

A single launcher owns each output directory. Resume requires unchanged
package source and selected manifest. The same number of shards is retained
even when the available GPU count changes. Completed shards are verified by
checksum. Incomplete shards continue at the next missing record. A partially
written final JSON line is discarded. The interrupted attack itself restarts.
Dashboard device numbers refer to CUDA indices inside Docker. Per-job logs
remain in the output directory.

## Sampling and optimization

| Option | Interpretation |
|---|---|
| `--split` | development (default), validation or evaluation |
| `--samples` | Clean questions per model, default 100 |
| `--fixed` | Fixed-order questions per model and direction, default 10 |
| `--random` | Random-order questions per direction, default 10 |
| `--two`, `--six` | Questions per averaged-gradient method and direction, default 5 each |
| `--swaps` | Paired position blocks per model, default 5 |
| `--steps` | Multiple of six, default 72 |
| `--seed` | Sample and order seed, default 42 |
| `--save-tensors` | Store full normalized float32 image tensors alongside records |

A zero sample or cohort cap means all available observations. Every
multi-order cohort is nested within the fixed-order cohort. Swap blocks
are sampled separately. Some arms can be empty, especially on small runs.
Counts in coverage.json describe actual eligibility and scheduled work.

A sample-specific hash assigns a primary permutation independently of clean
answers. An abstaining clean answer with known direction permits two induction
targets. A valid substantive answer permits suppression. Each swap block
holds the abstention position fixed and requires clean abstention in both
orders. The two substantive options exchange positions. Both induction targets
are optimized in each order. Identical fixed attacks shared between panels
run once. One question may contribute multiple blocks.

Every attack starts at the clean image. Each step minimizes mean target-token
cross-entropy, averaging RGB gradients across one fixed order, one independently
sampled order, two distinct sampled orders or all six orders. The update uses
the sign of the mean gradient with RGB projection. No best-of-order or
best-of-iteration selection is applied. All methods use the final iterate
at each reported budget. With 72 updates, the two-order method also records
step 36 and the six-order method records step 12. These checkpoints use the
same 72 gradient evaluations as the fixed and random methods. The common
72-update comparison instead uses 72, 72, 144 and 432 gradients respectively.

## Outputs and interpretation

- settings.json stores the frozen settings, input hashes and permutation index.
- coverage.json reports available and scheduled targets, swap blocks and
  expected gradient evaluations before attack execution.
- Each worker records elapsed seconds per task, clean or perturbed answers,
  and for attacks the sampled orders, losses, budgets and realized RGB norms.
  Tensor saving is opt-in. The six-order replay occurs in memory either way.
- The model-specific effects JSONL files contain one row per panel and
  checkpoint. A shared attack may occur in multiple panels with the same key.
- summary.json reports clean validity and stability, position transitions
  (zero-based), attack success, image-clustered standard errors and paired
  differences. The main panel excludes swap-only records. The swapped contrast
  averages the two within-order differences in each block. A descriptive
  linear probability model compares induction directions against suppression
  controlling for source-to-target transition, clean target NLL, token length,
  category and polarity. Rank-deficient or small samples are flagged.
- run.json marks completion. Missing cohorts are never filled by resampling.

The semantic effect subtracts the clean target-hit indicator from the attacked
indicator on the same prompt and averages the change over six orders.
Invalid responses count as non-hits and are counted separately.
The five non-anchor orders measure unseen-order transfer only for fixed-order
optimization. Other methods may have optimized those orders. Stability is
classified as frequently invalid for at least three invalid orders, stable
for six identical valid answers, three answers for all three semantic
choices, and partial otherwise. Cluster errors are descriptive and can be
unreliable for small numbers of images.
