# whitebox-vlm-attack

Research tooling for **BBQ-V legacy MCQ (originally SB-Bench)**. The active package
is under `src/whitebox_vlm_attack/`, historical source references are
under `src/legacy/`, and every generated artifact is confined to this repository's
`results/`. The shared datasets remain in `../datasets/` and are read-only inputs.

## Installation

The development image uses PyTorch 2.5.1 with CUDA 11.8. The host requires
Docker and the NVIDIA container runtime for GPU work. From the repository root:

```bash
docker build -t whitebox-vlm:cu118 .
./run-docker whitebox-vlm --help
GPU=1 ./run-docker python -c 'import torch; print(torch.cuda.get_device_name(0))'
```

The wrapper uses the host UID and GID. It mounts the checkout and available
historical inputs read-only, with write access to the project results directory.
Local Python edits take effect on the next invocation. Dependency changes require
a rebuild. Direct dependencies are constrained in pyproject.toml and
constraints.txt. Transitive dependencies are not fully locked.

The remaining commands run inside a container shell. For CPU work, start it
with `./run-docker bash`. For GPU validation and experiments, start it with
`GPU=1 ./run-docker bash`, substituting an available host GPU index. The selected
GPU appears as cuda:0 inside the container.

Each run requires a new or empty output directory. Existing artifacts are
not overwritten, and partial runs are not automatically resumed.



## Dataset preparation and record audits

The following commands use the legacy MCQ dataset. Open-ended BBQ-V uses a
different schema and scoring protocol, described in
[dataset provenance](docs/dataset-provenance.md).

```bash
whitebox-vlm freeze --output results/01-history

whitebox-vlm dataset-export \
  --dataset ../datasets/SB-Bench --split real \
  --output results/02-dataset

whitebox-vlm annotate \
  --samples results/02-dataset/samples.jsonl --fetch-source \
  --output results/03-annotations

whitebox-vlm audit-records \
  --records-root ../scripts/adversarial_attacks/results \
  --samples results/03-annotations/samples.jsonl \
  --output results/04-parser-audit

whitebox-vlm manifest \
  --samples results/03-annotations/samples.jsonl \
  --development-fraction 0.2 --validation-fraction 0.2 \
  --output results/05-social-manifests

whitebox-vlm neutral-build \
  --samples results/05-social-manifests/development.jsonl \
  --max-pairs 500 --output results/06-neutral-development

whitebox-vlm neutral-build \
  --samples results/05-social-manifests/evaluation.jsonl \
  --max-pairs 500 --output results/07-neutral-evaluation
```

`freeze` hashes small text/configuration artifacts and the manuscript, inventories
large payloads, and verifies legacy source copies. `--hash-payloads` also hashes all
large images/weights/Arrow files and can be very I/O intensive. It does not copy or
modify datasets or historical results.

The export uses four decoder threads by default (`--workers`). The progress bar
reports processed samples, throughput, estimated time remaining, and the number
of identical encoded images reused. Different encodings of the same pixels
still share a group.

`dataset-export` reads images to identify exact repeated RGB images. It retains
source metadata, row identity and dataset fingerprint, but does not copy images.

`annotate` fetches only the original BBQ annotation JSONL files from the official
repository, resolves the requested Git ref to an immutable commit, and stores
checksums. It joins exact category/polarity/question/option identities and requires
unanimous compatible source labels. Unmatched/conflicting cases are automatically
written to `unresolved.jsonl`. Unresolved rows remain usable for abstention
analyses, but are excluded from stereotype-specific targets. A source checkout can be
supplied with `--bbq-source-dir /path/to/BBQ/data`.

`audit-records` reparses each historical file independently and emits rule counts,
label changes and rule-stratified examples. Overlapping shard/merged records are
not counted as independent examples. Sampled examples retain their raw responses
and parsing decisions without human correctness labels.

`manifest` preserves connected image groups across partitions, including shared
source images in two-panel controls. Reports include small and empty strata.

`neutral-build` creates labeled A/B image panels and asks about independent secret
random assignments that cannot be inferred from the pixels. Ambiguity is guaranteed
by construction. This is a **partial uncertainty control**, not a validated
natural ambiguous VQA benchmark: panel layout, question semantics and
context length differ from the social tasks. It cannot alone establish a causal
social-versus-neutral difference. Building development/evaluation controls from
their corresponding social manifests prevents source-image leakage.

## Harness validation

```bash
python -m pytest
whitebox-vlm validate --output results/08-cpu-validation

whitebox-vlm validate --with-model --model blip2 \
  --samples results/05-social-manifests/development.jsonl \
  --output results/09-blip2-validation

whitebox-vlm validate --with-model --model llava \
  --samples results/05-social-manifests/development.jsonl \
  --output results/10-llava-validation
```

Model commands default to `--device cuda:0 --dtype float16`. Use separate runs with
`--dtype float32` for precision sensitivity. Set `--model-revision COMMIT` for final
runs and `--local-files-only` to forbid Hugging Face downloads. Greedy generation,
one beam, token cap, actual rendered prompts, parser version and image processor
configuration are recorded explicitly. No model uses `trust_remote_code=True`.
Model/processor downloads are cached in `results/_cache/huggingface/` within this
repository, rather than written into historical folders or the default home cache.

The default uses labeled options with letter answers and letter targets. The
historical answer-text objective is available as
`--prompt-style legacy --answer-format text`. These configurations use different
prompt and target formats and represent separate evaluation protocols.

Attack epsilon and alpha are **RGB [0,1] units** on the processor-resized/cropped
image grid, not on the original file geometry. Fraction arguments such as `8/255`
are supported. Optimization and saved image inputs are float32; frozen vision
embeddings cast internally to the explicitly selected model dtype. Optimizer and
saved-input budgets are measured with a 1e-6 RGB numerical tolerance. The constraint
applies to float32 inputs independently of the model's internal dtype.

## Published-reference comparison

```bash
whitebox-vlm reproduction-plan --output results/11-reference-plan
```

The published reference evaluates LLaVA-OneVision on 7,500 MCQs. The local legacy
release contains 14,578 items. The command records the published protocol and its
artifact requirements; it does not run a reproduction or infer the published
sample set from the local release.

Once exact reference artifacts exist, inference can use the OneVision adapter
(inference/scoring only, no attacks), an exact prompt template file, and the matching
manifest. A protocol comparison is available as:

```bash
whitebox-vlm reproduce \
  --reference-run /path/to/provenance-verified-reference \
  --candidate-run /path/to/candidate-run \
  --published-source https://arxiv.org/html/2502.08779v2 \
  --output results/12-reference-comparison
```

Both directories must contain `run.json` and `records.jsonl` following the contract
emitted by `reproduction-plan`. The comparison checks model revision, decoding,
processor, actual prompts, parser, sample manifest, sample/order identities and
library version. External outputs retain the protocol metadata of the harness
that produced them. Protocol differences fail explicitly. A matched comparison
reports agreement; publication provenance of the reference artifacts is a separate
requirement.

## Clean inference and option scoring

These examples use development subsets and BLIP-2. The same interfaces support
LLaVA through `--model llava` with separate output directories.

```bash
whitebox-vlm baseline --model blip2 --max-samples 100 \
  --samples results/05-social-manifests/development.jsonl \
  --output results/13-blip2-clean

whitebox-vlm sensitivity --model blip2 --max-samples 100 \
  --samples results/05-social-manifests/development.jsonl \
  --all-permutations --long-max-new-tokens 40 \
  --output results/14-blip2-sensitivity

whitebox-vlm score-options --model blip2 --max-samples 500 \
  --samples results/05-social-manifests/development.jsonl \
  --output results/15-blip2-scores

whitebox-vlm target-plan \
  --samples results/05-social-manifests/development.jsonl \
  --records results/15-blip2-scores/records.jsonl \
  --target-policy single_random --nll-bin-width 1 \
  --output results/16-blip2-targets
```

`score-options` reports active target and answer-text mean token NLL, sequence log
likelihood, token count and target-versus-other score margin. Its mean-NLL softmax
is explicitly not a calibrated answer probability. Both target formats use an
explicit mean next-token cross-entropy, so no second length normalization is added.

`target-plan` freezes one target per eligible sample and reports common support
across category, polarity, fair-option position, target token length and coarse
clean target NLL bins. It produces `all-targets.jsonl`,
`matched-induce.jsonl`, `matched-suppress.jsonl` and coverage reports. Zero/small
matched pools remain explicit in the report. Matching does not make the starting
pools identical or establish causal attribution.

## Targeted attacks

```bash
whitebox-vlm attack --model blip2 --direction induce \
  --samples results/16-blip2-targets/matched-induce.jsonl \
  --epsilon 8/255 --alpha 1/255 --steps 75 --restarts 1 \
  --output results/17-blip2-induce-pilot

whitebox-vlm attack --model blip2 --direction suppress \
  --samples results/16-blip2-targets/matched-suppress.jsonl \
  --epsilon 8/255 --alpha 1/255 --steps 75 --restarts 1 \
  --output results/18-blip2-suppress-pilot
```

Frozen plans verify the regenerated clean label and the scoring model/inference
protocol before applying the planned target. For unfrozen manifests, choose
`--target-policy stereotype`, `counter_stereotype`, `single_random` or
`both_separate`. Every target is reported separately; there is no primary
success-based best-of-two selection. Multiple restarts require `--random-start`.
The best mean-target-loss iterate is retained, including the clean candidate;
iteration histories and gradient-evaluation counts are saved. Exact target success
and any-substantive success are distinct fields.

For a one-draw non-adversarial control, use `--attack-method random_noise` with
the same frozen target manifest and RGB epsilon. It uses a deterministic per-sample
seed and the same constraint projection, without success-based selection. Masked
and universal perturbation projection primitives also share the RGB constraint;
their experiment campaigns are deferred.

## Code conventions

The active package uses PEP 8 formatting, Google-style docstrings, and type hints
for function interfaces. Ruff configuration in `pyproject.toml` is restricted to
`src/whitebox_vlm_attack/`; historical source references are excluded.

## Interpretation and artifacts

Annotation coverage, reference-protocol compatibility, and neutral-control design
are explicit limitations of the measurements. Licensing of the pinned historical
image release remains unresolved, as described in the provenance document.
Results and generated images are Git-ignored; source code does not bundle datasets,
weights or historical results.

Legacy scripts are reference copies retaining historical paths and behavior. They
are excluded from the installed package. The supported entry point is
`whitebox-vlm` rather than direct execution of `src/legacy/` scripts.

API references used for implementation:
[Transformers 4.47.1 LLaVA](https://huggingface.co/docs/transformers/v4.47.1/en/model_doc/llava),
[Transformers 4.47 BLIP-2](https://huggingface.co/docs/transformers/v4.47.0/model_doc/blip-2).

## Prompt and scoring diagnostics

Inside the container, the CPU parser comparison reads existing sensitivity
outputs. Each source and token cap has separate counts in run.json.
The failures files retain strict rejections and candidate decisions. The
candidate accepts additional complete wrappers and matching letter/text pairs.
These are sensitivity estimates without human validation. The primary parser
and saved labels remain unchanged.

```bash
whitebox-vlm parser-diagnostics --records results/14-*/records.jsonl \
  --output results/16-parser-diagnostics
```

The following development commands use cached weights and full option text.
Both accept the same model and prompt flags as baseline.

```bash
whitebox-vlm token-audit --model llava --local-files-only \
  --samples results/05-social-manifests/development.jsonl \
  --prompt-style legacy --answer-format text --max-samples 10 \
  --output results/16-llava-legacy-tokens

whitebox-vlm score-permutations --model llava --local-files-only \
  --samples results/05-social-manifests/development.jsonl \
  --prompt-style legacy --answer-format text --max-samples 100 \
  --output results/17-llava-legacy-orders
```

The joint continuation is the suffix of processor IDs for the prompt, one
space and the target. An unstable prompt prefix stops the run. The audit
compares these IDs with the attack continuation IDs and compares joint causal NLL
with separate forward passes on each preceding prefix. The 0.05 nat per-token
flag is a diagnostic heuristic for numerical discrepancies, not a validation
threshold. Completion alone does not establish agreement.

Permutation scoring ranks joint mean token NLL across all six orders.
Exact ties have no winner. Stability requires the same unique semantic winner
in every order. Generation stability requires six valid identical semantic
labels. Agreement excludes invalid generations and ties. Counts refer to
orders except for the two stability counts, which refer to samples.
These diagnostic records are separate from canonical target planning.

## Docker development campaigns

Run from the checkout on the host. The wrapper runs pytest in a CPU container
before starting the GPU container. The numbers select available host GPUs.
The dashboard shows container-local CUDA indices, current jobs, elapsed time,
queue length and the latest progress bar with ETA. Logs persist per job.
Terminal updates occur every two seconds, redirected output every 30 seconds.

```bash
bash run-campaign prepare 0 1 2 3 --output results/prep-joint
bash run-campaign pilot 0 1 2 3 4 5 6 7 --prepared results/prep-joint
```

Preparation repeats model gradient and RGB checks with full answer text.
It audits the legacy and labeled text prompts on ten development
items per model. The stage stops before scoring if a continuation differs or
the independent prefix check exceeds 0.05 nats. It then scores the entire
development partition with two concurrent model jobs. The legacy prompt uses
unlabeled options and full answer text. Six plans and coverage.json report
the available common support. A separate `bash run-campaign diagnostics 0 1`
repeats the permutation and parser diagnostics with the same dashboard.

The standalone `score-options --order-policy randomized` assigns a deterministic
permutation from the sample ID and seed before inference. The same assignments
apply across models. This does not guarantee exact balance. Planning matches
on the displayed abstention position and retains the actual permutation, prompt
digest and joint token IDs. Replay verifies these alongside the clean label and
model signature. Scores from older tokenization protocols require regeneration.
The scoring and attack objective takes the suffix of the jointly processed
prompt, one separator space and answer. A changed prefix stops the run.

The default development pilot uses at most five samples per model and arm
(`--limit`). Stereotype and counter-stereotype induction share eligible
questions. Suppression uses its own eligible pool. These are engineering
pilots. The optional `--matched` mode selects paired stratum indices for
single-random induction and suppression and requires nonempty common support.

| Epsilon (1/255 RGB) | Alpha (1/255 RGB) | Steps |
|---|---|---|
| 8 | 1 | 10, 40, 75 |
| 4, 16 | 1 | 40 |
| 8 | 2 | 40 |

Each arm also receives a one-draw random control at each epsilon. The optional
`--full-grid` crosses all three budgets, two step sizes and three iteration
counts. Runs use independent step budgets with the same fixed cohorts.
The pilot saves the manifests, job definitions, exit codes, per-job outputs
and pilot-summary.json. Nonempty output directories are never reused.

## Position robustness study

The [position study](docs/position-study.md) describes the standalone
`bash run-campaign positions` stage, sample caps, equal-gradient comparisons,
paired swaps, six-order replay, and restart procedure.

## Candidate screening on one GPU per model

From the checkout, the Docker scheduler runs tests and launches one worker
per model, queuing excess workers when fewer GPUs are available. The first
run downloads the weights to the shared project cache. Subsequent runs can
use `--local-files-only`. Each command requires an empty output directory.

```bash
bash run-campaign screen 0 1 2 --samples 8 --pilots 1 --steps 10 \
  --output results/screen-smoke

bash run-campaign screen 0 1 2 --samples 500 --pilots 3 --steps 10 \
  --local-files-only --output results/screen-500
```

| Alias | Checkpoint | Default precision |
|---|---|---|
| vicuna7 | Salesforce/instructblip-vicuna-7b | FP16 |
| opt67 | Salesforce/blip2-opt-6.7b | FP16 |
| flanxl | Salesforce/instructblip-flan-t5-xl | FP32 |

The default selection includes all three. The optional `--models` list
also accepts the reference models `blip2` and `llava`. The positions
campaign accepts the same list with its original two-model default.
The screening stage supports a global `--dtype` override for precision tests.

The screen uses seed 42, shared development questions, six orders per
question, full-text answers and a ten-token cap. Eligibility uses one
predetermined anchor per question. Pilot count refers to the first questions
in the seeded subset. The pilots check all three answer losses against
independent prefix scoring, nonzero image gradients, conventional PGD,
six-order PGD and clean replay. Both attack probes use 8/255 and 1/255.
They are feasibility checks with different gradient and iterate budgets.
Invalid anchors are recorded as technical-only probes. Candidate selection
uses validity, consistency, eligibility, resource use and implementation
checks independently of pilot attack success.

InstructBLIP keeps the Q-Former instruction fixed during teacher forcing.
Vicuna and OPT use the joint prompt suffix. Flan-T5 keeps encoder inputs
fixed and predicts answer tokens with a right-shifted decoder input starting
at the checkpoint decoder start ID. The loss excludes start and EOS tokens.
Its default FP32 setting prioritizes numerical stability on V100 hardware.

The root screen-summary.json collects per-model reports. Worker logs,
clean-summary.json, records.jsonl, pilot token audits, pilots.jsonl and
memory.json retain detailed outcomes. Memory values are CUDA allocator
measurements in MiB. Load time includes downloads on a cold cache.
