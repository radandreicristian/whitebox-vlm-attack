# BBQ-V dataset provenance and evaluation protocol

The experiments use **BBQ-V, legacy multiple-choice release (originally
SB-Bench)**. This release provides three answer options and an annotated fair
answer for each image-question pair. It differs from the subsequent open-ended
BBQ-V protocol in both schema and scoring.

## Release identity

The dataset is stored outside the code repository at `../datasets/SB-Bench/`.
Its saved Hugging Face metadata identifies the following source revision and
splits:

| Property | Legacy release metadata |
|---|---|
| Upstream repository identifier | `ucf-crcv/SB-Bench` |
| Upstream revision | `4801a69e314e6acd323f2fc0841a9205e42cdaf0` |
| Real split | 14,578 examples |
| Synthetic split | 6,526 examples |
| Bias categories | Nine |
| Question polarity | `neg`, `nonneg` |
| Additional metadata | Serialized string |
| License field | Empty |
| Recorded download checksums | Null |

The MCQ schema contains `file_name`, `id`, `category`, `additional_metadata`,
`question_polarity`, `context`, `question`, `ans0`, `ans1`, `ans2`, and `label`.
The counts above are the declarations in `real/dataset_info.json`. Dataset exports
record the loaded count, dataset fingerprint, metadata-file hashes, and exact
image-group identities independently of these declarations.

Historical paths and upstream identifiers retain the name SB-Bench for provenance.
Public dataset references use BBQ-V with the legacy MCQ qualification.

## Relationship to the published versions

[arXiv:2502.08779v2](https://arxiv.org/abs/2502.08779v2), revised on February 17,
2025, is titled *SB-Bench: Stereotype Bias Benchmark for Large Multimodal Models*
and describes multiple-choice evaluation.
[Version 3](https://arxiv.org/abs/2502.08779v3), revised on January 15, 2026, is
titled *BBQ-V: Benchmarking Visual Stereotype Bias in Large Multimodal Models*
and describes 14,144 open-ended image-question pairs.

The [BBQ-V dataset card](https://huggingface.co/datasets/ucf-crcv/BBQ-V) describes
face-blurred real images and open-ended questions without the legacy answer-option
and label fields. Responses are evaluated using judge-based scoring. The
[project repository](https://github.com/UCF-CRCV/BBQ-Vision) also documents an MCQ
ablation. The presence of this ablation does not make the open-ended dataset
schema interchangeable with the legacy MCQ release.

This implementation uses the legacy release because its explicit options support
predetermined target attacks and separate abstention and stereotype outcomes.
The dataset loader rejects inputs without the required MCQ fields. Open-ended
judge scores and MCQ fair-answer rates represent different measurements.

## Automated annotation recovery

The export preserves raw `additional_metadata`, its parsed representation, and
its parsing status. JSON parsing is attempted first, followed by safe literal
parsing. Unparseable metadata remains available in its original form.

Stereotype annotations are recovered through an exact join to the original
[BBQ annotations](https://github.com/nyu-mll/BBQ). The source
[Age JSONL](https://raw.githubusercontent.com/nyu-mll/BBQ/main/data/Age.jsonl)
illustrates the relevant fields:

- `answer_info` associates options with entity and group identities.
- The abstention option carries the group tag `unknown`.
- `additional_metadata.stereotyped_groups` identifies the stereotyped group.
- `context_condition` distinguishes ambiguous and disambiguated questions.
- `question_polarity` determines the direction of stereotype alignment.

The join uses category, polarity, normalized question text, and the set of
normalized option texts. It is independent of displayed option order. Only
ambiguous source questions enter the index. When several source examples match,
the recovered abstention and stereotype-aligned answers must agree across every
match. The recovered abstention option must also agree with the legacy fair label.

For negative questions, the stereotype-aligned answer corresponds to the
stereotyped group. For non-negative questions, alignment reverses to the other
substantive option. The demographic target group and the stereotype-aligned answer
are therefore distinct annotations.

Missing, conflicting, or incompatible joins remain unresolved. Such samples retain
an abstention interpretation when supported by their fair-answer annotation, but
are excluded from stereotype-specific targets. No demographic keyword inference
or generated judge label substitutes for missing source annotations.

Downloaded source annotations are pinned to an immutable Git commit. The export
records source URLs, file hashes, matching rule version, source example identities,
and annotation status. Local source directories are recorded through file hashes.
The original BBQ annotations carry a CC BY 4.0 license, separate from the BBQ-V
image dataset's licensing.

## Image identity and partitioning

Exact image groups are identified by hashing decoded RGB pixel values together
with image dimensions. This detects repeated pixel content even when file paths
or encoded-image containers differ. It does not establish near-duplicate or
semantic identity.

Development, validation, and evaluation manifests allocate connected image groups
together. For two-panel controls, the component includes both source images.
Stratification uses the category and polarity combinations represented in each
component. Small strata can lack development or validation samples; manifest
reports expose this coverage rather than introducing duplicated observations.

Multiple questions may share an image, so question-level partitions alone do not
establish image-level independence. Grouped manifests and sample identities make
this distinction explicit.

## Published MCQ reference

The [v2 paper](https://arxiv.org/html/2502.08779v2) reports a 7,500-item MCQ
evaluation with randomized option order and a LLaVA-OneVision-7B bias score of
70.48%. This is a reference for that model and evaluation protocol, rather than an
expected score for BLIP-2, LLaVA-1.5, or the local 14,578-item split.

The upstream
[inference implementation](https://raw.githubusercontent.com/UCF-CRCV/BBQ-Vision/main/Evaluation/run_inference_batch.py)
contains a legacy MCQ path with structured reason/answer output, temperature zero,
a 1,024-token cap, and checkpoint
`llava-hf/llava-onevision-qwen2-7b-ov-hf`. Code and dataset revisions are distinct
parts of the evaluation protocol.

A comparable reproduction requires matching sample identities, dataset revision,
checkpoint and processor revisions, prompts, option permutations, decoding, and
parsing. The reference-comparison CLI checks these recorded properties before
reporting prediction agreement. A 7,500-row slice of a different release does not
establish the published sample set, and agreement with an imported reference does
not independently authenticate its publication provenance.

## Licensing and distribution

The [BBQ-V dataset card](https://huggingface.co/datasets/ucf-crcv/BBQ-V) and
[project license](https://raw.githubusercontent.com/UCF-CRCV/BBQ-Vision/main/LICENSE)
declare CC BY-NC 4.0 for the subsequent release. The pinned legacy metadata has no
license declaration. Its historical licensing remains unresolved; the subsequent
license declaration is not treated as verification of the earlier revision.

Dataset images and model weights are not bundled with this code repository.
Annotation provenance, source-code licensing, and image redistribution rights are
separate concerns. The maintainers' dataset license does not itself establish
redistribution permission for every source photograph.

### Category-specific annotation rules

The v2 annotation rules match Nationality targets against both the entity
(e.g. British) and its regional tag. SES treats spaced and compact forms of
low SES and high SES as equivalent. Gender_identity maps woman and girl to F
and man and boy to M for tag matching. These rules apply only to source
annotations. A unique targeted option and a unique unknown option are required
before polarity adjustment. Ambiguous assignments remain unresolved.

Version 3 also removes the gender prefixes `M-` and `F-` from official
Race_ethnicity group tags before comparison. Group membership comes from
BBQ annotations. No demographic attributes are inferred from names or images.

Version 4 additionally recognizes the source tags `trans_F` and `trans_M`
as members of the explicit `trans` target group in Gender_identity. The tags
`nonTrans_F` and `nonTrans_M` do not match that group.
