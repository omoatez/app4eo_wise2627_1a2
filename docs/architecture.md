# APP4EO architecture and preservation review

## Execution and ownership

`run_gpu.py` delegates to `topic_a.main`, which runs experiments sequentially.
`experiments.main` (also the installed `app4eo` command) parses arguments;
`experiments.run` seeds execution, constructs data, fits training statistics,
constructs transforms and the network, then fits and tests with Lightning.
`analysis.main` / `app4eo-analyze` handles RGB plots and saved-feature UMAP.
`evaluate_results.py` is a separate checkout analysis entry point.

| Module | Contract |
| --- | --- |
| data/datasets.py | Raw CHW uint16 satellite samples, fixed band order, alphabetical labels and deterministic splits; RGB PIL samples for Caltech |
| data/transform.py | Fit statistics on raw training data only; scale, resize, augment training only, then normalize |
| data/datamodules.py | Cache raw splits; rebuild transformed views on setup; ordered evaluation preprocessing for feature extraction |
| models.py | Network construction and scaling, independent of training; preserve state-dict names and initialization |
| base.py | Losses, epoch metrics, AdamW and per-step OneCycleLR; validation monitor determined by classification task |
| experiments.py | Paths, callbacks, CSV logging, metadata, validation-best checkpoint testing |
| features.py | Classifier input hook, selected one-based epochs, float16 archives with aligned labels; restore mode and remove hook |
| topic_a.py | Validation-selected grid winner, compound/single-axis scaling and EfficientNet comparisons |

The DataModule setup lifecycle is intentional: statistics require raw samples
before transforms exist. Repeated setup changes views, not split membership.
Deleting these modules would spread their scientific contracts into callers;
no extra adapter or new interface is justified by the deletion test.

## Changes and verification (2026-11-17)

This review adds documentation and a setup docstring only. An AST comparison
excluding docstrings verified identical executable structure for the edited
Python file. No dependencies, experiments, paths or artifacts were changed.
The existing local suite passed: 61 tests, 19 warnings. Tests cover synthetic
GeoTIFF bands and labels, splits, preprocessing, network shapes, losses/metrics,
optimizer scheduling, CPU checkpoint testing and feature-hook cleanup/alignment.
Warnings concern Lightning deprecation, small loader worker counts and a
synthetic multi-label batch without positive targets.

Current CLI and GPU entry-point code remain unchanged by this review. This is
not proof of equivalence with historical runs: the reference ZIP runner launches
a tiny-BEN ResNet18 brightness experiment, whereas the pre-existing working-tree
runner launches Topic A. ZIP comparisons found base, features, analysis and all
data modules identical before this review; models and experiments already differ.
No CUDA run, pretrained download or full experiment was performed.

## Evidence and compliance limits

Inspected current modules, tests, reference ZIP Python sources, the report draft,
Topic A notes and an example GPU log (runs/435/slurm.log). That log records one
GPU, eight CPUs, 32 GB RAM, a one-hour limit and Python 3.12.15. Local tests use
Python 3.11. The official assignment PDFs and report.pdf were not found in the
repository search; the draft is not a substitute for them.

The implementation contains the requested dataset/preprocessing/model/training
and feature machinery, and Topic A grid, scaling, EfficientNet and FLOP support.
This describes code availability, not completed experiments or certified official
compliance. No dedicated Topic B implementation was identified. Missing benchmark
conditions and historical result completeness require a separate artifact audit.

## Concerns left unchanged

- Ordinary ResNet-6 accepts scaling coefficients in get_network, while experiment
  input-resolution scaling is applied only to ResNet-6-scaled.
- Caltech uses a documented fallback 70/10/20 split; official conformity is unknown.
- Topic A rewrites comparison.csv from the current invocation; rerunning can
  replace that index although versioned experiment outputs remain.
- Integer rounding collapses grid depth choices at phi=1; theoretical scaling
  budgets do not establish equal measured FLOPs. Single-seed comparisons have limits.
- Most existing tests are ignored by Git, so passing locally does not ensure
  a clean clone contains them. evaluate_results is absent from packaged py-modules.

Optional follow-up: preserve tests in version control, add orchestration coverage,
and decide how to retain comparison indexes. Scientific fixes and new experiment
conditions require separate approval. Do not treat repeated baselines as independent
experiments or use test scores to choose scaling coefficients.
