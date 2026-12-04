# Changelog

All notable changes to this project are documented in this file.
The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.4.0] - 2026-12-04

_Final test on the held-out post, MLX export and rule baseline._

Fourth checkpoint. The final test is run and reported; further work on model training is stopped and the project is archived.

## Added

* MLX export: `mlx-export` trains MLX head and MLX head with context on all of v3 and saves the weights (safetensors, 512 and 1024 inputs) to `Models/mlx/`, with a save/load round-trip check
* Held-out post `data/heldout_post.csv`: 84 sentences in text order, markdown markup removed before the test, never read by the training or evaluation modes
* `final-test` mode: loads the saved weights and runs each model once on the post, nothing is trained
* Rule baseline (`RuleBaseline.swift`): keyword list from the class definitions in ADR 7, no training
* Baseline macro F1 in the metrics output, and the number of sentences on which the two MLX models differ
* Output formatting: full class names, fixed-width columns, separated confusion matrix; mistakes are printed for every class
* README rewritten: results, final test, instructions for reproducing it

Results (final test, 84 sentences: 47 Assertion, 22 Illustration, 15 Qualification; one run per model, baselines always reported)

* Majority baseline 56.0% accuracy / 23.9% macro F1
* Rule baseline 84.5% / 78.3%
* MLX head 66.7% / 57.0%
* MLX head with context 71.4% / 64.0%
* The two MLX models differ on 20 of 84 sentences; 60 vs 56 correct sentences counts as a tie by the ADR 8 protocol

Known limitations

* One post and 84 sentences; Qualification has 15, so one sentence moves its recall by almost 7 points
* Both MLX variants beat the majority baseline but neither beats the rule baseline; most of its Illustration score comes from the question mark (17 of 22 Illustration sentences are questions, noticed after the test)
* Each model run once, from one training seed; the result says nothing about other authors
* Labels come from an LLM first and my review second; 9 sentences marked as close calls between two classes
* Create ML was not tested on the post
* The saved weights depend on NLEmbedding vectors (trained on macOS 27.2.1); on other versions results may differ slightly

## [0.3.0] - 2026-12-02

_Corpus v3 with redefined classes (Qualification, Illustration, Assertion) and its experiments._

Third checkpoint. The last iteration of model training is done and results are frozen; the final test on the held-out post is not run yet.

Added
* Corpus v3: 13 real documents, 427 sentences, no synthetic data, labeled with the new function-based classes (ADR 7)
* Fragments shorter than 4 words excluded before labeling
* Runs on v3 for Create ML, MLX head and MLX head with context (LODO, 13 folds)
* Runs on `labeled.csv` (four classes and three after merging) added to the results for completeness
* Project site: runs, conclusions and ADR 8 (final test protocol)

Results (LODO, one run per variant after determinism check, baseline always reported)
* v3, baseline 66.0% accuracy / about 26% macro F1: Create ML 66% / 32%, MLX 64% / 52%, MLX with context 66% / 49%

Known limitations
* Accuracy stays at or below the baseline; macro F1 is far above it, but only the MLX variants
* Qualification is the weakest class (F1 about 35% for MLX)
* Labels come from an LLM first and my review second; results are not comparable with v1 or v2 (different classes)
* Single runs, no confidence intervals; differences of 1-3 points are noise
* MLX export not implemented

Next: final test on the held-out post (MLX head, selected by macro F1)

## [0.2.0] - 2026-12-02

_MLX training loop, versioned corpora and the end of the three-class iteration._

Second checkpoint. The MLX path works and the three-class experiment is closed; the app is not built.

### Added
- MLX Swift training path next to Create ML: linear head on 512-dim sentence embeddings, class-weighted loss, Adam, fixed seed 42 (two runs give identical confusion matrices)
- Exploratory variant with the previous sentence as context (1024 dims)
- `dist` mode: class distribution, fold count and per-document counts
- Corpus v2 (full documents, 241 evaluated sentences, 6 folds, synthetic sentences in training only)

### Results (LODO, one run per variant, baseline always reported)
- v2, baseline 76.3% accuracy / 28.9% macro F1: Create ML 67.2% / 45.6%, MLX 73.4% / 50.3%, MLX with context 71.0% / 42.7%

### Known limitations
- No model beats the accuracy baseline; both beat the macro F1 baseline; model order is not established
- Filler is inconclusive (12 test sentences in v2)
- Training loss falls to ~0.001 (overfitting suspected, not tested)
- Markdown normalization and `splitSentences` not implemented; Create ML run is not repeated for determinism
- Held-out post unused

Next: redesigned classes, one final iteration

## [0.1.0] - 2026-11-29

_Create ML baseline with LODO (Leave-one-document-out) evaluation._

First checkpoint. The training and evaluation pipeline works; the app is not built yet.

### Added
- 3-class sentence classifier (Signal / Framing / Filler) trained with Create ML
- Leave-one-document-out evaluation: per-class precision/recall, macro F1, confusion matrix, majority-class baseline
- Error report listing misclassified sentences
- Labeled corpus (5 documents), labeling guide, experiment log and decision records (docs/)

### Known limitations
- Does not clearly beat the baseline; Filler cannot be measured reliably (8 real examples)
- Held-out document not evaluated yet

Next: MLX Swift experiment (experiment/mlx), context experiment, macOS app
