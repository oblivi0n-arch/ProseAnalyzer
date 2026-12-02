# Changelog

All notable changes to this project are documented in this file.
The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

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
