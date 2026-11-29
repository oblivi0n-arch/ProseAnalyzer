# Changelog

All notable changes to this project are documented in this file.
The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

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
