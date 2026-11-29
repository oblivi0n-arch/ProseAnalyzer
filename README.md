# ProseAnalyzer

A sentence classifier for technical writing, trained and evaluated entirely in Swift with Create ML. It labels each sentence of a README or blog post by its function (concrete signal, framing or filler), and the evaluation is the point: leave-one-document-out, a majority-class baseline and a full error report.

> **Status: v0.1.0 checkpoint.** The training and evaluation pipeline works. The macOS app is not built yet.

## What it does

- Trains a 3-class sentence classifier (Signal / Framing / Filler) with BERT transfer learning in Create ML.
- Evaluates it with leave-one-document-out cross-validation: per-class precision and recall, macro F1, a confusion matrix and the accuracy of always guessing the largest class.
- Prints every misclassified sentence, so errors can be read instead of only counted. Exports the trained `.mlmodel` for the planned app.

## Built with

<!-- quieta:built-with -->
- SwiftUI
- CreateML
- MLX
- MLXNN
- MLXOptimizers
- NaturalLanguage
- TabularData
<!-- /quieta:built-with -->

## Requirements

<!-- quieta:requirements -->
- macOS 14 or later
- Xcode 27.2 or later
<!-- /quieta:requirements -->

## Why

I tend to ramble and pad my writing, and I dislike writing documentation. The goal is a local tool that shows which sentences carry content and which only fill space, with different expectations per text type: a README should be almost all concrete, a blog post can reflect more. This repository covers the first half of that: a model, and an honest measurement of how well it works.

## Classes

| Class | What it means |
|---|---|
| **Signal** | Concrete fact, mechanism, decision, instruction, description of how something works |
| **Framing** | Introductions, transitions, context, and scenarios that set up a problem before the text solves it |
| **Filler** | Adds nothing to the text's purpose: self-comment, empty hedges, marketing language, platitudes |

The first design had a fourth class, **Reflection** (a conclusion or lesson about a class of things). It could not be learned: in the four-class runs its recall stayed below 10%, with errors split between Signal and Framing. It is now merged into Signal through `Config.labelMap`.

## Data

- A hand-labeled corpus from my own writing: 5 real documents (2 READMEs, a project page and blog posts), one sentence per row, labeled by sentence function.
- Columns: `doc`, `text`, `label`, `note`. The `note` column marks uncertain labels with `?`.
- Two synthetic sets (`made-up`, `made-up-2`) were generated with an LLM from written definitions. They are only ever used for training, never for testing, and the default configuration does not use them (see Results).
- Only 8 real Filler sentences exist, all in one document. Filler is therefore not reliably measurable.
- A separate blog post is held out for one final evaluation. It has not been labeled or run yet.

## Results

Leave-one-document-out over the 6 real documents in `labeled_v2.csv`
(241 sentences). The 4 synthetic posts (42 sentences) are used for
training only and are never held out.

| Metric | Create ML | MLX (class-weighted linear head on NLEmbedding) | Baseline (always Signal) |
| :--- | :---: | :---: | :---: |
| Accuracy | 67.2% (162/241) | 73.4% (177/241) | 76.3% |
| Signal F1 | 81.5% | 84.5% | 86.6% |
| Framing F1 | 35.4% | 47.7% | 0% |
| Filler F1 | 20.0% | 18.8% | 0% |
| Macro F1 | 45.6% | 50.3% | 28.9% |

Earlier dataset (v1, 166 sentences, 5 documents, baseline 63.9%):
Create ML 59.6%, MLX 47.6–48.8% accuracy.

What the numbers show:

- Neither model beats the always-Signal baseline on accuracy. Both beat it
  on macro F1, i.e. they carry some information about Framing and Filler.
- MLX is ahead of Create ML on v2, but behind it on v1, and it also uses
  class weights while Create ML does not. The ranking is not established.
- Filler has 12 real sentences (MLX found 3, Create ML 4, with many false
  alarms). No conclusion can be drawn about it.
- Two documents make up 70% of the evaluated sentences.
- Class definitions, class weights and epochs were chosen while looking at
  these same folds, so the numbers are optimistic. The reserved final test
  sentence has not been used.
- v1 and v2 are not directly comparable (different data and class definitions).
- Create ML runs are deterministic. MLX is not seeded yet; v1 runs gave
  79–81 correct out of 166.

Hypothesis (not tested): classifying each sentence in isolation from frozen
`NLEmbedding` vectors is probably the main ceiling, since Framing/Signal
boundary cases are the most common errors.

## Limitations

- Small corpus, five documents, mostly one author's style. Results will not generalize to other writers.
- Class definitions were refined after reading errors from the cross-validation. This is normal during development but means the numbers are not a clean test. The held-out post is for exactly that reason.
- Labels are subjective and unvalidated: no second annotator, and my own re-labeling consistency has not been measured.
- Filler cannot be evaluated meaningfully with 8 real examples.

## Lessons

- A baseline comes first. Accuracy of 65% sounded fine until the majority class alone scored 70%.
- Accuracy cannot be compared across different class sets, because each set has its own baseline. Macro F1 and per-class recall are more honest here.
- Generated data in a single style teaches the model the style, not the class. Counterexamples in the same voice are needed.
- Split by document, not by sentence, and label in order instead of picking examples.
- A rare class needs real examples from several documents. More synthetic ones do not fix the measurement.
- When labelers hesitate, the definition is usually the gap, not the model.

## Running it

1. Open `ProseAnalyzer.xcodeproj` and select the `Trainer` scheme.
2. Edit Scheme, Run, Options: set the working directory to the repository root.
3. Edit Scheme, Run, Arguments: pass `eval` (cross-validation and metrics) or `export` (train on all data and write the model to `Models/`).
4. Settings live in one place, `Trainer/Dataset.swift` (`Config`): classes, label map, synthetic data policy and model parameters.

## Dependencies

This project relies on the following third-party Swift packages:

- **[mlx-swift](https://github.com/ml-explore/mlx-swift)** — Apple Machine Learning Research (MIT License)
- **[swift-numerics](https://github.com/apple/swift-numerics)** — Apple Inc. (Apache License 2.0)

## License

© 2026 oblivi0n-arch. All rights reserved.

This covers the source code. None of it may be copied, changed or redistributed without written permission. Training data derived from personal writings and project notes is excluded from any open redistribution. Third-party dependencies remain governed by their respective licenses listed in [Dependencies](#dependencies).
