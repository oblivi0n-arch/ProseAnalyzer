# ProseAnalyzer

A sentence classifier for technical writing, trained and evaluated in Swift. It labels each sentence of a README or blog post by its function (qualification, illustration or assertion). Three variants are compared on the same data: Create ML with BERT transfer learning, a small linear head trained with MLX Swift on `NLEmbedding` sentence vectors, and the same head with the previous sentence as context.

> **Status: work in progress.** The training and evaluation pipeline works for both approaches. The macOS app target only contains a placeholder view.

## What it does

- Trains a 3-class sentence classifier (Signal / Framing / Filler) in two ways: Create ML BERT transfer learning, and a linear head on frozen sentence embeddings trained with MLX Swift.
- Evaluates both with leave-one-document-out cross-validation: per-class precision and recall, macro F1, a confusion matrix and the accuracy of always guessing the largest class.
- Prints misclassified sentences, so errors can be read instead of only counted (by default up to 15 errors of one class).
- Exports the trained Create ML `.mlmodel` for the planned app.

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
| **Qualification** | Limits, softens or contests a claim: a condition, scope limit, doubt, counter-point |
| **Illustration** | A concrete scene, an explicit example, an analogy or hypothetical, or an opening or rhetorical question |
| **Assertion** | A declarative statement of fact, mechanism, decision, instruction, number or conclusion (the default class) |

Earlier iterations used Signal / Framing / Filler (and a fourth class, Reflection). *Framing* ended up as a residual class, so the classes were redefined by sentence function (see the project site, ADR 7). Results are not comparable across class sets.

## Data

`data/labeled_v3.csv` is the current dataset: 427 sentences in 13 real documents, no synthetic data, one sentence per row, in document order. Columns: `doc`, `text`, `label`, `note`. Fragments shorter than 4 words and headings are excluded.

| Class | Sentences |
|---|---:|
| Assertion | 286 (67.0%) |
| Illustration | 87 (20.4%) |
| Qualification | 54 (12.6%) |

Per-document counts come from the `dist` mode. Three documents (post-001, blog-002, blog-003) make up 55.5% of the sentences.

## Approaches

**Create ML.** `MLTextClassifier` with BERT transfer learning, English, automatic validation split. Training is deterministic: identical runs give identical predictions.

**MLX.** Each sentence becomes a 512-dimensional vector from `NLEmbedding.sentenceEmbedding(for: .english)` (frozen). One linear layer (512 → 3) is trained with my own loop in MLX Swift: cross-entropy with a per-sample weight of `n / (k * count of its class)` over the classes present in the training fold, Adam, learning rate 0.01, 150 full-batch epochs, no regularization and no validation split. Epochs and learning rate were fixed in advance, not tuned on the folds. Weights are initialized with a fixed seed (42); two runs give identical confusion matrices. (Runs on the first dataset, made before seeding, gave 79, 80 and 81 correct out of 166.) A variant with the previous sentence as context (1024 dims) is reported separately.

## Evaluation

- **Leave-one-document-out.** Each real document is held out once; the model trains on all other documents. Only real documents are ever tested (v3 has no synthetic data; in v2 synthetic posts were used for training only).
- **Baseline.** Always predicting the largest class (Signal in v1/v2, Assertion in v3).
- **Macro F1** averages the F1 of the three classes, so a rare class counts as much as a common one.
- The program prints whole percents. The numbers below have one decimal and are computed from the confusion matrices.

## Results

### Current dataset (`labeled_v3.csv`): 13 real documents, 427 sentences

| Metric | Create ML | MLX head | MLX with context | Baseline (always Assertion) |
| :--- | :---: | :---: | :---: | :---: |
| Accuracy | 66.7% (285/427) | 64.6% (276/427) | 66.3% (283/427) | 67.0% (286/427) |
| Qualification F1 | 6.9% | 36.7% | 23.1% | 0% |
| Illustration F1 | 9.9% | 42.4% | 46.8% | 0% |
| Assertion F1 | 80.0% | 77.3% | 79.0% | 80.2% |
| Macro F1 | 32.3% | 52.1% | 49.6% | 26.7% |

### Second dataset (`labeled_v2.csv`): 6 real documents, 241 sentences

| Metric | Create ML | MLX (class-weighted linear head) | Baseline (always Signal) |
| :--- | :---: | :---: | :---: |
| Accuracy | 67.2% (162/241) | 73.4% (177/241) | 76.3% (184/241) |
| Signal F1 | 81.5% | 84.5% | 86.6% |
| Framing F1 | 35.4% | 47.7% | 0% |
| Filler F1 | 20.0% | 18.8% | 0% |
| Macro F1 | 45.6% | 50.3% | 28.9% |

Confusion matrices (rows = true class, columns = predicted):

| MLX | Signal | Framing | Filler |
|---|---:|---:|---:|
| Signal | 153 | 18 | 13 |
| Framing | 20 | 21 | 4 |
| Filler | 5 | 4 | 3 |

| Create ML | Signal | Framing | Filler |
|---|---:|---:|---:|
| Signal | 141 | 30 | 13 |
| Framing | 17 | 17 | 11 |
| Filler | 4 | 4 | 4 |

### First dataset (`labeled.csv`): 5 real documents, 166 sentences

| Metric | Create ML | MLX | Baseline (always Signal) |
| :--- | :---: | :---: | :---: |
| Accuracy | 59.6% (99/166) | 47.6–48.8% (79–81/166, three runs) | 63.9% (106/166) |
| Macro F1 | 36.7% | about 30% | 26.0% |

All 7 real Filler sentences of this dataset sit in one document, so in cross-validation the model never saw a real Filler example when that document was held out. Filler could not be measured there at all.

## Conclusions

**Established**

- No variant beats the majority baseline on accuracy on any dataset (v3: 285, 276 and 283 correct vs 286).
- On v3 the MLX variants beat the macro F1 baseline (52.1% and 49.6% vs 26.7%). Create ML (32.3%) barely does: it predicts Assertion for almost everything (recall 3.7% and 5.7% on the other two classes).
- Filler in dataset v2 has 12 real sentences in 3 documents. MLX found 3 of them and raised 17 false alarms, Create ML found 4 and raised 24. This is not a result about Filler.
- Changing the dataset did not move all metrics in one direction. MLX improved on both the accuracy gap to the baseline (from about -16 to -3 points) and the macro F1 margin. For Create ML the accuracy gap widened (from about -4 to -9 points) while the macro F1 margin grew (from about +11 to +17). The data also changed in size, documents and class definitions at once, so the change cannot be attributed to one cause.
- Create ML and MLX runs are reproducible.

**Not established**

- That MLX is better than Create ML. The ranking flips between the two datasets, MLX uses class weights and Create ML does not, the minority classes have 12 and 45 sentences, and two documents make up 70% of the evaluated sentences.
- The previous sentence did not help on v2 (71.0% vs 73.4%) and gave no clear gain on v3 (macro F1 49.6% vs 52.1%); single runs.
- What limits the models: single-sentence embeddings, label quality or corpus size. Framing/Signal boundary cases are the most common errors, which fits all three.
- Anything about writers other than me.

## Limitations

- Small corpus: 13 real documents, one author. Three documents make up 55.5% of the sentences. Qualification has 54 sentences, so differences of a few points are noise (single runs, no confidence intervals).
- Class definitions were refined after reading errors from cross-validation, and the two approaches and several variants were compared on the same folds. The numbers are therefore optimistic. The final test below exists for exactly that reason.
- Labels are subjective and partly LLM-made: LLM first, my review second. A pre-relabeling check on 34 sentences found about 24% borderline cases.
- Filler cannot be evaluated meaningfully with 12 real examples.

## Final test

One blog post, never labeled, analyzed or used in training, is reserved for a single final measurement. The model was chosen in advance by the highest leave-one-document-out macro F1: the MLX head on `labeled_v3.csv`. The protocol is on the project site (ADR 8). Results will be added here after the test.

## Lessons

- A baseline comes first. On the first dataset Create ML scored 59.6%, which sounded fine until the majority class alone scored 63.9%.
- Accuracy cannot be compared across different class sets, because each set has its own baseline. Macro F1 and per-class recall are more honest here.
- Generated data in a single style teaches the model the style, not the class (observed in earlier runs). Counterexamples in the same voice are needed.
- Split by document, not by sentence, and label in order instead of picking examples.
- A rare class needs real examples from several documents. More synthetic ones do not fix the measurement.
- When labelers hesitate, the definition is usually the gap, not the model.
- Check what actually lands in the test set. A naming convention in the data decides which documents are held out, so print the folds and the sentence count after every change to the data.
- A result below the baseline is still a result, as long as the baseline is printed next to it.

## Running it

1. Open `ProseAnalyzer.xcodeproj` and select the `Trainer` scheme. Build and run from Xcode: the MLX package needs Xcode to build its Metal shaders (plain `swift build` does not), and the first build takes a few minutes.
2. Edit Scheme, Run, Options: set the working directory to the repository root.
3. Edit Scheme, Run, Arguments: pass one of
   - `eval`: Create ML cross-validation and metrics,
   - `mlx-eval`: the same for the MLX head,
   - `export`: train Create ML on every row of the CSV (synthetic posts included) and write the model to `Models/`,
   - `probe`, `mlx`, `mlx-sanity`: smoke tests (embedding vectors, a first MLX tensor, in-sample accuracy of the MLX head, which should be all correct).
4. Settings live in `Config` in `Trainer/Dataset.swift` (data path, classes, label map, synthetic policy, Create ML parameters). The MLX settings (`epochs`, `learningRate`) are in `MLXHead.swift`. To reproduce the first-dataset results, set `Config.dataPath` to `data/labeled.csv`.

## Dependencies

This project relies on the following third-party Swift packages:

- **[mlx-swift](https://github.com/ml-explore/mlx-swift)** — Apple Machine Learning Research (MIT License)
- **[swift-numerics](https://github.com/apple/swift-numerics)** — Apple Inc. (Apache License 2.0)

## License

© 2026 oblivi0n-arch. All rights reserved.

This covers the source code. None of it may be copied, changed or redistributed without written permission. Training data derived from personal writings and project notes is excluded from any open redistribution. Third-party dependencies remain governed by their respective licenses listed in [Dependencies](#dependencies).