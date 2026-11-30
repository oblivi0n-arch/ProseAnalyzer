# ProseAnalyzer

A sentence classifier for technical writing, trained and evaluated in Swift. It labels each sentence of a README or blog post by its function (concrete signal, framing or filler). Two approaches are compared on the same data: Create ML with BERT transfer learning, and a small linear head trained with MLX Swift on `NLEmbedding` sentence vectors. The evaluation is the point: leave-one-document-out, a majority-class baseline and a full error report.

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
| **Signal** | Concrete fact, mechanism, decision, instruction, description of how something works |
| **Framing** | Introductions, transitions, context, and scenarios that set up a problem before the text solves it |
| **Filler** | Adds nothing to the text's purpose: self-comment, empty hedges, marketing language, platitudes |

The first design had a fourth class, **Reflection** (a conclusion or lesson about a class of things). It could not be learned: in the four-class runs its recall stayed below 10%, with errors split between Signal and Framing. It is now merged into Signal through `Config.labelMap`.

## Data

`data/labeled_v2.csv` is the current dataset: 283 sentences in 10 documents, one sentence per row, in document order. Columns: `doc`, `text`, `label`, `note`. The `note` column marks uncertain labels with `?` (54 of 283 rows have a note). Headings were left out of the corpus, so the app will have to strip them before analysis.

| Document | Kind | Sentences | Signal | Framing | Filler |
|---|---|---:|---:|---:|---:|
| blog-01 | real | 85 | 58 | 20 | 7 |
| sariel-site | real | 84 | 71 | 9 | 4 |
| ashira-adr-002 | real | 33 | 27 | 6 | 0 |
| ashira-site | real | 17 | 15 | 1 | 1 |
| sariel-idea | real | 12 | 4 | 8 | 0 |
| irin-site | real | 10 | 9 | 1 | 0 |
| **Real, total** | | **241** | **184** | **45** | **12** |
| synthetic-post-01 | synthetic | 10 | 4 | 1 | 5 |
| synthetic-post-02 | synthetic | 8 | 4 | 2 | 2 |
| synthetic-post-03 | synthetic | 12 | 6 | 1 | 5 |
| synthetic-post-04 | synthetic | 12 | 6 | 1 | 5 |
| **Synthetic, total** | | **42** | **20** | **5** | **17** |

- The 6 real documents come from my own writing. Labels were first assigned by an LLM from written class definitions and then reviewed by me. I did not record how many labels I changed.
- The 4 synthetic posts were written together with an LLM to cover gaps (mostly Filler) and then split into sentences. They are used for training only and are never held out. `Config.syntheticPrefixes` and `Config.includeSynthetic` control this.
- `data/labeled.csv` is the first dataset (5 real documents, 166 sentences, plus two older synthetic sets that are switched off). Results on it are kept below for comparison.

## Approaches

**Create ML.** `MLTextClassifier` with BERT transfer learning, English, automatic validation split. Training is deterministic: identical runs give identical predictions.

**MLX.** Each sentence becomes a 512-dimensional vector from `NLEmbedding.sentenceEmbedding(for: .english)` (frozen). One linear layer (512 → 3) is trained with my own loop in MLX Swift: cross-entropy with a per-sample weight of `n / (k * count of its class)` over the classes present in the training fold, Adam, learning rate 0.01, 150 full-batch epochs, no regularization and no validation split. Epochs and learning rate were fixed in advance, not tuned on the folds. Weights are initialized randomly and the run is not seeded yet. On the first dataset the head fit its training data completely (166 of 166 in-sample), so it memorizes; whether that matters on v2 has not been checked.

## Evaluation

- **Leave-one-document-out.** Each real document is held out once; the model trains on all other documents plus the synthetic posts. Only real documents are ever tested.
- **Baseline.** Always predicting the largest class (Signal). Its accuracy is the share of that class; its macro F1 is the F1 of that constant prediction averaged over the three classes (the two other classes score 0).
- **Macro F1** averages the F1 of the three classes, so a rare class counts as much as a common one.
- The program prints whole percents. The numbers below have one decimal and are computed from the confusion matrices.

## Results

### Current dataset (`labeled_v2.csv`): 6 real documents, 241 sentences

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

- Neither model beats the always-Signal baseline on accuracy, on either dataset. On the current one MLX is 7 sentences short of it (177 vs 184 correct).
- Both models beat the baseline on macro F1 (50.3% and 45.6% vs 28.9%). The gain comes from Framing; Filler is too small to say anything.
- Filler has 12 real sentences in 3 documents. MLX found 3 of them and raised 17 false alarms, Create ML found 4 and raised 24. This is not a result about Filler.
- Changing the dataset did not move all metrics in one direction. MLX improved on both the accuracy gap to the baseline (from about -16 to -3 points) and the macro F1 margin. For Create ML the accuracy gap widened (from about -4 to -9 points) while the macro F1 margin grew (from about +11 to +17). The data also changed in size, documents and class definitions at once, so the change cannot be attributed to one cause.
- Create ML runs are reproducible. MLX is not seeded yet: three runs on the first dataset gave 79, 80 and 81 correct out of 166.

**Not established**

- That MLX is better than Create ML. The ranking flips between the two datasets, MLX uses class weights and Create ML does not, the minority classes have 12 and 45 sentences, and two documents make up 70% of the evaluated sentences.
- That the previous sentence helps. The idea (concatenating the previous sentence's vector) has not been tested under the current protocol.
- What limits the models: single-sentence embeddings, label quality or corpus size. Framing/Signal boundary cases are the most common errors, which fits all three.
- Anything about writers other than me.

## Limitations

- Small corpus: 6 real documents, mostly one author's style. Two documents (blog-01 and sariel-site) make up 70% of the evaluated sentences. The standard error of an accuracy on 241 sentences is about 3 points even if sentences were independent; they are not, so the real uncertainty is larger.
- Class definitions were refined after reading errors from cross-validation, and the two approaches and several variants were compared on the same folds. The numbers are therefore optimistic. The final test below exists for exactly that reason.
- Labels are subjective and partly LLM-made: there is no independent human annotator, and neither the agreement between the LLM draft and my final labels nor my own re-labeling consistency has been measured.
- Filler cannot be evaluated meaningfully with 12 real examples.

## Final test

A separate blog post I wrote is reserved for one final measurement. It has not been labeled or run yet. The results will be written here as soon as the test is made.

## Next steps

- Seed the MLX run and check that two runs give identical numbers.
- Check whether MLX errors concentrate on rows marked `?`.
- One run of the previous-sentence variant (`[previous vector, current vector]`, a zero vector for the first sentence), fixed in advance and reported as exploratory.
- Make the app split text into sentences the same way the corpus was split, and strip headings first.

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