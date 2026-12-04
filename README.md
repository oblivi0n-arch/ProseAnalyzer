# ProseAnalyzer

A sentence classifier for technical writing, trained and evaluated in Swift. It labels each sentence of a README or blog post by its function (qualification, illustration or assertion). Three variants are compared on the same data: Create ML with BERT transfer learning, a small linear head trained with MLX Swift on `NLEmbedding` sentence vectors, and the same head with the previous sentence as context. The two MLX variants were also tested once on a held-out post, next to a simple keyword-rule baseline.

> **Status: archived.** The training, evaluation and final-test pipeline works. Further work on this part is stopped. The macOS app target only contains a placeholder view – as the results proven to be rather poor, creating an app based on the model seems pointless. Perhaps I will add an interface just for learning SwiftUI, but as a product it would be highly unreliable.

The full write-up of the assignment (including: the way to get to this point, ADRs, results and conclusions) is on my page: 

[ProseAnalyzer](https://klinga.pages.dev/branches/prose-analyzer)

If the link somehow doesn't work, go to: my profile on GitHub-> link to the main page of my website -> branches -> prose-analyzer

## What it does (as of v0.4.0)

- Trains a 3-class sentence classifier (Qualification / Illustration / Assertion) in two ways: Create ML BERT transfer learning, and a linear head on frozen sentence embeddings trained with MLX Swift.
- Evaluates both with leave-one-document-out cross-validation: per-class precision and recall, macro F1, a confusion matrix, and the accuracy and macro F1 of always guessing the largest class.
- Prints misclassified sentences, so errors can be read instead of only counted (by default up to 5 errors per class).
- Exports the trained MLX heads as `safetensors` weights, and runs the final test on a held-out post from those saved weights, without training.
- Exports the trained Create ML `.mlmodel`.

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

The saved MLX weights depend on the sentence vectors from `NLEmbedding`, which ship with the operating system. The weights in `Models/mlx/` were trained on macOS 27.2.1. On a different macOS version the vectors may differ slightly, so results can differ from the ones below; to be safe, rerun `mlx-export` before `final-test`.

## Why

I tend to ramble and pad my writing, and I dislike writing documentation. The goal is a local tool that shows which sentences carry content and which only fill space, with different expectations per text type: a README should be almost all concrete, a blog post can reflect more. 

The project is structured in Xcode with two targets:

- **Trainer**– a Command Line Tool responsible for preparing data and training the model (the main point in this repository that this README focuses on).
- **App** – a macOS application, kept conditional on whether the model’s results justify building an interface around it. Because the dataset is built from one author’s documents and writing style, the classifier is inherently personal and may not generalize to other writers. It does have some foundation, but it remains unfinished.

## Classes

| Class | What it means |
|---|---|
| **Qualification** | Limits, softens or contests a claim: a condition, scope limit, doubt, counter-point |
| **Illustration** | A concrete scene, an explicit example, an analogy or hypothetical, or an opening or rhetorical question |
| **Assertion** | A declarative statement of fact, mechanism, decision, instruction, number or conclusion (the default class) |

Earlier iterations used Signal / Framing / Filler (and a fourth class, Reflection). *Framing* ended up as a residual class, so the classes were redefined by sentence function (see the project site, ADR-007). Results are not comparable across class sets.

## Data

`data/labeled_v3.csv` is the current dataset: 427 sentences in 13 real documents, no synthetic data, one sentence per row, in document order. Columns: `doc`, `text`, `label`, `note`. Fragments shorter than 4 words and headings are excluded.

| Class | Sentences |
|---|---:|
| Assertion | 286 (67.0%) |
| Illustration | 87 (20.4%) |
| Qualification | 54 (12.6%) |

Per-document counts come from the `dist` mode. Three documents (post-001, blog-002, blog-003) make up 55.5% of the sentences.

**Held-out post.** `data/heldout_post.csv` holds one complete post, `Nobody would delete main` (document name `holdout-post`), in the same format: 84 sentences in text order (47 Assertion, 22 Illustration, 15 Qualification), fragments under 4 words excluded. It is never read by `loadDataset()`, so no training or cross-validation mode can see it. Markdown markup (`*italic*`, `**bold**`, `` `code` ``) was removed from the text before the test; labels and notes were not changed. The `note` column marks 9 sentences where the choice between two classes was a close call.

`toy_sample.csv` (40 sentences, with the earliest four classes) was only used in the first days to check that the training pipeline works; no results are reported from it.

## Approaches

**Create ML.** `MLTextClassifier` with BERT transfer learning, English, automatic validation split. No seed is set in my code. Runs repeated on the same machine and macOS version gave identical predictions, so a run can be repeated; this does not show that it is stable across seeds or system versions.

**MLX.** Each sentence becomes a 512-dimensional vector from `NLEmbedding.sentenceEmbedding(for: .english)` (frozen). One linear layer (512 → 3) is trained with my own loop in MLX Swift: cross-entropy with a per-sample weight of `n / (k * count of its class)` over the classes present in the training fold, Adam, learning rate 0.01, 150 full-batch epochs, no regularization and no validation split. Epochs and learning rate were fixed in advance, not tuned on the folds. Weights are initialized with a fixed seed (42). Repeated runs gave identical confusion matrices, but every MLX number comes from this one seed, so differences of a few points between methods may be within the noise of the seed (Three runs on the first dataset, made before the seed was fixed, gave 79, 80 and 81 correct out of 166). A variant with the previous sentence as context (1024 dims; the first sentence of a document gets a zero vector as its previous sentence) is reported separately.

**Rule baseline.** A fixed keyword list taken from the class definitions in ADR-007, with no training: a sentence is Qualification if it contains one of *depends, maybe, probably, though, however, unless, seems*; otherwise Illustration if it ends with a question mark or contains *for example, imagine, it's like*; otherwise Assertion. The order follows the priority rule from ADR-007. The code is in `RuleBaseline.swift`. The list was committed before the final test and not changed afterwards.

## Evaluation

- **Leave-one-document-out.** Each real document is held out once; the model trains on all other documents. Only real documents are ever tested (v3 has no synthetic data; in v2 synthetic posts were used for training only).
- **Baseline.** Always predicting the largest class (Signal in v1/v2, Assertion in v3).
- **Macro F1** averages the F1 of the three classes, so a rare class counts as much as a common one.
- **Final test.** One run per model on the held-out post, with models loaded from saved weights (see below).
- The program prints whole percents (cut, not rounded). The numbers in the tables below have one decimal and are computed from the confusion matrices.

## Results

### Current dataset (`labeled_v3.csv`): 13 real documents, 427 sentences

| Metric | Create ML | MLX head | MLX with context | Baseline (always Assertion) |
| :--- | :---: | :---: | :---: | :---: |
| Accuracy | 66.7% (285/427) | 64.6% (276/427) | 66.3% (283/427) | 67.0% (286/427) |
| Qualification F1 | 6.9% | 36.7% | 23.1% | 0% |
| Illustration F1 | 9.9% | 42.4% | 46.8% | 0% |
| Assertion F1 | 80.0% | 77.3% | 79.0% | 80.2% |
| Macro F1 | 32.3% | 52.1% | 49.6% | 26.7% |

Terminal output of the three runs:

`eval` – Create ML:

![Create ML results on labeled_v3.csv](Docs/create_ml_v3.png)

`mlx-eval` – MLX Head:

![MLX Head results on labeled_v3.csv](Docs/mlx_v3.png)

`mlx-context` – MLX Head with Context:

![MLX Head with Context results on labeled_v3.csv](Docs/mlx_+_v3.png)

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

### First dataset (`labeled.csv`), three classes after merging Reflection into Signal: 5 real documents, 166 sentences

| Metric | Create ML | MLX | Baseline (always Signal) |
| :--- | :---: | :---: | :---: |
| Accuracy | 59.6% (99/166) | 47.6–48.8% (79–81/166, three runs) | 63.9% (106/166) |
| Macro F1 | 36.7% | about 30% | 26.0% |

The original four-class variant (with Reflection) did worse: all three methods stayed below the 44% majority baseline in accuracy (Create ML 40%, MLX Head 33%, MLX with context 33%), with macro F1 between 21% and 23%. Its confusion matrices are on the project site.

All 7 real Filler sentences of this dataset sit in one document, so in cross-validation the model never saw a real Filler example when that document was held out. Filler could not be measured there at all.

The second and first datasets are earlier, experimental iterations with different classes. They are kept for the record and are not comparable with v3.

## Conclusions (cross-validation)

**Established**

- No variant beats the majority baseline on accuracy on any dataset in cross-validation (v3: 285, 276 and 283 correct vs 286).
- On v3 the MLX variants beat the macro F1 baseline (52.1% and 49.6% vs 26.7%). Create ML (32.3%) barely does: it predicts Assertion for almost everything (recall 3.7% and 5.7% on the other two classes).
- Filler in dataset v2 has 12 real sentences in 3 documents. MLX found 3 of them and raised 17 false alarms, Create ML found 4 and raised 24. This is not a result about Filler.
- Changing the dataset did not move all metrics in one direction. MLX improved on both the accuracy gap to the baseline (from about -16 to -3 points) and the macro F1 margin. For Create ML the accuracy gap widened (from about -4 to -9 points) while the macro F1 margin grew (from about +11 to +17). The data also changed in size, documents and class definitions at once, so the change cannot be attributed to one cause.
- Runs repeated on the same machine and macOS version gave identical results. This shows that a run can be repeated, not that it is stable; not every run was repeated (see the project site).

**Not established**

- That MLX is better than Create ML. The ranking flips between the two datasets, MLX uses class weights and Create ML does not, the minority classes have 12 and 45 sentences, and two documents make up 70% of the evaluated sentences.
- The previous sentence did not help on v2 (71.0% vs 73.4%) and gave no clear gain on v3 (macro F1 49.6% vs 52.1%); single runs.
- What limits the models: single-sentence embeddings, label quality or corpus size. Framing/Signal boundary cases are the most common errors, which fits all three.
- Anything about writers other than me.

## Final test

One complete blog post, `Nobody would delete main`, was reserved for a single final measurement. It was written before the project started and was never used in training, validation or any change to the class definitions. The protocol was written down before the run (project site, ADR 8). In short:

- Both MLX variants were trained on all of `labeled_v3.csv` with the settings above and saved to `Models/mlx/` (`head.safetensors`, 512 inputs, and `head-context.safetensors`, 1024 inputs). Create ML was not tested.
- Each model was run once on the post, from the saved weights, with no retries, other seeds or adjustments.
- No winner is picked from the post. A difference of a few sentences counts as a tie.
- Labels were assigned by the same procedure as for the rest of the corpus (LLM first, my review second) and were fixed before any model ran on the post.
- Code and the rule-baseline keyword list were frozen at commit `[f8f6d0e]`

### Results (84 sentences: 47 Assertion, 22 Illustration, 15 Qualification)

| Metric | Majority baseline (always Assertion) | Rule baseline | MLX head | MLX with context |
| :--- | :---: | :---: | :---: | :---: |
| Accuracy | 56.0% (47/84) | 84.5% (71/84) | 66.7% (56/84) | 71.4% (60/84) |
| Qualification F1 | 0% | 57.1% | 41.4% | 53.3% |
| Illustration F1 | 0% | 90.0% | 50.0% | 57.1% |
| Assertion F1 | 71.8% | 87.9% | 79.6% | 81.6% |
| Macro F1 | 23.9% | 78.3% | 57.0% | 64.0% |

The two MLX models give different predictions on 20 of the 84 sentences.

Terminal output of the run:

Baseline rule:

![Baseline rule results on  final test](Docs/final-test-rule-baseline.png)

`mlx-eval` – MLX Head:

![MLX Head results on  final test, trained on labeled_v3.csv](Docs/final-test-mlx.png)

`mlx-context` – MLX Head with Context:

![MLX Head with Context results on  final test, trained on labeled_v3.csv](Docs/final-test-mlx-+.png)


### What it shows

- Both models learned something: they are 10.7 and 15.5 points above the majority baseline in accuracy, and far above it in macro F1.
- Neither beats the rule baseline, which scores higher on both metrics. On this post, a short list of keywords and the question mark carried more of the signal than a sentence embedding with a linear layer.
- The two MLX variants are a tie by the protocol: 60 vs 56 correct sentences is a difference of 4 of 84. The context variant is ahead in this single run, and the head was ahead in macro F1 under cross-validation, so the data does not separate them.
- Looking at the post after the test (an explanation, not a result): every question in it is labeled Illustration (17 of 17), and questions make up 17 of its 22 Illustration sentences, so the rule gets most of that class from the question mark alone. The rule is also conservative: it never labeled a sentence Qualification or Illustration wrongly (precision 100% for both), but it missed 9 of 15 Qualification sentences and sent them to the default class. This matches the risk named in ADR-007: classes defined partly by cues make a simple rule hard to beat.

### Limits

One post with 84 sentences is a small test. Qualification has 15 sentences, so one sentence moves its recall by almost 7 points. Nine sentences were labeled with a note that the choice between two classes was a close call. The labels come from an LLM first and my review second. Each model was run once, from one training seed, and the result says nothing about other authors. It is an indication, not a conclusion.

## Limitations

- Small corpus: 13 real documents, one author. Three documents make up 55.5% of the sentences. Qualification has 54 sentences, so differences of a few points are noise (single runs, no confidence intervals).
- Class definitions were refined after reading errors from cross-validation, and the two approaches and several variants were compared on the same folds. The cross-validation numbers are therefore optimistic. The final test exists for exactly that reason.
- Labels are subjective and partly LLM-made: LLM first, my review second. A pre-relabeling check on 34 sentences found about 24% borderline cases.
- Filler cannot be evaluated meaningfully with 12 real examples.

## Lessons

- A baseline comes first. On the first dataset Create ML scored 59.6%, which sounded fine until the majority class alone scored 63.9%.
- A simple rule baseline is worth building too: on the held-out post, a short keyword list beat both trained variants.
- Accuracy cannot be compared across different class sets, because each set has its own baseline. Macro F1 and per-class recall are more honest here.
- Generated data in a single style teaches the model the style, not the class (observed in earlier runs). Counterexamples in the same voice are needed.
- Split by document, not by sentence, and label in order instead of picking examples.
- A rare class needs real examples from several documents. More synthetic ones do not fix the measurement.
- When labelers hesitate, the definition is usually the gap, not the model.
- Check what actually lands in the test set. A naming convention in the data decides which documents are held out, so print the folds and the sentence count after every change to the data.
- Write the test protocol down before running the test, and keep the test data out of every training mode in code, not only by promise.
- A result below the baseline is still a result, as long as the baseline is printed next to it.

## Running it

1. Open `ProseAnalyzer.xcodeproj` and select the `Trainer` scheme. Build and run from Xcode: the MLX package needs Xcode to build its Metal shaders (plain `swift build` does not), and the first build takes a few minutes.
2. Edit Scheme, Run, Options: set the working directory to the repository root.
3. Edit Scheme, Run, Arguments: pass one of
   - `eval`: Create ML cross-validation and metrics (the default when no argument is given),
   - `mlx-eval`: the same for the MLX head,
   - `mlx-context`: the same for the head with the previous sentence as context (marked exploratory in the output),
   - `mlx-export`: train both MLX variants on all of `labeled_v3.csv`, write the weights to `Models/mlx/` and check that the reloaded weights give identical predictions,
   - `final-test`: load the saved weights and run the rule baseline and both MLX models once on `data/heldout_post.csv`; nothing is trained,
   - `export`: train Create ML on every row of the CSV and write the model to `Models/` (git-ignored),
   - `dist`: per-document class counts,
   - `probe`, `mlx`, `mlx-sanity`: smoke tests (embedding vectors, a first MLX tensor, in-sample accuracy of the MLX head, which should be all correct).
4. To reproduce the final test: run `mlx-export`, then `final-test`. The weights in `Models/mlx/` are committed (about 6 KB and 12 KB), so `final-test` also runs without `mlx-export`; see the note on macOS versions under Requirements.
5. Settings live in `Config` in `Trainer/Dataset.swift` (data path, classes, label map, synthetic policy, Create ML parameters). The MLX settings (`epochs`, `learningRate`, `seed`) and the weights folder are in `MLXHead.swift`, and the held-out file path is in `FinalTest.swift`. To reproduce the first-dataset results, set `Config.dataPath` to `data/labeled.csv` (and the classes to Signal / Framing / Filler).

## Dependencies

This project relies on the following third-party Swift packages:

- **[mlx-swift](https://github.com/ml-explore/mlx-swift)** — Apple Machine Learning Research (MIT License)
- **[swift-numerics](https://github.com/apple/swift-numerics)** — Apple Inc. (Apache License 2.0)

## License

© 2026 oblivi0n-arch. All rights reserved.

This covers the source code. None of it may be copied, changed or redistributed without written permission. Training data derived from personal writings and project notes is excluded from any open redistribution. Third-party dependencies remain governed by their respective licenses listed in [Dependencies](#dependencies).
