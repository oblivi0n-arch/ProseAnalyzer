import CreateML
import TabularData
import Foundation
import NaturalLanguage

let url = URL(fileURLWithPath: "data/toy_sample.csv")
let data = try DataFrame(contentsOfCSVFile: url)
let (train, test) = data.randomSplit(by: 0.8, seed: 42)

let params = MLTextClassifier.ModelParameters(
    validation: .split(strategy: .automatic),
    algorithm: .transferLearning(.bertEmbedding, revision: nil),
    language: .english
)

let model = try MLTextClassifier(
    trainingData: DataFrame(train),
    textColumn: "text",
    labelColumn: "label",
    parameters: params
)

let metrics = model.evaluation(
    on: DataFrame(test), textColumn: "text", labelColumn: "label"
)
print("Classification error:", metrics.classificationError)
print(metrics.confusion)
try model.write(to: URL(fileURLWithPath: "ProseAnalyzer.mlmodel"))
