import CreateML
import TabularData
import Foundation
import NaturalLanguage

let classes = ["Signal", "Framing", "Reflection", "Filler"]

func printDistribution(of data: DataFrame, title: String) {
    let labels = data["label", String.self].map { $0 ?? ""}
    let total = labels.count
    
    print("\n\(title): \(total) sentences")
    for name in classes {
        let count = labels.filter { $0 == name }.count
        let percent = total == 0 ? 0 : Double(count) / Double(total) * 100
        let bar = String(repeating: "█", count: count / 2)
        print("\(name.padding(toLength: 11, withPad: " ", startingAt: 0)) \(count)  (\(Int(percent))%) \(bar)")
    }
    
    let unknown = labels.filter { !classes.contains($0) }.count
    if unknown > 0 {
        print("WARNING: \(unknown) rows contain unknown class")
    }
}

let url = URL(fileURLWithPath: "data/labeled.csv")
let data = try DataFrame(contentsOfCSVFile: url)
printDistribution(of: data, title: "The entire collection")

let (train, test) = data.randomSplit(by: 0.8, seed: 42)
printDistribution(of: DataFrame(train), title: "Training")
printDistribution(of: DataFrame(test), title: "Test")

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
