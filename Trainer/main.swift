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

let allDocs = Set(data["doc", String.self].compactMap { $0 })
let testableDocs = allDocs.filter { $0 != "made-up" }.sorted()

// confusion[true][predicted] = sentences count
var confusion: [String: [String: Int]] = [:]

for heldOut in testableDocs {
    let trainPart = DataFrame(data.filter(on: "doc", String.self) { $0 != heldOut })
    let testPart  = DataFrame(data.filter(on: "doc", String.self) { $0 == heldOut })

    let model = try MLTextClassifier(
        trainingData: trainPart,
        textColumn: "text",
        labelColumn: "label",
        parameters: params
    )

    for row in testPart.rows {
        guard let text = row["text", String.self],
              let truth = row["label", String.self],
              let predicted = try? model.prediction(from: text) else { continue }
        confusion[truth, default: [:]][predicted, default: 0] += 1
    }
    print("Fold \(heldOut): \(testPart.rows.count) test sentences")
}

// precision and recall for every class
for name in classes {
    let tp = confusion[name]?[name] ?? 0
    let actual = confusion[name]?.values.reduce(0, +) ?? 0
    let predicted = classes.map { confusion[$0]?[name] ?? 0 }.reduce(0, +)
    let precision = predicted == 0 ? 0 : Double(tp) / Double(predicted)
    let recall = actual == 0 ? 0 : Double(tp) / Double(actual)
    print("\(name): precision \(Int(precision * 100))%, recall \(Int(recall * 100))% (sentences: \(actual))")
}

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
