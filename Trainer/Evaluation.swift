import CreateML
import TabularData
import Foundation

typealias Confusion = [String: [String: Int]]   // [true][predicted] = sentences count

func crossValidate(_ data: DataFrame) throws -> Confusion {
    let docs = Set(data["doc", String.self].compactMap { $0 })
        .subtracting(Config.alwaysInTraining)
        .sorted()
    var confusion: Confusion = [:]

    for heldOut in docs {
        let trainPart = DataFrame(data.filter(on: "doc", String.self) { $0 != heldOut })
        let testPart  = DataFrame(data.filter(on: "doc", String.self) { $0 == heldOut })

        let model = try MLTextClassifier(
            trainingData: trainPart,
            textColumn: "text",
            labelColumn: "label",
            parameters: Config.parameters
        )

        for row in testPart.rows {
            guard let text = row["text", String.self],
                  let truth = row["label", String.self],
                  let predicted = try? model.prediction(from: text) else { continue }
            confusion[truth, default: [:]][predicted, default: 0] += 1
        }
        print("Fold \(heldOut): \(testPart.rows.count) test sentences")
    }
    return confusion
}

func printMetrics(_ confusion: Confusion) {
    var correct = 0, total = 0
    print("\nClass        precision  recall  sentences")
    for name in Config.classes {
        let tp = confusion[name]?[name] ?? 0
        let actual = confusion[name]?.values.reduce(0, +) ?? 0
        let predicted = Config.classes.map { confusion[$0]?[name] ?? 0 }.reduce(0, +)
        let precision = predicted == 0 ? 0 : Double(tp) / Double(predicted)
        let recall = actual == 0 ? 0 : Double(tp) / Double(actual)
        correct += tp
        total += actual
        print("\(name.padding(toLength: 12, withPad: " ", startingAt: 0)) \(Int(precision * 100))%       \(Int(recall * 100))%     \(actual)")
    }
    print("\nOverall accuracy: \(total == 0 ? 0 : correct * 100 / total)% (\(correct) from \(total))")
}
