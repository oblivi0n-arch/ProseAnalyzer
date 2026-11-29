import CreateML
import TabularData
import Foundation

typealias Confusion = [String: [String: Int]]   // [true][predicted] = sentences count

struct Mistake {
    let doc: String
    let text: String
    let truth: String
    let predicted: String
}

struct EvaluationResult {
    var confusion: Confusion
    var mistakes: [Mistake]
}

func crossValidate(_ input: DataFrame) throws -> EvaluationResult {
    let data = Config.useSynthetic
        ? input
    : DataFrame(input.filter(on: "doc", String.self) { !$0!.hasPrefix("made-up") })
    let docs = Set(data["doc", String.self].compactMap { $0 })
        .subtracting(Config.alwaysInTraining)
        .sorted()
    
    var confusion: Confusion = [:]
    var mistakes: [Mistake] = []

    for heldOut in docs {
        let trainPart = DataFrame(data.filter(on: "doc", String.self) { $0 != heldOut })
        let testPart  = DataFrame(data.filter(on: "doc", String.self) { $0 == heldOut })

        let model = try MLTextClassifier(
            trainingData: trainPart,
            textColumn: "text",
            labelColumn: "label",
            parameters: Config.parameters
        )

        var foldCorrect = 0, foldTotal = 0
        for row in testPart.rows {
            guard let text = row["text", String.self],
                  let truth = row["label", String.self],
                  let predicted = try? model.prediction(from: text) else { continue }
            confusion[truth, default: [:]][predicted, default: 0] += 1
            if truth != predicted {                                    // nowy blok
                mistakes.append(Mistake(doc: heldOut, text: text, truth: truth, predicted: predicted))
            }
            foldTotal += 1
            if truth == predicted { foldCorrect += 1 }
        }
        print("Fold \(heldOut): \(foldCorrect) from \(foldTotal) hits")
    }
    return EvaluationResult(confusion: confusion, mistakes: mistakes)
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
    let majority = Config.classes.map { confusion[$0]?.values.reduce(0, +) ?? 0 }.max() ?? 0
    print("Base (always the largest class): \(total == 0 ? 0 : majority * 100 / total)%")
    
    let recalls = Config.classes.compactMap { name -> Double? in
        let actual = confusion[name]?.values.reduce(0, +) ?? 0
        guard actual > 0 else { return nil }
        return Double(confusion[name]?[name] ?? 0) / Double(actual)
    }
    let macro = recalls.isEmpty ? 0 : recalls.reduce(0, +) / Double(recalls.count)
    print("Average recall by class: \(Int(macro * 100))% (guess: \(100 / max(recalls.count, 1))%)")
    
    var f1s: [Double] = []
    for name in Config.classes {
        let tp = confusion[name]?[name] ?? 0
        let actual = confusion[name]?.values.reduce(0, +) ?? 0
        let predicted = Config.classes.map { confusion[$0]?[name] ?? 0 }.reduce(0, +)
        guard actual > 0 else { continue }
        let p = predicted == 0 ? 0 : Double(tp) / Double(predicted)
        let r = Double(tp) / Double(actual)
        f1s.append(p + r == 0 ? 0 : 2 * p * r / (p + r))
    }
    let macroF1 = f1s.isEmpty ? 0 : f1s.reduce(0, +) / Double(f1s.count)
    print("Average F1 by class: \(Int(macroF1 * 100))%")
}

func printConfusion(_ confusion: Confusion) {
    func cell(_ text: String, _ width: Int) -> String {
        text.padding(toLength: width, withPad: " ", startingAt: 0)
    }
    print("\nrow = ground truth class, column = predicted class")
    print(cell("", 13) + Config.classes.map { cell($0, 11) }.joined())
    for truth in Config.classes {
        let cells = Config.classes.map { cell(String(confusion[truth]?[$0] ?? 0), 11) }.joined()
        print(cell(truth, 13) + cells)
    }
}

func printMistakes(_ mistakes: [Mistake], truth: String, limit: Int = 15) {
    let subset = mistakes.filter { $0.truth == truth }
    print("\nErrors for class \(truth): \(subset.count)")
    for m in subset.prefix(limit) {
        print("[\(m.doc)] predicted \(m.predicted): \(m.text)")
    }
}
