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

// Unlike String.padding(toLength:), this never cuts a long text short.
func pad(_ text: String, _ width: Int) -> String {
    text.count >= width ? text : text + String(repeating: " ", count: width - text.count)
}

extension Config {
    // Width of the first column: the longest class name plus 2 spaces.
    static var nameWidth: Int { (classes.map { $0.count }.max() ?? 0) + 2 }
}

func crossValidate(_ input: DataFrame) throws -> EvaluationResult {
    let data = applySyntheticPolicy(input)
    let docs = Set(data["doc", String.self].compactMap { $0 })
        .filter { !isSynthetic($0) }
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
    let nameW = Config.nameWidth
    var correct = 0, total = 0
    var recalls: [Double] = []
    var f1s: [Double] = []

    print("\n" + pad("Class", nameW) + pad("precision", 11) + pad("recall", 8) + "sentences")
    for name in Config.classes {
        let tp = confusion[name]?[name] ?? 0
        let actual = confusion[name]?.values.reduce(0, +) ?? 0
        let predicted = Config.classes.map { confusion[$0]?[name] ?? 0 }.reduce(0, +)
        let precision = predicted == 0 ? 0 : Double(tp) / Double(predicted)
        let recall = actual == 0 ? 0 : Double(tp) / Double(actual)
        correct += tp
        total += actual
        print(pad(name, nameW) + pad("\(Int(precision * 100))%", 11) + pad("\(Int(recall * 100))%", 8) + "\(actual)")
        if actual > 0 {                       // classes absent from the test set are skipped
            recalls.append(recall)
            f1s.append(precision + recall == 0 ? 0 : 2 * precision * recall / (precision + recall))
        }
    }

    print("\nOverall accuracy: \(total == 0 ? 0 : correct * 100 / total)% (\(correct) from \(total))")
    let majority = Config.classes.map { confusion[$0]?.values.reduce(0, +) ?? 0 }.max() ?? 0
    print("Base (always the largest class): \(total == 0 ? 0 : majority * 100 / total)%")

    let macroRecall = recalls.isEmpty ? 0 : recalls.reduce(0, +) / Double(recalls.count)
    print("Average recall by class: \(Int(macroRecall * 100))% (guess: \(100 / max(recalls.count, 1))%)")

    let macroF1 = f1s.isEmpty ? 0 : f1s.reduce(0, +) / Double(f1s.count)
    print("Average F1 by class: \(Int(macroF1 * 100))%")

    // Majority baseline macro F1: the largest class gets precision = its share and
    // recall = 1, every other class gets F1 = 0; then average over present classes.
    let share = total == 0 ? 0 : Double(majority) / Double(total)
    let majorityF1 = 2 * share / (1 + share)
    let baseMacroF1 = f1s.isEmpty ? 0 : majorityF1 / Double(f1s.count)
    print("Base F1 (always the largest class): \(Int(baseMacroF1 * 100))%")
}

func printConfusion(_ confusion: Confusion) {
    let w = Config.nameWidth
    print("\nrow = ground truth class, column = predicted class")
    print(pad("", w) + Config.classes.map { pad($0, w) }.joined())
    for truth in Config.classes {
        let cells = Config.classes.map { pad(String(confusion[truth]?[$0] ?? 0), w) }.joined()
        print(pad(truth, w) + cells)
    }
}

func printMistakes(_ mistakes: [Mistake], truth: String, limit: Int = 15) {
    let subset = mistakes.filter { $0.truth == truth }
    print("\nErrors for class \(truth): \(subset.count)")
    for m in subset.prefix(limit) {
        print("[\(m.doc)] predicted \(m.predicted): \(m.text)")
    }
}
