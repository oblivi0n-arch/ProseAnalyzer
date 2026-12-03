import Foundation
import MLX
import MLXNN
import TabularData

extension Config {
    static let heldOutPath = "data/heldout_post.csv"
}

// Not called by loadDataset(), so no training or evaluation mode can see the post.
func loadHeldOut() throws -> DataFrame {
    try DataFrame(contentsOfCSVFile: URL(fileURLWithPath: Config.heldOutPath))
}

func buildConfusion(truths: [String], predictions: [String]) -> Confusion {
    var confusion: Confusion = [:]
    for (truth, predicted) in zip(truths, predictions) {
        confusion[truth, default: [:]][predicted, default: 0] += 1
    }
    return confusion
}

func printRun(_ title: String, truths: [String], predictions: [String]) {
    print("\n=== \(title) ===")
    let confusion = buildConfusion(truths: truths, predictions: predictions)
    printMetrics(confusion)
    printConfusion(confusion)
}

// Loads the saved weights (no training) and runs each model once on the held-out post.
func finalTest() throws {
    let held = try loadHeldOut()
    let base = buildSamples(from: held)           // sentences stay in text order
    guard base.count == held.rows.count else {
        fatalError("Some sentences got no embedding: \(base.count) of \(held.rows.count)")
    }
    let truths = base.map { $0.label }
    print("FINAL TEST: held-out post, \(base.count) sentences, one run per model")
    printDistribution(of: held, title: "Held-out post")

    printRun("Rule baseline", truths: truths, predictions: base.map { RuleBaseline.predict($0.text) })

    var modelPredictions: [[String]] = []
    for useContext in [false, true] {
        let samples = useContext ? addContext(base) : base
        let model = try loadHead(
            from: Config.mlxWeightsPath(useContext: useContext),
            inputDim: samples[0].vector.count
        )
        let predicted = predict(model, samples).map { Config.classes[$0] }
        modelPredictions.append(predicted)
        printRun(useContext ? "MLX Head with Context" : "MLX Head", truths: truths, predictions: predicted)
    }

    let differ = zip(modelPredictions[0], modelPredictions[1]).filter { $0.0 != $0.1 }.count
    print("\nThe two MLX models differ on \(differ) of \(base.count) sentences")
}
