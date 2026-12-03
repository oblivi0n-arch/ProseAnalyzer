import Foundation
import MLX
import MLXNN
import MLXOptimizers
import TabularData

extension Config {
    static let epochs = 150
    static let learningRate: Float = 0.01
    static let seed: UInt64 = 42
}

func classIndex(_ label: String) -> Int32 {
    guard let i = Config.classes.firstIndex(of: label) else {
        fatalError("Unknown label: \(label)")
    }
    return Int32(i)
}

func makeArrays(_ samples: [Sample]) -> (x: MLXArray, y: MLXArray) {
    let flat = samples.flatMap { $0.vector }
    let x = MLXArray(flat, [samples.count, samples[0].vector.count])
    let y = MLXArray(samples.map { classIndex($0.label) })
    return (x, y)
}

// Weight per sample = n / (k * count of its class); only classes present in the training set count.
func sampleWeights(_ samples: [Sample]) -> MLXArray {
    var counts: [String: Int] = [:]
    for s in samples { counts[s.label, default: 0] += 1 }
    let n = Float(samples.count)
    let k = Float(counts.count)
    return MLXArray(samples.map { n / (k * Float(counts[$0.label]!)) })
}

func trainHead(_ train: [Sample]) -> Linear {
    MLXRandom.seed(Config.seed)
    let (x, y) = makeArrays(train)
    let w = sampleWeights(train)
    let model = Linear(x.shape[1], Config.classes.count)

    let loss: (Linear, MLXArray, MLXArray) -> MLXArray = { m, xs, ys in
        let perSample = crossEntropy(logits: m(xs), targets: ys, reduction: .none)
        return (perSample * w).sum() / w.sum()
    }
    let lossAndGrad = valueAndGrad(model: model, loss)
    let optimizer = Adam(learningRate: Config.learningRate)

    for epoch in 1...Config.epochs {
        let (value, grads) = lossAndGrad(model, x, y)
        optimizer.update(model: model, gradients: grads)
        eval(model, optimizer)
        if epoch == 1 || epoch % 50 == 0 {
            print("  epoch \(epoch): loss \(value.item(Float.self))")
        }
    }
    return model
}

func predict(_ model: Linear, _ samples: [Sample]) -> [Int] {
    let (x, _) = makeArrays(samples)
    return model(x).argMax(axis: 1).asArray(Int32.self).map { Int($0) }
}

func crossValidateMLX(_ input: DataFrame, useContext: Bool = false) -> EvaluationResult {
    let base = buildSamples(from: applySyntheticPolicy(input))
    let samples = useContext ? addContext(base) : base
    let docs = Set(samples.map { $0.doc }).filter { !isSynthetic($0) }.sorted()

    var confusion: Confusion = [:]
    var mistakes: [Mistake] = []

    for heldOut in docs {
        let train = samples.filter { $0.doc != heldOut }
        let test = samples.filter { $0.doc == heldOut }
        print("Fold \(heldOut):")
        let model = trainHead(train)
        for (s, p) in zip(test, predict(model, test)) {
            let predicted = Config.classes[p]
            confusion[s.label, default: [:]][predicted, default: 0] += 1
            if s.label != predicted {
                mistakes.append(Mistake(doc: heldOut, text: s.text, truth: s.label, predicted: predicted))
            }
        }
    }
    return EvaluationResult(confusion: confusion, mistakes: mistakes)
}

extension Config {
    static let mlxDir = "Models/mlx"
    static func mlxWeightsPath(useContext: Bool) -> String {
        "\(mlxDir)/head\(useContext ? "-context" : "").safetensors"
    }
}

func saveHead(_ model: Linear, to path: String) throws {
    let url = URL(fileURLWithPath: path)
    try FileManager.default.createDirectory(
        at: url.deletingLastPathComponent(),
        withIntermediateDirectories: true
    )
    let weights = Dictionary(uniqueKeysWithValues: model.parameters().flattened())
    try save(arrays: weights, url: url)
}

func loadHead(from path: String, inputDim: Int) throws -> Linear {
    let weights = try loadArrays(url: URL(fileURLWithPath: path))
    let model = Linear(inputDim, Config.classes.count)
    try model.update(parameters: ModuleParameters.unflattened(weights), verify: [.all])
    eval(model)
    return model
}

func exportMLX(from data: DataFrame) throws {
    let base = buildSamples(from: applySyntheticPolicy(data))
    for useContext in [false, true] {
        let samples = useContext ? addContext(base) : base
        let dim = samples[0].vector.count
        print("\nTraining \(useContext ? "with context" : "plain"): \(samples.count) sentences, \(dim) dims")
        let model = trainHead(samples)
        let path = Config.mlxWeightsPath(useContext: useContext)
        try saveHead(model, to: path)

        // round-trip check: reloaded weights must give identical predictions
        let reloaded = try loadHead(from: path, inputDim: dim)
        let same = predict(model, samples) == predict(reloaded, samples)
        print("Saved \(path), round-trip predictions identical: \(same)")
    }
}
