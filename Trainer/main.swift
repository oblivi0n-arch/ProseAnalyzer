import CreateML
import TabularData
import Foundation
import NaturalLanguage
import MLX

func probeMLX() {
    let a = MLXArray([1.0, 2.0, 3.0] as [Float])
    let b = a * 2 + 1
    print(b)
}

func probeEmbedding() {
    guard let embedding = NLEmbedding.sentenceEmbedding(for: .english) else {
        print("No English sentence embedding on this system")
        return
    }
    print("dimension: \(embedding.dimension)")
    let v = embedding.vector(for: "Everything runs on your machine.")
    print("vector: \(v?.count ?? -1) values, first 3: \(v?.prefix(3) ?? [])")
}

func exportModel(from data: DataFrame) throws {
    let model = try MLTextClassifier(
        trainingData: data,
        textColumn: "text",
        labelColumn: "label",
        parameters: Config.parameters
    )
    let url = URL(fileURLWithPath: Config.modelPath)
    try FileManager.default.createDirectory(
        at: url.deletingLastPathComponent(),
        withIntermediateDirectories: true
    )
    try model.write(to: url)
    print("Saved model: \(Config.modelPath)")
}

let mode = CommandLine.arguments.dropFirst().first ?? "eval"
if mode == "final-test" {
    try finalTest()
    exit(0)
}
let data = try loadDataset()
printDistribution(of: data, title: "Dataset")

switch mode {
case "eval":
    let result = try crossValidate(data)
    printMetrics(result.confusion)
    printConfusion(result.confusion)
    for name in Config.classes { printMistakes(result.mistakes, truth: name, limit: 5) }
case "export":
    try exportModel(from: data)
case "probe":
    probeSamples(data)
case "mlx":
    probeMLX()
case "mlx-eval":
    let result = crossValidateMLX(data)
    printMetrics(result.confusion)
    printConfusion(result.confusion)
    for name in Config.classes { printMistakes(result.mistakes, truth: name, limit: 5) }
case "mlx-sanity":
    let samples = buildSamples(from: applySyntheticPolicy(data))
    let model = trainHead(samples)
    let predictions = predict(model, samples)
    let hits = zip(samples, predictions).filter { pair in
        pair.0.label == Config.classes[pair.1]
    }.count
    print("in-sample accuracy: \(hits) from \(samples.count)")
case "mlx-context":
    print("EXPLORATORY: previous + current sentence (1024 dims)")
    let result = crossValidateMLX(data, useContext: true)
    printMetrics(result.confusion)
    printConfusion(result.confusion)
case "dist":
    let applied = applySyntheticPolicy(data)
    printDistribution(of: applied, title: "Training set (after synthetic policy)")
    let real = DataFrame(applied.filter(on: "doc", String.self) { !isSynthetic($0 ?? "") })
    printDistribution(of: real, title: "Evaluation set (real documents only)")
    let docs = Set(real["doc", String.self].compactMap { $0 })
    print("\nFolds: \(docs.count), evaluated sentences: \(real.rows.count)")
    for doc in docs.sorted() {
        let part = DataFrame(real.filter(on: "doc", String.self) { $0 == doc })
        let labels = part["label", String.self].map { $0 ?? "" }
        let counts = Config.classes.map { name in labels.filter { $0 == name }.count }
        print("\(doc.padding(toLength: 22, withPad: " ", startingAt: 0)) \(counts) total \(labels.count)")
    }
case "mlx-export":
    try exportMLX(from: data)
default:
    print("Usage: Trainer [eval|mlx-eval|mlx-context|export|dist|probe|mlx|mlx-sanity|mlx-export|final-test]")
}
