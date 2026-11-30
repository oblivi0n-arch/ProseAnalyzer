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
let data = try loadDataset()
printDistribution(of: data, title: "Dataset")

switch mode {
case "eval":
    let result = try crossValidate(data)
    printMetrics(result.confusion)
    printConfusion(result.confusion)
    printMistakes(result.mistakes, truth: "Framing")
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
    printMistakes(result.mistakes, truth: "Framing")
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
default:
    print("Usage: Trainer [eval|export]")
}
