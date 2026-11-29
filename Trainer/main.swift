import CreateML
import TabularData
import Foundation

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
default:
    print("Usage: Trainer [eval|export]")
}
