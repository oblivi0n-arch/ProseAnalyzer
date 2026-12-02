import CreateML
import TabularData
import Foundation
import NaturalLanguage

enum Config {
    static let dataPath = "data/labeled_v3.csv"
    static let modelPath = "Models/ProseAnalyzer.mlmodel"
    ///classes for dataset labeled.csv & labeled_v2.csv
    //static let classes = ["Signal", "Framing", "Filler"]
    ///classes for dataset labeled_v3.csv only
    static let classes = ["Qualification", "Illustration", "Assertion"]
    //label map for merging classes in labeled.csv
    static let labelMap: [String: String] = ["Reflection": "Signal"]
    
    static let parameters = MLTextClassifier.ModelParameters(
        validation: .split(strategy: .automatic),
        algorithm: .transferLearning(.bertEmbedding, revision: nil),
        language: .english
        )
    static let syntheticPrefixes = ["made-up", "synthetic"]
    static let includeSynthetic: Set<String> = ["synthetic-post-01", "synthetic-post-02", "synthetic-post-03", "synthetic-post-04"]
}

func loadDataset() throws -> DataFrame {
    var data = try DataFrame(contentsOfCSVFile: URL(fileURLWithPath: Config.dataPath))
    guard !Config.labelMap.isEmpty else { return data }
    let mapped = data["label", String.self].map { label -> String in
        let name = label ?? ""
        return Config.labelMap[name] ?? name
    }
    data.removeColumn("label")
    data.append(column: Column(name: "label", contents: mapped))
    return data
}

func printDistribution(of data: DataFrame, title: String) {
    let labels = data["label", String.self].map { $0 ?? ""}
    let total = labels.count
    
    print("\n\(title): \(total) sentences")
    for name in Config.classes {
        let count = labels.filter { $0 == name }.count
        let percent = total == 0 ? 0 : Double(count) / Double(total) * 100
        let bar = String(repeating: "█", count: count / 2)
        print("\(name.padding(toLength: 11, withPad: " ", startingAt: 0)) \(count)  (\(Int(percent))%) \(bar)")
    }
    
    let unknown = labels.filter { !Config.classes.contains($0) }.count
    if unknown > 0 {
        print("WARNING: \(unknown) rows contain unknown class")
    }
}

func isSynthetic(_ doc: String) -> Bool {
    Config.syntheticPrefixes.contains { doc.hasPrefix($0) }
}

func applySyntheticPolicy(_ input: DataFrame) -> DataFrame {
    DataFrame(input.filter(on: "doc", String.self) { doc in
        let name = doc ?? ""
        return !isSynthetic(name) || Config.includeSynthetic.contains(name)
    })
}
