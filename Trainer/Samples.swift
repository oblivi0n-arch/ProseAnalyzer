import Foundation
import NaturalLanguage
import TabularData

struct Sample {
    let doc: String
    let text: String
    let label: String
    let vector: [Float]
}

func buildSamples(from data: DataFrame) -> [Sample] {
    guard let embedding = NLEmbedding.sentenceEmbedding(for: .english) else {
        fatalError("No English sentence embedding on this system")
    }
    var samples: [Sample] = []
    for row in data.rows {
        guard let doc = row["doc", String.self],
              let text = row["text", String.self],
              let label = row["label", String.self],
              let v = embedding.vector(for: text) else {
            print("skipped: \(row["text", String.self] ?? "?")")
            continue
        }
        samples.append(Sample(doc: doc, text: text, label: label, vector: v.map { Float($0) }))
    }
    return samples
}

func probeSamples(_ data: DataFrame) {
    let start = Date()
    let samples = buildSamples(from: applySyntheticPolicy(data))
    let seconds = String(format: "%.2f", Date().timeIntervalSince(start))
    print("samples: \(samples.count) in \(seconds) s")
    for name in Config.classes {
        print("\(name): \(samples.filter { $0.label == name }.count)")
    }
}
