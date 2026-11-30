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

func addContext(_ samples: [Sample]) -> [Sample] {
    guard let dim = samples.first?.vector.count else { return samples }
    let zero = [Float](repeating: 0, count: dim)
    var result: [Sample] = []
    for (i, s) in samples.enumerated() {
        let previous: [Float]
        if i > 0, samples[i - 1].doc == s.doc {
            previous = samples[i - 1].vector
        } else {
            previous = zero
        }
        result.append(Sample(doc: s.doc, text: s.text, label: s.label, vector: previous + s.vector))
    }
    return result
}
