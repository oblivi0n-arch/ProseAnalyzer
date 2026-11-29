import SwiftUI

struct ContentView: View {
    @State private var text = ""
    @State private var isAnalyzing: Bool = false
    
    var body: some View {
        VStack {
            TextEditor(text: $text)
                .scrollContentBackground(.hidden)
                .border(.white)
                .overlay {
                    if text.isEmpty {
                        Text("Paste your text to analyze")
                            .foregroundStyle(.secondary)
                    }
                }
            
            HStack {
                Button(isAnalyzing ? "Analyzing..." : "Analyze") {
                    analyze()
                }
                .buttonStyle(.borderedProminent)
                .controlSize(.large)
                .disabled(isAnalyzing)
            }
        }
        .padding()
        .background(Color.black)
    }
    
    func analyze() {
        guard isAnalyzing == false else { return }
        isAnalyzing = true

        Task {
            try? await Task.sleep(for: .seconds(4))
            isAnalyzing = false
        }
    }
}

#Preview {
    ContentView()
}
