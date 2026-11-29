import SwiftUI

struct ContentView: View {
    @State private var text = ""
    @State private var isAnalyzing: Bool = false
    
    var body: some View {
        VStack {
            Text("Prose Analyzer")
                .font(.headline)
                .foregroundStyle(.secondary)
                .padding(.top, -8)
            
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
        .background(Color.black.ignoresSafeArea())
        .frame(minWidth: 600, minHeight: 500)
        .ignoresSafeArea()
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
