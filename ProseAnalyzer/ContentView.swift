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
                Button("Analyze") {
                    analyze()
                }
                .buttonStyle(.borderedProminent)
                .controlSize(.large)
            }
        }
        .padding()
        .background(Color.black)
    }
    
    func analyze() {
        guard isAnalyzing == false else { return }
        //analyze the user input
    }
}

#Preview {
    ContentView()
}
