import Foundation

// Rule baseline from ADR 7. The keyword list below is the whole "model":
// nothing is trained, nothing is tuned. It is committed BEFORE the final test.
//
// Priority (ADR 7): Qualification, then Illustration, then Assertion (default).
enum RuleBaseline {
    // Cues named in ADR 7 for Qualification.
    static let qualificationCues = ["depends", "maybe", "probably", "though", "however", "unless", "seems"]

    // Cues named in ADR 7 for Illustration, plus a sentence ending with "?"
    // (ADR 7: "an opening or rhetorical question").
    static let illustrationCues = ["for example", "imagine", "it's like"]

    static func predict(_ text: String) -> String {
        let padded = normalized(text)
        if qualificationCues.contains(where: { padded.contains(" \($0) ") }) {
            return "Qualification"
        }
        let isQuestion = text.trimmingCharacters(in: .whitespacesAndNewlines).hasSuffix("?")
        if isQuestion || illustrationCues.contains(where: { padded.contains(" \($0) ") }) {
            return "Illustration"
        }
        return "Assertion"
    }

    // Lowercase, curly apostrophe -> straight, everything except letters, digits
    // and ' becomes a space, words joined by single spaces, one space at each end.
    // Searching for " maybe " then matches the whole word only (not "maybery"),
    // and a phrase like " for example " matches as a unit.
    private static func normalized(_ text: String) -> String {
        let lowered = text.lowercased().replacingOccurrences(of: "’", with: "'")
        let cleaned = lowered.map { $0.isLetter || $0.isNumber || $0 == "'" ? $0 : " " }
        let words = String(cleaned).split(separator: " ")
        return " " + words.joined(separator: " ") + " "
    }
}
