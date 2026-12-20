import Foundation

public enum QuietAsk: Sendable {
    case title
    case followup
    case sentence(String)
    case notes(String)

    var label: String {
        switch self {
        case .title: "title"
        case .followup: "followup"
        case .sentence: "sentence"
        case .notes: "notes"
        }
    }

    var instruction: String {
        switch self {
        case .title: ChatSession.titleInstruction
        case .followup: ChatSession.followUpInstruction
        case .sentence(let text), .notes(let text): text
        }
    }

    var characters: Int {
        switch self {
        case .title: 160
        case .followup: 280
        case .sentence: 320
        case .notes: 2400
        }
    }
}
