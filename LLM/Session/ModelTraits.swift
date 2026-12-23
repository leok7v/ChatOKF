import Foundation

public struct ModelTraits: Sendable {

    public enum Recall: String, Sendable {
        case none, lines, notes, picks, words, tool, whole
    }

    public struct Recipe: Sendable, Equatable {
        public let quick: Recall
        public let deep: Recall
    }

    public struct Told: Sendable, Equatable {
        public let lines: Int
        public let answers: Int
        public let past: Bool
        public let asks: Bool

        public var questions: Bool { asks && lines > 1 }
    }

    public enum DateFrom: String, Sendable { case line, clock }

    public let name: String
    public var kin: String? = nil
    public var headOf: String? = nil
    public var shift = ChatSession.ShiftMode.off
    public var slides = false
    public var judges = true
    public var simple = false
    public var brief = false
    public var thinks = false
    public var recipe = lines
    public var told = wide
    public var overthink: Float = 1
    public var dateFrom = DateFrom.line

    public var family: String { kin ?? headOf ?? name }

    public func recall(thinking: Bool) -> Recall {
        thinking ? recipe.deep : recipe.quick
    }

    static let soft = ChatSession.ShiftMode.soft
    static let qwen38 = "Qwen3.8-27B"
    static let lines = Recipe(quick: .lines, deep: .lines)
    static let picks = Recipe(quick: .picks, deep: .picks)
    static let wide = Told(lines: 7, answers: 2, past: false, asks: true)
    static let lean = Told(lines: 1, answers: 0, past: true, asks: false)
    public static let inkling = "Inkling-2-Mini"
    public static let glimmer = "Muse-Glimmer-1.5-30B"

    static let rows: [ModelTraits] = [
        ModelTraits(name: "Ternary-Bonsai-2.5-27B", shift: soft,
                    recipe: picks),
        ModelTraits(name: "Ternary-Bonsai-2-9B", shift: soft),
        ModelTraits(name: "Ternary-Bonsai-2-4B", shift: soft,
                    recipe: picks),
        ModelTraits(name: "Ternary-Bonsai-2-2B", slides: true, judges: false,
                    brief: true, recipe: Recipe(quick: .lines, deep: .picks),
                    told: lean),
        ModelTraits(name: inkling, thinks: true),
        ModelTraits(name: "Qwen4-35B-A3B",
                    recipe: Recipe(quick: .notes, deep: .notes)),
        ModelTraits(name: glimmer, thinks: true),
        ModelTraits(name: "gemma-4-31B"),
        ModelTraits(name: "gemma-4-26B-A4B", recipe: picks),
        ModelTraits(name: "gemma-4-12B", recipe: picks),
        ModelTraits(name: "gemma-4-E4B"),
        ModelTraits(name: "gemma-4-E2B", recipe: picks),
        ModelTraits(name: "Qwen3.5-2B", judges: false),
        ModelTraits(name: "Qwen3.5-4B", shift: soft),
        ModelTraits(name: "Qwen3.5-9B", shift: soft),
        ModelTraits(name: "Qwen3.8-27B-IQ1_S", kin: qwen38),
        ModelTraits(name: "Qwen3.8-27B-IQ2_XXS", kin: qwen38),
        ModelTraits(name: "Qwen3.8-27B-IQ3_XXS", kin: qwen38),
        ModelTraits(name: "Qwen3.8-27B-IQ4_XS", kin: qwen38),
        ModelTraits(name: "Qwen3.8-27B-Q4_K_S", kin: qwen38),
        ModelTraits(name: "Ternary-Bonsai-27B"),
        ModelTraits(name: "Ternary-Bonsai-1.7B", judges: false, simple: true),
        ModelTraits(name: "Ternary-Bonsai-2-27B", shift: soft),
        ModelTraits(name: "gemma-4-E2B-MTP", headOf: "gemma-4-E2B",
                    recipe: picks),
        ModelTraits(name: "gemma-4-E4B-MTP", headOf: "gemma-4-E4B"),
        ModelTraits(name: "gemma-4-12B-MTP", headOf: "gemma-4-12B",
                    recipe: picks),
    ]

    static let table: [String: ModelTraits] = Dictionary(
        uniqueKeysWithValues: rows.map { row in (row.name, row) })

    public static let names: [String] = rows.map { row in row.name }

    public static func of(_ name: String) -> ModelTraits {
        table[name] ?? ModelTraits(name: name)
    }

    public static func of(file path: String) -> ModelTraits {
        let file = URL(fileURLWithPath: path).lastPathComponent
        let exact = ModelCatalog.ggufFiles.first { name, pinned in
            pinned == file
        }?.key
        let name = exact ?? names.filter { name in
            file.hasPrefix(name + "-")
        }.max { a, b in a.count < b.count }
        return name.map { found in of(found) } ?? ModelTraits(name: file)
    }

    public static func told(_ name: String) -> Told {
        let row = of(name).told
        return Told(lines: Flags.int("told-lines") ?? row.lines,
                    answers: Flags.int("told-answers") ?? row.answers,
                    past: row.past, asks: row.asks)
    }

    public static func shift(_ name: String) -> ChatSession.ShiftMode {
        ChatSession.ShiftMode(rawValue: Flags.value("shift") ?? "")
            ?? shift(name, long: LongChat.on || MemoryFloor.floorAt > 0)
    }

    static func shift(_ name: String,
                      long: Bool) -> ChatSession.ShiftMode {
        let row = of(name)
        return row.slides && long ? soft : row.shift
    }
}
