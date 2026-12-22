import Foundation

package struct ToolSpec: Sendable {
    package let name: String
    package let description: String
    package let parametersJSON: String

    package init(name: String, description: String,
                parametersJSON: String) {
        self.name = name
        self.description = description
        self.parametersJSON = parametersJSON
    }
}

public struct ToolArg: Codable, Sendable, Equatable {
    public let name: String
    package let typed: JSONValue

    public var value: String { typed.text }

    package init(name: String, value: String) {
        self.init(name: name, typed: .string(value))
    }

    package init(name: String, typed: JSONValue) {
        self.name = name
        self.typed = typed
    }
}

package struct ToolCall: Sendable {
    package var functionName: String
    package var params: [ToolArg]
    package var rawBlock: String

    package init(functionName: String, params: [ToolArg],
                rawBlock: String) {
        self.functionName = functionName
        self.params = params
        self.rawBlock = rawBlock
    }
}

public struct RoundCall: Codable, Sendable, Equatable {
    package let preamble: String
    package let emitted: String
    package let resolved: String
    package let arguments: [ToolArg]
    public let said: Int
    package let thought: String?
}

public struct LaidRound: Sendable {
    public let call: RoundCall
    package let result: String

    public init(call: RoundCall, result: String) {
        self.call = call
        self.result = result
    }
}

public struct ToolLook: Sendable {
    public let label: String
    public let symbol: String
    public let spoken: String?
    package let edition: (argument: String, label: String)?

    package init(label: String, symbol: String, spoken: String? = nil,
                edition: (argument: String, label: String)? = nil) {
        self.label = label
        self.symbol = symbol
        self.spoken = spoken
        self.edition = edition
    }

    public func label(for args: [ToolArg]) -> String {
        let named = edition.map { e in
            Tools.isOn(args, e.argument) ? e.label : label
        }
        return named ?? label
    }

    public func shown(_ args: [ToolArg]) -> [ToolArg] {
        args.filter { arg in arg.name != edition?.argument }
    }
}

package struct ToolPolicy: Sendable {
    package var network: Bool
    package var seconds: TimeInterval?
    package var pagedBy: String?
    package var typed: Bool
    package var rounds: RoundTraits
    package var limits: CallLimits

    package static let standard = ToolPolicy()

    package init(network: Bool = false, seconds: TimeInterval? = nil,
                pagedBy: String? = nil, typed: Bool = false,
                rounds: RoundTraits = [], limits: CallLimits = CallLimits()) {
        self.typed = typed
        self.network = network
        self.seconds = seconds
        self.pagedBy = pagedBy
        self.rounds = rounds
        self.limits = limits
    }
}

package struct RoundTraits: OptionSet, Sendable {
    package let rawValue: Int

    package static let repeats = RoundTraits(rawValue: 1)
    package static let keptWhenStopped = RoundTraits(rawValue: 2)
    package static let replayed = RoundTraits(rawValue: 4)

    package init(rawValue: Int) { self.rawValue = rawValue }
}

package struct CallLimits: Sendable {
    package var bytes: Int
    package var parameters: Int
    package var pages: Int

    package init(bytes: Int = 8192, parameters: Int = 8, pages: Int = 8) {
        self.bytes = bytes
        self.parameters = parameters
        self.pages = pages
    }
}

package struct RoundPolicy: Sendable {
    package var rounds: Int
    package var fruitless: Int

    package init(rounds: Int = 10, fruitless: Int = 2) {
        self.rounds = rounds
        self.fruitless = fruitless
    }
}

public enum ToolStatus: String, Codable, Sendable {
    case done, failed, refused, stopped

    public static let mark = "error"

    public init(ofText text: String) {
        self = text.hasPrefix(ToolStatus.mark) ? .failed : .done
    }

    package static func failure(_ why: String) -> String {
        mark + ": " + why
    }
}

public struct ToolNote: Sendable {
    package let id: String
    package let title: String
    package let source: String
    package let body: String
}

public struct ToolArtifact: Sendable {
    public enum Body: Sendable, Equatable {
        case bytes(Data)
        case file(URL)
    }

    public let id: String
    public let kind: String
    public let title: String
    public let body: Body

    public init(id: String, kind: String, title: String, body: Body) {
        self.id = id
        self.kind = kind
        self.title = title
        self.body = body
    }

    public var file: URL? {
        if case .file(let url) = body { url } else { nil }
    }
}

public struct ToolProgress: Sendable, Equatable {
    package let text: String
    package let fraction: Double?

    package init(_ text: String, fraction: Double? = nil) {
        self.text = text
        self.fraction = fraction
    }
}

public struct ToolResult: Sendable {
    public var status: ToolStatus
    public var text: String
    package var next: String?
    package var fruitless: Bool
    package var note: ToolNote?
    public var artifacts: [ToolArtifact]

    package init(_ text: String, status: ToolStatus = .done,
                next: String? = nil, fruitless: Bool = false,
                note: ToolNote? = nil, artifacts: [ToolArtifact] = []) {
        self.artifacts = artifacts
        self.status = status
        self.text = text
        self.next = next
        self.fruitless = fruitless
        self.note = note
    }

    package static func failed(_ why: String) -> ToolResult {
        ToolResult(ToolStatus.failure(why), status: .failed)
    }

    package static func refused(_ text: String,
                               fruitless: Bool = false) -> ToolResult {
        ToolResult(text, status: .refused, fruitless: fruitless)
    }
}

public protocol PageShelf: Sendable {
    func page(_ id: String, limit: Int) async -> ToolResult?
    func keepPage(_ note: ToolNote) async -> Bool
    func rank(_ query: String, _ texts: [String]) async -> [Float]
}

public struct ToolContext: Sendable {
    package var conversation: UUID? = nil
    package var turn = 0
    package var question = ""
    package var deadline: Date? = nil
    package var budget = ReadBudget()
    package var memo = TurnMemo()
    package var shelf: (any PageShelf)? = nil
    package var sites: (any SiteAsker)? = nil
    package var report: @Sendable (String) -> Void = { line in
        Diag.shared.report(.tools, line)
    }
    package var progress: @Sendable (ToolProgress) -> Void = { _ in }

    public init() {}
}

package struct PageLookup: Sendable {
    package let ids: [String]
    package let limit: Int

    package init(ids: [String], limit: Int) {
        self.ids = ids
        self.limit = limit
    }
}

public struct Tool: Sendable {
    package typealias Run = @Sendable ([ToolArg], ToolContext) async
        -> ToolResult
    package typealias Lookup = @Sendable ([ToolArg], ToolContext)
        -> PageLookup
    package typealias Reach = @Sendable ([ToolArg], ToolContext) -> String?

    package let spec: ToolSpec
    public let look: ToolLook
    package let policy: ToolPolicy
    package let aliases: [String]
    let kept: Lookup?
    let reach: Reach?
    let run: Run

    package var name: String { spec.name }

    package init(_ spec: ToolSpec, look: ToolLook? = nil,
                policy: ToolPolicy = ToolPolicy(), aliases: [String] = [],
                kept: Lookup? = nil, reach: Reach? = nil,
                run: @escaping Run) {
        self.spec = spec
        self.look = look ?? ToolLook(label: spec.name,
                                     symbol: "wrench.and.screwdriver")
        self.policy = policy
        self.aliases = aliases
        self.kept = kept
        self.reach = reach
        self.run = run
    }
}

public enum ChatLife: String, Sendable {
    case opened, parked, resumed, trashed, restored, deleted
}

public protocol ToolRunner: Sendable {
    var tools: [Tool] { get }
    var leads: Bool { get }
    var shelf: (any PageShelf)? { get }
    var sites: (any SiteAsker)? { get }
    func prose(network: Bool) -> String
    func turned(network: Bool) -> String
    func beginTurn(_ context: ToolContext)
    func chat(_ id: UUID, _ life: ChatLife) async
    func sweep(keeping ids: Set<UUID>) async
}

public extension ToolRunner {
    var leads: Bool { false }
    var shelf: (any PageShelf)? { nil }
    var sites: (any SiteAsker)? { nil }
    func prose(network: Bool) -> String { "" }
    func turned(network: Bool) -> String { "" }
    func beginTurn(_ context: ToolContext) {}
    func chat(_ id: UUID, _ life: ChatLife) async {}
    func sweep(keeping ids: Set<UUID>) async {}

    func execute(_ name: String, _ args: [ToolArg],
                 _ context: ToolContext = ToolContext()) async
        -> ToolResult {
        var out = ToolResult.failed("tool \(name) unavailable in this "
                                    + "environment")
        if let tool = tools.first(where: { t in t.name == name }) {
            var given = context
            given.shelf = context.shelf ?? shelf
            given.sites = context.sites ?? sites
            out = await Tools.run(tool, args, given)
        }
        return out
    }
}

public struct ToolSet: ToolRunner {
    let runners: [any ToolRunner]
    let network: Bool
    public let sites: (any SiteAsker)?

    public init(_ runners: [any ToolRunner], network: Bool = true,
                sites: (any SiteAsker)? = Sites.fixed) {
        self.runners = runners
        self.network = network
        self.sites = sites
    }

    public static func made() -> [any ToolRunner] {
        [LocalTools(), WebTools()]
    }

    package static func standard(network: Bool,
                                with more: [any ToolRunner] = [])
        -> ToolSet {
        ToolSet(made() + more, network: network)
    }

    public var tools: [Tool] {
        runners.flatMap { runner in runner.tools }.filter { tool in
            network || !tool.policy.network
        }
    }

    public var shelf: (any PageShelf)? {
        runners.lazy.compactMap { runner in runner.shelf }.first
    }

    public func beginTurn(_ context: ToolContext) {
        for runner in runners { runner.beginTurn(context) }
    }

    public func chat(_ id: UUID, _ life: ChatLife) async {
        for runner in runners { await runner.chat(id, life) }
    }

    public func sweep(keeping ids: Set<UUID>) async {
        for runner in runners { await runner.sweep(keeping: ids) }
    }

    public func turned(network: Bool) -> String {
        runners.map { runner in runner.turned(network: network) }
            .filter { text in !text.isEmpty }
            .joined(separator: " ")
    }

    public func paragraphs(leading: Bool) -> [String] {
        runners.filter { runner in runner.leads == leading }
            .map { runner in runner.prose(network: network) }
            .filter { text in !text.isEmpty }
    }
}

package enum Tools {

    static func run(_ tool: Tool, _ args: [ToolArg],
                    _ context: ToolContext) async -> ToolResult {
        let out: ToolResult
        if let kept = await served(tool, args, context) {
            out = kept
        } else if let site = await withheld(tool, args, context) {
            out = Sites.withheld(site)
        } else {
            out = await noted(timed(tool, args, context), context.shelf)
        }
        return out
    }

    private static func withheld(_ tool: Tool, _ args: [ToolArg],
                                 _ context: ToolContext) async -> String? {
        var out: String? = nil
        if let href = tool.reach?(args, context),
           await !Sites.asks(href, context) {
            out = Sites.site(href) ?? href
        }
        return out
    }

    private static func served(_ tool: Tool, _ args: [ToolArg],
                               _ context: ToolContext) async -> ToolResult? {
        var out: ToolResult? = nil
        if let shelf = context.shelf, let asked = tool.kept?(args, context) {
            for id in asked.ids where out == nil {
                out = await shelf.page(id, limit: asked.limit)
            }
        }
        return out
    }

    private static func noted(_ result: ToolResult,
                              _ shelf: (any PageShelf)?) async -> ToolResult {
        var out = result
        if let note = result.note, let shelf, await shelf.keepPage(note) {
            out.text += "\n[kept as note " + note.id + "]"
        }
        return out
    }

    private static func timed(_ tool: Tool, _ args: [ToolArg],
                              _ context: ToolContext) async -> ToolResult {
        let out: ToolResult
        if let seconds = tool.policy.seconds {
            let end = Date().addingTimeInterval(seconds)
            var limited = context
            limited.deadline = end
            let given = limited
            let got = await WebSearch.within(end) {
                await tool.run(args, given)
            }
            if got == nil {
                context.report("\(tool.name): no answer in \(seconds) s")
            }
            out = got ?? .failed("\(tool.name) gave no answer in "
                                 + "\(Int(seconds.rounded())) seconds")
        } else {
            out = await tool.run(args, context)
        }
        return out
    }

    package static func parameterNames(_ parametersJSON: String)
        -> Set<String> {
        Set(parameterTypes(parametersJSON).keys)
    }

    static func parameterTypes(_ parametersJSON: String)
        -> [String: String] {
        var out: [String: String] = [:]
        if let obj = try? JSONSerialization.jsonObject(
               with: Data(parametersJSON.utf8)) as? [String: Any],
           let props = obj["properties"] as? [String: Any] {
            out = props.mapValues { entry in
                (entry as? [String: Any])?["type"] as? String ?? ""
            }
        }
        return out
    }

    static func signature(_ spec: ToolSpec) -> String {
        let object = try? JSONSerialization.jsonObject(
            with: Data(spec.parametersJSON.utf8)) as? [String: Any]
        let needed = object?["required"] as? [String] ?? []
        return spec.name + "(" + needed.joined(separator: ", ") + ")"
    }

    private static let argAliases: [(canon: String, alias: String)] = [
        ("query", "q"), ("url", "link"), ("url", "u"),
    ]

    package static func canonicalArgName(_ name: String,
                                        _ known: Set<String>) -> String? {
        var result: String? = known.contains(name) ? name : nil
        var k = 0
        while result == nil && k < argAliases.count {
            if argAliases[k].alias == name
                && known.contains(argAliases[k].canon) {
                result = argAliases[k].canon
            }
            k += 1
        }
        return result
    }

    static func firstValue(_ args: [ToolArg], _ name: String) -> String? {
        args.first { arg in arg.name == name }?.value
    }

    static func findArg(_ args: [ToolArg], _ name: String) -> String? {
        var result = firstValue(args, name)
        var k = 0
        while result == nil && k < argAliases.count {
            if argAliases[k].canon == name {
                result = firstValue(args, argAliases[k].alias)
            }
            k += 1
        }
        return result
    }

    static func isOn(_ args: [ToolArg], _ name: String) -> Bool {
        firstValue(args, name).map { text in Flags.truthy(text) } ?? true
    }
}
