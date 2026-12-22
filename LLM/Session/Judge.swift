import Foundation

package struct JudgeItem: Decodable, Sendable {
    package let text: String
    package let gold: String
    package let images: [String]?
}

package struct JudgeTask: Decodable, Sendable {
    package let name: String
    package let system: String?
    package let frame: String
    package let options: [String]
    package let items: [JudgeItem]
    package let exact: Bool?
}

package extension JudgeTask {
    init(name: String, frame: String, options: [String], items: [String]) {
        self.init(name: name, system: nil, frame: frame, options: options,
                  items: items.map { text in
                      JudgeItem(text: text, gold: "", images: nil)
                  },
                  exact: nil)
    }
}

final class LogitTap: @unchecked Sendable {
    private let lock = NSLock()
    private var kept: [Float] = []

    func keep(_ logits: [Float]) {
        lock.lock()
        kept = logits
        lock.unlock()
    }

    var logits: [Float] {
        lock.lock()
        defer { lock.unlock() }
        return kept
    }
}

public struct Judge: Sendable {

    let backend: Lane
    let template: String
    let vocabSize: Int
    let media: (any Senses)?
    let budget: Int

    public init(backend: Lane, template: String, vocabSize: Int,
                media: (any Senses)? = nil,
                budget: Int = SoftTokens.standard) {
        self.backend = backend
        self.template = template
        self.vocabSize = vocabSize
        self.media = media
        self.budget = budget
    }

    static let sentinel = "ZqItemZq"

    static func spellings(_ option: String, exact: Bool = false) -> [String] {
        let forms = exact ? [option]
            : [option, option.lowercased(), option.capitalized,
               option.uppercased()]
        return forms + forms.map { form in " " + form }
    }

    package func ids(_ option: String, exact: Bool = false) -> Set<Int32> {
        var out: Set<Int32> = []
        for spelling in Judge.spellings(option, exact: exact) {
            if let first = backend.encode(spelling).first { out.insert(first) }
        }
        return out
    }

    package static func shares(_ logits: [Float],
                              _ ids: [Set<Int32>]) -> [Double] {
        let top = logits.max() ?? 0
        var total = 0.0
        for value in logits { total += exp(Double(value - top)) }
        return ids.map { set in
            var sum = 0.0
            for id in set where Int(id) < logits.count {
                sum += exp(Double(logits[Int(id)] - top))
            }
            return total > 0 ? sum / total : 0
        }
    }

    static func parts(_ seen: [ContentPart], _ text: String) -> [ContentPart] {
        var out: [ContentPart] = []
        for (index, part) in seen.enumerated() {
            out.append(.text("Picture \(index + 1): "))
            out.append(part)
        }
        return out + [.text(text)]
    }

    func prompt(_ task: JudgeTask, _ item: String,
                seen: [ContentPart] = []) -> String {
        var messages: [AgentMessage] = []
        if let system = task.system, !system.isEmpty {
            messages.append(AgentMessage(role: "system", content: system))
        }
        let text = task.frame.replacingOccurrences(of: "{item}", with: item)
        messages.append(AgentMessage(
            role: "user", content: text,
            contentParts: seen.isEmpty ? nil : Judge.parts(seen, text)))
        return (try? renderPrompt(
            template: template, messages: messages, tools: [],
            addGenerationPrompt: true, enableThinking: false,
            bosToken: backend.bosToken)) ?? ""
    }

    static func common(_ a: [Int32], _ b: [Int32]) -> Int {
        var n = 0
        while n < a.count && n < b.count && a[n] == b[n] { n += 1 }
        return n
    }

    func pictures(_ item: JudgeItem) throws -> Attached {
        var out = Attached()
        for path in item.images ?? [] {
            let data = try Data(contentsOf: URL(fileURLWithPath: path))
            if let media {
                out.append(try media.image(data, budget: budget))
            } else {
                throw MediaError("this model reads no picture")
            }
        }
        return out
    }

    private func opened(_ head: [Int32]) async throws {
        await backend.reset()
        if !head.isEmpty { _ = try await backend.extend(head) }
        try await backend.mark()
    }

    private func laid(_ task: JudgeTask, _ item: JudgeItem,
                      after head: [Int32]) async throws -> [String: Any] {
        let seen = try pictures(item)
        let full = Continuation.expandSpans(
            backend.encode(prompt(task, item.text, seen: seen.parts)),
            seen.spans)
        let shared = Judge.common(head, full) == head.count
        if shared && backend.markedAt == nil {
            try await opened(head)
        } else if shared {
            try await backend.rewind()
        } else {
            await backend.reset()
        }
        let tail = shared ? Array(full[head.count...]) : full
        if seen.spans.isEmpty {
            _ = try await backend.extend(tail)
        } else {
            _ = try await backend.extendSoft(tail, spans: seen.spans)
        }
        return ["laid": tail.count, "head": shared ? head.count : 0,
                "soft": seen.rows]
    }

    private func wanted(_ task: JudgeTask) -> [Set<Int32>] {
        task.options.map { option in
            ids(option, exact: task.exact ?? false)
        }
    }

    private func shared(_ task: JudgeTask) -> [Int32] {
        let probe = backend.encode(prompt(task, Judge.sentinel))
        let opening = task.items.first
        let first = backend.encode(prompt(
            task, opening?.text ?? "",
            seen: (opening?.images ?? []).map { _ in ContentPart.image }))
        return Array(probe.prefix(Judge.common(probe, first)))
    }

    private func holds(_ head: [Int32]) -> Bool {
        backend.markedAt == head.count && !backend.shouldStop()
            && Array(backend.fed.prefix(head.count)) == head
    }

    public func stop() { backend.requestStop() }

    public func close() { backend.close() }

    package func shares(of task: JudgeTask) async throws -> [[Double]] {
        let tap = LogitTap()
        var sampler = Sampler(vocabSize: vocabSize, config: .greedy)
        sampler.logitMask = { logits in tap.keep(logits) }
        await backend.useSampler(sampler)
        let head = shared(task)
        if !holds(head) { try await opened(head) }
        var out: [[Double]] = []
        for item in task.items {
            _ = try await laid(task, item, after: head)
            out.append(Judge.shares(tap.logits, wanted(task)))
        }
        return out
    }

    func run(_ task: JudgeTask, _ tap: LogitTap,
             _ emit: @Sendable (String) -> Void) async throws {
        let ids = wanted(task)
        let head = shared(task)
        try await opened(head)
        for (index, item) in task.items.enumerated() {
            let began = Date()
            var row: [String: Any] = [
                "task": task.name, "index": index, "gold": item.gold,
                "text": item.text, "options": task.options,
            ]
            do {
                let cost = try await laid(task, item, after: head)
                let logits = tap.logits
                let best = logits.indices.max { a, b in
                    logits[a] < logits[b]
                } ?? 0
                row.merge(cost) { _, new in new }
                row["shares"] = Judge.shares(logits, ids)
                row["top"] = backend.text([Int32(best)])
            } catch let fault as MediaError {
                row["error"] = "\(fault)"
            } catch let fault as CocoaError {
                row["error"] = fault.localizedDescription
            }
            row["ms"] = Date().timeIntervalSince(began) * 1000
            if let data = try? JSONSerialization.data(withJSONObject: row) {
                emit(String(decoding: data, as: UTF8.self))
            }
        }
    }

    public func run(file: URL,
                    _ emit: @Sendable (String) -> Void) async throws {
        let tasks = try JSONDecoder().decode(
            [JudgeTask].self, from: Data(contentsOf: file))
        let tap = LogitTap()
        var sampler = Sampler(vocabSize: vocabSize, config: .greedy)
        sampler.logitMask = { logits in tap.keep(logits) }
        await backend.useSampler(sampler)
        for task in tasks { try await run(task, tap, emit) }
        await backend.useSampler(nil)
        await backend.reset()
    }
}
