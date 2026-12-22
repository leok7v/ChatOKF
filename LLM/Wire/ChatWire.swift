import Foundation

enum WireErr: Error, CustomStringConvertible {
    case unreadThinking(file: String)

    var description: String {
        let out: String
        switch self {
        case .unreadThinking(let file):
            out = "the chat template of \(file) thinks, but its think "
                + "markers cannot be read from it"
        }
        return out
    }
}

struct ChatWire: Sendable {
    let reasoningOpen: String
    let reasoningClose: String
    let toolCallOpen: String
    let toolCallClose: String
    let turnOpen: String
    let turnClose: String
    let derivedReasoning: Bool
    var header = ""
    var answerOpen = ""
    var answerClose = ""
    var nameLeads = false
    var markersRead = false
    var lead = ""
    var headEnd = ""

    var segmented: Bool { !header.isEmpty }

    func led(_ gen: String) -> String {
        !lead.isEmpty && gen.hasSuffix(header + lead) ? lead : ""
    }

    static let defaultReasoningOpen = "<think>"
    static let defaultReasoningClose = "</think>"
    static let defaultToolCallOpen = "<tool_call>"
    static let defaultToolCallClose = "</tool_call>"

    // Sentinels are ASCII and shaped to survive a `| trim` and any
    // strip-thinking macro, while never occurring in a real template.
    private static let sBody = "ZqBodyZq"
    private static let sReason = "ZqReasonZq"
    private static let sTool = "ZqToolZq"
    private static let sArgKey = "ZqArgKZq"
    private static let sArgVal = "ZqArgVZq"
    private static let sUser = "ZqUserZq"

    static func derive(_ template: String) -> ChatWire {
        let reason = deriveReasoning(template)
        let turn = deriveTurn(template)
        let call = deriveToolCall(template, framing: tags(turn?.open ?? ""))
        let body = deriveBody(template, turn?.close ?? "")
        let shared = sharedTags(reason?.open ?? "", body?.open ?? "")
        let open = reason.map { r in
            trimWhitespace(String(r.open.dropFirst(shared.count)))
        }
        let always = reason == nil ? alwaysReasoning(template) : nil
        var wire = ChatWire(
            reasoningOpen: open ?? always?.open ?? defaultReasoningOpen,
            reasoningClose: reason?.close ?? always?.close
                ?? defaultReasoningClose,
            toolCallOpen: call?.open ?? defaultToolCallOpen,
            toolCallClose: call?.close ?? defaultToolCallClose,
            turnOpen: turn?.open ?? "",
            turnClose: turn?.close ?? "",
            derivedReasoning: reason != nil)
        if !shared.isEmpty, let body, open?.isEmpty == false {
            wire.header = shared
            wire.answerOpen = String(body.open.dropFirst(shared.count))
            wire.answerClose = tags(body.close).first ?? ""
        }
        wire.nameLeads = call?.leads ?? false
        wire.markersRead = reason != nil || always != nil
        wire.lead = deriveLead(template, wire)
        wire.headEnd = deriveHeadEnd(wire)
        return wire
    }

    private static func deriveLead(_ t: String, _ wire: ChatWire) -> String {
        let user = [AgentMessage(role: "user", content: sUser)]
        let shut = render(t, user, think: true)
        let full = render(t, user, think: true, gen: true)
        var out = ""
        if wire.segmented, full.hasPrefix(shut) {
            let gen = full.dropFirst(shut.count)
            let rest = String(gen.dropFirst(wire.header.count))
            if gen.hasPrefix(wire.header), !rest.isEmpty,
               wire.reasoningOpen.hasPrefix(rest),
               wire.answerOpen.hasPrefix(rest) {
                out = rest
            }
        }
        return out
    }

    private static func deriveHeadEnd(_ wire: ChatWire) -> String {
        let last = tags(wire.answerOpen).last ?? ""
        let named = wire.nameLeads && !last.isEmpty
            && last != wire.answerOpen && wire.answerOpen.hasSuffix(last)
            && wire.reasoningOpen.hasSuffix(last)
        return named ? last : ""
    }

    private static func sharedTags(_ a: String, _ b: String) -> String {
        var out = ""
        for (x, y) in zip(tags(a), tags(b)) where x == y
            && a.hasPrefix(out + x) && b.hasPrefix(out + x) {
            out += x
        }
        return out
    }

    private static func deriveBody(
        _ t: String, _ turnClose: String
    ) -> (open: String, close: String)? {
        let user = AgentMessage(role: "user", content: sUser)
        let bare = AgentMessage(role: "assistant", content: sBody)
        let b = render(t, [user, bare], think: false)
        var result: (open: String, close: String)? = nil
        if !turnClose.isEmpty,
           let u = b.range(of: sUser + turnClose),
           let at = b.range(of: sBody, range: u.upperBound ..< b.endIndex) {
            result = (String(b[u.upperBound ..< at.lowerBound]),
                      String(b[at.upperBound...]))
        }
        return result
    }

    private static func deriveReasoning(
        _ t: String
    ) -> (open: String, close: String)? {
        let user = AgentMessage(role: "user", content: sUser)
        let bare = AgentMessage(role: "assistant", content: sBody)
        let with = AgentMessage(role: "assistant", content: sBody,
                                reasoning: sReason)
        let a = render(t, [user, with], think: true)
        let b = render(t, [user, bare], think: true)
        return span(a, b, sReason)
            .map { pair in
                (trimWhitespace(pair.open), trimWhitespace(pair.close))
            }
            .flatMap { pair in
                pair.open.isEmpty || pair.close.isEmpty ? nil : pair
            }
    }

    private static func alwaysReasoning(
        _ t: String
    ) -> (open: String, close: String)? {
        let user = AgentMessage(role: "user", content: sUser)
        let with = AgentMessage(role: "assistant", content: sBody,
                                reasoning: sReason)
        let a = render(t, [user, with], think: true)
        var out: (open: String, close: String)? = nil
        if let at = a.range(of: sReason) {
            let before = trimWhitespace(String(a[..<at.lowerBound]))
            let after = trimWhitespace(String(a[at.upperBound...]))
            if before.hasSuffix(">"), let lt = before.lastIndex(of: "<"),
               after.hasPrefix("<"), let gt = after.firstIndex(of: ">") {
                let pair = (String(before[lt...]), String(after[...gt]))
                let plain = [pair.0, pair.1].allSatisfy { tag in
                    tags(tag) == [tag] && !tag.contains(" ")
                        && !tag.contains("\n")
                }
                out = plain ? pair : nil
            }
        }
        return out
    }

    private static func deriveToolCall(
        _ t: String, framing: [String]
    ) -> (open: String, close: String, leads: Bool)? {
        let user = AgentMessage(role: "user", content: sUser)
        let bare = AgentMessage(role: "assistant", content: sBody)
        let call = AgentToolCall(name: sTool,
                                 arguments: [ToolArg(name: sArgKey,
                                                     value: sArgVal)])
        let with = AgentMessage(role: "assistant", content: sBody,
                                toolCalls: [call])
        let a = render(t, [user, with], think: false)
        let b = render(t, [user, bare], think: false)
        return span(a, b, sTool).map { pair in
            let after = trimWhitespace(pair.close)
            let next = after.hasPrefix("<") ? tags(after).first { tag in
                !framing.contains(tag)
            } ?? "" : ""
            let leads = !next.isEmpty && after.contains(sTool)
            return (leads ? next : headTag(pair.open), tailTag(pair.close),
                    leads)
        }
    }

    private static func deriveTurn(
        _ t: String
    ) -> (open: String, close: String)? {
        let a = render(t, [AgentMessage(role: "user", content: sUser)],
                       think: false)
        var result: (open: String, close: String)? = nil
        if let r = a.range(of: sUser) {
            var open = String(a[..<r.lowerBound])
            let close = String(a[r.upperBound...])
            if !close.isEmpty,
               let last = open.range(of: close, options: .backwards) {
                open = String(open[last.upperBound...])
            }
            result = (open, close)
        }
        return result
    }

    private static func render(_ t: String, _ msgs: [AgentMessage],
                               think: Bool, gen: Bool = false) -> String {
        (try? renderPrompt(template: t, messages: msgs, tools: [],
                           addGenerationPrompt: gen,
                           enableThinking: think)) ?? ""
    }

    private static func thinks(_ t: String) -> Bool {
        let user = AgentMessage(role: "user", content: sUser)
        let with = AgentMessage(role: "assistant", content: sBody,
                                reasoning: sReason)
        let shown = render(t, [user, with], think: true).contains(sReason)
        return shown || render(t, [user], think: true, gen: true)
            != render(t, [user], think: false, gen: true)
    }

    static func check(_ template: String, file: String) throws {
        let wire = derive(template)
        if !wire.markersRead && !wire.reasons(template: template)
            && thinks(template) {
            throw WireErr.unreadThinking(file: file)
        }
    }

    private static func span(_ a: String, _ b: String,
                             _ sentinel: String) -> (open: String,
                                                     close: String)? {
        let x = Array(a.utf8)
        let y = Array(b.utf8)
        let s = Array(sentinel.utf8)
        var pre = 0
        while pre < x.count && pre < y.count && x[pre] == y[pre] { pre += 1 }
        var suf = 0
        while suf < x.count - pre && suf < y.count - pre
            && x[x.count - 1 - suf] == y[y.count - 1 - suf] { suf += 1 }
        // Rotate to the LEFTMOST diff: a byte shared by the prefix end and the
        // insertion start would otherwise decapitate a marker opening with '<'.
        let len = x.count - suf - pre
        let most = pre
        while pre > 0 && len > 0 && x[pre - 1] == x[pre - 1 + len] {
            pre -= 1
            suf += 1
        }
        var at = pre
        while at <= most && !whole(x[at ..< (at + len)]) { at += 1 }
        if at <= most && len > 0 {
            suf -= at - pre
            pre = at
        }
        let mid = Array(x[pre ..< (x.count - suf)])
        var result: (open: String, close: String)? = nil
        if let at = index(mid, s) {
            result = (String(decoding: mid[..<at], as: UTF8.self),
                      String(decoding: mid[(at + s.count)...], as: UTF8.self))
        }
        return result
    }

    private static func whole(_ mid: ArraySlice<UInt8>) -> Bool {
        let blank: Set<UInt8> = [9, 10, 13, 32]
        let first = mid.first { c in !blank.contains(c) }
        let last = mid.last { c in !blank.contains(c) }
        return first == UInt8(ascii: "<") && last == UInt8(ascii: ">")
    }

    private static func index(_ b: [UInt8], _ pat: [UInt8]) -> Int? {
        var result: Int? = nil
        var i = 0
        let last = b.count - pat.count
        while result == nil && i <= last {
            var j = 0
            while j < pat.count && b[i + j] == pat[j] { j += 1 }
            if j == pat.count { result = i }
            i += 1
        }
        return result
    }

    private static func trimWhitespace(_ s: String) -> String {
        s.trimmingCharacters(in: .whitespacesAndNewlines)
    }

    private static func headTag(_ s: String) -> String {
        let t = trimWhitespace(s)
        var result = t
        if let gt = t.firstIndex(of: ">") {
            result = String(t[...gt])
        }
        return result
    }

    private static func tailTag(_ s: String) -> String {
        let t = trimWhitespace(s)
        var result = t
        if let lt = t.lastIndex(of: "<") {
            result = String(t[lt...])
        }
        return result
    }

    func reasons(template: String) -> Bool {
        var result = derivedReasoning
        if !result {
            let probe = [AgentMessage(role: "user", content: "x")]
            let closed = (try? renderPrompt(
                template: template, messages: probe, tools: [],
                addGenerationPrompt: false, enableThinking: true)) ?? ""
            let full = (try? renderPrompt(
                template: template, messages: probe, tools: [],
                addGenerationPrompt: true, enableThinking: true)) ?? ""
            if !closed.isEmpty, full.hasPrefix(closed) {
                let gen = String(full.dropFirst(closed.count))
                result = opensReasoning(gen)
            }
        }
        return result
    }

    func opensReasoning(_ gen: String) -> Bool {
        var result = false
        if let at = gen.range(of: reasoningOpen, options: .backwards) {
            result = gen.range(of: reasoningClose,
                               range: at.upperBound ..< gen.endIndex) == nil
        }
        return result
    }

    func closesReasoning(_ gen: String) -> Bool {
        gen.contains(reasoningClose)
    }

    func startsInReasoning(genPrompt: String, enabled: Bool) -> Bool {
        var result = false
        if enabled {
            if closesReasoning(genPrompt) {
                result = false
            } else if opensReasoning(genPrompt) {
                result = true
            } else {
                result = !derivedReasoning
            }
        }
        return result
    }

    var penaltyExemptCandidates: [String] {
        var out: [String] = []
        for marker in [reasoningOpen, reasoningClose, toolCallOpen,
                       toolCallClose, turnOpen, turnClose]
        where !marker.isEmpty {
            out.append(marker)
            out.append(contentsOf: ChatWire.tags(marker))
        }
        return out
    }

    private static func tags(_ s: String) -> [String] {
        var out: [String] = []
        var rest = Substring(s)
        while let lt = rest.firstIndex(of: "<") {
            let tail = rest[lt...]
            if let gt = tail.firstIndex(of: ">") {
                out.append(String(tail[...gt]))
                rest = tail[tail.index(after: gt)...]
            } else {
                rest = rest[rest.endIndex...]
            }
        }
        return out
    }
}
