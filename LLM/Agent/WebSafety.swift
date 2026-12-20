import Foundation

extension Tools {

    package static func outboundSecret(_ s: String) -> String? {
        let b = Array(s.utf8)
        return namedSecret(s, b) ?? entropySecret(b)
    }

    private static let hash = UInt8(ascii: "#")
    private static let question = UInt8(ascii: "?")
    private static let slash = UInt8(ascii: "/")

    static func urlSecret(_ href: String) -> String? {
        let b = Array(href.utf8)
        let path = b.prefix { c in c != question && c != hash }
        let steps = path.split(separator: slash)
        let kept = steps.indices.filter { i in
            !revision(Array(steps[..<i]), steps[i])
        }.map { i in steps[i] }
        let parts = (kept + [b.dropFirst(path.count)]).flatMap { step in
            step.split { c in urlBreaks.contains(c) }
        }
        return namedSecret(href, b) ?? parts.lazy.compactMap { part in
            entropySecret(Array(part))
        }.first
    }

    private static let revisionSteps: Set<String> = [
        "commit", "commits", "tree", "blob", "raw",
    ]

    private static let revisionPlaces = ["raw.githubusercontent.com": 4]

    private static func revision(_ before: [ArraySlice<UInt8>],
                                 _ step: ArraySlice<UInt8>) -> Bool {
        let names = before.map { b in String(decoding: b, as: UTF8.self) }
        let host = names.count > 1 ? names[1].lowercased() : ""
        return [40, 64].contains(step.count)
            && step.allSatisfy { c in digitValue(c, true) >= 0 }
            && (revisionSteps.contains(names.last ?? "")
                || revisionPlaces[host] == names.count)
    }

    private static func namedSecret(_ s: String, _ b: [UInt8]) -> String? {
        s.contains("PRIVATE KEY-----") ? "a private key" : tokenSecret(b)
    }

    private static let urlBreaks = Set(Array("/?&=+#;".utf8))
    private static let digitBytes = Set(Array("0123456789".utf8))

    private static let secretPrefixes: [[UInt8]] = [
        Array("sk-".utf8), Array("ghp_".utf8), Array("gho_".utf8),
        Array("ghs_".utf8), Array("github_pat_".utf8),
        Array("xoxb-".utf8), Array("xoxp-".utf8), Array("AKIA".utf8),
    ]
    private static let idsetBytes = Set(Array(
        ("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
            + "0123456789_-").utf8))
    private static let b64Bytes = Set(Array(
        ("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
            + "0123456789+/=").utf8))

    private static func tokenSecret(_ b: [UInt8]) -> String? {
        var result: String? = nil
        var p = 0
        while result == nil && p < b.count {
            var k = 0
            while result == nil && k < secretPrefixes.count {
                let pat = secretPrefixes[k]
                if startsAt(b, p, pat)
                    && runLen(b, p + pat.count, idsetBytes) >= 16 {
                    result = "an API key or access token"
                }
                k += 1
            }
            p += 1
        }
        return result
    }

    private static func entropySecret(_ b: [UInt8]) -> String? {
        var result: String? = nil
        var p = 0
        while result == nil && p < b.count {
            let n = runLen(b, p, b64Bytes)
            let coded = n >= 40 && b[p..<(p + n)].contains { c in
                digitBytes.contains(c)
            }
            if coded { result = "a long high-entropy token" }
            p += n > 0 ? n : 1
        }
        return result
    }

    private static func runLen(_ b: [UInt8], _ from: Int,
                               _ set: Set<UInt8>) -> Int {
        var n = 0
        while from + n < b.count && set.contains(b[from + n]) { n += 1 }
        return n
    }

    static func unsent(_ secret: String) -> ToolResult {
        .refused("outbound request appears to contain \(secret); not "
                 + "sending it")
    }

    static func resolveSource(_ arg: String) -> String? {
        var result: String? = nil
        if arg.hasPrefix("http://") || arg.hasPrefix("https://") {
            result = arg
        } else if isDomainShaped(arg) {
            result = "https://" + arg
        }
        return result
    }

    private static let commonTLDs: Set<String> = [
        "com", "net", "org", "io", "dev", "ai", "gov", "edu", "co",
        "app", "xyz", "info", "biz", "me", "us", "uk", "de", "fr", "jp",
        "cn", "ca", "au", "in", "br", "ru", "nl", "it", "es", "se", "no",
        "ch", "eu", "tv", "gg", "sh", "to", "ly", "cc", "tech", "online",
    ]

    private static func isDomainShaped(_ arg: String) -> Bool {
        let host = String(arg.prefix(while: { c in c != "/" }))
        let bare = String(host.prefix(while: { c in c != ":" }))
        var result = false
        if let dot = bare.lastIndex(of: "."), bare.first != "." {
            let tld = bare[bare.index(after: dot)...]
            result = !tld.isEmpty
                && commonTLDs.contains(tld.lowercased())
        }
        return result
    }

    private static func number(_ part: Substring) -> UInt32? {
        let hex = part.hasPrefix("0x") || part.hasPrefix("0X")
        let octal = !hex && part.count > 1 && part.hasPrefix("0")
        let digits = hex ? part.dropFirst(2) : part
        return digits.isEmpty
            ? nil : UInt32(digits, radix: hex ? 16 : (octal ? 8 : 10))
    }

    static func ipv4(_ host: String) -> UInt32? {
        let parts = host.split(separator: ".",
                               omittingEmptySubsequences: false)
        let values = parts.compactMap { part in number(part) }
        var out: UInt32? = nil
        if parts.count <= 4, values.count == parts.count,
           let last = values.last {
            let heads = values.dropLast()
            let room = UInt64(1) << UInt64(8 * (5 - parts.count))
            if heads.allSatisfy({ v in v < 256 }), UInt64(last) < room {
                out = heads.enumerated().reduce(last) { sum, head in
                    sum | (head.element << UInt32(24 - 8 * head.offset))
                }
            }
        }
        return out
    }

    private static let localNets: [(net: UInt32, bits: UInt32)] = [
        (0x0000_0000, 8), (0x0A00_0000, 8), (0x6440_0000, 10),
        (0x7F00_0000, 8), (0xA9FE_0000, 16), (0xAC10_0000, 12),
        (0xC0A8_0000, 16),
    ]

    private static func localV4(_ address: UInt32) -> Bool {
        localNets.contains { range in
            address >> (32 - range.bits) == range.net >> (32 - range.bits)
        }
    }

    private static func words(_ text: String) -> [UInt16]? {
        let parts = text.isEmpty ? [] : text.components(separatedBy: ":")
        var out: [UInt16]? = []
        for (i, part) in parts.enumerated() {
            if part.count <= 4, let word = UInt16(part, radix: 16) {
                out?.append(word)
            } else if i == parts.count - 1, part.contains("."),
                      let v4 = ipv4(part) {
                out?.append(UInt16(v4 >> 16))
                out?.append(UInt16(v4 & 0xFFFF))
            } else {
                out = nil
            }
        }
        return out
    }

    static func ipv6(_ host: String) -> [UInt16]? {
        let bare = host.components(separatedBy: "%")[0]
        let halves = bare.components(separatedBy: "::")
        var out: [UInt16]? = nil
        if bare.contains(":"), halves.count <= 2,
           let head = words(halves[0]),
           let tail = words(halves.count == 2 ? halves[1] : "") {
            let gap = 8 - head.count - tail.count
            if halves.count == 2 ? gap >= 0 : gap == 0 {
                out = head + [UInt16](repeating: 0, count: gap) + tail
            }
        }
        return out
    }

    private static func localV6(_ g: [UInt16]) -> Bool {
        let zeros = g.prefix(5).allSatisfy { word in word == 0 }
        let inner = (UInt32(g[6]) << 16) | UInt32(g[7])
        let mapped = zeros && (g[5] == 0xFFFF || g[5] == 0)
        return (mapped && (localV4(inner) || inner == 1))
            || g[0] & 0xFFC0 == 0xFE80 || g[0] & 0xFE00 == 0xFC00
    }

    static func localHost(_ name: String) -> Bool {
        var host = name.lowercased()
        while host.hasSuffix(".") { host.removeLast() }
        if host.hasPrefix("["), host.hasSuffix("]") {
            host = String(host.dropFirst().dropLast())
        }
        let named = host == "localhost" || host.hasSuffix(".localhost")
            || host.hasSuffix(".local")
        let v4 = ipv4(host).map { address in localV4(address) } ?? false
        let v6 = ipv6(host).map { words in localV6(words) } ?? false
        return named || v4 || v6
    }

    static func local(_ href: String) -> Bool {
        URL(string: href)?.host.map { host in localHost(host) } ?? false
    }
}

final class PublicRedirects: NSObject, URLSessionTaskDelegate,
                             @unchecked Sendable {
    private let report: @Sendable (String) -> Void
    private let permits: @Sendable (String) -> Bool
    private let lock = NSLock()
    private var elsewhere: String?

    init(_ report: @escaping @Sendable (String) -> Void,
         permits: @escaping @Sendable (String) -> Bool = { _ in true }) {
        self.report = report
        self.permits = permits
    }

    var moved: String? { lock.withLock { elsewhere } }

    func urlSession(_ session: URLSession, task: URLSessionTask,
                    willPerformHTTPRedirection response: HTTPURLResponse,
                    newRequest request: URLRequest) async -> URLRequest? {
        let to = request.url?.absoluteString ?? ""
        let inside = Tools.local(to)
        let refused = inside || !permits(to)
        if refused && !inside { lock.withLock { elsewhere = to } }
        if refused { report("fetch_url refused a redirect to \(to)") }
        return refused ? nil : request
    }
}
