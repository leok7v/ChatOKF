import Foundation

public final class WebTape: URLProtocol {

    struct Reply: Codable, Sendable, Equatable {
        let holds: [String]
        var status: Int?
        let body: String
    }

    private static let lock = NSLock()
    nonisolated(unsafe) private static var replies: [Reply] = []
    nonisolated(unsafe) private static var offline = false

    public static func play(_ file: URL) {
        let read = (try? Data(contentsOf: file)).flatMap { data in
            try? JSONDecoder().decode([Reply].self, from: data)
        }
        Diag.shared.report("[tape] \(file.lastPathComponent): "
            + (read.map { r in "\(r.count) replies" } ?? "cannot be read"))
        serve(read ?? [])
    }

    static func serve(_ given: [Reply]) {
        lock.withLock { replies = given }
        URLProtocol.registerClass(WebTape.self)
    }

    public static func cut() {
        serve([])
        lock.withLock { offline = true }
    }

    public static func stop() {
        URLProtocol.unregisterClass(WebTape.self)
        lock.withLock {
            replies = []
            offline = false
        }
    }

    static func reply(to asked: String, from given: [Reply]) -> Reply? {
        let plain = asked.replacingOccurrences(of: "\\/", with: "/")
            .replacingOccurrences(of: "+", with: " ")
        let text = (plain.removingPercentEncoding ?? plain).lowercased()
        return given.first { reply in
            reply.holds.allSatisfy { part in text.contains(part.lowercased()) }
        }
    }

    private static func sent(_ request: URLRequest) -> String {
        var body = request.httpBody ?? Data()
        if let stream = request.httpBodyStream {
            var chunk = [UInt8](repeating: 0, count: 4096)
            stream.open()
            var count = stream.read(&chunk, maxLength: chunk.count)
            while count > 0 {
                body.append(contentsOf: chunk[0 ..< count])
                count = stream.read(&chunk, maxLength: chunk.count)
            }
            stream.close()
        }
        return (request.url?.absoluteString ?? "") + " "
            + String(decoding: body, as: UTF8.self)
    }

    public override class func canInit(with request: URLRequest) -> Bool {
        request.url?.scheme?.hasPrefix("http") == true
    }

    public override class func canonicalRequest(for request: URLRequest)
        -> URLRequest { request }

    public override func startLoading() {
        if WebTape.lock.withLock({ WebTape.offline }) {
            client?.urlProtocol(
                self, didFailWithError: URLError(.notConnectedToInternet))
        } else {
            answer(WebTape.sent(request))
        }
    }

    private func answer(_ asked: String) {
        let given = WebTape.lock.withLock { WebTape.replies }
        let found = WebTape.reply(to: asked, from: given)
        Diag.shared.report("[tape] " + (found == nil ? "miss " : "hit ")
                           + String(asked.prefix(200)))
        if let url = request.url,
           let response = HTTPURLResponse(
               url: url, statusCode: found.map { r in r.status ?? 200 } ?? 404,
               httpVersion: "HTTP/1.1",
               headerFields: ["Content-Type": "application/json"]) {
            client?.urlProtocol(self, didReceive: response,
                                cacheStoragePolicy: .notAllowed)
            client?.urlProtocol(self, didLoad: Data((found?.body ?? "").utf8))
            client?.urlProtocolDidFinishLoading(self)
        }
    }

    public override func stopLoading() {}
}
