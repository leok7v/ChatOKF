import Foundation

public final class Relay: NSObject, URLSessionDownloadDelegate,
                          @unchecked Sendable {
    public static let shared = Relay()
    package static let identifier = "io.github.leok7v.ChatOKF.download"
    nonisolated(unsafe) public static var idle: (@Sendable () -> Void)?

    private let lock = NSLock()
    private var live: [String: Int64] = [:]

    private lazy var session: URLSession = {
        let c = URLSessionConfiguration.background(
            withIdentifier: Relay.identifier)
        c.isDiscretionary = false
        c.sessionSendsLaunchEvents = true
        return URLSession(configuration: c, delegate: self,
                          delegateQueue: nil)
    }()

    public func start() {
        _ = session
        Task { await dropStale() }
    }

    static func owns(_ description: String?, _ part: URL) -> Bool {
        description?.hasPrefix(Relay.stamp(part) + ".") ?? false
    }

    func cancel(_ part: URL) async {
        for task in await session.allTasks
        where Relay.owns(task.taskDescription, part) {
            task.cancel()
        }
        forget(part)
        Diag.shared.report(.net, "background tasks cancelled for foreground")
    }

    func cancel(under dir: URL) async {
        let stem = Relay.stamp(dir) + "/"
        for task in await session.allTasks
        where task.taskDescription?.hasPrefix(stem) == true {
            task.cancel()
        }
        Diag.shared.report(.net, "background tasks cancelled under "
            + dir.lastPathComponent)
    }

    private func forget(_ part: URL) {
        lock.lock()
        live = live.filter { pair in !Relay.owns(pair.key, part) }
        lock.unlock()
    }

    func dropStale() async {
        let fm = FileManager.default
        for task in await session.allTasks {
            let dst = Relay.resolve(task.taskDescription)
            let dir = dst?.deletingLastPathComponent().path
            let live = dir.map { d in fm.fileExists(atPath: d) } ?? false
            if !live {
                task.cancel()
                Diag.shared.report(.net, "cancelled stale "
                    + "\(task.taskDescription ?? "?")")
            }
        }
    }

    static func base() -> URL {
        FileManager.default.urls(for: .applicationSupportDirectory,
                                 in: .userDomainMask)[0]
    }

    static func stamp(_ dst: URL) -> String {
        let root = base().path
        var out = dst.path
        if out.hasPrefix(root + "/") {
            out = String(out.dropFirst(root.count + 1))
        }
        return out
    }

    static func resolve(_ stamp: String?) -> URL? {
        var out: URL? = nil
        if let stamp, !stamp.isEmpty {
            out = stamp.hasPrefix("/")
                ? URL(fileURLWithPath: stamp)
                : base().appendingPathComponent(stamp)
        }
        return out
    }

    func enqueue(_ url: URL, _ dst: URL, _ from: Int64, _ to: Int64,
                 rank: Int = 0) {
        var req = URLRequest(url: url)
        req.setValue("bytes=\(from)-\(to)", forHTTPHeaderField: "Range")
        let task = session.downloadTask(with: req)
        task.priority = max(0.05, 1 - Float(rank) * 0.03)
        task.taskDescription = Relay.stamp(dst)
        lock.lock()
        live[Relay.stamp(dst)] = 0
        lock.unlock()
        task.resume()
        Diag.shared.report(.net, "enqueue \(dst.lastPathComponent)")
    }

    func busy(_ part: URL) async -> Set<Int64> {
        var out: Set<Int64> = []
        for task in await session.allTasks
        where Relay.owns(task.taskDescription, part) {
            if let at = Relay.offset(task.taskDescription) {
                out.insert(at)
            }
        }
        return out
    }

    func state() async -> String {
        var run = 0
        var idle = 0
        var done = 0
        for task in await session.allTasks {
            if task.state == .running {
                run += 1
            } else if task.state == .suspended {
                idle += 1
            } else {
                done += 1
            }
        }
        return "running \(run) suspended \(idle) other \(done) "
            + "inflight \(inflight()) bytes"
    }

    func inflight(_ part: URL? = nil) -> Int64 {
        lock.lock()
        let mine = live.filter { pair in
            part.map { p in Relay.owns(pair.key, p) } ?? true
        }
        lock.unlock()
        return mine.values.reduce(Int64(0)) { acc, v in acc + v }
    }

    static func offset(_ path: String?) -> Int64? {
        var out: Int64? = nil
        if let tail = path?.split(separator: ".").last {
            out = Int64(tail)
        }
        return out
    }

    private func retire(_ task: URLSessionTask) {
        if let path = task.taskDescription {
            lock.lock()
            live[path] = nil
            lock.unlock()
        }
    }

    public func urlSession(_ session: URLSession,
                           downloadTask: URLSessionDownloadTask,
                           didFinishDownloadingTo location: URL) {
        let code = (downloadTask.response as? HTTPURLResponse)?.statusCode ?? 0
        let dst = Relay.resolve(downloadTask.taskDescription)
        let range = downloadTask.originalRequest?
            .value(forHTTPHeaderField: "Range")
        if let dst, HubFetch.accepts(code, range: range) {
            let fm = FileManager.default
            try? fm.removeItem(at: dst)
            do {
                try fm.moveItem(at: location, to: dst)
                Diag.shared.report(.net, "landed \(dst.lastPathComponent)")
            } catch {
                Diag.shared.report("landed BUT MOVE FAILED "
                    + "\(dst.lastPathComponent): \(error)")
            }
        } else {
            Diag.shared.report(.net, "piece failed code \(code)")
        }
        retire(downloadTask)
    }

    public func urlSession(_ session: URLSession, task: URLSessionTask,
                           didCompleteWithError error: Error?) {
        let code = (error as? URLError)?.code
        if let error, code != .cancelled {
            Diag.shared.report(.net, "piece error "
                + error.localizedDescription)
        }
        retire(task)
    }

    public func urlSession(_ session: URLSession,
                           downloadTask: URLSessionDownloadTask,
                           didWriteData bytesWritten: Int64,
                           totalBytesWritten: Int64,
                           totalBytesExpectedToWrite: Int64) {
        if let path = downloadTask.taskDescription {
            lock.lock()
            live[path] = totalBytesWritten
            lock.unlock()
        }
    }

    public func urlSessionDidFinishEvents(
        forBackgroundURLSession session: URLSession) {
        Diag.shared.report(.net, "background session idle")
        Relay.idle?()
    }
}

final class Left: @unchecked Sendable {
    private let lock = NSLock()
    private var flag = false

    func set() { lock.lock(); flag = true; lock.unlock() }

    var isSet: Bool { lock.lock(); defer { lock.unlock() }; return flag }
}

extension HubFetch {
    static let window = 1024

    public static func discard(partials dest: URL,
                               background: Bool) async {
        if background { await Relay.shared.cancel(under: dest) }
        let dropped = unfinished(dest)
        Diag.shared.report(.net, "dropped \(dropped) unfinished file(s) "
            + "under \(dest.lastPathComponent)")
    }

    static func unfinished(_ dest: URL) -> Int {
        let fm = FileManager.default
        var dropped = 0
        let all = fm.enumerator(at: dest, includingPropertiesForKeys: nil)
        while let url = all?.nextObject() as? URL {
            if url.lastPathComponent.contains(".part") {
                try? fm.removeItem(at: url)
                dropped += 1
            }
        }
        return dropped
    }

    static func piece(_ part: URL, _ at: Int64) -> URL {
        part.deletingLastPathComponent()
            .appendingPathComponent(part.lastPathComponent + ".\(at)")
    }

    static func assemble(_ part: URL) throws -> Int64 {
        let fm = FileManager.default
        var have = committed(part)
        var more = true
        while more {
            let next = piece(part, have)
            if fm.fileExists(atPath: next.path) {
                have = try splice(next, into: part, at: have)
                try commit(part, have)
                try? fm.removeItem(at: next)
                Diag.shared.report(.net, "assembled to \(have)")
            } else {
                more = false
            }
        }
        return have
    }

    static func carry(_ url: URL, _ e: Entry, _ part: URL, _ pump: Pump,
                      _ transport: Transport,
                      _ onBytes: @escaping @Sendable (Int64) -> Void)
        async throws {
        var have = committed(part)
        while have < e.size {
            if BackgroundGate.shared.parked {
                try await drain(url, e, part, onBytes)
            } else {
                Diag.shared.report(.net, "foreground lanes take over")
                await Relay.shared.cancel(part)
                _ = try assemble(part)
                try await lanes(url, e, part, pump, transport, onBytes)
            }
            have = try assemble(part)
        }
    }

    static let handover = 1.5

    static func lanes(_ url: URL, _ e: Entry, _ part: URL, _ pump: Pump,
                      _ transport: Transport,
                      _ onBytes: @escaping @Sendable (Int64) -> Void)
        async throws {
        let left = Left()
        let watch = Task {
            var held = 0.0
            while !Task.isCancelled && held < handover {
                try? await Task.sleep(for: .milliseconds(100))
                held = BackgroundGate.shared.parked ? held + 0.1 : 0
            }
            if !Task.isCancelled {
                left.set()
                Diag.shared.report(.net, "lanes dropped for the background")
                pump.abort()
            }
        }
        defer { watch.cancel() }
        do {
            try await foreground(url, e, part, pump, transport, onBytes)
        } catch {
            let away = left.isSet || BackgroundGate.shared.parked
            if !away || Task.isCancelled { throw error }
        }
    }

    static let pieceMargin = 2 * span

    static func affordable(room: Int64, pending: Int64) -> Int {
        Int(max(0, room - max(0, pending) - pieceMargin) / span)
    }

    static func top(up url: URL, _ e: Entry, _ part: URL, from have: Int64,
                    _ tries: inout [Int64: Int]) async throws {
        let fm = FileManager.default
        let relay = Relay.shared
        let busy = await relay.busy(part)
        let free = room(near: part)
        let fits = affordable(
            room: free.important,
            pending: Int64(busy.count) * span - relay.inflight(part))
        let landed = fm.fileExists(atPath: piece(part, have).path)
        if fits == 0, busy.isEmpty, !landed, size(part) < e.size {
            throw HubError.space(needed: e.size - have, free: free.free,
                                 freeable: free.important)
        }
        var at = have
        var added = 0
        while at < e.size && busy.count + added < window && added < fits {
            let already = busy.contains(at)
                || fm.fileExists(atPath: piece(part, at).path)
            if !already {
                let n = (tries[at] ?? 0) + 1
                tries[at] = n
                if n > 3 {
                    throw HubError.http(0, url.absoluteString)
                }
                relay.enqueue(url, piece(part, at), at,
                              min(at + span, e.size) - 1,
                              rank: busy.count + added)
                added += 1
            }
            at += span
        }
    }

    static func drain(_ url: URL, _ e: Entry, _ part: URL,
                      _ onBytes: @escaping @Sendable (Int64) -> Void,
                      parked: @escaping @Sendable () -> Bool
                          = { BackgroundGate.shared.parked })
        async throws {
        let fm = FileManager.default
        if !fm.fileExists(atPath: part.path) {
            fm.createFile(atPath: part.path, contents: nil)
        }
        let relay = Relay.shared
        var have = try assemble(part)
        var tick = 0
        var tries: [Int64: Int] = [:]
        while have < e.size && parked() {
            try await top(up: url, e, part, from: have, &tries)
            try await Task.sleep(nanoseconds: 1_000_000_000)
            if parked() {
                try await top(up: url, e, part, from: have, &tries)
            }
            have = try assemble(part)
            onBytes(have + relay.inflight(part))
            tick += 1
            if !parked() {
                await relay.cancel(part)
            }
            if tick % 10 == 0 {
                Diag.shared.report(.net, "drain \(have)/\(e.size) "
                    + (await relay.state()))
            }
        }
    }
}
