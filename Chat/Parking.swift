import Foundation
import LLM

public struct ParkBudget: Sendable {
    public let free: Int
    public let ram: Int

    public static let diskShare = 0.25
    public static let ramShare = 0.15

    public init(free: Int, ram: Int) {
        self.free = free
        self.ram = ram
    }

    public static func current(at dir: URL) -> ParkBudget {
        let values = try? dir.resourceValues(
            forKeys: [.volumeAvailableCapacityForImportantUsageKey])
        let free = values?.volumeAvailableCapacityForImportantUsage ?? 0
        return ParkBudget(free: Int(free), ram: Machine.memory)
    }

    public func refusal(for bytes: Int) -> String? {
        var out: String? = nil
        if Double(bytes) > Double(free) * ParkBudget.diskShare {
            out = "over a quarter of the \(free >> 20) MB free on disk"
        } else if Double(bytes) > Double(ram) * ParkBudget.ramShare {
            out = "over 15 percent of the \(ram >> 20) MB of memory"
        }
        return out
    }
}

extension Session {

    nonisolated public static let parked: URL = {
        let fm = FileManager.default
        let support = (try? fm.url(for: .applicationSupportDirectory,
                                   in: .userDomainMask, appropriateFor: nil,
                                   create: true)) ?? fm.temporaryDirectory
        var dir = support.appendingPathComponent("parked", isDirectory: true)
        try? fm.createDirectory(at: dir, withIntermediateDirectories: true)
        var values = URLResourceValues()
        values.isExcludedFromBackup = true
        try? dir.setResourceValues(values)
        Platform.protectUntilFirstUnlock(dir)
        return dir
    }()

    static func liveDir(_ name: String) -> URL {
        Session.parked.appendingPathComponent(
            "live." + Session.parkStamp(name), isDirectory: true)
    }

    nonisolated static let noRevision = "local"

    static func revision8(_ name: String) -> String {
        let set = ModelCatalog.localSet(name, in: Bundle.modelStore())
        return String((set?.lastPathComponent ?? noRevision).prefix(8))
    }

    static func parkStamp(_ name: String) -> String {
        name + "." + Session.revision8(name)
    }

    static func parkURL(_ id: UUID, _ name: String) -> URL {
        Session.parked.appendingPathComponent(
            id.uuidString + "." + Session.parkStamp(name), isDirectory: true)
    }

    nonisolated static func parkedURLs() -> [URL] {
        let found = (try? FileManager.default.contentsOfDirectory(
            at: Session.parked,
            includingPropertiesForKeys: [.isDirectoryKey])) ?? []
        return found.filter { url in
            (try? url.resourceValues(forKeys: [.isDirectoryKey]))?
                .isDirectory == true
            && UUID(uuidString: String(
                url.lastPathComponent.split(separator: ".").first ?? "")) != nil
        }
    }

    nonisolated static func states(of name: String) -> [URL] {
        let all = (try? FileManager.default.contentsOfDirectory(
            at: Session.parked, includingPropertiesForKeys: nil)) ?? []
        let stem = "." + name + "."
        return all.filter { url in
            let last = url.lastPathComponent
            let rest = last.firstIndex(of: ".").map { dot in
                String(last[dot...])
            } ?? ""
            return rest.hasPrefix(stem)
                && !rest.dropFirst(stem.count).contains(".")
        }
    }

    nonisolated static func sameDir(_ a: URL, _ b: URL?) -> Bool {
        a.resolvingSymlinksInPath().path == b?.resolvingSymlinksInPath().path
    }

    nonisolated static func strangers(_ found: [URL],
                                      keeping kept: [URL?]) -> [URL] {
        found.filter { url in
            !kept.contains { other in Session.sameDir(url, other) }
        }
    }

    nonisolated static func parkDrops(_ found: [URL], parking url: URL,
                                      live: URL?, opening: URL?,
                                      resumable: Bool) -> [URL] {
        resumable ? []
            : Session.strangers(found, keeping: [url, live, opening])
    }

    public func hasParked(_ id: UUID) -> Bool {
        FileManager.default.fileExists(
            atPath: Session.parkURL(id, modelName).path)
    }

    public func dropParked(_ id: UUID) {
        for url in Session.parkedURLs()
        where url.lastPathComponent.hasPrefix(id.uuidString + ".") {
            try? FileManager.default.removeItem(at: url)
        }
        refreshStorage()
    }

    public static func eraseParked() {
        try? FileManager.default.removeItem(at: Session.parked)
    }

    public func pruneParked(keeping ids: Set<UUID>) {
        var dropped = 0
        let all = (try? FileManager.default.contentsOfDirectory(
            at: Session.parked, includingPropertiesForKeys: nil)) ?? []
        for url in all where !url.lastPathComponent.hasPrefix("live.") {
            let head = url.lastPathComponent.split(separator: ".").first
            let id = head.flatMap { text in UUID(uuidString: String(text)) }
            let dir = (try? url.resourceValues(forKeys: [.isDirectoryKey]))?
                .isDirectory == true
            if id == nil || !ids.contains(id!) || !dir {
                try? FileManager.default.removeItem(at: url)
                dropped += 1
            }
        }
        if dropped > 0 {
            Diag.shared.report(.load, "[park] dropped \(dropped) state(s) "
                               + "of conversations that are gone")
        }
        let binned = ConversationStore.shared.trashed.map { c in c.id }
        sweepRunners(keeping: ids.union(binned))
    }

    nonisolated static let replayCeiling = 10.0

    nonisolated static func parkRefusal(committed: Int, attached: Bool,
                                        resumable: Bool, soft: Bool,
                                        replaySeconds: Double,
                                        budget: String?) -> String? {
        let why: String?
        if committed == 0 || !attached {
            why = "nothing committed"
        } else if resumable && !soft
                    && replaySeconds < Session.replayCeiling {
            why = String(format: "replays in %.0fs", replaySeconds)
        } else {
            why = budget
        }
        return why
    }

    func park(_ chat: ChatSession, as id: UUID, model name: String,
              opening: UUID? = nil) async {
        let tokens = await chat.committedCount
        let live = await chat.liveDir
        let bytes = await chat.allocatedLive()
        let replay = await chat.replayTokens
        let soft = await chat.hasSoftTurns
        let resumable = Session.resumable
        let url = Session.parkURL(id, name)
        let budget = ParkBudget.current(at: Session.parked)
        let why = Session.parkRefusal(
            committed: tokens, attached: live != nil, resumable: resumable,
            soft: soft, replaySeconds: Double(replay) / measuredPP,
            budget: budget.refusal(for: bytes))
        let label = String(id.uuidString.prefix(8))
        if let why {
            Diag.shared.report(.load, String(
                format: "[park] skipped %@ at %d tokens, %d MB: %@", label,
                tokens, bytes >> 20, why))
            await chat.detach()
            if let live { try? FileManager.default.removeItem(at: live) }
        } else {
            for other in Session.parkDrops(
                Session.parkedURLs(), parking: url, live: live,
                opening: opening.map { o in Session.parkURL(o, name) },
                resumable: resumable) {
                try? FileManager.default.removeItem(at: other)
                Diag.shared.report(.load, "[park] dropped "
                                   + other.lastPathComponent
                                   + ": one conversation parks")
            }
            let t0 = Date()
            do {
                try await chat.park(to: url, stamp: Session.parkStamp(name))
                let saved = await chat.lastSaved
                Diag.shared.report(.load, String(
                    format: "[park] %@ at %d tokens, %d MB in %.2fs", label,
                    tokens, (saved?.bytes ?? 0) >> 20,
                    Date().timeIntervalSince(t0)))
            } catch {
                try? FileManager.default.removeItem(at: url)
                Diag.shared.report("[park] FAILED \(label): \(error)")
            }
        }
        await tell(id, .parked)
    }

    public func parkCurrent(_ id: UUID, opening: UUID? = nil) async {
        await parked(id, opening: opening).value
    }

    @discardableResult
    func parked(_ id: UUID, opening: UUID? = nil) -> Task<Void, Never> {
        leaveMeta()
        return inLane {
            if let session = self.session {
                await session.quiesce()
                await self.payOwed(session)
                await self.park(session, as: id, model: self.modelName,
                                opening: opening)
                self.refreshStorage()
            }
        }
    }

    public enum Resumed: Sendable { case live, torn, unavailable }

    typealias Exchange = (said: String, answer: String)

    nonisolated static func exchanges(_ messages: [Message]) -> [Exchange] {
        messages.indices.filter { i in
            messages[i].fromUser && i + 1 < messages.count
                && !messages[i + 1].fromUser
                && !messages[i + 1].replied.isEmpty
        }.map { i in
            (Session.spokenMark(messages[i].text) ? "" : messages[i].text,
             messages[i + 1].replied)
        }
    }

    nonisolated static func answered(_ messages: [Message]) -> Int {
        exchanges(messages).count
    }

    public func resumeParked(_ id: UUID, _ messages: [Message],
                             _ config: SessionConfig,
                             onEvent: @escaping @MainActor (TraceEvent) -> Void
    ) async -> Resumed {
        leaveMeta()
        let turns = Session.exchanges(messages)
        return await inLane {
            await self.resumed(id, turns, config, onEvent: onEvent)
        }.value
    }

    func rewindow(_ turns: [Exchange], _ chat: ChatSession) async {
        long?.rebuild(turns, shed: await chat.shedCount)
    }

    private func resumed(_ id: UUID, _ turns: [Exchange],
                         _ config: SessionConfig,
                         onEvent: @escaping @MainActor (TraceEvent) -> Void
    ) async -> Resumed {
        let answers = turns.count
        var out = Resumed.unavailable
        let url = Session.parkURL(id, modelName)
        if ggufBackend != nil,
           FileManager.default.fileExists(atPath: url.path) {
            await session?.quiesce()
            await session?.endPriming()
            await payOwed(session)
            Footprint.report(.load, "resume outgoing released")
            forgetRecalled()
            await memories.awaitOpen()
            makeSession(config, as: id, onEvent: onEvent)
            if let session {
                let t0 = Date()
                let live = (try? await session.resume(
                    from: url, stamp: Session.parkStamp(modelName),
                    answers: answers)) == true
                out = live ? .live : .torn
                let label = String(id.uuidString.prefix(8))
                begun = live
                if live {
                    await rewindow(turns, session)
                    await tellBegun(.resumed)
                    Diag.shared.report(.load, String(
                        format: "[park] resumed %@ at %d tokens in %.2fs",
                        label, await session.committedCount,
                        Date().timeIntervalSince(t0)))
                } else {
                    Diag.shared.report("[park] resume FAILED \(label), "
                                       + "priming a fresh session instead")
                    primeSession(resetFirst: true)
                }
            }
        }
        return out
    }
}
