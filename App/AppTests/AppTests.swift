import Chat
import LLM
import XCTest
@testable import ChatOKF

final class ModelNamingTests: XCTestCase {

    private let both = ["gemma-4-12B", "gemma-4-12B-MTP"]
    private let one = ["gemma-4-12B-MTP", "Ternary-Bonsai-1.7B"]

    func testMtpIsHiddenWhenNothingSharesTheFamily() {
        XCTAssertEqual(Models.display("gemma-4-12B-MTP", among: one),
                       "Gemma 12B")
    }

    func testMtpAppearsWhenBothBuildsAreVisible() {
        XCTAssertEqual(Models.display("gemma-4-12B", among: both),
                       "Gemma 12B")
        XCTAssertEqual(Models.display("gemma-4-12B-MTP", among: both),
                       "Gemma 12B MTP")
    }

    func testQuantSuffixOnlyWhenRungsCollide() {
        let rungs = ["Qwen3.8-27B-IQ1_S", "Qwen3.8-27B-IQ4_XS"]
        XCTAssertEqual(Models.display("Qwen3.8-27B-IQ1_S", among: rungs),
                       "Qwen3.8 27B 1-bit")
        XCTAssertEqual(Models.display("Qwen3.8-27B-IQ1_S",
                                      among: ["Qwen3.8-27B-IQ1_S"]),
                       "Qwen3.8 27B")
    }

    func testProseNameNeverCarriesATag() {
        XCTAssertEqual(Models.display("gemma-4-E2B-MTP"), "Gemma E2B")
        XCTAssertEqual(Models.display("gemma-4-E4B-MTP"), "Gemma E4B")
    }

    func testTheSpeechFloorFallbackIsTheKnobDefault() {
        let knob = Flags.registry.first { k in k.name == "speech-floor" }
        XCTAssertEqual(knob?.defaultValue,
                       String(VoicePlayer.speechFloorDefault))
    }

    func testOnlyTheHybridsOf4BAndUpShiftAFullContext() {
        for name in ["Qwen3.5-4B", "Qwen3.5-9B", "Ternary-Bonsai-2-4B",
                     "Ternary-Bonsai-2-9B", "Ternary-Bonsai-2-27B",
                     "Ternary-Bonsai-2.5-27B"] {
            XCTAssertEqual(Models.shift(name), .soft, name)
        }
        for name in ["Qwen3.5-2B", "Ternary-Bonsai-2-2B", "gemma-4-E2B",
                     "gemma-4-E4B", "gemma-4-12B", "Qwen3.8-27B-IQ1_S",
                     "Ternary-Bonsai-1.7B", "Ternary-Bonsai-27B"] {
            XCTAssertEqual(Models.shift(name), .off, name)
        }
    }

    func testInklingIsShownByItsShortName() {
        XCTAssertEqual(Models.display(Models.inkling), "Inkling")
        XCTAssertEqual(Models.shift(Models.inkling), .off)
        XCTAssertEqual(Models.shown.contains(Models.inkling), true)
        XCTAssertNotNil(ModelCatalog.source(Models.inkling))
    }

    func testEachCardKeepsTheNameTheTextAndTheFlagsOfItsModel() {
        let named = [
            "Qwen3.5-2B": "Qwen3.5 2B", "Qwen3.5-9B": "Qwen3.5 9B",
            "Qwen3.8-27B-Q4_K_S": "Qwen3.8 27B 4-bit K",
            "Qwen3.8-27B-IQ4_XS": "Qwen3.8 27B 4-bit IQ",
            "Ternary-Bonsai-27B": "Bonsai 27B",
            "Ternary-Bonsai-1.7B": "Bonsai 1.7B",
            "Ternary-Bonsai-2-2B": "Bonsai2 2B",
            "Ternary-Bonsai-2-27B": "Bonsai2 27B",
            "Ternary-Bonsai-2.5-27B": "Bonsai2.5 27B",
            "gemma-4-E2B": "Gemma E2B", "gemma-4-12B": "Gemma 12B",
            "gemma-4-12B-MTP": "Gemma 12B MTP",
            "Inkling-2-Mini": "Inkling", "no-such-model": "no-such-model",
            "Qwen4-35B-A3B": "Qwen4 35B",
            "other-MTP": "other-MTP MTP",
        ]
        for (name, text) in named {
            XCTAssertEqual(Models.qualified(name), text, name)
        }
        for name in ModelCatalog.sources.keys {
            XCTAssertNotEqual(Models.display(name), name, name)
            XCTAssertEqual(Models.judges(name),
                           !["Ternary-Bonsai-1.7B", "Qwen3.5-2B",
                             "Ternary-Bonsai-2-2B"].contains(name), name)
            XCTAssertEqual(Models.isSimple(name),
                           name == "Ternary-Bonsai-1.7B", name)
            XCTAssertEqual(Models.isBrief(name),
                           name == "Ternary-Bonsai-2-2B", name)
            XCTAssertEqual(Models.alwaysThinks(name), name == Models.inkling,
                           name)
            XCTAssertEqual(Models.blurb(name).hasPrefix("An earlier model"),
                           !Models.shown.contains(name), name)
        }
        XCTAssertEqual(Models.blurb("gemma-4-E4B"),
                       "Understands pictures, sound and video.")
        XCTAssertEqual(Models.blurb("no-such-model"),
                       "An earlier model, kept on this device.")
        XCTAssertTrue(Models.judges("no-such-model"))
    }

    func testEachMemorySizeIsOfferedTheModelsOfItsTier() {
        let b2 = "Ternary-Bonsai-2-2B", b4 = "Ternary-Bonsai-2-4B"
        let b9 = "Ternary-Bonsai-2-9B", b27 = "Ternary-Bonsai-2.5-27B"
        let e2 = "gemma-4-E2B", e4 = "gemma-4-E4B", g12 = "gemma-4-12B"
        let q4 = "Qwen4-35B-A3B"
        let phone: [Int: Set<String>] = [
            3: [b2], 4: [e2, b2], 5: [e2], 6: [e2], 7: [e4, b4, b9],
            8: [e4, b4, b9], 12: [e4, b4, b9],
        ]
        for (gb, want) in phone {
            XCTAssertEqual(Models.band(gb: gb, phone: true), want,
                           "an iPhone of \(gb) GB")
        }
        let mac: [Int: Set<String>] = [
            4: [b2], 7: [b2], 8: [b2, b4, b9, e4],
            9: [b2, b4, b9, e4, b27], 15: [b2, b4, b9, e4, b27],
            16: [b2, b4, b9, e4, b27, g12],
            23: [b2, b4, b9, e4, b27, g12],
            24: [b2, b4, b9, e4, b27, g12, Models.inkling],
            47: [b2, b4, b9, e4, b27, g12, Models.inkling],
            48: [b2, b4, b9, e4, b27, g12, Models.inkling, q4],
        ]
        for (gb, want) in mac {
            XCTAssertEqual(Models.band(gb: gb, phone: false), want,
                           "a Mac of \(gb) GB")
        }
        XCTAssertEqual(Set(Models.known(phone: true)), [
            e2, e4, "Qwen3.5-2B", "Qwen3.5-4B", "Ternary-Bonsai-1.7B", b2,
            b4, b9])
        XCTAssertEqual(Set(Models.known(phone: false)), [
            "Qwen3.5-4B", "Qwen3.5-9B", "Qwen3.8-27B-IQ1_S",
            "Qwen3.8-27B-IQ2_XXS", "Qwen3.8-27B-IQ3_XXS",
            "Qwen3.8-27B-IQ4_XS", "Qwen3.8-27B-Q4_K_S",
            "Ternary-Bonsai-27B", "Ternary-Bonsai-1.7B", b2, b4, b9,
            "Ternary-Bonsai-2-27B", b27, Models.inkling, q4, e2, e4, g12])
        XCTAssertEqual(Models.shown, [b27, b9, b4, b2, Models.inkling, q4,
                                      g12, e4, e2])
        XCTAssertEqual(Array(Models.known(phone: false).prefix(7)),
                       [b27, b9, b4, b2, Models.inkling, q4, g12],
                       "the shown models come first, the largest first")
    }

    func testARetiredModelIsKeptOnDiskAndNeverOfferedAgain() {
        let retired = ["Qwen3.5-2B", "Qwen3.5-4B", "Qwen3.5-9B",
                       "Qwen3.8-27B-IQ1_S", "Ternary-Bonsai-2-27B",
                       "Ternary-Bonsai-1.7B"]
        let every = Set(Models.every)
        let held = Models.downloaded
        for name in retired where every.contains(name) {
            XCTAssertNotNil(ModelCatalog.source(name), name)
            XCTAssertEqual(Models.all.contains(name), held.contains(name),
                           name)
        }
        XCTAssertTrue(retired.contains { name in every.contains(name) })
    }

}

final class Calls: @unchecked Sendable {
    private let lock = NSLock()
    private var n = 0
    var count: Int { lock.withLock { n } }
    func bump() { lock.withLock { n += 1 } }
}

@MainActor final class WarmedTests: XCTestCase {

    func testAWarmThatMadeNothingIsTriedAgain() async {
        let warmed = Warmed<Int>()
        let calls = Calls()
        let first = await warmed.take {
            calls.bump()
            return nil
        }.value
        XCTAssertNil(first)
        var second: Int? = nil
        let deadline = Date().addingTimeInterval(2)
        while second == nil && Date() < deadline {
            second = await warmed.take {
                calls.bump()
                return 7
            }.value
            await Task.yield()
        }
        XCTAssertEqual(second, 7, "a failed load stayed cached")
        let kept = await warmed.take { 9 }.value
        XCTAssertEqual(kept, 7, "a good load was not kept")
    }

}

@MainActor final class MicOpeningTests: XCTestCase {

    private func begin(_ opening: MicOpening, _ opens: Calls, _ gate: Calls,
                       _ closes: Calls, _ opened: Calls) async {
        opening.begin(allowed: { true }, open: {
            opens.bump()
            while gate.count == 0 { await Task.yield() }
            return nil
        }, close: { closes.bump() }, then: { outcome in
            if outcome == .opened { opened.bump() }
        })
        let deadline = Date().addingTimeInterval(2)
        while opens.count == 0 && Date() < deadline { await Task.yield() }
    }

    private func settle(_ opening: MicOpening) async {
        let deadline = Date().addingTimeInterval(2)
        while opening.pending && Date() < deadline { await Task.yield() }
    }

    func testASecondTapDuringTheOpenOpensOnce() async {
        let opening = MicOpening()
        let (opens, gate, closes, opened) = (Calls(), Calls(), Calls(),
                                             Calls())
        await begin(opening, opens, gate, closes, opened)
        XCTAssertTrue(opening.pending, "the guard fell before the open ended")
        await begin(opening, opens, gate, closes, opened)
        gate.bump()
        await settle(opening)
        XCTAssertEqual(opens.count, 1, "a second tap opened a second duplex")
        XCTAssertEqual(opened.count, 1)
        XCTAssertEqual(closes.count, 0)
    }

    func testAWishWithdrawnDuringTheOpenClosesWhatOpened() async {
        let opening = MicOpening()
        let (opens, gate, closes, opened) = (Calls(), Calls(), Calls(),
                                             Calls())
        await begin(opening, opens, gate, closes, opened)
        opening.withdraw()
        XCTAssertTrue(opening.pending, "a tap can open beside this open")
        await begin(opening, opens, gate, closes, opened)
        gate.bump()
        await settle(opening)
        XCTAssertEqual(opens.count, 1)
        XCTAssertEqual(closes.count, 1, "the withdrawn open stayed open")
        XCTAssertEqual(opened.count, 0, "a withdrawn wish opened the mic")
    }

    func testAWishWithdrawnBeforeThePermissionNeverOpens() async {
        let opening = MicOpening()
        let (asked, gate, opens) = (Calls(), Calls(), Calls())
        opening.begin(allowed: {
            asked.bump()
            while gate.count == 0 { await Task.yield() }
            return true
        }, open: {
            opens.bump()
            return nil
        }, close: { }, then: { _ in })
        let deadline = Date().addingTimeInterval(2)
        while asked.count == 0 && Date() < deadline { await Task.yield() }
        opening.withdraw()
        gate.bump()
        await settle(opening)
        XCTAssertEqual(opens.count, 0, "a withdrawn wish opened the mic")
        XCTAssertFalse(opening.pending)
    }

}

final class AttachmentRefsTests: XCTestCase {

    func testInsertThenStripLeavesThePlainText() {
        let r = AttachmentRefs.insert("a.png", into: "look", at: 4)
        XCTAssertTrue(r.text.contains("a.png"))
        XCTAssertEqual(AttachmentRefs.names(in: r.text), ["a.png"])
        XCTAssertEqual(
            AttachmentRefs.stripped(r.text)
                .trimmingCharacters(in: .whitespaces),
            "look @a.png")
    }

    func testScrubRemovesTheWholeToken() {
        let r = AttachmentRefs.insert("a.png", into: "", at: 0)
        XCTAssertEqual(
            AttachmentRefs.scrub("a.png", from: r.text)
                .trimmingCharacters(in: .whitespaces), "")
    }

    func testSubstituteReplacesByName() {
        let r = AttachmentRefs.insert("doc.md", into: "read", at: 4)
        let out = AttachmentRefs.substitute(r.text) { name in
            "<\(name)>"
        }
        XCTAssertTrue(out.contains("<doc.md>"))
    }

}

@MainActor final class ZoomTests: XCTestCase {

    func testZoomClampsToTheDeclaredLimit() {
        XCTAssertEqual(ChatModel.clampZoom(9), ChatModel.zoomLimit)
        XCTAssertEqual(ChatModel.clampZoom(-9), -ChatModel.zoomLimit)
    }

    func testNotchRoundTripsThroughScale() {
        for notch in -ChatModel.zoomLimit ... ChatModel.zoomLimit {
            let scale = ChatModel.zoomScale(notch)
            XCTAssertEqual(ChatModel.zoomNotch(nearest: scale), notch)
        }
    }

}

@MainActor final class DownloadBarTests: XCTestCase {

    func testThePlanIsTheModelBytesOnly() throws {
        let bytes = try XCTUnwrap(ModelCatalog.source(Models.start)?.bytes)
        XCTAssertEqual(ChatModel.plannedBytes(Models.start), bytes)
        XCTAssertEqual(ChatModel.plannedBytes("no-such-model"), 0)
    }

    func testTheBarFillsWhenTheModelLands() throws {
        let bytes = try XCTUnwrap(ModelCatalog.source(Models.start)?.bytes)
        let first = ChatModel.barProgress(done: 0, total: 0, planned: bytes)
        XCTAssertEqual(first.total, bytes)
        let last = ChatModel.barProgress(done: bytes, total: bytes,
                                         planned: bytes)
        XCTAssertEqual(last.done, last.total)
    }

    func testTheMissingPacksComeBeforeTheModel() {
        let steps = ChatModel.downloadSteps(
            "m", packs: [.encoder, .voice, .hearing])
        XCTAssertEqual(steps, [.pack(.encoder), .pack(.voice),
                               .pack(.hearing), .model("m")])
        XCTAssertEqual(ChatModel.downloadSteps("m", packs: []), [.model("m")])
    }

}

@MainActor final class StoredMessageTests: XCTestCase {

    private func msg(posters: [Data]?) -> ConversationStore.Msg {
        ConversationStore.Msg(
            fromUser: true, text: "watch this", reasoning: "",
            rounds: [], images: [], loopStopped: false, clips: nil,
            docs: nil, posters: posters)
    }

    func testAPosterSurvivesTheRoundTrip() throws {
        let frame = Data([0xFF, 0xD8, 0xFF])
        let data = try JSONEncoder().encode(msg(posters: [frame]))
        let back = try JSONDecoder().decode(ConversationStore.Msg.self,
                                            from: data)
        XCTAssertEqual(back.posters, [frame])
    }

    func testARecordWrittenBeforePostersStillDecodes() throws {
        let json = "{\"fromUser\":true,\"text\":\"watch this\","
            + "\"reasoning\":\"\",\"rounds\":[],\"images\":[],"
            + "\"loopStopped\":false}"
        let back = try JSONDecoder().decode(ConversationStore.Msg.self,
                                            from: Data(json.utf8))
        XCTAssertNil(back.posters)
        XCTAssertEqual(back.text, "watch this")
    }

}

@MainActor final class ConversationSearchTests: XCTestCase {

    func testShortQueryIsNotActive() {
        XCTAssertFalse(ConversationSearch.active("a"))
        XCTAssertTrue(ConversationSearch.active("ab"))
    }

    func testRankingRequiresEveryWordToLand() {
        let id = UUID()
        let convo = ConversationStore.Convo(
            id: id, title: "Harvest report", created: Date(),
            updated: Date(), messages: [])
        let index = [id: ["harvest": 5, "report": 5]]
        XCTAssertEqual(
            ConversationSearch.rank([convo], index, "harvest").count, 1)
        XCTAssertEqual(
            ConversationSearch.rank([convo], index, "harvest wombat").count,
            0)
    }

}

@MainActor final class SavedStatsTests: XCTestCase {

    private func event(_ kind: TraceEvent.Kind, tokens: Int, ctx: Int,
                       seconds: Double, summary: String = "") -> TraceEvent {
        let t0 = Date(timeIntervalSince1970: 1000)
        return TraceEvent(kind: kind, t0: t0,
                          t1: t0.addingTimeInterval(seconds), ctx: ctx,
                          tokens: tokens, summary: summary, text: "")
    }

    func testSavedStatsAverageOverTheWholeTranscript() {
        let events = [
            event(.user, tokens: 0, ctx: 10, seconds: 0),
            event(.prefill, tokens: 200, ctx: 210, seconds: 2),
            event(.decode, tokens: 100, ctx: 310, seconds: 5,
                  summary: "eos (think 40, content 60, tg 20.0 t/s)"),
            event(.answer, tokens: 60, ctx: -1, seconds: 0),
            event(.user, tokens: 0, ctx: 310, seconds: 0),
            event(.prefill, tokens: 100, ctx: 410, seconds: 1),
            event(.decode, tokens: 50, ctx: 460, seconds: 5,
                  summary: "loop-breaker"),
        ]
        let stats = ChatModel.savedStats(events)
        XCTAssertEqual(stats, ChatModel.SavedStats(
            ctx: 460, think: 40, content: 110, pp: 100, tg: 15, turns: 2))
        XCTAssertTrue(ChatModel.savedLabel(events).hasSuffix("2 turns"))
    }

    func testATranscriptWithoutATraceHasNoLabel() {
        XCTAssertNil(ChatModel.savedStats([]))
        XCTAssertEqual(ChatModel.savedLabel(
            [event(.user, tokens: 0, ctx: 0, seconds: 0)]), "")
    }

    func testASingleTurnDoesNotSayOneTurn() {
        let label = ChatModel.savedLabel([
            event(.user, tokens: 0, ctx: 10, seconds: 0),
            event(.prefill, tokens: 100, ctx: 110, seconds: 1),
            event(.decode, tokens: 50, ctx: 160, seconds: 5,
                  summary: "eos (think 0, content 50, tg 10.0 t/s)"),
        ])
        XCTAssertFalse(label.contains("turn"))
        XCTAssertTrue(label.hasPrefix("\u{21C4} 160"))
    }

}

private final class ParkBackend: Loom, Tokenizing, @unchecked Sendable {
    let eosId: Int32 = -1
    var eosIds: Set<Int32> { [eosId] }
    var bosToken: String { "" }
    var vocabCount: Int { 256 }
    var sampler: Sampler?
    private let lock = NSLock()
    private var marks = ByteMarks()
    private var holding = false
    private var waiting = false
    private let gate = DispatchSemaphore(value: 0)
    private let parks: Bool

    init(parks: Bool = true) { self.parks = parks }

    var held: Bool { lock.withLock { waiting } }

    func holdNextResume() { lock.withLock { holding = true } }

    func release() {
        let was = lock.withLock { () -> Bool in
            let out = waiting
            waiting = false
            return out
        }
        if was { gate.signal() }
    }

    func encode(_ text: String, addSpecial: Bool) -> [Int32] {
        text.utf8.map { byte in Int32(byte) }
    }

    func decodeBytes(_ ids: [Int32]) -> [UInt8] {
        ids.flatMap { id in id >= 0 && id < 256 ? [UInt8(id)] : [] }
    }

    func decode(_ ids: [Int32]) -> String {
        String(decoding: decodeBytes(ids), as: UTF8.self)
    }

    var pos: Int { lock.withLock { marks.at } }

    var position: Int { get async { pos } }

    func reset() { lock.withLock { marks.at = 0 } }

    func extend(_ ids: [Int32]) -> Int32 {
        lock.withLock { marks.at += ids.count }
        return 111
    }

    func decode(_ token: Int32) -> Int32 {
        lock.withLock { marks.at += 1 }
        return token == 111 ? 107 : eosId
    }

    func bookmark() -> ByteMarks.Bookmark {
        lock.withLock { marks.bookmark() }
    }

    func retain(from position: Int) {
        lock.withLock { marks.retain() }
    }

    func restore(_ b: ByteMarks.Bookmark) {
        lock.withLock { marks.restore(b) }
    }

    private var slots = Slots<ByteMarks.Bookmark>()

    func mark() -> Int {
        let b = bookmark()
        return lock.withLock { slots.put(b) }
    }

    func back(_ slot: Int) {
        if let b = lock.withLock({ slots.get(slot) }) { restore(b) }
    }

    private func wait() {
        let waits = lock.withLock { () -> Bool in
            let out = holding
            holding = false
            waiting = out
            return out
        }
        if waits { gate.wait() }
    }

    func attach(_ dir: URL) throws {
        if parks {
            wait()
            try FileManager.default.createDirectory(
                at: dir, withIntermediateDirectories: true)
        } else {
            throw EngineError.missingModel("talk")
        }
    }

    func export(_ dir: URL) throws {
        try FileManager.default.createDirectory(
            at: dir, withIntermediateDirectories: true)
    }

    func detach() {}
}

@MainActor final class ChatModelOrderTests: XCTestCase {

    private let template = systemFirstTemplate()

    private func talking(
        _ backend: some Loom & Tokenizing = ParkBackend(parks: false))
        -> ChatModel {
        let model = ChatModel()
        model.session.modelName = "ui-order-test"
        model.session.installBackend(
            Lane(engine: backend, tokenizer: backend), template: template,
            vocabSize: 256, presets: .greedy)
        model.session.makeSession(model.sessionConfig()) { _ in }
        model.session.primeSession()
        return model
    }

    private func settle(_ model: ChatModel) async {
        let deadline = Date().addingTimeInterval(10)
        while (model.busy || model.pendingSend != nil) && Date() < deadline {
            try? await Task.sleep(for: .milliseconds(5))
        }
        await model.session.awaitPrimed()
        await model.session.awaitMeta()
        XCTAssertFalse(model.busy, "the model is stuck busy")
    }

    private func say(_ model: ChatModel, _ text: String) {
        model.input = text
        model.caret = text.utf16.count
        model.send()
    }

    func testAStopBeforeTheTurnStartsCancelsTheTurn() async {
        let model = talking()
        await settle(model)
        say(model, "hi")
        XCTAssertTrue(model.showsStop)
        model.stop()
        await settle(model)
        XCTAssertTrue(model.messages.isEmpty,
                      "the stopped ask ran as a turn: \(model.messages.count)")
    }

    func testAStopOutsideATurnDoesNotOutliveIt() async {
        let model = talking()
        await settle(model)
        model.newChat()
        model.stop()
        await settle(model)
        say(model, "hi")
        XCTAssertTrue(model.showsStop, "the next turn shows no Stop")
        XCTAssertFalse(model.canSend, "Send is live beside a turn")
        await settle(model)
        XCTAssertEqual(model.messages.count, 2)
    }

    func testAMessageSentWhileANoteIsWrittenCutsTheNote() async throws {
        let backend = LaneBackend()
        backend.answer()
        let model = talking(backend)
        await settle(model)
        say(model, "hi")
        await settle(model)
        let session = model.session
        await session.memories.awaitOpen()
        try XCTSkipUnless(session.memories.isOpen, "no encoder pack")
        let before = model.messages.count
        var noted = false
        backend.holdNextExtend()
        session.runMetaTurns(titled: false, wantsFollowup: false,
                             conversation: LaneBackend.note,
                             onTitle: { _ in }, onFollowup: { _ in },
                             onNoted: { noted = true })
        let reached = await backend.reached()
        XCTAssertTrue(reached, "no note was asked")
        say(model, "")
        XCTAssertTrue(session.metaTaskRunning, "no text cuts no note")
        say(model, "again")
        XCTAssertNil(model.pendingSend, "the message waits for the note")
        XCTAssertTrue(model.input.isEmpty)
        backend.release()
        await settle(model)
        XCTAssertEqual(model.messages.count, before + 2)
        XCTAssertFalse(noted)
        XCTAssertEqual(backend.crossed, 0)
    }

    func testOnlyTheFirstTypedTurnCarriesTheDate() async {
        let model = talking()
        await settle(model)
        say(model, "hi")
        await settle(model)
        say(model, "again")
        await settle(model)
        let asked = model.messages.filter { m in m.fromUser }
            .map { m in m.prompt }
        XCTAssertEqual(asked.count, 2)
        XCTAssertTrue(asked.first?.hasPrefix("It is ") == true,
                      "the first typed turn has no date: \(asked)")
        XCTAssertFalse(asked.last?.contains("It is ") == true,
                       "a later turn has the date: \(asked)")
    }

    func testAReadOnlyConversationTakesNoTurn() async {
        let model = talking()
        await settle(model)
        model.messages = [Message(fromUser: true, text: "kept"),
                          Message(fromUser: false, text: "answer")]
        model.readOnly = true
        say(model, "hi")
        await settle(model)
        XCTAssertEqual(model.messages.count, 2,
                       "a turn ran in a read-only conversation")
    }

    func testANewChatTakesNothingFromTheTurnItCut() async {
        var faults: [String] = []
        for run in 0 ..< 4 {
            let model = talking()
            await settle(model)
            UserDefaults.standard.removeObject(forKey: "tg.ui-order-test")
            say(model, "hi")
            let deadline = Date().addingTimeInterval(5)
            while Session.storedTG("ui-order-test") == 0
                    && Date() < deadline {
                await Task.yield()
            }
            model.newChat()
            let settled = model.settledTurns
            await settle(model)
            if !model.messages.isEmpty || !model.statsLabel.isEmpty
                || model.settledTurns != settled {
                faults.append("run \(run): \(model.messages.count) "
                    + "message(s), stats \(model.statsLabel.debugDescription)"
                    + ", \(model.settledTurns - settled) turn(s) settled")
            }
        }
        XCTAssertEqual(faults, [])
    }

    func testAnOpenGivesWayToANewChatTappedDuringItsRead() async {
        let model = talking()
        await settle(model)
        let id = UUID()
        let said = String(repeating: "an exchange long enough to keep ",
                          count: 8)
        let store = ConversationStore.shared
        await store.commit(
            id: id, title: "ui-order-test", fallbackTitle: "ui-order-test",
            messages: [Message(fromUser: true, text: said),
                       Message(fromUser: false, text: said)],
            trace: [], extracted: nil).value
        var landed: [Int] = []
        for gap in 0 ..< 16 {
            model.openConversation(id)
            for _ in 0 ..< gap { await Task.yield() }
            model.newChat()
            let deadline = Date().addingTimeInterval(0.3)
            while model.currentConversationId != id && Date() < deadline {
                try? await Task.sleep(for: .milliseconds(10))
            }
            await settle(model)
            if model.currentConversationId == id { landed.append(gap) }
            model.newChat()
            await settle(model)
        }
        await store.trash(id)
        await store.deleteForever(id)
        XCTAssertEqual(landed, [], "the open landed over the new chat")
    }

    func testATurnAndAModelSwitchKeepTheHoldOfADownload() async {
        let model = talking()
        await settle(model)
        let landed = Calls()
        model.downloads.begin("ui-order-test", total: 1, fetch: { _ in
            while landed.count == 0 {
                try? await Task.sleep(for: .milliseconds(5))
            }
            return nil
        }, discard: { }, onEnd: { name, failure, cancelled in
            model.fetched(name, failure, cancelled)
        })
        say(model, "hi")
        await settle(model)
        try? await Task.sleep(for: .milliseconds(100))
        XCTAssertTrue(KeepAwake.held,
                      "the end of a turn released the hold of a download")
        model.downloading = false
        XCTAssertTrue(KeepAwake.held,
                      "a model switch released the hold of a download")
        landed.bump()
        let deadline = Date().addingTimeInterval(5)
        while model.downloads.active && Date() < deadline {
            try? await Task.sleep(for: .milliseconds(5))
        }
        XCTAssertFalse(KeepAwake.held, "the hold outlived its reasons")
    }

    func testTheResumeAlertStartsNoSecondFetchOfADownload() async {
        let model = ChatModel()
        let name = Models.fallback
        let landed = Calls()
        model.downloads.begin(name, total: 1, fetch: { _ in
            while landed.count == 0 {
                try? await Task.sleep(for: .milliseconds(5))
            }
            return nil
        }, discard: { }, onEnd: { _, _, _ in })
        model.resumeAsk = name
        model.downloadForResume()
        XCTAssertNil(model.resumeAsk)
        XCTAssertNil(model.downloadName,
                     "the alert offered a fetch of a model on its way")
        model.downloadName = name
        model.confirmDownload()
        XCTAssertFalse(model.downloading,
                       "a second fetch began on the same part file")
        model.abortFirst()
        landed.bump()
        let deadline = Date().addingTimeInterval(5)
        while model.downloads.active && Date() < deadline {
            try? await Task.sleep(for: .milliseconds(5))
        }
        XCTAssertFalse(model.downloads.active)
    }

    private static let said = String(
        repeating: "an exchange long enough to keep ", count: 8)

    private static func parkDir(_ id: UUID) -> URL {
        Session.parked.appendingPathComponent(
            id.uuidString + ".ui-order-test.local", isDirectory: true)
    }

    private func forget(_ id: UUID, _ model: ChatModel) async {
        model.session.dropParked(id)
        try? FileManager.default.removeItem(at: Session.parked
            .appendingPathComponent("live.ui-order-test.local"))
        await ConversationStore.shared.trash(id)
        await ConversationStore.shared.deleteForever(id)
    }

    private func open(_ id: UUID, in model: ChatModel) async {
        model.openConversation(id)
        let deadline = Date().addingTimeInterval(5)
        while model.currentConversationId != id && Date() < deadline {
            try? await Task.sleep(for: .milliseconds(10))
        }
        await settle(model)
    }

    func testAParkThatDoesNotResumeFallsBackToTheReplay() async throws {
        let model = talking()
        await settle(model)
        let id = UUID()
        await ConversationStore.shared.commit(
            id: id, title: "ui-order-test", fallbackTitle: "ui-order-test",
            messages: [Message(fromUser: true, text: ChatModelOrderTests.said),
                       Message(fromUser: false, text: "kept")],
            trace: [], extracted: nil).value
        try FileManager.default.createDirectory(
            at: ChatModelOrderTests.parkDir(id),
            withIntermediateDirectories: true)
        XCTAssertTrue(model.session.hasParked(id))
        await open(id, in: model)
        XCTAssertEqual(model.currentConversationId, id)
        XCTAssertFalse(model.readOnly, "a park that failed left the "
            + "conversation read only with no word: \(model.savedLabel)")
        await forget(id, model)
    }

    private func afterAPark(
        _ body: (ParkBackend, ChatModel, UUID, Any?) async throws -> Void)
        async throws {
        let defaults = UserDefaults.standard
        let resumable = defaults.object(forKey: "flag.resumable")
        let pp = defaults.object(forKey: "pp.ui-order-test")
        defer {
            defaults.set(resumable, forKey: "flag.resumable")
            defaults.set(pp, forKey: "pp.ui-order-test")
        }
        Flags.store("resumable", true)
        let backend = ParkBackend()
        let model = talking(backend)
        await settle(model)
        say(model, ChatModelOrderTests.said)
        await settle(model)
        let id = try XCTUnwrap(model.currentConversationId)
        defaults.set(0.001, forKey: "pp.ui-order-test")
        model.newChat()
        await settle(model)
        XCTAssertTrue(model.session.hasParked(id), "the chat did not park")
        try await body(backend, model, id, pp)
        await forget(id, model)
    }

    func testAResumeTheUserLeftWritesNothingOnTheNewChat() async throws {
        try await afterAPark { backend, model, id, _ in
            backend.holdNextResume()
            model.openConversation(id)
            let deadline = Date().addingTimeInterval(5)
            while !backend.held && Date() < deadline {
                try? await Task.sleep(for: .milliseconds(5))
            }
            XCTAssertTrue(backend.held, "the resume never started")
            model.newChat()
            backend.release()
            await settle(model)
            XCTAssertNil(model.currentConversationId)
            XCTAssertNil(model.generatedTitle,
                         "the left chat's title landed on the new chat")
            XCTAssertEqual(model.statsLabel, "")
        }
    }

    func testAResumeOnAnEngineThatLostTheChatFallsBackToTheReplay()
        async throws {
        try await afterAPark { backend, model, id, pp in
            UserDefaults.standard.set(pp, forKey: "pp.ui-order-test")
            let fresh = await backend.position
            await open(id, in: model)
            XCTAssertEqual(model.currentConversationId, id)
            XCTAssertFalse(model.readOnly)
            let held = await backend.position
            XCTAssertGreaterThanOrEqual(
                held, fresh + ChatModelOrderTests.said.utf8.count,
                "the chat reads as resumed and the engine holds a fresh chat")
        }
    }

}

final class BargeInFoldTests: XCTestCase {

    func testAQuestionWithNoAnswerYetIsKeptForTheNextTurn() {
        let asked = Message(fromUser: true, text: "What is dark energy?")
        let silent = Message(fromUser: false, text: "")
        XCTAssertEqual(ChatModel.unanswered([asked, silent]),
                       "What is dark energy?")
        let spoken = Message(fromUser: true, text: "Spoken, 1.9s",
                             placeholder: true)
        XCTAssertEqual(ChatModel.unanswered([spoken, silent]), "")
        let answered = Message(fromUser: false, text: "Dark energy is")
        XCTAssertEqual(ChatModel.unanswered([asked, answered]), "")
        XCTAssertEqual(ChatModel.unanswered([silent]), "")
    }
}

final class RethoughtTests: XCTestCase {

    func testTextBeforeASecondCloseLeavesTheAnswer() {
        XCTAssertEqual(ChatModel.without(
            "Wait, check the sum.", in: "Wait, check the sum.\n\n"), "")
        XCTAssertEqual(ChatModel.without(
            "Wait.", in: "First part.\n\nWait.\n\nThe sum is 12."),
            "First part.\n\nThe sum is 12.")
        XCTAssertEqual(ChatModel.without("x", in: "a x b x c"), "a x b c")
        XCTAssertNil(ChatModel.without("not there", in: "The sum is 12."))
        XCTAssertNil(ChatModel.without("", in: "The sum is 12."))
    }
}
