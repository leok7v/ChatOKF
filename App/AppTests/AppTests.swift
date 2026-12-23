import AVFoundation
@testable import Chat
import LLM
import TTS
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

    func testInklingIsShownByItsShortName() {
        let ink = ModelTraits.inkling
        XCTAssertEqual(Models.display(ink), "Inkling")
        XCTAssertEqual(Models.shown.contains(ink), true)
        XCTAssertNotNil(ModelCatalog.source(ink))
    }

    func testEachCardNamesAModelOfTheListAndEachModelHasACard() {
        let listed = Set(ModelTraits.names)
        let carded = Set(Models.rows.map { card in card.name })
        XCTAssertEqual(carded.subtracting(listed), [],
                       "a card names a model that LLM does not list")
        let offered = listed.filter { name in
            ModelCatalog.source(name) != nil
        }
        XCTAssertEqual(offered.subtracting(carded), [],
                       "a model that the app can fetch has no card")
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
            "Muse-Glimmer-1.5-30B": "Glimmer",
            "other-MTP": "other-MTP",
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
            XCTAssertEqual(Models.alwaysThinks(name),
                           [ModelTraits.inkling, ModelTraits.glimmer]
                               .contains(name), name)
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
        let g26 = "gemma-4-26B-A4B", g31 = "gemma-4-31B"
        let ink = ModelTraits.inkling, glim = ModelTraits.glimmer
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
            24: [b2, b4, b9, e4, b27, g12, ink, g26],
            31: [b2, b4, b9, e4, b27, g12, ink, g26],
            32: [b2, b4, b9, e4, b27, g12, ink, g26, g31, glim],
            47: [b2, b4, b9, e4, b27, g12, ink, g26, g31, glim],
            48: [b2, b4, b9, e4, b27, g12, ink, g26, g31, glim, q4],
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
            "Ternary-Bonsai-2-27B", b27, ink, q4, e2, e4, g12,
            g26, g31, glim])
        XCTAssertEqual(Models.shown, [b27, b9, b4, b2, ink, q4,
                                      glim, g31, g26, g12, e4, e2])
        XCTAssertEqual(Array(Models.known(phone: false).prefix(7)),
                       [b27, b9, b4, b2, ink, q4, glim],
                       "the shown models come first, the largest first")
    }

    func testAModelOnTrialIsOfferedOnlyWithTheSwitchOn() {
        let trial = "a-model-on-trial"
        let rows = Models.rows + [Models.Card(
            name: trial, display: "Trial", trial: true, mac: 48)]
        let off = Models.band(gb: 48, phone: false, trials: false, of: rows)
        let on = Models.band(gb: 48, phone: false, trials: true, of: rows)
        XCTAssertEqual(off, Models.band(gb: 48, phone: false))
        XCTAssertEqual(on.subtracting(off), [trial])
        XCTAssertFalse(Models.band(gb: 47, phone: false, trials: true,
                                   of: rows).contains(trial))
    }

    @MainActor func testTheExperimentalSwitchIsStoredAndTheSamePressEndsIt() {
        let kept = Models.trials
        defer { Models.trials = kept }
        Models.trials = false
        let model = ChatModel()
        model.toggleExperimental()
        XCTAssertTrue(Models.trials)
        XCTAssertTrue(ChatModel().experimental)
        XCTAssertEqual(model.screen, .settings(direct: false))
        XCTAssertEqual(model.settingsCategory, .misc)
        XCTAssertEqual(model.hud?.text,
                       Words.say("Experimental Features On"))
        model.screen = .chat
        model.toggleExperimental()
        XCTAssertFalse(Models.trials)
        XCTAssertFalse(ChatModel().experimental)
        XCTAssertEqual(model.screen, .chat)
        XCTAssertEqual(model.hud?.text,
                       Words.say("Experimental Features Off"))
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

final class Said: @unchecked Sendable {
    private let lock = NSLock()
    private var all: [String] = []
    var list: [String] { lock.withLock { all } }
    func add(_ text: String) { lock.withLock { all.append(text) } }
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

    func testOnlyTheBackgroundEndsAConversation() {
        XCTAssertFalse(
            ChatModel.sceneEndsConversation(.inactive, phone: true),
            "a moment of inactive scene ends a hands-free conversation")
        XCTAssertTrue(
            ChatModel.sceneEndsConversation(.background, phone: true))
        XCTAssertFalse(ChatModel.sceneEndsConversation(.active, phone: true))
        XCTAssertFalse(
            ChatModel.sceneEndsConversation(.background, phone: false))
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

@MainActor final class VoiceConsentTests: XCTestCase {

    func testAPreviewBeforeTheAgreementAsksAndQueuesNothing() {
        let speech = VoiceSession(pack: .ready, agreed: { false })
        speech.preview(Speech.defaultVoice)
        let queued = speech.queued
        speech.stopSpeaking()
        XCTAssertTrue(speech.asking, "the preview did not ask")
        XCTAssertFalse(queued, "a preview spoke before the agreement")
    }

    func testNoPathSpeaksBeforeTheAgreement() async {
        let speech = VoiceSession(pack: .ready, agreed: { false })
        speech.demoVoice = Speech.defaultVoice.name
        speech.announce("Hello there.")
        let announced = speech.queued
        speech.beginTurn()
        speech.answerArrived("Hello there. ")
        speech.endTurn()
        let answered = speech.queued
        await speech.read("Hello there.", voice: Speech.defaultVoice.name)
        speech.demoVoice = nil
        speech.stopSpeaking()
        XCTAssertFalse(announced, "a line spoke before the agreement")
        XCTAssertFalse(answered, "an answer spoke before the agreement")
    }

    func testATapOnTheSpeakerCancelsTheQuietFetchOfTheVoice() {
        let speech = VoiceSession(pack: .missing, agreed: { true })
        let cancelled = Calls()
        speech.onCancelCarried = { cancelled.bump() }
        speech.carrying(0.3)
        speech.toggle()
        XCTAssertEqual(cancelled.count, 1,
                       "the tap is offered as a cancel and cancels nothing")
    }

    private func afterACut(_ cut: (VoiceSession) async -> Void) async
        -> VoiceSession.Mode {
        let defaults = UserDefaults.standard
        let keys = ["voiceMode", "voiceLast", "voiceTermsAccepted.openrail-m"]
        let kept = keys.map { key in defaults.object(forKey: key) }
        let landed = Calls()
        let speech = VoiceSession(pack: .missing, agreed: { true },
                                  onDisk: { landed.count > 0 },
                                  load: { _ in
            while !Task.isCancelled { await Task.yield() }
            return "cancelled"
        })
        speech.choose(.replies)
        speech.agree()
        await cut(speech)
        landed.bump()
        let deadline = Date().addingTimeInterval(5)
        while speech.pack == .fetching && Date() < deadline {
            await Task.yield()
        }
        speech.adoptPack()
        let mode = speech.mode
        for (key, value) in zip(keys, kept) {
            defaults.set(value, forKey: key)
        }
        return mode
    }

    func testTheWantedModeOutlivesAFetchThatAModelDownloadCuts() async {
        let mode = await afterACut { speech in
            await speech.yieldFetch()?.value
        }
        XCTAssertEqual(mode, .replies,
                       "a model download turned off the voice that was agreed")
    }

    func testACancelOfTheUserForgetsTheWantedMode() async {
        let mode = await afterACut { speech in speech.cancelFetch() }
        XCTAssertEqual(mode, .off, "a cancelled voice came on by itself")
    }

    func testAPreviewAfterTheAgreementIsQueued() throws {
        let speech = VoiceSession(pack: .ready, agreed: { true })
        try XCTSkipUnless(speech.available, "no player on this machine")
        speech.preview(Speech.defaultVoice)
        let queued = speech.queued
        speech.stopSpeaking()
        XCTAssertFalse(speech.asking)
        XCTAssertTrue(queued, "an agreed preview was not queued")
    }

}

final class VoicePlayerTests: XCTestCase {

    func testAnInterruptionEndsADuplexAndItsEndReplaysAPlainRead() {
        XCTAssertEqual(VoicePlayer.reaction(began: true, duplex: true), .ends)
        XCTAssertEqual(VoicePlayer.reaction(began: false, duplex: false),
                       .replays)
        XCTAssertEqual(VoicePlayer.reaction(began: true, duplex: false),
                       .waits)
        XCTAssertEqual(VoicePlayer.reaction(began: false, duplex: true),
                       .waits)
    }

    func testThePlayerStaysActiveFromTheEnqueueToTheBuffer() throws {
        let tone = (0 ..< 44100 * 30).map { i in
            0.011 * sinf(Float(i) * 0.004)
        }
        let player = try XCTUnwrap(VoicePlayer(synth: { _, _, _ in tone }),
                                   "no player on this machine")
        let heard = Calls()
        player.onSpeaking = { tag in
            if tag != nil { heard.bump() }
        }
        var gaps = 0
        for round in 0 ..< 8 {
            let before = heard.count
            let deadline = Date().addingTimeInterval(5)
            player.enqueue("one", tag: round, voice: "F1", speed: 1)
            while heard.count == before && Date() < deadline {
                gaps += player.isActive ? 0 : 1
            }
            XCTAssertGreaterThan(heard.count, before, "round \(round)")
            player.stop()
        }
        player.idle()
        XCTAssertEqual(gaps, 0, "the player was idle before its buffer")
    }

    func testEachSentenceIsRenderedAtTheSpeedOfItsOwnCall() throws {
        let said = Said()
        let gate = DispatchSemaphore(value: 0)
        let player = try XCTUnwrap(VoicePlayer(synth: { text, _, speed in
            said.add("\(text) \(speed)")
            if text == "a" { gate.wait() }
            return []
        }), "no player on this machine")
        player.enqueue("a", tag: 0, voice: "F1", speed: 1)
        player.enqueue("b", tag: 1, voice: "F1", speed: 1)
        player.enqueue("c", tag: 2, voice: "F1", speed: 2)
        gate.signal()
        let deadline = Date().addingTimeInterval(5)
        while player.isActive && Date() < deadline { usleep(1000) }
        player.idle()
        XCTAssertEqual(said.list, ["a 1.0", "b 1.0", "c 2.0"])
    }

    func testAReconfigurationReachesTheWatchOfItsEngineOnly() {
        let engine = AVAudioEngine()
        let calls = Calls()
        let center = NotificationCenter.default
        var watch: Microphone.Watch? = Microphone.Watch(engine) {
            calls.bump()
        }
        center.post(name: .AVAudioEngineConfigurationChange, object: engine)
        XCTAssertEqual(calls.count, 1, "the watch did not see its engine")
        center.post(name: .AVAudioEngineConfigurationChange,
                    object: AVAudioEngine())
        XCTAssertEqual(calls.count, 1, "the watch saw another engine")
        XCTAssertNotNil(watch)
        watch = nil
        center.post(name: .AVAudioEngineConfigurationChange, object: engine)
        XCTAssertEqual(calls.count, 1, "a released watch still calls")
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
        XCTAssertEqual(Zoom(9).notch, Zoom.limit)
        XCTAssertEqual(Zoom(-9).notch, -Zoom.limit)
        XCTAssertEqual(Zoom(Zoom.limit).larger, Zoom(Zoom.limit))
        XCTAssertEqual(Zoom(-Zoom.limit).smaller, Zoom(-Zoom.limit))
    }

    func testNotchRoundTripsThroughScale() {
        for notch in -Zoom.limit ... Zoom.limit {
            XCTAssertEqual(Zoom(nearest: Zoom(notch).scale).notch, notch)
        }
    }

}

final class SampleTests: XCTestCase {

    func testEachSampleHasAPromptAndAMarkOfItsOwnSubject() {
        let pictures = PictureSample.all.map { one in Sample.picture(one) }
        for sample in Sample.fixed + pictures {
            XCTAssertFalse(sample.prompt.isEmpty, sample.id)
        }
        XCTAssertEqual(Sample.fixed.map { sample in sample.mark },
                       ["research", "calc", "calc", "calc", "video",
                        "document"])
        XCTAssertEqual(pictures.map { sample in sample.mark },
                       PictureSample.all.map { one in one.id })
        XCTAssertEqual(Sample.prompts.count,
                       Sample.fixed.count + pictures.count)
    }

}

@MainActor final class ScreenTests: XCTestCase {

    func testSettingsAndTheDebugViewNeverStandTogether() {
        let model = ChatModel()
        XCTAssertEqual(model.screen, .chat)
        model.screen = .debug
        model.closeSettings()
        XCTAssertEqual(model.screen, .debug, "no settings were open")
        model.openSettings()
        XCTAssertEqual(model.screen, .settings(direct: false))
        model.closeSettings()
        XCTAssertEqual(model.screen, .chat)
        model.showModels()
        XCTAssertEqual(model.screen, .settings(direct: true))
        XCTAssertEqual(model.settingsCategory, .models)
        model.closeSettings()
        XCTAssertEqual(model.screen, .chat)
    }

}

@MainActor final class DraftTests: XCTestCase {

    private func filled() -> Draft {
        let draft = Draft()
        draft.write("see ")
        for kind in ["Image", "Video", "Text"] {
            let name = draft.uniqueName(draft.serialName(kind))
            switch kind {
            case "Image":
                draft.images.append(ImageAttachment(name: name, file: "a.png",
                                                    data: Data()))
            case "Video":
                draft.clips.append(ClipAttachment(
                    name: name, file: "a.mp4", url: URL(filePath: "/a.mp4"),
                    isVideo: true, thumbnail: nil))
            default:
                draft.docs.append(Doc(name: name, content: "a", url: nil,
                                      short: false, total: 1))
            }
            draft.refer(to: name, at: draft.caret)
        }
        return draft
    }

    func testARemovedAttachmentLeavesTheTextToo() throws {
        let draft = filled()
        XCTAssertEqual(AttachmentRefs.names(in: draft.input),
                       ["Image1", "Video1", "Text1"])
        XCTAssertEqual(draft.glyph, "film.fill")
        draft.remove(try XCTUnwrap(draft.clips.first?.id))
        XCTAssertEqual(AttachmentRefs.names(in: draft.input),
                       ["Image1", "Text1"])
        XCTAssertEqual(draft.glyph, "photo.fill")
        XCTAssertEqual([draft.images.count, draft.clips.count,
                        draft.docs.count], [1, 0, 1])
        XCTAssertLessThanOrEqual(draft.caret, draft.input.utf16.count)
    }

    func testANameDeletedInTheTextRemovesItsAttachment() {
        let draft = filled()
        draft.input = AttachmentRefs.scrub("Image1", from: draft.input)
        draft.reconcile()
        XCTAssertTrue(draft.images.isEmpty)
        XCTAssertEqual(draft.clips.count + draft.docs.count, 2)
        draft.write("")
        draft.reconcile()
        XCTAssertFalse(draft.hasAttachments)
        XCTAssertFalse(draft.asks)
    }

    func testASwitchOfTheModelKeepsTheDocuments() {
        let draft = filled()
        draft.dropMedia()
        XCTAssertFalse(draft.hasMedia)
        XCTAssertEqual(draft.docs.count, 1)
        XCTAssertEqual(draft.serialName("Image"), "Image1")
    }

    func testTheCaretAloneWakesNoReaderOfTheText() {
        let draft = Draft()
        let woken = Calls()
        withObservationTracking {
            _ = draft.input.isEmpty && !draft.hasAttachments
        } onChange: {
            woken.bump()
        }
        draft.caret = 1
        XCTAssertEqual(woken.count, 0)
        draft.input = "a"
        XCTAssertEqual(woken.count, 1)
    }

}

@MainActor final class DownloadBarTests: XCTestCase {

    func testTheBytesOfAFetchWakeNoReaderOfItsPhase() {
        let fetch = ModelFetch()
        fetch.begin(planned: 100, back: nil)
        let (phase, bytes) = (Calls(), Calls())
        withObservationTracking {
            _ = (fetch.asked, fetch.running, fetch.failure, fetch.back)
        } onChange: {
            phase.bump()
        }
        withObservationTracking { _ = fetch.bytes } onChange: {
            bytes.bump()
        }
        fetch.observe(done: 10, total: 100)
        XCTAssertEqual(bytes.count, 1)
        XCTAssertEqual(phase.count, 0, "each step draws the whole screen")
        fetch.end()
        XCTAssertEqual(phase.count, 1)
    }


    func testThePlanIsTheModelBytesOnly() throws {
        let bytes = try XCTUnwrap(ModelCatalog.source(Models.start)?.bytes)
        XCTAssertEqual(ModelFetch.planned(Models.start), bytes)
        XCTAssertEqual(ModelFetch.planned("no-such-model"), 0)
    }

    func testTheBarFillsWhenTheModelLands() throws {
        let bytes = try XCTUnwrap(ModelCatalog.source(Models.start)?.bytes)
        let fetch = ModelFetch()
        fetch.begin(planned: bytes, back: nil)
        XCTAssertNil(fetch.bytes)
        fetch.observe(done: 0, total: 0)
        XCTAssertEqual(fetch.bytes?.total, bytes)
        fetch.observe(done: bytes, total: bytes)
        XCTAssertEqual(fetch.bytes?.fraction, 1)
    }

    func testACancelledFetchStopsBeforeTheNextOneIsAsked() {
        let fetch = ModelFetch()
        var held: [Bool] = []
        fetch.onPhase = { held.append(fetch.running) }
        fetch.ask("a")
        XCTAssertEqual(fetch.phase, .asked("a", nil))
        fetch.begin(planned: 1, back: "b")
        XCTAssertEqual(fetch.back, "b")
        XCTAssertNil(fetch.asked)
        fetch.ask("a")
        XCTAssertEqual(fetch.phase, .stopping("a"))
        XCTAssertTrue(fetch.running, "the cancelled task still runs")
        fetch.end()
        XCTAssertEqual(fetch.phase, .asked("a", nil))
        fetch.withdraw()
        XCTAssertEqual(fetch.phase, .none(nil))
        XCTAssertEqual(held, [false, true, true, false, false])
    }

    func testAFailureStaysWhileTheModelIsAskedAgain() {
        let failure = ModelFetch.Failure(text: "no link", back: "b")
        let fetch = ModelFetch()
        fetch.begin(planned: 1, back: "b")
        fetch.end()
        fetch.end(failure)
        fetch.ask("a")
        XCTAssertEqual(fetch.phase, .asked("a", failure))
        fetch.forgive()
        XCTAssertEqual(fetch.phase, .asked("a", nil))
    }

    func testTheClockOfAFetchStartsAgainWhenTheAppComesBack() {
        let fetch = ModelFetch()
        fetch.begin(planned: 100, back: nil)
        fetch.observe(done: 10, total: 100)
        XCTAssertEqual(fetch.bytes?.base, 10)
        fetch.observe(done: 40, total: 100)
        fetch.sceneChanged(active: true)
        XCTAssertEqual(fetch.bytes?.base, 10, "the app was never away")
        fetch.sceneChanged(active: false)
        fetch.sceneChanged(active: true)
        XCTAssertEqual(fetch.bytes?.base, 40)
        XCTAssertNil(fetch.timeLeft)
    }

    func testTheShareOfTheLastPackStaysUntilTheModelReports() {
        XCTAssertNil(PackFetch.none.note)
        let live = PackFetch.running(.voice, 0.5)
        XCTAssertEqual(live.pack, .voice)
        XCTAssertNotNil(live.note)
        let ended = PackFetch.ended(live.fraction)
        XCTAssertNil(ended.note)
        XCTAssertEqual(ended.fraction, 0.5)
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
    private let keeps: Bool

    init(parks: Bool = true, keeps: Bool = false) {
        self.parks = parks
        self.keeps = keeps
    }

    private static func place(_ dir: URL) -> URL {
        dir.appendingPathComponent("pos")
    }

    func flush(_ dir: URL) throws {
        try String(pos).write(to: ParkBackend.place(dir), atomically: true,
                              encoding: .utf8)
    }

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
            let kept = try? String(contentsOf: ParkBackend.place(dir),
                                   encoding: .utf8)
            if keeps, let at = kept.flatMap({ text in Int(text) }) {
                lock.withLock { marks.at = at }
            }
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
        model.draft.write(text)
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

    private func heldInANote(_ noted: Calls = Calls()) async throws
        -> (LaneBackend, ChatModel) {
        let backend = LaneBackend()
        backend.answer()
        let model = talking(backend)
        await settle(model)
        say(model, "hi")
        await settle(model)
        let session = model.session
        await session.memories.awaitOpen()
        try XCTSkipUnless(session.memories.isOpen, "no encoder pack")
        backend.holdNextExtend()
        session.runMetaTurns([.note(LaneBackend.note)]) { _ in noted.bump() }
        let reached = await backend.reached()
        XCTAssertTrue(reached, "no note was asked")
        return (backend, model)
    }

    func testAMessageSentWhileANoteIsWrittenCutsTheNote() async throws {
        let noted = Calls()
        let (backend, model) = try await heldInANote(noted)
        let session = model.session
        let before = model.messages.count
        say(model, "")
        XCTAssertTrue(session.metaTaskRunning, "no text cuts no note")
        say(model, "again")
        XCTAssertNil(model.pendingSend, "the message waits for the note")
        XCTAssertTrue(model.draft.input.isEmpty)
        backend.release()
        await settle(model)
        XCTAssertEqual(model.messages.count, before + 2)
        XCTAssertEqual(noted.count, 0)
        XCTAssertEqual(backend.crossed, 0)
        await session.memories.deleteForever(
            ConversationNote.id(LaneBackend.note.conversation))
    }

    func testAShortExchangeGetsAnIdAndANoteAndNoFile() async throws {
        let backend = LaneBackend()
        backend.answer()
        let model = talking(backend)
        await settle(model)
        await model.session.memories.awaitOpen()
        say(model, "Remember that my daughter is Anna.")
        await settle(model)
        XCTAssertEqual(model.messages.count, 2)
        let id = try XCTUnwrap(model.currentConversationId,
                               "a short chat has no id, so no note")
        XCTAssertNil(model.liveConversation, "a chat with no file parks")
        await ConversationStore.shared.settled()
        XCTAssertFalse(ConversationStore.shared.list.contains { convo in
            convo.id == id
        }, "a short chat became a file")
        let memories = model.session.memories
        try XCTSkipUnless(memories.active && memories.isOpen,
                          "no encoder pack")
        XCTAssertTrue(backend.fedText.contains("episode note"),
                      "the engine was not asked for a note")
        await memories.deleteForever(ConversationNote.id(id))
    }

    func testANoteCutByAMessageIsWrittenWhenThatMessageNeverRuns()
        async throws {
        let (backend, model) = try await heldInANote()
        say(model, "again")
        model.stop()
        backend.release()
        await settle(model)
        let asked = backend.fedText.components(separatedBy: "episode note")
        XCTAssertEqual(asked.count - 1, 2,
                       "the note that the stopped message cut is not written")
        await model.session.memories.deleteForever(
            ConversationNote.id(LaneBackend.note.conversation))
    }

    func testAFallbackTitleIsNotTakenAsAGeneratedOne() async {
        let model = talking()
        await settle(model)
        let id = UUID()
        let kept = [Message(fromUser: true, text: ChatModelOrderTests.said),
                    Message(fromUser: false, text: "kept")]
        let store = ConversationStore.shared
        await store.commit(
            id: id, title: nil, fallbackTitle: "ui-order-test",
            messages: kept, trace: [], extracted: nil).value
        await open(id, in: model)
        XCTAssertFalse(model.readOnly)
        XCTAssertNil(model.generatedTitle,
                     "a reopened chat took its fallback title as generated")
        model.newChat()
        await settle(model)
        await store.commit(
            id: id, title: "made", fallbackTitle: "ui-order-test",
            messages: kept, trace: [], extracted: nil).value
        await open(id, in: model)
        XCTAssertEqual(model.generatedTitle, "made")
        await forget(id, model)
    }

    func testASendEndsTheDictationOfAModelThatHears() async {
        let model = talking()
        Ears.give(model.session)
        await settle(model)
        model.listening = true
        say(model, "typed beside the speech")
        XCTAssertFalse(model.listening, "the turn of the typed text began "
            + "and the speech waits for a turn that cannot take it")
        await settle(model)
        XCTAssertEqual(model.messages.count, 2)
    }

    private func hearing(_ asked: Calls, _ gate: Calls) async -> ChatModel {
        let model = talking()
        Ears.give(model.session)
        await settle(model)
        model.micAllowed = {
            asked.bump()
            while gate.count == 0 { await Task.yield() }
            return false
        }
        return model
    }

    private func reached(_ calls: Calls) async {
        let deadline = Date().addingTimeInterval(5)
        while calls.count == 0 && Date() < deadline { await Task.yield() }
    }

    private func noted(_ model: ChatModel) async {
        let deadline = Date().addingTimeInterval(5)
        while model.notice == nil && Date() < deadline {
            try? await Task.sleep(for: .milliseconds(5))
        }
        for _ in 0 ..< 64 { await Task.yield() }
    }

    func testASecondWishDuringThePermissionQuestionAsksOnce() async {
        let (asked, gate) = (Calls(), Calls())
        let model = await hearing(asked, gate)
        model.voice()
        await reached(asked)
        model.voice()
        for _ in 0 ..< 64 { await Task.yield() }
        gate.bump()
        await noted(model)
        XCTAssertEqual(asked.count, 1,
                       "a second wish opened a dictation beside the first")
    }

    func testATapDuringTheOpenOfTheMicrophoneWithdrawsTheOpen() async {
        let (asked, gate) = (Calls(), Calls())
        let model = await hearing(asked, gate)
        model.toggleMic()
        await reached(asked)
        model.toggleMic()
        gate.bump()
        await noted(model)
        XCTAssertEqual(model.notice, Words.say("Microphone off"),
                       "the tap that cancels was dropped")
        XCTAssertFalse(model.micInUse)
    }

    func testATypedSendTakesTheSpeechOfAConversationWithAModelThatHears()
        async {
        let (asked, gate) = (Calls(), Calls())
        let model = await hearing(asked, gate)
        let tone = (0 ..< 24000).map { i in 0.1 * sinf(Float(i) * 0.1) }
        let said = ChatModel.gated(tone, (16000, 30))
        XCTAssertFalse(said.isEmpty)
        model.step(.wished)
        await reached(asked)
        model.step(.opened(at: Date().timeIntervalSinceReferenceDate,
                           idle: true))
        model.heard.add(said)
        say(model, "typed beside the speech")
        XCTAssertFalse(model.heard.hasSpeech, "the typed text began a turn "
            + "and the speech is dropped when the microphone comes back")
        await settle(model)
        XCTAssertEqual(model.messages.count, 2)
        XCTAssertTrue(model.lastTurnSpoken)
        model.step(.ended)
        gate.bump()
        XCTAssertFalse(model.conversing)
    }

    func testTheBackgroundEndsADictation() async {
        let model = talking()
        await settle(model)
        model.listening = true
        model.sceneChanged(.background, phone: true)
        let left = model.listening
        model.listening = false
        XCTAssertFalse(left, "a dictation outlives the background")
        XCTAssertEqual(model.notice, Words.say("Microphone off"))
    }

    func testClearAllLeavesNoChatOnScreen() async throws {
        let model = talking()
        await settle(model)
        say(model, ChatModelOrderTests.said)
        await settle(model)
        let id = try XCTUnwrap(model.currentConversationId)
        let scratch = ConversationStore(
            root: FileManager.default.temporaryDirectory
                .appendingPathComponent("clear-" + UUID().uuidString))
        model.clearAllConversations(in: scratch)
        await settle(model)
        XCTAssertTrue(model.messages.isEmpty, "the cleared chat stays on "
            + "screen, so the next commit writes it under a new id")
        XCTAssertNil(model.currentConversationId)
        await forget(id, model)
        try? FileManager.default.removeItem(at: scratch.root)
    }

    func testAPictureDroppedOnAModelThatCannotSeeGetsAWord() async throws {
        let model = talking()
        await settle(model)
        let file = FileManager.default.temporaryDirectory
            .appendingPathComponent("drop-" + UUID().uuidString + ".png")
        try Data([0x89, 0x50, 0x4E, 0x47]).write(to: file)
        model.handleDrop([file], at: 0)
        let deadline = Date().addingTimeInterval(5)
        while model.draft.converting > 0 && Date() < deadline {
            try? await Task.sleep(for: .milliseconds(5))
        }
        XCTAssertTrue(model.draft.images.isEmpty)
        XCTAssertNotNil(model.notice, "the picture was dropped with no word")
        try? FileManager.default.removeItem(at: file)
    }

    func testAHeardSendThatStartsNoTurnLeavesTheNextTurnTyped() async {
        let model = talking()
        await settle(model)
        model.readOnly = true
        model.draft.input = "heard words"
        model.send(heard: true)
        model.readOnly = false
        say(model, "typed")
        await settle(model)
        XCTAssertEqual(model.messages.count, 2)
        XCTAssertFalse(model.lastTurnSpoken,
                       "a typed turn ran as a heard one, with no thinking")
    }

    func testADeclinedResumeIsNotArmedForTheNextLoad() async {
        let model = talking()
        await settle(model)
        let id = UUID()
        model.resumeAfterLoad = id
        model.resumeAsk = Models.fallback
        model.resumeAsk = nil
        XCTAssertNil(model.resumeAfterLoad, "Read Only left the resume armed")
        model.resumeAfterLoad = id
        model.cancelDownload()
        XCTAssertNil(model.resumeAfterLoad,
                     "a cancelled download left the resume armed")
        model.resumeAfterLoad = id
        model.resumeAsk = Models.fallback
        model.downloadForResume()
        XCTAssertEqual(model.resumeAfterLoad, model.fetch.asked == nil
                       ? nil : id, "the resume and the download disagree")
        model.fetch.withdraw()
    }

    private func otherEffort(_ model: ChatModel) -> ChatModel.ReasoningEffort {
        model.reasoningEffort == .high ? .low : .high
    }

    func testAnEffortChangeInAnEmptyChatPrimesAgain() async {
        let model = talking()
        await settle(model)
        let was = model.reasoningEffort
        model.setReasoningEffort(otherEffort(model))
        XCTAssertTrue(model.priming,
                      "the first turn runs at the level of the old prime")
        await settle(model)
        model.setReasoningEffort(was)
        await settle(model)
    }

    func testAnEffortChangeKeepsTheCookedPrefixes() async throws {
        let fm = FileManager.default
        let kept = fm.urls(for: .cachesDirectory, in: .userDomainMask)[0]
            .appendingPathComponent(Bundle.main.bundleIdentifier ?? "app")
            .appendingPathComponent("precook/ui-order-test.kept")
        try fm.createDirectory(at: kept, withIntermediateDirectories: true)
        let model = ChatModel()
        let was = model.reasoningEffort
        model.setReasoningEffort(otherEffort(model))
        XCTAssertTrue(fm.fileExists(atPath: kept.path),
                      "a change of the effort deleted each cooked prefix")
        model.setReasoningEffort(was)
        try? fm.removeItem(at: kept)
    }

    func testADownloadCutByAQuitKeepsItsPiecesAtTheNextLoad() {
        let model = ChatModel()
        let name = "ui-order-test-cut"
        model.downloads.store(name, running: true)
        XCTAssertTrue(model.keptOnLoad("loaded").contains(name),
                      "the load erases the pieces that the launch resumes")
        XCTAssertTrue(model.keptOnLoad("loaded").contains("loaded"))
        model.downloads.store(name, running: false)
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
        XCTAssertTrue(asked.first?.hasPrefix("[") == true,
                      "the first typed turn has no date: \(asked)")
        XCTAssertFalse(asked.last?.contains("[") == true,
                       "a later turn has the date: \(asked)")
    }

    func testAWebSwitchIsToldWithTheNextMessageAndOnlyWhenItChanged() async {
        let model = talking()
        await settle(model)
        var told: [String] = []
        for flips in [1, 0, 2, 1, 0, 1, 3] {
            for _ in 0 ..< flips { model.setAccess(web: !model.webAccess) }
            await settle(model)
            say(model, "hi")
            await settle(model)
            let prompt = model.messages.last { m in m.fromUser }?.prompt ?? ""
            let on = prompt.contains("Web access is on now")
            let off = prompt.contains("Web access is off now")
            told.append(on ? "on" : off ? "off" : "")
        }
        XCTAssertEqual(told, ["", "", "", "on", "", "off", "on"])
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
        model.fetch.end()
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
        XCTAssertNil(model.fetch.asked,
                     "the alert offered a fetch of a model on its way")
        model.fetch.ask(name)
        model.confirmDownload()
        XCTAssertFalse(model.fetch.running,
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

    func testAStateOfAnOlderTranscriptGivesWayToTheReplay() async throws {
        let later = String(repeating: "a later question ", count: 8)
        for grown in [false, true] {
            try await afterAPark(ParkBackend(keeps: true)) {
                backend, model, id, pp in
                UserDefaults.standard.set(pp, forKey: "pp.ui-order-test")
                let fresh = await backend.position
                if grown {
                    let said = ChatModelOrderTests.said
                    await ConversationStore.shared.commit(
                        id: id, title: "ui-order-test",
                        fallbackTitle: "ui-order-test",
                        messages: [Message(fromUser: true, text: said),
                                   Message(fromUser: false, text: "ok"),
                                   Message(fromUser: true, text: later),
                                   Message(fromUser: false, text: "two"),
                                   Message(fromUser: true, text: later),
                                   Message(fromUser: false, text: "three")],
                        trace: [], extracted: nil).value
                }
                await open(id, in: model)
                XCTAssertFalse(model.readOnly)
                XCTAssertEqual(model.session.hasParked(id), !grown, grown
                    ? "a state of 1 answer resumed under a chat of 3"
                    : "the state of the chat itself was refused")
                let held = await backend.position
                let whole = ChatModelOrderTests.said.utf8.count
                    + 2 * later.utf8.count
                XCTAssertEqual(held >= fresh + whole, grown,
                               "the engine holds \(held - fresh) tokens")
            }
        }
    }

    private func afterAPark(
        _ backend: ParkBackend = ParkBackend(),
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

    func testARemovalBehindAPrimeLeavesNoTraceOfTheModel() async {
        let backend = ParkBackend()
        let model = talking(backend)
        await settle(model)
        let name = model.session.modelName
        backend.holdNextResume()
        model.session.primeSession(resetFirst: true)
        let entered = Date()
        while !backend.held && Date().timeIntervalSince(entered) < 5 {
            await Task.yield()
        }
        model.session.releaseSession()
        let removal = model.deleteModel(name)
        backend.release()
        await removal?.value
        await model.session.awaitPrimed()
        let cooks = (try? FileManager.default.contentsOfDirectory(
            at: Session.precookDir, includingPropertiesForKeys: nil)) ?? []
        let left = (Session.states(of: name) + cooks).map { url in
            url.lastPathComponent
        }.filter { last in last.contains(name + ".") }
        Session.eraseTraces(of: name)
        XCTAssertNotNil(removal, "the removal did not start")
        XCTAssertEqual(left, [], "a prime in the lane wrote after the "
            + "removal of its model")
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
