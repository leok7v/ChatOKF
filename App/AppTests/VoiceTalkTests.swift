import XCTest
@testable import ChatOKF

final class VoiceTalkTests: XCTestCase {

    private typealias Look = VoiceTalk.Look
    private typealias Row = (VoiceTalk.Event, VoiceTalk, [VoiceTalk.Effect])

    private static let kinds: Set<String> = [
        "wished", "opened", "refused", "tick", "sendTapped", "finished",
        "typed", "understood", "missed", "barged", "tapped", "ended", "lost",
    ]

    private static func kind(_ event: VoiceTalk.Event) -> String {
        String("\(event)".prefix { c in c != "(" })
    }

    private func check(_ state: VoiceTalk, _ rows: [Row],
                       line: UInt = #line) {
        for (event, want, effects) in rows {
            let got = VoiceTalk.next(state, event)
            XCTAssertEqual(got.state, want, "\(state) + \(event)", line: line)
            XCTAssertEqual(got.effects, effects, "\(state) + \(event)",
                           line: line)
        }
        XCTAssertEqual(Set(rows.map { row in VoiceTalkTests.kind(row.0) }),
                       VoiceTalkTests.kinds, "\(state) misses an event",
                       line: line)
    }

    private func still(_ state: VoiceTalk, _ events: [VoiceTalk.Event])
        -> [Row] {
        events.map { event in (event, state, []) }
    }

    private static let ends: [Row] = [
        (.tapped, .closed, [.close, .typedNext, .note(.micOff)]),
        (.ended, .closed, [.close]),
        (.lost, .closed, [.close, .note(.micOff)]),
    ]

    func testClosedOpensOnAWishOnly() {
        check(.closed, [(.wished, .opening, [.open])] + still(.closed, [
            .opened(at: 5, idle: true), .refused, .tick(Look(at: 5)),
            .sendTapped, .finished(spoke: true, free: true),
            .typed(words: true), .understood, .missed,
            .barged(at: 5, sending: false), .tapped, .ended, .lost,
        ]))
    }

    func testAnOpenWaitsForTheMicrophoneAndATapWithdrawsIt() {
        check(.opening, [
            (.opened(at: 5, idle: true), .listening(since: 5, misses: 0),
             [.phrases]),
            (.opened(at: 5, idle: false), .waiting(misses: 0, quiet: nil),
             [.deafen]),
            (.refused, .closed, []),
            (.tapped, .opening, [.withdraw, .note(.micOff)]),
            (.ended, .opening, [.withdraw]),
        ] + still(.opening, [
            .wished, .tick(Look(at: 5)), .sendTapped,
            .finished(spoke: true, free: true), .typed(words: true),
            .understood, .missed,
            .barged(at: 5, sending: false), .lost,
        ]))
    }

    func testListeningEndsWithASendAnIdleMinuteOrATap() {
        let state = VoiceTalk.listening(since: 100, misses: 1)
        let sent = VoiceTalk.waiting(misses: 1, quiet: nil)
        check(state, VoiceTalkTests.ends + still(state, [
            .wished, .opened(at: 5, idle: true), .refused,
            .barged(at: 110, sending: false), .barged(at: 110, sending: true),
            .tick(Look(at: 159.9)),
            .tick(Look(at: 170, hearing: true)),
            .tick(Look(at: 170, heardAt: 168.6)),
            .tick(Look(at: 170, heardAt: 160, hearing: true)),
            .tick(Look(at: 170, heardAt: 160, free: false)),
        ]) + [
            (.tick(Look(at: 170, heardAt: 168.5)), state, [.finishWords]),
            (.tick(Look(at: 160)), .closed, [.close, .note(.micOff)]),
            (.sendTapped, state, [.finishWords]),
            (.finished(spoke: false, free: true), state,
             [.note(.nothingSaid)]),
            (.finished(spoke: true, free: false), state,
             [.note(.oneMoment)]),
            (.finished(spoke: true, free: true), sent, [.deafen, .send]),
            (.typed(words: false), sent, [.deafen]),
            (.typed(words: true), sent, [.deafen, .send]),
            (.understood, .listening(since: 100, misses: 0), []),
            (.missed, .apologizing(misses: 2, quiet: nil),
             [.deafen, .apologize]),
        ])
    }

    func testASentTurnWaitsForTheVoiceOrForItsEnd() {
        let state = VoiceTalk.waiting(misses: 0, quiet: nil)
        let back = VoiceTalk.listening(since: 10, misses: 0)
        check(state, VoiceTalkTests.ends + still(state, [
            .wished, .opened(at: 5, idle: true), .refused, .sendTapped,
            .finished(spoke: true, free: true), .typed(words: true),
            .understood, .tick(Look(at: 10, idle: false)),
            .tick(Look(at: 10, engaged: true, idle: false)),
        ]) + [
            (.tick(Look(at: 10, sounding: true, engaged: true, idle: false)),
             .speaking(misses: 0), [.watch]),
            (.tick(Look(at: 10)), back, [.hear, .phrases]),
            (.tick(Look(at: 10, engaged: true)),
             .waiting(misses: 0, quiet: 10), []),
            (.missed, .apologizing(misses: 1, quiet: nil), [.apologize]),
            (.barged(at: 10, sending: false), back, [.interrupt, .phrases]),
            (.barged(at: 10, sending: true), state, [.decline, .unwatch]),
        ])
    }

    func testAVoiceThatSoundsIsWatched() {
        let state = VoiceTalk.speaking(misses: 2)
        let back = VoiceTalk.listening(since: 10, misses: 2)
        check(state, VoiceTalkTests.ends + still(state, [
            .wished, .opened(at: 5, idle: true), .refused, .sendTapped,
            .finished(spoke: true, free: true), .typed(words: true),
            .tick(Look(at: 10, sounding: true, engaged: true)),
            .tick(Look(at: 10, sounding: true, engaged: true, idle: false)),
        ]) + [
            (.tick(Look(at: 10, engaged: true, idle: false)),
             .pausing(misses: 2, ended: 10, quiet: nil), []),
            (.tick(Look(at: 10, engaged: true)),
             .pausing(misses: 2, ended: 10, quiet: 10), []),
            (.tick(Look(at: 10)), back, [.hear, .phrases]),
            (.understood, .speaking(misses: 0), []),
            (.missed, .closed, [.close, .note(.micOff)]),
            (.barged(at: 10, sending: false), back, [.interrupt, .phrases]),
            (.barged(at: 10, sending: true), state, [.decline]),
        ])
    }

    func testAPauseOfTheVoiceKeepsTheWatchForASecond() {
        let state = VoiceTalk.pausing(misses: 1, ended: 10, quiet: nil)
        let back = VoiceTalk.listening(since: 11, misses: 1)
        check(state, VoiceTalkTests.ends + still(state, [
            .wished, .opened(at: 5, idle: true), .refused, .sendTapped,
            .finished(spoke: true, free: true), .typed(words: true),
            .tick(Look(at: 10.9, engaged: true, idle: false)),
        ]) + [
            (.tick(Look(at: 10.9, sounding: true, engaged: true)),
             .speaking(misses: 1), []),
            (.tick(Look(at: 11, sounding: true, engaged: true)),
             .speaking(misses: 1), [.watch]),
            (.tick(Look(at: 11, engaged: true, idle: false)),
             .waiting(misses: 1, quiet: nil), [.unwatch]),
            (.tick(Look(at: 11, engaged: true)),
             .waiting(misses: 1, quiet: 11), [.unwatch]),
            (.tick(Look(at: 11)), back, [.unwatch, .hear, .phrases]),
            (.understood, .pausing(misses: 0, ended: 10, quiet: nil), []),
            (.missed, .apologizing(misses: 2, quiet: nil),
             [.unwatch, .apologize]),
            (.barged(at: 11, sending: false), back, [.interrupt, .phrases]),
            (.barged(at: 11, sending: true), state, [.decline]),
        ])
    }

    func testAnApologyIsNotWatchedAndGivesTheMicrophoneBack() {
        let state = VoiceTalk.apologizing(misses: 1, quiet: nil)
        let back = VoiceTalk.listening(since: 10, misses: 1)
        check(state, VoiceTalkTests.ends + still(state, [
            .wished, .opened(at: 5, idle: true), .refused, .sendTapped,
            .finished(spoke: true, free: true), .typed(words: true),
            .tick(Look(at: 10, sounding: true, engaged: true)),
        ]) + [
            (.tick(Look(at: 10, engaged: true)),
             .apologizing(misses: 1, quiet: 10), []),
            (.tick(Look(at: 10)), back, [.hear, .phrases]),
            (.understood, .apologizing(misses: 0, quiet: nil), []),
            (.missed, .apologizing(misses: 2, quiet: nil), [.apologize]),
            (.barged(at: 10, sending: false), back, [.interrupt, .phrases]),
            (.barged(at: 10, sending: true), state, [.decline, .unwatch]),
        ])
    }

    private func ran(_ from: VoiceTalk, _ events: [VoiceTalk.Event])
        -> (state: VoiceTalk, effects: [VoiceTalk.Effect]) {
        events.reduce((from, [])) { out, event in
            let next = VoiceTalk.next(out.0, event)
            return (next.state, out.1 + next.effects)
        }
    }

    func testAVoiceThatNeverEndsGivesTheMicrophoneBackAfterTheCeiling() {
        let stuck = { at in VoiceTalk.Event.tick(Look(at: at, engaged: true)) }
        for from in [VoiceTalk.waiting(misses: 0, quiet: nil),
                     .apologizing(misses: 0, quiet: nil)] {
            let held = ran(from, [stuck(10), stuck(29.9)])
            XCTAssertFalse(held.state.listening)
            XCTAssertEqual(held.effects, [])
            let freed = ran(held.state, [stuck(30)])
            XCTAssertEqual(freed.state, .listening(since: 30, misses: 0))
            XCTAssertEqual(freed.effects, [.hush, .hear, .phrases])
        }
    }

    func testATurnThatBeginsDuringAnApologyIsWatched() {
        let got = ran(.apologizing(misses: 1, quiet: 9), [
            .tick(Look(at: 10, engaged: true, idle: false)),
            .tick(Look(at: 12, sounding: true, engaged: true, idle: false)),
        ])
        XCTAssertEqual(got.state, .speaking(misses: 1))
        XCTAssertEqual(got.effects, [.watch], "the answer cannot be cut")
    }

    func testAVoiceThatSoundsAgainStartsTheCeilingAgain() {
        let got = ran(.waiting(misses: 0, quiet: nil), [
            .tick(Look(at: 10, engaged: true)),
            .tick(Look(at: 29, sounding: true, engaged: true)),
            .tick(Look(at: 31, engaged: true)),
        ])
        XCTAssertEqual(got.state, .pausing(misses: 0, ended: 31, quiet: 31))
    }

    func testDroppedNoiseGivesTheMicrophoneBackAtTheNextTick() {
        let got = ran(.listening(since: 0, misses: 1), [
            .finished(spoke: true, free: true),
            .tick(Look(at: 4, idle: false)),
            .tick(Look(at: 5)),
        ])
        XCTAssertEqual(got.state, .listening(since: 5, misses: 1))
        XCTAssertEqual(got.effects, [.deafen, .send, .hear, .phrases])
    }

    func testAMutedAnswerGivesTheMicrophoneBackAtTheEndOfTheTurn() {
        let got = ran(.waiting(misses: 0, quiet: nil), [
            .tick(Look(at: 4, idle: false)), .tick(Look(at: 9, idle: false)),
            .tick(Look(at: 9.1)),
        ])
        XCTAssertEqual(got.state, .listening(since: 9.1, misses: 0))
    }

    func testThreeMissesInARowEndTheConversation() {
        let miss: [VoiceTalk.Event] = [
            .finished(spoke: true, free: true), .missed, .tick(Look(at: 5)),
        ]
        let two = ran(.listening(since: 0, misses: 0), miss + miss)
        XCTAssertEqual(two.state, .listening(since: 5, misses: 2))
        let three = ran(two.state, miss)
        XCTAssertEqual(three.state, .closed)
        XCTAssertEqual(three.effects.suffix(2), [.close, .note(.micOff)])
        let forgiven = ran(two.state, [
            .finished(spoke: true, free: true), .understood,
            .tick(Look(at: 6)),
        ])
        XCTAssertEqual(forgiven.state, .listening(since: 6, misses: 0))
    }
}
