import Foundation
import Testing
@testable import LLM

struct BargeInTests {
    private static let rate = 16000.0

    private static func noise(_ seconds: Double, level: Float,
                              seed: UInt64 = 1) -> [Float] {
        var s = seed &* 0x9E3779B97F4A7C15
        return (0 ..< Int(rate * seconds)).map { _ in
            s = s &* 6364136223846793005 &+ 1442695040888963407
            return Float(Int32(truncatingIfNeeded: s >> 33))
                / Float(1 << 31) * level
        }
    }

    private static func fires(_ detector: BargeIn, _ audio: [Float]) -> Int? {
        var at: Int? = nil
        var i = 0
        while i < audio.count && at == nil {
            let end = min(i + 1024, audio.count)
            if detector.push(Array(audio[i ..< end])) { at = end }
            i = end
        }
        return at
    }

    @Test func aSteadyResidueNeverStopsTheVoice() {
        let detector = BargeIn(rate: BargeInTests.rate, settleSeconds: 1)
        let heard = BargeInTests.noise(30, level: 0.001)
        #expect(BargeInTests.fires(detector, heard) == nil)
    }

    @Test func aShortBurstDoesNotStopTheVoice() {
        let detector = BargeIn(rate: BargeInTests.rate, settleSeconds: 1)
        let heard = BargeInTests.noise(5, level: 0.001)
            + BargeInTests.noise(0.2, level: 0.1, seed: 2)
            + BargeInTests.noise(5, level: 0.001, seed: 3)
        #expect(BargeInTests.fires(detector, heard) == nil,
                "a burst of 200 ms stopped the voice")
    }

    @Test func speechStopsTheVoiceWithinHalfASecondAndOnce() {
        let detector = BargeIn(rate: BargeInTests.rate, settleSeconds: 1)
        let quiet = BargeInTests.noise(5, level: 0.001)
        let speech = BargeInTests.noise(3, level: 0.1, seed: 2)
        #expect(BargeInTests.fires(detector, quiet) == nil)
        let at = BargeInTests.fires(detector, speech)
        #expect(at != nil, "3 s of speech did not stop the voice")
        #expect(Double(at ?? 0) / BargeInTests.rate < 0.5,
                "the stop came \(Double(at ?? 0) / BargeInTests.rate)s in")
        #expect(BargeInTests.fires(detector, speech) == nil,
                "one detector stopped the voice twice")
    }

    @Test func speechDoesNotTeachTheBar() {
        let detector = BargeIn(rate: BargeInTests.rate, settleSeconds: 1)
        _ = detector.push(BargeInTests.noise(5, level: 0.001))
        let before = detector.bar
        _ = detector.push(BargeInTests.noise(0.25, level: 0.1, seed: 2))
        #expect(detector.bar == before, "loud frames moved the bar")
    }

    @Test func nothingStopsTheVoiceWhileTheCancellerSettles() {
        let detector = BargeIn(rate: BargeInTests.rate, settleSeconds: 3)
        let loud = BargeInTests.noise(2.5, level: 0.1)
        #expect(BargeInTests.fires(detector, loud) == nil)
    }

    @Test func theLastSecondIsKeptForTheRecognizer() {
        let detector = BargeIn(rate: BargeInTests.rate, settleSeconds: 1)
        _ = detector.push(BargeInTests.noise(4, level: 0.001))
        let kept = detector.take()
        #expect(kept.count == Int(BargeInTests.rate * BargeIn.keptSeconds))
        #expect(detector.take().isEmpty)
    }
}

struct VoiceEarTests {
    private static let rate = 16000.0

    private static func noise(_ seconds: Double, level: Float,
                              seed: UInt64 = 1) -> [Float] {
        var s = seed &* 0x9E3779B97F4A7C15
        return (0 ..< Int(rate * seconds)).map { _ in
            s = s &* 6364136223846793005 &+ 1442695040888963407
            return Float(Int32(truncatingIfNeeded: s >> 33))
                / Float(1 << 31) * level
        }
    }

    private static func voice(_ seconds: Double, level: Float) -> [Float] {
        (0 ..< Int(rate * seconds)).map { i in
            let t = Float(i) / Float(rate)
            let tone = sinf(2 * .pi * 140 * t)
                + 0.5 * sinf(2 * .pi * 280 * t)
                + 0.3 * sinf(2 * .pi * 420 * t)
            return level * tone / 1.8
        }
    }

    private static func feed(_ ear: VoiceEar, _ audio: [Float])
        -> (said: [SpeechGate.Utterance], barged: Int) {
        var out: (said: [SpeechGate.Utterance], barged: Int) = ([], 0)
        var i = 0
        while i < audio.count {
            let end = min(i + 1024, audio.count)
            let got = ear.push(Array(audio[i ..< end]))
            out.said += got.said
            out.barged += got.barged ? 1 : 0
            i = end
        }
        return out
    }

    @Test func aTalkOverTheVoiceBecomesOneUtteranceFromBeforeTheStop() {
        let ear = VoiceEar(rate: VoiceEarTests.rate, maxSeconds: 30,
                           settleSeconds: 1)
        ear.reads(true)
        ear.voiceStarted()
        let residue = VoiceEarTests.feed(
            ear, VoiceEarTests.noise(5, level: 0.0005))
        #expect(residue.barged == 0 && residue.said.isEmpty)
        let talk = VoiceEarTests.feed(
            ear, VoiceEarTests.voice(2, level: 0.1)
                + VoiceEarTests.noise(1.5, level: 0.0005, seed: 3))
        #expect(talk.barged == 1, "the talk stopped the voice \(talk.barged)x")
        #expect(talk.said.count == 1, "got \(talk.said.count) utterance(s)")
        let secs = talk.said.first?.seconds ?? 0
        #expect(secs > 1.9 && secs < 3.3, "the utterance is \(secs)s")
        #expect(!ear.watching)
    }

    @Test func nothingIsHeardWhileTheVoiceReadsAndNobodyTalks() {
        let ear = VoiceEar(rate: VoiceEarTests.rate, maxSeconds: 30,
                           settleSeconds: 1)
        _ = VoiceEarTests.feed(ear, VoiceEarTests.noise(1, level: 0.0005))
        ear.reads(true)
        let got = VoiceEarTests.feed(
            ear, VoiceEarTests.noise(0.25, level: 0.1, seed: 2)
                + VoiceEarTests.noise(3, level: 0.0005, seed: 3))
        #expect(got.barged == 0 && got.said.isEmpty)
        ear.reads(false)
        let after = VoiceEarTests.feed(
            ear, VoiceEarTests.noise(1, level: 0.0005)
                + VoiceEarTests.voice(1, level: 0.1)
                + VoiceEarTests.noise(1.5, level: 0.0005, seed: 5))
        #expect(after.said.count == 1 && after.barged == 0)
    }

    @Test func theOpeningSecondOfATalkIsNotHeard() {
        let ear = VoiceEar(rate: VoiceEarTests.rate, maxSeconds: 30,
                           settleSeconds: 1)
        let click = VoiceEarTests.feed(
            ear, VoiceEarTests.noise(0.9, level: 0.1)
                + VoiceEarTests.noise(3, level: 0.0005, seed: 2))
        #expect(click.said.isEmpty, "the opening click became an utterance")
    }

    @Test func aSoundBeforeTheVoiceSoundsIsNotABargeIn() {
        let ear = VoiceEar(rate: VoiceEarTests.rate, maxSeconds: 30,
                           settleSeconds: 1)
        _ = VoiceEarTests.feed(ear, VoiceEarTests.noise(1.1, level: 0.0005))
        ear.reads(true)
        let cough = VoiceEarTests.feed(
            ear, VoiceEarTests.noise(2, level: 0.1, seed: 2))
        #expect(cough.barged == 0 && cough.said.isEmpty,
                "a sound while the model thinks stopped the turn")
    }

    @Test func aLoudRoomAfterTheVoiceIsNotATurn() {
        let ear = VoiceEar(rate: VoiceEarTests.rate, maxSeconds: 30,
                           settleSeconds: 1)
        _ = VoiceEarTests.feed(ear, VoiceEarTests.noise(1.1, level: 0.003))
        ear.reads(true)
        ear.voiceStarted()
        _ = VoiceEarTests.feed(ear, VoiceEarTests.noise(2, level: 0.003,
                                                        seed: 2))
        ear.reads(false)
        let room = VoiceEarTests.feed(
            ear, VoiceEarTests.noise(5, level: 0.003, seed: 3))
        #expect(!ear.hearing, "the room after the voice holds the gate open")
        let left = room.said + ear.finish()
        #expect(left.isEmpty,
                "the room after the voice became \(left.count) turn(s)")
    }

    @Test func aQuietClatterIsNotATurnAndSpeechIs() {
        let ear = VoiceEar(rate: VoiceEarTests.rate, maxSeconds: 30,
                           settleSeconds: 1)
        let room = VoiceEarTests.noise(2, level: 0.0001)
        let clatter = VoiceEarTests.feed(
            ear, room + VoiceEarTests.noise(0.6, level: 0.002, seed: 2)
                + VoiceEarTests.noise(2, level: 0.0001, seed: 3))
        #expect(clatter.said.isEmpty,
                "a clatter at -59 dBFS became \(clatter.said.count) turn(s)")
        let speech = VoiceEarTests.feed(
            ear, VoiceEarTests.voice(1, level: 0.1)
                + VoiceEarTests.noise(2, level: 0.0001, seed: 5))
        #expect(speech.said.count == 1, "speech at -25 dBFS was dropped")
    }

    @Test func aDroppedClatterDoesNotSilenceASofterVoice() {
        let ear = VoiceEar(rate: VoiceEarTests.rate, maxSeconds: 30,
                           settleSeconds: 1)
        let got = VoiceEarTests.feed(
            ear, VoiceEarTests.noise(2, level: 0.0001)
                + VoiceEarTests.noise(1.5, level: 0.3, seed: 2)
                + VoiceEarTests.noise(2, level: 0.0001, seed: 3)
                + VoiceEarTests.voice(1.5, level: 0.03)
                + VoiceEarTests.noise(2, level: 0.0001, seed: 4))
        #expect(got.said.count == 1,
                "a softer voice after a clatter gave \(got.said.count)")
    }

    @Test func aLouderRoomIsLearnedAgain() {
        let ear = VoiceEar(rate: VoiceEarTests.rate, maxSeconds: 30,
                           settleSeconds: 1)
        _ = VoiceEarTests.feed(
            ear, VoiceEarTests.noise(2, level: 0.0001)
                + VoiceEarTests.noise(6, level: 0.01, seed: 2))
        #expect(!ear.hearing, "a louder room holds the gate open")
    }

    @Test func aLongSentenceIsNotCutForNoise() {
        let ear = VoiceEar(rate: VoiceEarTests.rate, maxSeconds: 30,
                           settleSeconds: 1)
        let pause = VoiceEarTests.noise(0.4, level: 0.0001, seed: 5)
        var talk = VoiceEarTests.noise(2, level: 0.0001)
        for _ in 0 ..< 8 {
            talk += VoiceEarTests.voice(0.8, level: 0.1) + pause
        }
        let got = VoiceEarTests.feed(
            ear, talk + VoiceEarTests.noise(2, level: 0.0001, seed: 6))
        #expect(got.said.count == 1,
                "a sentence with short pauses gave \(got.said.count)")
        let secs = got.said.first?.seconds ?? 0
        #expect(secs > 9, "the sentence was cut to \(secs)s")
    }

    @Test func anEchoOfTheFirstVoiceIsNotATurn() {
        let ear = VoiceEar(rate: VoiceEarTests.rate, maxSeconds: 30,
                           settleSeconds: 3)
        _ = VoiceEarTests.feed(ear, VoiceEarTests.noise(1.1, level: 0.0005))
        ear.reads(true)
        ear.voiceStarted()
        _ = VoiceEarTests.feed(
            ear, VoiceEarTests.noise(1.3, level: 0.0005, seed: 2)
                + VoiceEarTests.voice(0.7, level: 0.1))
        ear.reads(false)
        let after = VoiceEarTests.feed(
            ear, VoiceEarTests.noise(3, level: 0.0005, seed: 3))
        #expect(after.said.isEmpty, "the echo of the voice became a turn")
        #expect(!ear.hearing, "the echo of the voice holds the gate open")
        let reply = VoiceEarTests.feed(
            ear, VoiceEarTests.voice(1.5, level: 0.03)
                + VoiceEarTests.noise(2, level: 0.0005, seed: 4))
        #expect(reply.said.count == 1, "a reply after the echo was dropped")
    }

    private static func typing(_ seconds: Double) -> [Float] {
        var out = VoiceEarTests.noise(seconds, level: 0.0005, seed: 7)
        let click = VoiceEarTests.noise(0.02, level: 0.05, seed: 8)
        var at = Int(rate * 0.3)
        while at + click.count < out.count {
            for i in 0 ..< click.count { out[at + i] = click[i] }
            at += Int(rate * 0.25)
        }
        return out
    }

    @Test func keyClicksOverAQuietRoomAreNotSpeech() {
        let clicks = VoiceEarTests.typing(4)
        #expect(VoiceEar.activeLevel(clicks, VoiceEarTests.rate)
                >= VoiceEar.quietestTurn, "the clicks are loud enough")
        #expect(!VoiceEar.sustained(clicks, VoiceEarTests.rate))
        #expect(!VoiceEar.spoken(clicks, VoiceEarTests.rate))
        let talk = VoiceEarTests.noise(0.15, level: 0.0005)
            + VoiceEarTests.voice(2, level: 0.05)
            + VoiceEarTests.noise(0.3, level: 0.0005, seed: 2)
        #expect(VoiceEar.spoken(talk, VoiceEarTests.rate))
    }

    @Test func typingBesideTheMicrophoneIsNotATurn() {
        let ear = VoiceEar(rate: VoiceEarTests.rate, maxSeconds: 30,
                           settleSeconds: 1)
        let got = VoiceEarTests.feed(
            ear, VoiceEarTests.noise(2, level: 0.0005)
                + VoiceEarTests.typing(6)
                + VoiceEarTests.noise(2, level: 0.0005, seed: 3))
        #expect(got.said.isEmpty,
                "typing became \(got.said.count) turn(s)")
    }

    @Test func aLongSentenceIsKeptAtALowScoreAndAShortOneIsNot() {
        #expect(VoiceEar.doubt(
            "It is a humming noise in her room and hears and hates words.",
            score: -0.421, seconds: 4.9) == nil)
        #expect(VoiceEar.doubt("Stop that now.", score: -0.45,
                               seconds: 1.2) == "score")
        #expect(VoiceEar.doubt("location.", score: -0.43,
                               seconds: 0.8) == "brief")
        #expect(VoiceEar.doubt("Stop that now.", score: -0.2,
                               seconds: 1.2) == nil)
    }

    @Test func aShortPhraseIsJudgedByItsScoreAndLengthAlone() {
        #expect(VoiceEar.doubt("Thank you.", score: -0.019,
                               seconds: 1.8) == nil)
        #expect(VoiceEar.doubt("Okay.", score: -0.1,
                               seconds: 0.6) == nil)
        #expect(VoiceEar.doubt("Thank you.", score: -0.813,
                               seconds: 0.9) == "brief")
    }

    @Test func aFewWordsOverManySecondsAreDoubted() {
        #expect(VoiceEar.doubt("That's... That's...", score: -0.1,
                               seconds: 9.7) == "sparse")
        #expect(VoiceEar.doubt(
            "I want to tell you a story how you just listened for a minute.",
            score: -0.164, seconds: 7.9) == nil)
        #expect(VoiceEar.doubt("Yes, please.", score: -0.1,
                               seconds: 1.5) == nil)
    }

    @Test func aSoundAfterTheVoiceFellSilentIsNotABargeIn() {
        let ear = VoiceEar(rate: VoiceEarTests.rate, maxSeconds: 30,
                           settleSeconds: 1)
        _ = VoiceEarTests.feed(ear, VoiceEarTests.noise(1.1, level: 0.0005))
        ear.reads(true)
        ear.voiceStarted()
        _ = VoiceEarTests.feed(ear, VoiceEarTests.noise(2, level: 0.0005))
        ear.voiceStopped()
        #expect(!ear.watching)
        let cough = VoiceEarTests.feed(
            ear, VoiceEarTests.voice(1, level: 0.1)
                + VoiceEarTests.noise(1, level: 0.0005, seed: 2))
        #expect(cough.barged == 0, "a cough in the silence stopped the turn")
        #expect(cough.said.isEmpty)
        ear.voiceStarted()
        let talk = VoiceEarTests.feed(
            ear, VoiceEarTests.noise(1, level: 0.0005, seed: 3)
                + VoiceEarTests.voice(1, level: 0.1))
        #expect(talk.barged == 1, "the next sentence had no watch")
    }

    @Test func typingDoesNotStopTheVoiceAndSpeechDoes() {
        let ear = VoiceEar(rate: VoiceEarTests.rate, maxSeconds: 30,
                           settleSeconds: 1)
        _ = VoiceEarTests.feed(ear, VoiceEarTests.noise(1.1, level: 0.0005))
        ear.reads(true)
        ear.voiceStarted()
        var clicks = VoiceEarTests.noise(4, level: 0.0005, seed: 4)
        let burst = VoiceEarTests.noise(0.32, level: 0.05, seed: 5)
        var at = Int(VoiceEarTests.rate * 2)
        for i in 0 ..< burst.count where i % 1600 < 320 {
            clicks[at + i] = burst[i]
        }
        at += burst.count
        for i in 0 ..< burst.count where i % 1600 >= 320 {
            clicks[at - burst.count + i] = burst[i] * 0.02
        }
        let typed = VoiceEarTests.feed(ear, clicks)
        #expect(typed.barged == 0, "key clicks stopped the voice")
        let talk = VoiceEarTests.feed(
            ear, VoiceEarTests.voice(1, level: 0.1))
        #expect(talk.barged == 1, "speech after the clicks was not heard")
    }

    @Test func aFalseTriggerDoesNotLoseTheNextWords() {
        let ear = VoiceEar(rate: VoiceEarTests.rate, maxSeconds: 30,
                           settleSeconds: 1)
        _ = VoiceEarTests.feed(ear, VoiceEarTests.noise(1.1, level: 0.0002))
        ear.reads(true)
        ear.voiceStarted()
        let clatter = VoiceEarTests.feed(
            ear, VoiceEarTests.noise(3, level: 0.0002, seed: 2)
                + VoiceEarTests.noise(0.4, level: 0.0028, seed: 3))
        #expect(clatter.barged == 0, "a clatter at -56 dBFS stopped the voice")
        let talk = VoiceEarTests.feed(
            ear, VoiceEarTests.voice(2, level: 0.03)
                + VoiceEarTests.noise(1.5, level: 0.0002, seed: 4))
        #expect(talk.barged == 1, "the talk stopped the voice \(talk.barged)x")
        #expect(talk.said.count == 1,
                "the words after a false trigger gave \(talk.said.count)")
        #expect((talk.said.first?.seconds ?? 0) > 1.9)
    }

    @Test func aDeclinedBargeInKeepsTheWatch() {
        let ear = VoiceEar(rate: VoiceEarTests.rate, maxSeconds: 30,
                           settleSeconds: 1)
        _ = VoiceEarTests.feed(ear, VoiceEarTests.noise(1.1, level: 0.0005))
        ear.reads(true)
        ear.voiceStarted()
        let first = VoiceEarTests.feed(
            ear, VoiceEarTests.noise(2, level: 0.0005, seed: 2)
                + VoiceEarTests.voice(1, level: 0.1))
        #expect(first.barged == 1)
        #expect(!ear.watching)
        ear.declined()
        #expect(ear.watching)
        let again = VoiceEarTests.feed(
            ear, VoiceEarTests.noise(1, level: 0.0005, seed: 3)
                + VoiceEarTests.voice(1, level: 0.1))
        #expect(again.barged == 1, "no watch after a declined barge-in")
    }

    @Test func aSteadyHumIsTheRoomAndSpeechIsNot() {
        #expect(VoiceEar.steady(VoiceEarTests.noise(1, level: 0.01),
                                VoiceEarTests.rate))
        let talk = VoiceEarTests.voice(0.3, level: 0.1)
            + VoiceEarTests.noise(0.3, level: 0.0005, seed: 2)
            + VoiceEarTests.voice(0.4, level: 0.1)
        #expect(!VoiceEar.steady(talk, VoiceEarTests.rate))
    }

    @Test func aReplyRightAfterTheVoiceIsHeard() {
        let ear = VoiceEar(rate: VoiceEarTests.rate, maxSeconds: 30,
                           settleSeconds: 1)
        _ = VoiceEarTests.feed(ear, VoiceEarTests.noise(1.1, level: 0.0005))
        ear.reads(true)
        ear.voiceStarted()
        _ = VoiceEarTests.feed(ear, VoiceEarTests.noise(2, level: 0.0005))
        ear.reads(false)
        let reply = VoiceEarTests.feed(
            ear, VoiceEarTests.voice(1.5, level: 0.1)
                + VoiceEarTests.noise(1.5, level: 0.0005, seed: 3))
        #expect(reply.said.count == 1,
                "a reply at once after the voice gave \(reply.said.count)")
    }

    @Test func theFirstVoiceOfATalkSettlesLongerThanTheNext() {
        let ear = VoiceEar(rate: VoiceEarTests.rate, maxSeconds: 30,
                           settleSeconds: 3)
        ear.reads(true)
        ear.voiceStarted()
        let first = VoiceEarTests.feed(
            ear, VoiceEarTests.noise(2.5, level: 0.1))
        #expect(first.barged == 0, "a stop inside the first settle time")
        ear.reads(false)
        ear.reads(true)
        ear.voiceStarted()
        let next = VoiceEarTests.feed(
            ear, VoiceEarTests.noise(1, level: 0.0005, seed: 2)
                + VoiceEarTests.voice(1, level: 0.1))
        #expect(next.barged == 1, "the next voice did not hear the talk")
    }
}
