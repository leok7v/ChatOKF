import Foundation
import Testing
@testable import LLM

enum DraftQueue {

    static let laidSame = 4

    static func only(_ id: Int32, vocab: Int) -> Sampler {
        var sampler = Sampler(vocabSize: vocab,
                              config: SamplerConfig(temperature: 0))
        sampler.logitMask = { logits in
            for i in 0..<logits.count where i != Int(id) {
                logits[i] = -.infinity
            }
        }
        return sampler
    }

    static func masked<E: Steps>(_ e: E, _ ids: [Int32], vocab: Int,
                                 queue least: Int) -> [Int32] {
        var next = e.extend(ids)
        var given: [Int32] = []
        while given.count < 256 && e.spool.queue.count < least {
            given.append(next)
            next = e.decode(next)
        }
        #expect(e.spool.queue.count >= least, "no draft cycle left a queue")
        let forced = ids[0]
        e.sampler = only(forced, vocab: vocab)
        #expect(e.decode(next) == forced, "a queued token passed the mask")
        #expect(e.pos == ids.count + given.count + 1,
                "the engine kept rows of the dropped queue")
        e.sampler = nil
        return given + [next, forced]
    }

    static func tail<E: Steps>(_ e: E, after token: Int32,
                               count: Int) -> [Int32] {
        var out: [Int32] = []
        var next = token
        while out.count < count {
            next = e.decode(next)
            out.append(next)
        }
        return out
    }

    static func check<E: Steps>(_ e: E, _ ids: [Int32], vocab: Int,
                                queue least: Int) {
        e.reset()
        let laid = masked(e, ids, vocab: vocab, queue: least)
        let forced = laid[laid.count - 1]
        let drafted = tail(e, after: forced, count: 8)
        e.setSpeculation(false)
        e.reset()
        _ = e.extend(ids + laid.dropLast())
        let plain = tail(e, after: forced, count: 8)
        let same = zip(drafted, plain).prefix { a, b in a == b }.count
        #expect(same >= laidSame, "\(drafted) against \(plain)")
    }
}
