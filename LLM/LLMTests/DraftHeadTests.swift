import Foundation
import Metal
import Testing
@testable import LLM

@Suite(.serialized)
struct DraftHeadTests {

    typealias Place = (Int32, Int32, Int32)

    static let pad: Int32 = 7
    static let soft = 24
    static let text: [Int32] = [1, 450, 2793, 310, 3444]
    static let tail: [Int32] = [338, 263, 4272, 297]
    static let ids = text + [Int32](repeating: pad, count: soft) + tail

    static func embedding(_ m: QwenModel, _ id: Int32) -> [Float] {
        var row = [Float](repeating: 0, count: m.cfg.nEmbd)
        row.withUnsafeMutableBufferPointer { b in
            QB.dequant(m.tokEmbd, row: Int(id), count: b.count,
                       into: b.baseAddress!)
        }
        Hadamard.gathered(&row, m.tokEmbd, m.hadamard)
        return row
    }

    static func picture(_ m: QwenModel) -> SoftSpan {
        SoftSpan(placeholder: pad, ids: [Int32](repeating: pad, count: soft),
                 features: (0 ..< soft).flatMap { k in
                     embedding(m, Int32(1000 + 7 * k))
                 }, grid: (h: 8, w: 12))
    }

    static func run(_ ctx: MetalContext, _ body: (MetalEnc) -> Void) {
        let cb = GPUGate.encoded(ctx, body)
        cb.commit()
        cb.waitUntilCompleted()
    }

    static func cells(_ p: MetalKVPool,
                      _ row: Int) -> UnsafeMutablePointer<Float16> {
        p.kPages[row / p.P].contents().assumingMemoryBound(to: Float16.self)
            + (row % p.P) * p.kvDim
    }

    static func keys(_ p: MetalKVPool, _ rows: Range<Int>) -> [[Float]] {
        rows.map { r in
            let at = cells(p, r)
            return (0 ..< p.kvDim).map { i in Float(at[i]) }
        }
    }

    static func turned(_ ctx: MetalContext, _ rows: [[Float]],
                       _ places: [Place], _ s: KeyShape) -> [[Float]] {
        let x = ctx.makeF32(rows.flatMap { row in row })
        let at = ctx.makeU32(3 * rows.count)
        for (k, p) in places.enumerated() {
            let cell = at.u32(3 * rows.count)
            cell[3 * k] = UInt32(p.0)
            cell[3 * k + 1] = UInt32(p.1)
            cell[3 * k + 2] = UInt32(p.2)
        }
        run(ctx) { f in
            f.row(.ropeMropeBatch, [x, at],
                  [s.headDim, s.heads, s.nRot, Kernels.bits(s.base),
                   rows.count], grid: rows.count * s.heads * (s.nRot / 2))
        }
        let wide = s.headDim * s.heads
        let all = Array(x.f32(rows.count * wide))
        return rows.indices.map { r in
            Array(all[r * wide ..< (r + 1) * wide])
        }
    }

    static func apart(_ got: [[Float]], _ want: [[Float]]) -> [Float] {
        zip(got, want).map { a, b in
            let gap = zip(a, b).reduce(Float(0)) { sum, pair in
                sum + (pair.0 - pair.1) * (pair.0 - pair.1)
            }
            let size = b.reduce(Float(0)) { sum, v in sum + v * v }
            return (gap / max(size, 1e-12)).squareRoot()
        }
    }

    static func off(_ gaps: [Float], past limit: Float) -> [String] {
        gaps.enumerated().filter { _, gap in !(gap <= limit) }
            .map { row, gap in "row \(row) is \(gap) apart" }
    }

    struct Fed {
        let row: [Float]
        let hidden: [Float]
        let place: Place
    }

    static func laid<E: Steps>(_ e: E, _ plan: SoftPlan, _ span: SoftSpan,
                               _ each: (Int) -> Void,
                               after: (Int) -> Void) {
        e.reset()
        e.resume()
        #expect(e.begin(ids, soft: [span]))
        for i in ids.indices {
            each(i)
            #expect(e.lay(ids, at: i, most: 1) { _, _ in nil } == 1)
            after(i)
        }
        e.close(ids[...], at: 0)
    }

    private static func wanted(_ e: QwenMetalEngine,
                               _ fed: [Fed]) -> [[Float]] {
        let c = e.cfg
        let head = QwenMetalMTP(e.model, e.model.mtp!, ctx: e.ctx,
                                pageP: e.pageP)
        let s = QwenMTPSeedScratch(ctx: e.ctx, cfg: c, N: 1)
        for one in fed {
            let x = e.ctx.makeF32(one.row), prev = e.ctx.makeF32(one.hidden)
            run(e.ctx) { f in
                head.encodeSeedInput(f, x: x, N: 1, s)
                head.encodeSeed(f, hidden: prev, prev: prev, N: 1, basePos: 0,
                                s)
            }
        }
        return turned(e.ctx, keys(head.pool, 0 ..< fed.count),
                      fed.map { one in one.place },
                      KeyShape(headDim: c.headDim, heads: c.nHeadKV,
                               nRot: c.nRot, base: c.ropeBase, eps: c.eps))
    }

    private static func cycled(_ e: QwenMetalEngine, _ token: Int32,
                               _ place: Int32) throws -> [Fed] {
        let first = Fed(row: embedding(e.model, token),
                        hidden: e.bookmark().prev,
                        place: (place, place, place))
        let mark = e.mark()
        _ = try #require(e.verify(token, []))
        #expect(e.keep(1))
        let after = e.bookmark().prev
        e.back(mark)
        let drafts = try #require(e.verify(token, []))
        #expect(e.keep(2))
        return [first, Fed(row: embedding(e.model, drafts[0]), hidden: after,
                           place: (place + 1, place + 1, place + 1))]
    }

    @Test(.enabled(if: draftedGgufPath != nil))
    func theHeadOfQwenTurnsItsKeysAtThePlacesOfTheTrunk() throws {
        let chat = try QwenMetalChat(ggufPath: draftedGgufPath!)
        let e = chat.engine, n = e.cfg.nEmbd
        e.loadMTP(drafts: 1)
        let span = DraftHeadTests.picture(e.model)
        let plan = SoftPlan(DraftHeadTests.ids, [span],
                            merge: try #require(e.visionMerge), base: 0,
                            shift: 0)
        #expect(plan.shift < -8, "the picture moves no position")
        var fed: [Fed] = []
        DraftHeadTests.laid(e, plan, span, { i in
            let row = plan.feature(i, width: n).map { cut in Array(cut) }
            fed.append(Fed(
                row: row ?? DraftHeadTests.embedding(
                    e.model, DraftHeadTests.ids[i]),
                hidden: e.bookmark().prev, place: plan.places[i]))
        }, after: { _ in })
        let at = Int32(e.pos + plan.shift)
        fed.append(Fed(row: DraftHeadTests.embedding(e.model, 2000),
                       hidden: e.bookmark().prev, place: (at, at, at)))
        #expect(e.single(2000) != nil)
        #expect(e.fuses, "the head is out of step with the trunk")
        fed += try DraftHeadTests.cycled(e, 3000, at + 1)
        let pool = try #require(e.stores[-1])
        #expect(pool.len == fed.count)
        let want = DraftHeadTests.wanted(e, fed)
        let gaps = DraftHeadTests.apart(
            DraftHeadTests.keys(pool, 0 ..< fed.count), want)
        print("DRAFT-HEAD qwen, one row a chunk: \(gaps)")
        #expect(DraftHeadTests.off(gaps, past: 0.02).isEmpty,
                "\(DraftHeadTests.off(gaps, past: 0.02))")
        e.reset()
        _ = e.extend(DraftHeadTests.ids, soft: [span])
        let count = DraftHeadTests.ids.count
        let wide = DraftHeadTests.apart(
            DraftHeadTests.keys(pool, 0 ..< count), Array(want[..<count]))
        print("DRAFT-HEAD qwen, one chunk: \(wide)")
        #expect(DraftHeadTests.off(wide, past: 0.25).isEmpty,
                "\(DraftHeadTests.off(wide, past: 0.25))")
    }

    @Test(.enabled(if: TensorKernelTests.qwen4 != nil))
    func theHeadOfQwen4TurnsItsKeysAtTheTimesOfTheTrunk() throws {
        let chat = try Qwen4Chat(ggufPath: TensorKernelTests.qwen4!)
        let e = try Qwen4MetalEngine(chat.engine.model, ahead: 0)
        e.visionMerge = chat.engine.visionMerge
        let s = try #require(try DraftShape(e.model.gguf))
        let head = try DFlashMetal(e.model.gguf, s, ctx: e.ctx,
                                   embed: e.model.tokEmbd,
                                   head: e.model.output)
        let span = DraftHeadTests.picture(e.model)
        let plan = SoftPlan(DraftHeadTests.ids, [span],
                            merge: try #require(e.visionMerge), base: 0,
                            shift: 0)
        let copied = {
            DraftHeadTests.run(e.ctx) { f in
                head.inject(f, feats: e.feats!, rows: 1, pos: 0, serial: true)
            }
        }
        DraftHeadTests.laid(e, plan, span, { _ in }, after: { _ in copied() })
        let at = Int32(e.pos + plan.shift)
        #expect(e.single(2000) != nil)
        copied()
        let shape = KeyShape(headDim: s.hd, heads: s.kv, nRot: s.hd,
                             base: s.base, eps: s.eps)
        let count = e.pos
        for il in 0 ..< s.layers {
            let got = try #require(e.stores[1000 + il])
            let own = try #require(head.stores[1000 + il])
            let want = DraftHeadTests.turned(
                e.ctx, DraftHeadTests.keys(own, 0 ..< count),
                plan.places.map { p in (p.0, p.0, p.0) } + [(at, at, at)],
                shape)
            let gaps = DraftHeadTests.apart(
                DraftHeadTests.keys(got, 0 ..< count), want)
            print("DRAFT-HEAD qwen4 layer \(il): \(gaps)")
            #expect(DraftHeadTests.off(gaps, past: 0.02).isEmpty,
                    "layer \(il): \(DraftHeadTests.off(gaps, past: 0.02))")
            for (r, row) in want.enumerated() {
                let cell = DraftHeadTests.cells(own, r)
                for i in row.indices { cell[i] = Float16(row[i]) }
            }
        }
        _ = e.draft(3000)
        _ = head.draft(3000, pos0: count + plan.shift, e.work,
                       serial: false)
        for il in 0 ..< s.layers {
            let gaps = DraftHeadTests.apart(
                DraftHeadTests.keys(e.stores[1000 + il]!,
                                    count ..< count + s.block),
                DraftHeadTests.keys(head.stores[1000 + il]!,
                                    count ..< count + s.block))
            print("DRAFT-HEAD qwen4 block, layer \(il): \(gaps)")
            #expect(DraftHeadTests.off(gaps, past: 0.05).isEmpty,
                    "block \(il): \(DraftHeadTests.off(gaps, past: 0.05))")
        }
    }

    private static func end(_ e: QwenMetalEngine) -> Int {
        let b = e.bookmark()
        return b.specOrigin + (b.drafter?.len ?? 0)
    }

    private static func ready(_ drafts: Int) throws
        -> (engine: QwenMetalEngine, next: Int32) {
        let chat = try QwenMetalChat(ggufPath: draftedGgufPath!)
        chat.engine.loadMTP(drafts: drafts)
        chat.engine.reset()
        let next = chat.engine.extend(chat.tokenizer.encode(
            QwenMetalEngineTests.prompts[0], addSpecial: true))
        return (chat.engine, next)
    }

    @Test(.enabled(if: draftedGgufPath != nil))
    func aFaultedCycleLeavesTheHeadOfQwenAtThePosition() async throws {
        let (e, next) = try DraftHeadTests.ready(2)
        let mark = e.mark()
        let want = try #require(e.verify(next, []))
        e.back(mark)
        let none = await EngineFaults.staged { e.verify(next, []) }
        #expect(none == nil)
        #expect(DraftHeadTests.end(e) == e.pos,
                "the head kept the rows of the faulted cycle")
        #expect(e.fuses, "the head drafts no more after a faulted cycle")
        _ = e.admit(1)
        #expect(e.verify(next, []) == want)
    }

    @Test(.enabled(if: draftedGgufPath != nil))
    func aFaultedTokenLeavesTheHeadOfQwenAtThePosition() async throws {
        let (e, next) = try DraftHeadTests.ready(1)
        let none = await EngineFaults.staged { e.single(next) }
        #expect(none == nil)
        #expect(DraftHeadTests.end(e) == e.pos,
                "the head kept the row of the faulted token")
    }

    @Test(.enabled(if: draftedGgufPath != nil))
    func aFaultedTokenLeavesTheSeedOfTheHeadOfQwen() async throws {
        let (e, next) = try DraftHeadTests.ready(1)
        let before = e.bookmark().prev
        let none = await EngineFaults.staged { e.single(next) }
        #expect(none == nil)
        #expect(before.contains { v in v != 0 })
        #expect(e.bookmark().prev == before,
                "the seed is the hidden of the faulted token")
    }

    @Test(needsGemmaMTPWeights)
    func aDroppedQueueLeavesTheSeedOfTheLastRowOfGemma() throws {
        let path = try #require(gemmaMTPGgufPath)
        let e = try Gemma4MetalEngine(Gemma4Model(path: path), drafts: 3)
        let first = e.extend((0 ..< 24).map { i in Int32(1000 + i * 37) })
        let mark = e.mark()
        _ = try #require(e.verify(first, [7, 8]))
        #expect(e.keep(1))
        let want = e.hidden()
        e.back(mark)
        _ = try #require(e.verify(first, [7, 8]))
        #expect(e.keep(3))
        #expect(e.hidden() != want)
        #expect(e.retract(queued: 2) == .cleared)
        #expect(e.pos == 25)
        #expect(e.hidden() == want, "the seed is the hidden of a cut row")
    }

    @Test(.enabled(if: draftedGgufPath != nil))
    func aPictureFeedOfQwenThatStopsEarlyKeepsTheShiftOfItsRows()
        async throws {
        let e = try QwenMetalChat(ggufPath: draftedGgufPath!).engine
        _ = try #require(e.visionMerge)
        await EngineFaults.softFeed(e, DraftHeadTests.ids,
                                    DraftHeadTests.picture(e.model)) {
            e.bookmark().ropeShift
        }
    }

    @Test(.enabled(if: TensorKernelTests.qwen4 != nil))
    func aPictureFeedOfQwen4ThatStopsEarlyKeepsTheShiftOfItsRows()
        async throws {
        let e = try Qwen4Chat(ggufPath: TensorKernelTests.qwen4!).engine
        _ = try #require(e.visionMerge)
        await EngineFaults.softFeed(e, DraftHeadTests.ids,
                                    DraftHeadTests.picture(e.model)) {
            e.bookmark().ropeShift
        }
    }

    private static func failsSecond(_ seed: UInt64) -> Bool {
        var dice = SplitMix(seed)
        return dice.next() >= 0.5 && dice.next() < 0.5
    }

    @Test(needsGemmaMTPWeights)
    func aFaultedCycleLeavesTheSeedOfTheHeadOfGemma() throws {
        let path = try #require(gemmaMTPGgufPath)
        let e = try Gemma4MetalEngine(Gemma4Model(path: path), drafts: 3)
        let first = e.extend((0 ..< 24).map { i in Int32(1000 + i * 37) })
        let mark = e.mark()
        let seed = e.hidden(), drafts = e.draft(first)
        let dice = (1 ..< 99).first { s in DraftHeadTests.failsSecond(s) }
        GPUGate.shared.simulate(thermal: nil, faultRate: 0.5, seed: dice!)
        let none = e.verify(first, [7, 8])
        GPUGate.shared.simulate(thermal: nil, faultRate: 0)
        #expect(none == nil)
        e.back(mark)
        #expect(e.hidden() == seed,
                "the seed is the hidden of the faulted cycle")
        #expect(e.draft(first) == drafts)
    }
}
