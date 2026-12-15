import Foundation
import Testing
@testable import LLM

struct InklingTests {

    static let file = NSString(
        string: "~/huggingface.co/unsloth/Inkling-2-Mini-GGUF/"
            + "Inkling-2-Mini-UD-Q4_K_M.gguf").expandingTildeInPath

    @Test func theScaleByteDecodesAsUnsignedE4M3Halved() {
        #expect(NVFP4.scale(0) == 0)
        #expect(NVFP4.scale(0x7F) == 0)
        #expect(NVFP4.scale(0x38) == 0.5)
        #expect(NVFP4.scale(0x3C) == 0.75)
        #expect(NVFP4.scale(0x04) == 0.00390625)
        #expect(NVFP4.scale(0x40) == 1)
    }

    private static func block() -> [UInt8] {
        var out = [UInt8](repeating: 0, count: NVFP4.blockBytes)
        out[0] = 0x38
        out[1] = 0x40
        out[2] = 0
        out[3] = 0x38
        out[4] = 0x91
        out[4 + 8] = 0x7F
        out[4 + 16] = 0x55
        out[4 + 24 + 7] = 0xF3
        return out
    }

    @Test func aBlockDecodesByNibbleAndSubBlock() {
        let bytes = InklingTests.block()
        var out = [Float](repeating: -99, count: NVFP4.qk)
        bytes.withUnsafeBytes { p in
            NVFP4.dequant(p.baseAddress!, count: NVFP4.qk, into: &out)
        }
        #expect(out[0] == 0.5)
        #expect(out[8] == -0.5)
        #expect(out[16] == -12)
        #expect(out[24] == 12)
        #expect(out[32] == 0 && out[40] == 0)
        #expect(out[48 + 7] == 1.5)
        #expect(out[48 + 15] == -6)
        #expect(out[1] == 0 && out[63] == -6)
    }

    @Test func aBlockDotEqualsTheDotOfTheDecodedBlock() {
        let bytes = InklingTests.block()
        let x = (0..<NVFP4.qk).map { i in Float(i % 7) - 3 }
        var decoded = [Float](repeating: 0, count: NVFP4.qk)
        var dot: Float = 0
        bytes.withUnsafeBytes { p in
            NVFP4.dequant(p.baseAddress!, count: NVFP4.qk, into: &decoded)
            dot = x.withUnsafeBufferPointer { xb in
                NVFP4.blockDot(p.baseAddress!, xb.baseAddress!, 0)
            }
        }
        #expect(dot == InklingEngine.dot(decoded, x))
        #expect(GGUF.rowByteCount(.nvfp4, 2 * NVFP4.qk) == 72)
    }

    @Test func aRowOverTheLimitIsScaledDownAndAShortOneIsKept() {
        var x: [Float] = [3, 4, 0.3, 0.4]
        InklingEngine.clip(&x, rows: 2, scale: nil, limit: 1)
        #expect(abs(x[0] - 0.6) < 1e-6 && abs(x[1] - 0.8) < 1e-6)
        #expect(x[2] == 0.3 && x[3] == 0.4)
        var y: [Float] = [1, 1]
        InklingEngine.clip(&y, rows: 1, scale: [3, 4], limit: 10)
        #expect(y == [3, 4])
    }

    @Test func theDepthMixOfOneStateIsThatStateAtUnitMeanSquare() {
        let cur: [Float] = [2, -2, 2, -2]
        let one = InklingEngine.mix([], cur, [[1, 0, 0, 0]])[0]
        for i in 0..<4 { #expect(abs(one[i] - cur[i] / 2) < 1e-5) }
        let far: [Float] = [0, 0, 0, 8]
        let two = InklingEngine.mix([far], cur, [[40, 0, 0, 0]])[0]
        #expect(two[0] > 0.99, "the query did not pick the matching state")
    }

    static func looped(from start: Int, to end: Int,
                       block: Int) -> InklingConfig {
        InklingConfig(
            nLayer: 24, nEmbd: 8, nHead: 3, nHeadKV: 1, headDim: 2,
            nExpert: 2, nExpertUsed: 1, nFFExp: 4, loopStart: start,
            loopEnd: end, loopCount: 3, gateRank: 1, block: block, taps: 4,
            window: 8, nRel: 2, relExtent: 2,
            full: [Bool](repeating: false, count: 24), eps: 1e-6,
            qkClip: 1, relClip: 1, logFloor: 1, logAlpha: 0, expertScale: 1,
            situBeta: 1, situLinear: 0, softcap: 0, nVocab: 4,
            nVocabPadded: 4)
    }

    @Test func aLoopPassBanksItsBlocksButTheFirst() {
        #expect(InklingTests.looped(from: 6, to: 18, block: 6).banked == 1)
        #expect(InklingTests.looped(from: 6, to: 24, block: 6).banked == 2)
        #expect(InklingTests.looped(from: 6, to: 18, block: 4).banked == 2)
    }

    @Test func theMetalEngineGivesTheLayerOutputsOfTheCPUEngine() throws {
        if FileManager.default.fileExists(atPath: InklingTests.file),
           MetalContext.supported {
            let ids: [Int32] = [371, 151451, 149879]
            var want: [Int: Double] = [:]
            var got: [Int: Double] = [:]
            let cpu = try InklingEngine(path: InklingTests.file)
            cpu.tap = { name, slot, x in
                if name == "l_out" {
                    want[slot, default: 0] += x.reduce(0) { s, v in
                        s + Double(v)
                    }
                }
            }
            let gpu = try InklingMetal(path: InklingTests.file, capacity: 16)
            gpu.tap = { name, slot, x in
                if name == "l_out" {
                    got[slot, default: 0] += x.reduce(0) { s, v in
                        s + Double(v)
                    }
                }
            }
            let a = cpu.extend(ids)
            let b = gpu.extend(ids)
            #expect(a == b)
            #expect(want.count == 48 && got.count == 48)
            for slot in 0..<48 {
                let w = want[slot] ?? 0
                let g = got[slot] ?? .infinity
                #expect(abs(w - g) < 0.01 + 1e-4 * abs(w),
                        "slot \(slot): the CPU sums \(w), Metal \(g)")
            }
            gpu.tap = nil
            let again = gpu.bookmark()
            let next = gpu.decode(a)
            gpu.restore(again)
            #expect(gpu.decode(a) == next, "a restore changed the answer")
        }
    }

    @Test func aBatchGivesTheLayerOutputsOfOneTokenAtATime() throws {
        if FileManager.default.fileExists(atPath: InklingTests.file),
           MetalContext.supported {
            let ids: [Int32] = [371, 151451, 149879, 151194, 149884,
                                152717, 13, 371, 151451, 149879, 155345]
            var sums: [[Int: Double]] = []
            var nexts: [Int32] = []
            for width in [1, 4, InklingMetal.widest] {
                let engine = try InklingMetal(path: InklingTests.file,
                                              capacity: 16)
                engine.width = width
                var sum: [Int: Double] = [:]
                engine.tap = { name, slot, x in
                    if name == "l_out" {
                        sum[slot, default: 0] += x.reduce(0) { s, v in
                            s + Double(v)
                        }
                    }
                }
                nexts.append(engine.extend(ids))
                sums.append(sum)
            }
            #expect(nexts[0] == nexts[1] && nexts[0] == nexts[2])
            for slot in 0..<48 {
                let one = sums[0][slot] ?? 0
                let four = sums[1][slot] ?? .infinity
                #expect(abs(one - four) < 0.01 + 1e-4 * abs(one),
                        "slot \(slot): \(one) alone, \(four) by four")
            }
        }
    }

    @Test func aBatchGroupedByExpertGivesTheValuesOfOneTokenAtATime()
        throws {
        if FileManager.default.fileExists(atPath: InklingTests.file),
           MetalContext.supported {
            let head: [Int32] = [371, 151451, 149879, 151194, 149884,
                                 152717, 13, 371]
            let ids = (0..<5).flatMap { _ in head }
            var sums: [[Int: Double]] = []
            var nexts: [Int32] = []
            for width in [1, ids.count] {
                let engine = try InklingMetal(
                    path: InklingTests.file, capacity: ids.count + 8,
                    batch: ids.count)
                engine.width = width
                engine.exact = true
                var sum: [Int: Double] = [:]
                engine.tap = { name, slot, x in
                    if name == "l_out" {
                        sum[slot, default: 0] += x.reduce(0) { s, v in
                            s + Double(v)
                        }
                    }
                }
                nexts.append(engine.extend(ids))
                sums.append(sum)
            }
            #expect(ids.count >= InklingMetal.grouping)
            #expect(nexts[0] == nexts[1])
            for slot in 0..<48 {
                let one = sums[0][slot] ?? 0
                let all = sums[1][slot] ?? .infinity
                #expect(abs(one - all) < 0.05 + 1e-4 * abs(one),
                        "slot \(slot): \(one) alone, \(all) in one batch")
            }
        }
    }

    @Test func theTilesOfInklingGiveTheProductsOfTheOracle() throws {
        if FileManager.default.fileExists(atPath: InklingTests.file),
           MetalContext.supported {
            let g = try GGUF(path: InklingTests.file)
            let ctx = try MetalContext(g)
            let plain = try MetalContext(g, tensor: false)
            let whole = try g.tensor("blk.0.ffn_down_exps.weight")
            let views = try [
                InklingModel.expert(whole, 3),
                g.tensor("blk.0.attn_k.weight"),
            ]
            for t in views {
                let k = t.dims[0]
                let m = t.dims[1]
                var seed: UInt64 = 0x9E37_79B9_7F4A_7C15
                let x = (0..<(130 * k)).map { _ -> Float in
                    seed = seed &* 6364136223846793005 &+ 1442695040888963407
                    return Float(Int32(truncatingIfNeeded: seed >> 33))
                        / Float(1 << 31)
                }
                for n in [2, 40, 130] {
                    var want = [Float](repeating: 0, count: n * m)
                    var one = [Float](repeating: 0, count: m)
                    for r in 0..<n {
                        GQ.matvec(t, x: Array(x[(r * k)..<((r + 1) * k)]),
                                  out: &one)
                        for i in 0..<m { want[r * m + i] = one[i] }
                    }
                    let runs: [(MetalContext, Bool, Float)] = [
                        (plain, true, 1e-4), (plain, false, 0.05),
                        (ctx, false, 0.05),
                    ]
                    for (context, exact, limit) in runs {
                        let xb = context.makeF32(Array(x.prefix(n * k)))
                        let ob = context.makeF32(n * m)
                        let cb = context.queue.makeCommandBuffer()!
                        let e = cb.makeComputeCommandEncoder()!
                        MetalEnc(ctx: context, e: e).gemm(
                            t, X: xb, out: ob,
                            off: context.window(UInt64(t.base - g.map)),
                            N: n, exact: exact)
                        e.endEncoding()
                        cb.commit()
                        cb.waitUntilCompleted()
                        let got = ob.f32(n * m)
                        var worst: Float = 0
                        var scale: Float = 0
                        for i in 0..<(n * m) {
                            worst = max(worst, abs(got[i] - want[i]))
                            scale = max(scale, abs(want[i]))
                        }
                        let note = "\(t.type) N \(n) exact \(exact): "
                            + "\(worst) of \(scale)"
                        #expect(worst <= limit * scale, "\(note)")
                    }
                }
            }
        }
    }

    @Test func aRewindToTheMarkFindsItsWindowAfterALongReply() throws {
        if FileManager.default.fileExists(atPath: InklingTests.file),
           MetalContext.supported {
            let engine = try InklingMetal(path: InklingTests.file,
                                          capacity: 4096, batch: 64)
            var seed: UInt64 = 0x9E37_79B9_7F4A_7C15
            let draw = { (count: Int) -> [Int32] in
                (0..<count).map { _ in
                    seed = seed &* 6364136223846793005
                        &+ 1442695040888963407
                    return Int32((seed >> 33) % UInt64(engine.cfg.nVocab))
                }
            }
            let first = engine.extend(draw(engine.cfg.window + 500))
            let mark = engine.bookmark()
            engine.retain(from: engine.pos)
            let write = { () -> [Float] in
                var next = first
                for _ in 0..<3 { next = engine.decode(next) }
                return engine.logits()
            }
            let before = write()
            _ = engine.extend(draw(400))
            engine.restore(mark)
            let after = write()
            var worst: Float = 0
            for i in 0..<before.count {
                worst = max(worst, abs(before[i] - after[i]))
            }
            #expect(worst < 1e-3, "the logits moved by \(worst)")
        }
    }

    static func copyPrompt() throws -> [Int32] {
        let url = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent().deletingLastPathComponent()
            .appendingPathComponent("fixtures/pplit/pplit-corpus.txt")
        let text = try String(contentsOf: url, encoding: .utf8)
        let ids = try InklingGate.tokenize(path: InklingTests.file, text)
        let head = Array(ids.prefix(600))
        return head + head.prefix(100)
    }

    static func write(_ engine: InklingMetal, _ ids: [Int32], count: Int,
                      dropAt: Int? = nil) -> [Int32] {
        var next = engine.extend(ids)
        var out: [Int32] = []
        var dropped = dropAt == nil
        while out.count < count {
            out.append(next)
            if !dropped, engine.queued > 0, out.count >= dropAt ?? 0 {
                engine.dropQueued()
                dropped = engine.pos == ids.count + out.count - 1
            }
            next = engine.decode(next)
        }
        return dropped ? out : []
    }

    @Test func aLookupDraftWritesTheTokensOfThePlainDecode() throws {
        if FileManager.default.fileExists(atPath: InklingTests.file),
           MetalContext.supported {
            let ids = try InklingTests.copyPrompt()
            let plain = try InklingMetal(path: InklingTests.file,
                                         capacity: 2048)
            let want = InklingTests.write(plain, ids, count: 256)
            let drafted = try InklingMetal(path: InklingTests.file,
                                           capacity: 2048)
            drafted.loadLookup(NgramLookup(longest: InklingChat.drafts))
            let got = InklingTests.write(drafted, ids, count: 256)
            let turn = drafted.drainSpecTurn()
            #expect(got == want)
            #expect((turn?.accepted ?? 0) > 0, "no draft was accepted")
            let cut = try InklingMetal(path: InklingTests.file,
                                       capacity: 2048)
            cut.loadLookup(NgramLookup(longest: InklingChat.drafts))
            let after = InklingTests.write(cut, ids, count: 256, dropAt: 3)
            #expect(after == want, "a dropped queue moved the decode")
        }
    }

    @Test func aMaskSetInsideADraftCycleAppliesToTheNextToken() throws {
        if FileManager.default.fileExists(atPath: InklingTests.file),
           MetalContext.supported {
            let ids = try InklingTests.copyPrompt()
            let engine = try InklingMetal(path: InklingTests.file,
                                          capacity: 2048)
            engine.loadLookup(NgramLookup(longest: InklingChat.drafts))
            _ = DraftQueue.masked(engine, ids, vocab: engine.cfg.nVocab,
                                  queue: 3)
        }
    }

    static let head = NSString(
        string: "~/huggingface.co/unsloth/Inkling-2-Mini-GGUF/dspark/"
            + "dspark-Inkling-2-Mini-Q8_0-mainline.gguf")
        .expandingTildeInPath

    static var headed: Bool {
        FileManager.default.fileExists(atPath: InklingTests.file)
            && FileManager.default.fileExists(atPath: InklingTests.head)
            && MetalContext.supported
    }

    @Test func aDraftOfTheHeadWritesTheTokensOfThePlainDecode() throws {
        if InklingTests.headed {
            let ids = Array(try InklingTests.copyPrompt().prefix(300))
            let plain = try InklingMetal(path: InklingTests.file,
                                         capacity: 1024)
            let want = InklingTests.write(plain, ids, count: 96)
            for narrowed in [0, MetalEnc.narrowMax] {
                let drafted = try InklingMetal(path: InklingTests.file,
                                               capacity: 1024)
                try drafted.loadHead(path: InklingTests.head, drafts: 3)
                drafted.narrowed = narrowed
                let got = InklingTests.write(drafted, ids, count: 96)
                let turn = drafted.drainSpecTurn()
                #expect(got == want, "narrow kernels to \(narrowed)")
                #expect((turn?.accepted ?? 0) > 0, "no draft was accepted")
            }
            let cut = try InklingMetal(path: InklingTests.file,
                                       capacity: 1024)
            try cut.loadHead(path: InklingTests.head, drafts: 3)
            let after = InklingTests.write(cut, ids, count: 96, dropAt: 3)
            #expect(after == want, "a dropped queue moved the decode")
        }
    }

    @Test func aDraftOfTheHeadLeavesTheWidthOfTheLookup() throws {
        if InklingTests.headed {
            let ids = Array(try InklingTests.copyPrompt().prefix(300))
            let engine = try InklingMetal(path: InklingTests.file,
                                          capacity: 1024)
            let lookup = NgramLookup(longest: InklingChat.drafts)
            engine.loadLookup(lookup)
            try engine.loadHead(path: InklingTests.head, drafts: 3)
            _ = InklingTests.write(engine, ids, count: 96)
            let turn = engine.drainSpecTurn()
            #expect((turn?.cycles ?? 0) > 1, "one draft cycle or none")
            #expect((turn?.accepted ?? 0) < (turn?.drafted ?? 0),
                    "each draft of the head was accepted whole")
            #expect(lookup.current == lookup.longest,
                    "a draft of the head moved the width of the lookup")
        }
    }

    @Test func aTurnDraftedByTheHeadLeavesTheNextTurnAsThePlainDecode()
        throws {
        if InklingTests.headed {
            let ids = Array(try InklingTests.copyPrompt().prefix(300))
            let plain = try InklingMetal(path: InklingTests.file,
                                         capacity: 1024)
            let want = InklingTests.twoTurns(plain, ids)
            let drafted = try InklingMetal(path: InklingTests.file,
                                           capacity: 1024)
            try drafted.loadHead(path: InklingTests.head, drafts: 3)
            let got = InklingTests.twoTurns(drafted, ids)
            let turn = drafted.drainSpecTurn()
            #expect((turn?.cycles ?? 0) > 1, "one draft cycle or none")
            #expect(got[0] == want[0], "turn 1 differs")
            #expect(got[1] == want[1], "turn 2 differs")
            #expect(drafted.pos == plain.pos)
        }
    }

    @Test func aHeadThatDoesNotFitIsRefusedAndNotTrapped() throws {
        if InklingTests.headed {
            let engine = try InklingMetal(path: InklingTests.file,
                                          capacity: 16)
            let g = try GGUF(path: InklingTests.head)
            let c = try InklingDraft.config(g, engine.model)
            let lead = InklingDraft.lead(g) ?? ""
            let width = engine.model.output.dims[0]
            #expect(InklingDraftMetal.misfit(g, c, lead: lead, drafts: 3,
                                             width: width) == nil)
            let many = InklingDraftMetal.misfit(g, c, lead: lead,
                                                drafts: c.block, width: width)
            #expect(many?.contains("drafts") == true, "\(many ?? "nil")")
            let gone = InklingDraftMetal.misfit(g, c, lead: "nope.",
                                                drafts: 3, width: width)
            #expect(gone?.contains("no tensor") == true, "\(gone ?? "nil")")
            #expect(throws: (any Error).self) {
                try engine.loadHead(path: InklingTests.head, drafts: c.block)
            }
        }
    }

    @Test func theHeadOnMetalDraftsTheTokensOfTheCPUHead() throws {
        if InklingTests.headed {
            let ids = Array(try InklingTests.copyPrompt().prefix(40))
            let report = try InklingDraftGate.metal(
                trunkPath: InklingTests.file, headPath: InklingTests.head,
                ids: ids, depth: 3, every: 8, rounds: 1)
            #expect(report.contains("the same 3 tokens 4 of 4"),
                    "\(report)")
        }
    }

    static func said(_ engine: InklingMetal, from first: Int32,
                     count: Int) -> [Int32] {
        var next = first
        var out: [Int32] = []
        for _ in 0..<count {
            out.append(next)
            next = engine.decode(next)
        }
        engine.dropQueued()
        return out
    }

    @Test func theHeadDraftsOnAContextFromItsStateFile() throws {
        if InklingTests.headed {
            let ids = Array(try InklingTests.copyPrompt().prefix(1300))
            let dir = FileManager.default.temporaryDirectory
                .appendingPathComponent("inkling-head-\(UUID().uuidString)")
            var first: Int32 = 0
            var want: [Int32] = []
            do {
                let whole = try InklingMetal(path: InklingTests.file,
                                             capacity: 2048, batch: 64)
                try whole.loadHead(path: InklingTests.head, drafts: 3)
                first = whole.extend(ids)
                try whole.export(dir)
                want = InklingTests.said(whole, from: first, count: 48)
                #expect((whole.drainSpecTurn()?.accepted ?? 0) > 0)
            }
            let back = try InklingMetal(path: InklingTests.file,
                                        capacity: 2048, batch: 64)
            try back.loadHead(path: InklingTests.head, drafts: 3)
            try back.attach(dir)
            #expect(back.pos == ids.count)
            let got = InklingTests.said(back, from: first, count: 48)
            let turn = back.drainSpecTurn()
            #expect(got == want)
            #expect((turn?.accepted ?? 0) > 0,
                    "the head did not draft on the context from the file")
            try? FileManager.default.removeItem(
                at: dir.appendingPathComponent("head"))
            try back.attach(dir)
            #expect(back.pos == 0,
                    "a state with no head file is an empty context")
            try? FileManager.default.removeItem(at: dir)
        }
    }

    @Test func aStateWrittenAfterARewindHoldsTheHead() throws {
        if InklingTests.headed {
            let ids = Array(try InklingTests.copyPrompt().prefix(300))
            let dir = FileManager.default.temporaryDirectory
                .appendingPathComponent("inkling-mark-\(UUID().uuidString)")
            var first: Int32 = 0
            var want: [Int32] = []
            do {
                let whole = try InklingMetal(path: InklingTests.file,
                                             capacity: 1024, batch: 64)
                try whole.loadHead(path: InklingTests.head, drafts: 3)
                first = whole.extend(ids)
                let mark = whole.bookmark()
                want = InklingTests.said(whole, from: first, count: 48)
                whole.restore(mark)
                try whole.export(dir)
            }
            #expect(FileManager.default.fileExists(
                        atPath: dir.appendingPathComponent("head").path),
                    "a state written after a rewind has no head file")
            let back = try InklingMetal(path: InklingTests.file,
                                        capacity: 1024, batch: 64)
            try back.loadHead(path: InklingTests.head, drafts: 3)
            try back.attach(dir)
            #expect(back.pos == ids.count)
            let got = InklingTests.said(back, from: first, count: 48)
            #expect(got == want)
            #expect((back.drainSpecTurn()?.accepted ?? 0) > 0,
                    "the head did not draft after the rewind and the park")
            try? FileManager.default.removeItem(at: dir)
        }
    }

    static func rewound(_ engine: InklingMetal, _ ids: [Int32])
        -> [Int32] {
        var next = engine.extend(Array(ids[0..<300]))
        let mark = engine.bookmark()
        engine.retain(from: engine.pos)
        _ = engine.extend(Array(ids[300..<1600]))
        engine.restore(mark)
        var said: [Int32] = []
        for _ in 0..<1150 {
            said.append(next)
            next = engine.decode(next)
        }
        engine.dropQueued()
        return said
    }

    @Test func theHeadDraftsAgainAfterARewindPastItsRing() throws {
        if InklingTests.headed {
            let url = URL(fileURLWithPath: #filePath)
                .deletingLastPathComponent().deletingLastPathComponent()
                .appendingPathComponent("fixtures/pplit/pplit-corpus.txt")
            let text = try String(contentsOf: url, encoding: .utf8)
            let ids = try InklingGate.tokenize(path: InklingTests.file, text)
            let plain = try InklingMetal(path: InklingTests.file,
                                         capacity: 4096, batch: 32)
            let want = InklingTests.rewound(plain, ids)
            let drafted = try InklingMetal(path: InklingTests.file,
                                           capacity: 4096, batch: 32)
            try drafted.loadHead(path: InklingTests.head, drafts: 3,
                                 slack: 64)
            let got = InklingTests.rewound(drafted, ids)
            let turn = drafted.drainSpecTurn()
            #expect(got == want)
            #expect((turn?.cycles ?? 0) > 0,
                    "the head did not draft after its window was whole")
            #expect((turn?.cycles ?? 0) < 120,
                    "the head drafted through a short window")
        }
    }

    static func twoTurns(_ engine: InklingMetal, _ ids: [Int32])
        -> [[Int32]] {
        var turns: [[Int32]] = []
        var next = engine.extend(ids)
        let mark = engine.bookmark()
        engine.retain(from: engine.pos)
        var said: [Int32] = []
        for _ in 0..<40 {
            said.append(next)
            next = engine.decode(next)
        }
        engine.dropQueued()
        turns.append(said)
        engine.restore(mark)
        next = engine.extend(said + ids.prefix(80))
        said = []
        for _ in 0..<40 {
            said.append(next)
            next = engine.decode(next)
        }
        engine.dropQueued()
        turns.append(said)
        return turns
    }

    @Test func aDraftedTurnLeavesTheNextTurnAsThePlainDecode() throws {
        if FileManager.default.fileExists(atPath: InklingTests.file),
           MetalContext.supported {
            let ids = try InklingTests.copyPrompt()
            let plain = try InklingMetal(path: InklingTests.file,
                                         capacity: 2048)
            let want = InklingTests.twoTurns(plain, ids)
            let drafted = try InklingMetal(path: InklingTests.file,
                                           capacity: 2048)
            drafted.loadLookup(NgramLookup(longest: InklingChat.drafts))
            let got = InklingTests.twoTurns(drafted, ids)
            let turn = drafted.drainSpecTurn()
            #expect((turn?.cycles ?? 0) > 1, "one draft cycle or none")
            #expect(got[0] == want[0], "turn 1 differs")
            #expect(got[1] == want[1], "turn 2 differs")
            #expect(drafted.pos == plain.pos)
        }
    }

    @Test func aBatchPastTheWindowReadsTheKeysOfOneToken() throws {
        if FileManager.default.fileExists(atPath: InklingTests.file),
           MetalContext.supported {
            let url = URL(fileURLWithPath: #filePath)
                .deletingLastPathComponent().deletingLastPathComponent()
                .appendingPathComponent("fixtures/pplit/pplit-corpus.txt")
            let text = try String(contentsOf: url, encoding: .utf8)
            let all = try InklingGate.tokenize(path: InklingTests.file, text)
            let ids = Array(all.prefix(1200))
            let single = try InklingMetal(path: InklingTests.file,
                                          capacity: 1280)
            var want: [Float] = []
            for id in ids {
                single.forward(tokens: [id])
                want = single.logits()
            }
            let batched = try InklingMetal(path: InklingTests.file,
                                           capacity: 1280)
            batched.exact = true
            _ = batched.extend(ids)
            let got = batched.logits()
            var worst: Float = 0
            for (a, b) in zip(want, got) { worst = max(worst, abs(a - b)) }
            let note = "the logits differ by \(worst)"
            #expect(worst < 0.02, "\(note)")
        }
    }

    @Test func keysOf16BitsGiveTheLogitsOfKeysOf32() throws {
        if FileManager.default.fileExists(atPath: InklingTests.file),
           MetalContext.supported {
            let ids = Array(try InklingTests.copyPrompt().prefix(300))
            var all: [[Float]] = []
            for half in [false, true] {
                let engine = try InklingMetal(path: InklingTests.file,
                                              capacity: 512, half: half)
                engine.exact = true
                _ = engine.extend(ids)
                var next = Int32(Vectors.argmax(engine.logits()))
                for _ in 0..<8 {
                    engine.forward(tokens: [next])
                    next = Int32(Vectors.argmax(engine.logits()))
                }
                all.append(engine.logits())
            }
            var worst: Float = 0
            for (a, b) in zip(all[0], all[1]) { worst = max(worst, abs(a - b)) }
            let note = "the logits differ by \(worst)"
            #expect(worst > 0 && worst < 1, "\(note)")
        }
    }

    static func worst(_ a: [Float], _ b: [Float]) -> Float {
        var out: Float = 0
        for (x, y) in zip(a, b) { out = max(out, abs(x - y)) }
        return out
    }

    static func six(_ engine: InklingMetal, from first: Int32)
        -> (tokens: [Int32], logits: [Float]) {
        var next = first
        var out: [Int32] = []
        for _ in 0..<6 {
            next = engine.decode(next)
            out.append(next)
        }
        return (out, engine.logits())
    }

    @Test func aContextGrowsAndComesBackFromItsStateFile() throws {
        if FileManager.default.fileExists(atPath: InklingTests.file),
           MetalContext.supported {
            let url = URL(fileURLWithPath: #filePath)
                .deletingLastPathComponent().deletingLastPathComponent()
                .appendingPathComponent("fixtures/pplit/pplit-corpus.txt")
            let text = try String(contentsOf: url, encoding: .utf8)
            let all = try InklingGate.tokenize(path: InklingTests.file, text)
            let ids = Array(all.prefix(1400))
            let dir = FileManager.default.temporaryDirectory
                .appendingPathComponent("inkling-state-\(UUID().uuidString)")
            var first: Int32 = 0
            var want: (tokens: [Int32], logits: [Float]) = ([], [])
            var read: [Float] = []
            do {
                let whole = try InklingMetal(path: InklingTests.file,
                                             capacity: 4096, batch: 64)
                whole.exact = true
                first = whole.extend(ids)
                read = whole.logits()
                want = InklingTests.six(whole, from: first)
            }
            do {
                let grown = try InklingMetal(path: InklingTests.file,
                                             capacity: 4096, batch: 64,
                                             start: 512)
                grown.exact = true
                #expect(grown.extend(ids) == first)
                let apart = InklingTests.worst(read, grown.logits())
                let note = "a grown context differs by \(apart)"
                #expect(apart < 0.001, "\(note)")
                try grown.export(dir)
                #expect(grown.stateBytes > 0)
                let got = InklingTests.six(grown, from: first)
                #expect(got.tokens == want.tokens)
            }
            do {
                let back = try InklingMetal(path: InklingTests.file,
                                            capacity: 4096, batch: 64,
                                            start: 512)
                back.exact = true
                try back.attach(dir)
                #expect(back.pos == ids.count)
                let again = InklingTests.six(back, from: first)
                #expect(again.tokens == want.tokens)
                let far = InklingTests.worst(want.logits, again.logits)
                let after = "a context from its file differs by \(far)"
                #expect(far < 0.001, "\(after)")
                let state = dir.appendingPathComponent("state")
                let whole = try Data(contentsOf: state)
                try whole.prefix(whole.count / 3).write(to: state)
                try back.attach(dir)
                #expect(back.pos == 0, "a cut state file is an empty context")
                try? FileManager.default.removeItem(at: dir)
                try back.attach(dir)
                #expect(back.pos == 0, "a directory with no state is empty")
            }
        }
    }

    @Test func aHoldNamesTheWholeSetOfPositionsThatStay() throws {
        if FileManager.default.fileExists(atPath: InklingTests.file),
           MetalContext.supported {
            let url = URL(fileURLWithPath: #filePath)
                .deletingLastPathComponent().deletingLastPathComponent()
                .appendingPathComponent("fixtures/pplit/pplit-corpus.txt")
            let text = try String(contentsOf: url, encoding: .utf8)
            let all = try InklingGate.tokenize(path: InklingTests.file, text)
            let engine = try InklingMetal(path: InklingTests.file,
                                          capacity: 4096)
            _ = engine.extend(Array(all[0..<300]))
            let outer = engine.mark()
            let outerAt = engine.bookmark()
            engine.hold([outer])
            _ = engine.extend(Array(all[300..<400]))
            let inner = engine.mark()
            engine.hold([outer, inner])
            engine.hold([outer, inner])
            _ = engine.extend(Array(all[400..<1700]))
            #expect(engine.restorable(inner))
            #expect(engine.restorable(outer),
                    "a position of the set lost its window")
            engine.hold([inner])
            _ = engine.extend(Array(all[1700..<1800]))
            #expect(engine.restorable(inner))
            #expect(!engine.restorable(outerAt),
                    "a position out of the set kept its window")
        }
    }

    @Test func aDeadPositionDoesNotPushOutAHeldOne() throws {
        if FileManager.default.fileExists(atPath: InklingTests.file),
           MetalContext.supported {
            let url = URL(fileURLWithPath: #filePath)
                .deletingLastPathComponent().deletingLastPathComponent()
                .appendingPathComponent("fixtures/pplit/pplit-corpus.txt")
            let text = try String(contentsOf: url, encoding: .utf8)
            let all = try InklingGate.tokenize(path: InklingTests.file, text)
            let engine = try InklingMetal(path: InklingTests.file,
                                          capacity: 4096)
            _ = engine.extend(Array(all[0..<300]))
            let outer = engine.mark()
            engine.hold([outer])
            for _ in 0..<3 {
                _ = engine.extend(Array(all[300..<340]))
                let asked = engine.mark()
                _ = engine.extend(Array(all[340..<380]))
                engine.hold([outer, asked, engine.mark()])
                engine.back(outer)
            }
            _ = engine.extend(Array(all[300..<1700]))
            #expect(engine.restorable(outer),
                    "dead positions pushed out a held one")
        }
    }

    @Test func aContextThatStartsUnderABatchReadsTheSame() throws {
        if FileManager.default.fileExists(atPath: InklingTests.file),
           MetalContext.supported {
            let url = URL(fileURLWithPath: #filePath)
                .deletingLastPathComponent().deletingLastPathComponent()
                .appendingPathComponent("fixtures/pplit/pplit-corpus.txt")
            let text = try String(contentsOf: url, encoding: .utf8)
            let all = try InklingGate.tokenize(path: InklingTests.file, text)
            var want: [Float] = []
            do {
                let whole = try InklingMetal(path: InklingTests.file,
                                             capacity: 4096)
                whole.exact = true
                _ = whole.extend(Array(all[0..<4]))
                _ = whole.extend(Array(all[4..<516]))
                want = whole.logits()
            }
            let small = try InklingMetal(path: InklingTests.file,
                                         capacity: 4096, start: 64)
            small.exact = true
            _ = small.extend(Array(all[0..<4]))
            _ = small.extend(Array(all[4..<516]))
            let apart = InklingTests.worst(want, small.logits())
            let note = "a context that starts at 64 rows differs by \(apart)"
            #expect(apart < 0.001, "\(note)")
        }
    }

    @Test func aTurnRolledBackPastTheRingFindsItsWindows() async throws {
        if FileManager.default.fileExists(atPath: InklingTests.file),
           MetalContext.supported {
            let url = URL(fileURLWithPath: #filePath)
                .deletingLastPathComponent().deletingLastPathComponent()
                .appendingPathComponent("fixtures/pplit/pplit-corpus.txt")
            let text = try String(contentsOf: url, encoding: .utf8)
            let all = try InklingGate.tokenize(path: InklingTests.file, text)
            let chat = try InklingChat(ggufPath: InklingTests.file)
            let backend = chat.backend()
            backend.useSpeculation(false)
            _ = try await backend.extend(Array(all[0..<300]))
            try await backend.mark()
            let asked = try await backend.extend(Array(all[300..<350]))
            let turn = try await backend.checkpoint()
            _ = try await backend.extend(Array(all[350..<1050]))
            try await backend.mark()
            _ = try await backend.extend(Array(all[1050..<1750]))
            try await backend.mark()
            try await backend.rollback(turn)
            _ = try await backend.decode(asked)
            let plain = try InklingMetal(path: InklingTests.file,
                                         capacity: 4096)
            _ = plain.extend(Array(all[0..<300]))
            let first = plain.bookmark()
            let same = plain.extend(Array(all[300..<350]))
            #expect(same == asked)
            _ = plain.decode(same)
            let after = InklingTests.worst(plain.logits(),
                                           chat.engine.logits())
            let note = "after the turn went back the logits differ by "
                + "\(after)"
            #expect(after < 0.01, "\(note)")
            try await backend.rewind()
            _ = try await backend.extend(Array(all[2000..<2020]))
            plain.restore(first)
            _ = plain.extend(Array(all[2000..<2020]))
            let marked = InklingTests.worst(plain.logits(),
                                            chat.engine.logits())
            let second = "after the old mark the logits differ by \(marked)"
            #expect(marked < 0.01, "\(second)")
            let lost = chat.engine.bookmark()
            _ = try await backend.extend(Array(all[350..<1750]))
            #expect(!chat.engine.restorable(lost),
                    "a position with no window is not restorable")
        }
    }

    static func full(_ run: () async throws -> Int32) async -> Bool {
        var out = false
        do {
            _ = try await run()
        } catch EngineError.contextFull {
            out = true
        } catch {
            out = false
        }
        return out
    }

    @Test func aLayPastTheCapacityIsRefusedWithNothingLaid() async throws {
        if FileManager.default.fileExists(atPath: InklingTests.file),
           MetalContext.supported {
            let ids = Array(try InklingTests.copyPrompt().prefix(40))
            let chat = try InklingChat(ggufPath: InklingTests.file,
                                       capacity: 32)
            let backend = chat.backend()
            backend.useSpeculation(false)
            _ = try await backend.extend(Array(ids[0..<24]))
            let over = await InklingTests.full {
                try await backend.extend(Array(ids[24..<40]))
            }
            #expect(over, "a lay past the capacity was not refused")
            #expect(chat.engine.pos == 24, "a refused lay laid rows")
            var next = try await backend.extend(Array(ids[24..<31]))
            next = try await backend.decode(next)
            #expect(chat.engine.pos == chat.engine.capacity)
            let last = next
            let ended = await InklingTests.full {
                try await backend.decode(last)
            }
            #expect(ended, "a decode at the capacity was not refused")
            #expect(chat.engine.pos == chat.engine.capacity)
        }
    }

    @Test func aTemplateComparesAndPrintsDecimals() throws {
        let template = "{%- set n = '0.7' | float -%}{{ n }}"
            + "{% if n < 0.99 and n > 0.0 %} in{% endif %}"
            + " {{ 0.0 == 0 }} {{ -0.5 }} {{ 0.9 is string }}"
        let text = try renderPrompt(
            template: template, messages: [], tools: [],
            addGenerationPrompt: true, enableThinking: false)
        #expect(text == "0.7 in True -0.5 False")
    }

    @Test func aTemplateWritesADictionaryAsJSON() throws {
        let made = "{%- set d = {'b': 1, 'a': [true, none, 'x']} -%}"
        let sorted = try renderPrompt(
            template: made
                + "{{ d | tojson(sort_keys=true, separators=(',', ':')) }}",
            messages: [], tools: [], addGenerationPrompt: true,
            enableThinking: false)
        #expect(sorted == "{\"a\":[true,null,\"x\"],\"b\":1}")
        let plain = try renderPrompt(
            template: made + "{{ d | tojson }} {{ [d, 2] | tojson }}",
            messages: [], tools: [], addGenerationPrompt: true,
            enableThinking: false)
        #expect(plain == "{\"b\": 1, \"a\": [true, null, \"x\"]} "
            + "[{\"b\": 1, \"a\": [true, null, \"x\"]}, 2]")
    }

    static func template() throws -> String {
        let url = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent().deletingLastPathComponent()
            .appendingPathComponent("fixtures/inkling2-chat-template.jinja")
        return try String(contentsOf: url, encoding: .utf8)
    }

    @Test func theFixtureIsTheTemplateOfTheModelFile() throws {
        if FileManager.default.fileExists(atPath: InklingTests.file) {
            let g = try GGUF(path: InklingTests.file)
            #expect(try InklingTests.template()
                == g.string("tokenizer.chat_template"))
        }
    }

    @Test func theTemplateFramesATurnWithAToolCall() throws {
        let call = AgentToolCall(
            name: "clock", arguments: [ToolArg(name: "zone", value: "UTC")])
        let text = try renderPrompt(
            template: try InklingTests.template(),
            messages: [
                AgentMessage(role: "system", content: "Be brief."),
                AgentMessage(role: "user", content: "Time?"),
                AgentMessage(role: "assistant", content: "",
                             toolCalls: [call]),
                AgentMessage(role: "tool", content: "12:00", name: "clock"),
                AgentMessage(role: "assistant", content: "Noon."),
            ],
            tools: [], addGenerationPrompt: true, enableThinking: false,
            reasoningEffort: "none")
        let note = "the prompt is \(text)"
        #expect(text.hasPrefix("<|message_system|><|content_text|>Be brief."
            + "<|end_message|>"), "\(note)")
        #expect(text.contains("<|message_system|><|content_text|>"
            + "Thinking effort level: 0<|end_message|>"), "\(note)")
        #expect(text.contains("<|message_user|><|content_text|>Time?"
            + "<|end_message|>"), "\(note)")
        #expect(text.contains("<|message_model|>clock"
            + "<|content_invoke_tool_json|>{\"name\":\"clock\",\"args\":"
            + "{\"zone\":\"UTC\"}}<|end_message|>"), "\(note)")
        #expect(text.contains("<|message_tool|>clock<|content_text|>12:00"
            + "<|end_message|>"), "\(note)")
        #expect(text.hasSuffix("<|message_model|><|content_text|>Noon."
            + "<|end_message|><|content_model_end_sampling|>"), "\(note)")
    }

    @Test func aToolCallOfTheModelIsParsedWithItsArgs() throws {
        let call = Tools.parse("{\"name\":\"clock\",\"args\":"
            + "{\"zone\":\"UTC\"}}")
        #expect(call?.functionName == "clock")
        #expect(call?.params.first?.name == "zone")
        #expect(call?.params.first?.value == "UTC")
        let usual = Tools.parse("{\"name\":\"clock\",\"arguments\":"
            + "{\"zone\":\"GMT\"}}")
        #expect(usual?.params.first?.value == "GMT")
    }

    @Test func sortedKeysOfAToolAreInCodePointOrder() throws {
        let tool = ToolSpec(
            name: "t", description: "d",
            parametersJSON: "{\"properties\": {\"b\": 1, \"B\": 2, "
                + "\"a_1\": 3, \"a1\": 4, \"Z\": 1.5}}")
        let text = try renderPrompt(
            template: "{{ tools | tojson(sort_keys=true, "
                + "separators=(',', ':')) }}",
            messages: [], tools: [tool], addGenerationPrompt: true,
            enableThinking: false)
        let note = "the tools are \(text)"
        #expect(text.contains("{\"B\":2,\"Z\":1.5,\"a1\":4,\"a_1\":3,"
            + "\"b\":1}"), "\(note)")
    }

    @Test func theTemplateOfTheModelDeclaresAToolAsSortedJSON() throws {
        if FileManager.default.fileExists(atPath: InklingTests.file) {
            let g = try GGUF(path: InklingTests.file)
            let tool = ToolSpec(
                name: "clock", description: "the time.",
                parametersJSON: "{\"type\": \"object\", \"properties\": "
                    + "{\"zone\": {\"type\": \"string\"}}}")
            let text = try renderPrompt(
                template: g.string("tokenizer.chat_template") ?? "",
                messages: [AgentMessage(role: "user", content: "Hi")],
                tools: [tool], addGenerationPrompt: true,
                enableThinking: false)
            let declared = "<|message_system|>tool_declare<|content_xml|>"
                + "[{\"description\":\"the time.\",\"name\":\"clock\","
                + "\"parameters\":{\"properties\":{\"zone\":"
                + "{\"type\":\"string\"}},\"type\":\"object\"},"
                + "\"type\":\"function\"}]<|end_message|>"
            let note = "the prompt is \(text)"
            #expect(text.hasPrefix(declared), "\(note)")
        }
    }

    @Test func theTokenizerAndTheTemplateGiveThePromptOfLlamaCpp() throws {
        if FileManager.default.fileExists(atPath: InklingTests.file) {
            let ids = try InklingGate.tokenize(path: InklingTests.file,
                                               "The capital of France is")
            #expect(ids == [371, 151451, 149879, 151194, 149884])
            let g = try GGUF(path: InklingTests.file)
            let text = try renderPrompt(
                template: g.string("tokenizer.chat_template") ?? "",
                messages: [AgentMessage(role: "user", content: "Hi")],
                tools: [], addGenerationPrompt: true, enableThinking: false)
            #expect(text == "<|message_system|><|content_text|>"
                + "Thinking effort level: 0.9<|end_message|>"
                + "<|message_user|><|content_text|>Hi<|end_message|>")
        }
    }

    @Test func theModelSaysParisAfterTheCapitalOfFranceIs() throws {
        if FileManager.default.fileExists(atPath: InklingTests.file) {
            let engine = try InklingEngine(path: InklingTests.file)
            #expect(engine.cfg.slots == 48)
            let next = engine.extend([371, 151451, 149879, 151194, 149884])
            #expect(next == 152717, "the next token is \(next), not Paris")
            #expect(engine.pos == 5)
        }
    }
}
