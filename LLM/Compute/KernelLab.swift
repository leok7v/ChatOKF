import Foundation
import Metal

package enum Product { case gemv, gemm, tile }

package enum LabFeed {
    case reads([Float])
    case ints([Int32])
    case changes([Float])
    case room(Int)
    case weight(GGUFTensor)
}

package enum LabField {
    case int(Int)
    case real(Float)
    case offset
}

package enum AttendReach {
    case one(lo: Int, gated: Bool)
    case batch(base: Int, rows: Int, window: Int, blocks: [(Int, Int)]?,
               matrix: Bool)
}

package enum KernelJob {
    case row(Kernel, [LabFeed], [LabField], grid: Int, high: Int = 1,
             tgmem: Int? = nil)
    case multiply(Product, GGUFTensor, x: [Float], columns: Int)
    case dequant(GGUFTensor, row: Int)
    case hadamard(x: [Float], width: Int, block: Int, signs: [Float],
                  inverse: Bool)
    case grouped(x: [Float], hd: Int, nk: Int, rep: Int)
    case norm(x: [Float], plus: [Float]?, weight: GGUFTensor,
              signs: [Float], rows: Int, eps: Float, fused: Bool)
    case attend(hd: Int, heads: Int, page: Int, k: [Float], v: [Float],
                q: [Float], gate: [Float], scale: Float, AttendReach)
}

package struct KernelRun {
    package let seconds: Double
    package let fault: String?
    fileprivate let bufs: [(buf: MTLBuffer, count: Int)]

    package var outs: [[Float]] {
        bufs.map { b in Array(b.buf.f32(b.count)) }
    }
}

package struct LabFacts {
    package let threadgroupBytes: Int
    package let bufferBytes: Int
    package let windowMB: [Int]
    package let matrixUnits: Bool
    package let narrowMax: Int
    package let hadamardBlocks: [Int]
}

package struct KernelLab {
    private let ctx: MetalContext

    private struct Rig {
        let outs: [(buf: MTLBuffer, count: Int)]
        let encode: (MetalEnc) -> Void
    }

    package init(_ g: GGUF, towers: Bool) throws {
        ctx = try MetalContext(g)
        try ctx.prewarm(towers ? KernelFamily.all : KernelFamily.common)
    }

    package var facts: LabFacts {
        LabFacts(threadgroupBytes: ctx.device.maxThreadgroupMemoryLength,
                 bufferBytes: ctx.device.maxBufferLength,
                 windowMB: ctx.windowMB, matrixUnits: ctx.matrixUnits,
                 narrowMax: MetalEnc.narrowMax,
                 hadamardBlocks: MetalEnc.hadamardBlocks.sorted())
    }

    package var queue: MTLCommandQueue { ctx.queue }

    package func threads(of kernel: String) -> Int? {
        (try? ctx.pipeline(kernel))?.maxTotalThreadsPerThreadgroup
    }

    package static func fuses(_ width: Int) -> Bool {
        MetalEnc.fusesHadamard(block: 512, K: width)
    }

    package func run(_ job: KernelJob, times: Int = 1,
                     rounds: Int = 1) -> KernelRun {
        let made = rig(job)
        var best = Double.infinity
        var fault: String? = nil
        for _ in 0 ..< rounds {
            let cb = ctx.queue.makeCommandBuffer()!
            let e = cb.makeComputeCommandEncoder()!
            let f = MetalEnc(ctx: ctx, e: e)
            for _ in 0 ..< times { made.encode(f) }
            e.endEncoding()
            cb.commit()
            cb.waitUntilCompleted()
            if let error = cb.error {
                fault = "\(error)"
            } else {
                best = min(best, (cb.gpuEndTime - cb.gpuStartTime)
                               / Double(times))
            }
        }
        return KernelRun(seconds: best, fault: fault, bufs: made.outs)
    }

    package static func oracle(_ job: KernelJob) -> [Float] {
        let out: [Float]
        switch job {
        case .multiply(_, let w, let x, let columns):
            let k = w.dims[0]
            out = (0 ..< columns).flatMap { c in
                var one = [Float](repeating: 0, count: w.dims[1])
                QB.matvec(w, x: Array(x[c * k ..< (c + 1) * k]), out: &one)
                return one
            }
        case .dequant(let t, let row):
            var one = [Float](repeating: 0, count: t.dims[0])
            one.withUnsafeMutableBufferPointer { p in
                QB.dequant(t, row: row, count: t.dims[0],
                           into: p.baseAddress!)
            }
            out = one
        case .hadamard(let x, let width, let block, let signs, let inverse):
            var rows = x
            Hadamard.rows(&rows, width: width, block: block, signs: signs,
                          inverse: inverse)
            out = rows
        case .grouped(let x, let hd, let nk, let rep):
            var rows = x
            Hadamard.grouped(&rows, width: hd * nk * rep,
                             HadamardFold.Grouping(hd: hd, nk: nk, rep: rep))
            out = rows
        case .row, .norm, .attend:
            preconditionFailure("no Swift reference for \(job)")
        }
        return out
    }

    private func rig(_ job: KernelJob) -> Rig {
        let out: Rig
        switch job {
        case .row(let kernel, let feeds, let fields, let grid, let high,
                  let tgmem):
            out = fixed(kernel, feeds, fields, grid: grid, high: high,
                        tgmem: tgmem)
        case .multiply(let product, let w, let x, let columns):
            out = multiplied(product, w, x, columns)
        case .dequant(let t, let row):
            out = decoded(t, row)
        case .hadamard(let x, let width, let block, let signs, let inverse):
            let turned = ctx.makeF32(signs)
            out = listed(x) { s, from, to in
                Emit.hadamard(&s.g, &s.w, x: from, out: to, signs: turned,
                              K: width, rows: .k(x.count / width),
                              block: block, inverse: inverse)
            }
        case .grouped(let x, let hd, let nk, let rep):
            out = listed(x) { s, from, to in
                Emit.hadamardGroup(
                    &s.g, x: from, out: to,
                    rows: .k(x.count / (hd * nk * rep)),
                    HadamardFold.Grouping(hd: hd, nk: nk, rep: rep))
            }
        case .norm(let x, let plus, let weight, let signs, let rows, let eps,
                   let fused):
            out = normed(x, plus, weight, signs, rows, eps, fused)
        case .attend(let hd, let heads, let page, let k, let v, let q,
                     let gate, let scale, let reach):
            let pool = filled(hd: hd, page: page, k, v)
            out = attended(Heads(pool: pool, hd: hd, heads: heads, page: page,
                                 keys: k.count / hd, scale: scale),
                           q, gate, reach)
        }
        return out
    }

    private func fixed(_ kernel: Kernel, _ feeds: [LabFeed],
                       _ fields: [LabField], grid: Int, high: Int,
                       tgmem: Int?) -> Rig {
        var outs: [(buf: MTLBuffer, count: Int)] = []
        var offset = 0
        let bufs = feeds.map { feed in
            let buf: MTLBuffer
            switch feed {
            case .reads(let values):
                buf = ctx.makeF32(values)
            case .ints(let values):
                buf = ctx.makeU32(values.count)
                values.withUnsafeBytes { src in
                    buf.contents().copyMemory(from: src.baseAddress!,
                                              byteCount: src.count)
                }
            case .changes(let values):
                buf = ctx.makeF32(values)
                outs.append((buf, values.count))
            case .room(let count):
                buf = ctx.makeF32(count)
                outs.append((buf, count))
            case .weight(let t):
                let at = ctx.ref(t)
                offset = Int(at.local)
                buf = at.buf
            }
            return buf
        }
        let values = fields.map { field in
            let value: Int
            switch field {
            case .int(let v): value = v
            case .real(let v): value = Kernels.bits(v)
            case .offset: value = offset
            }
            return value
        }
        return Rig(outs: outs) { f in
            f.row(kernel, bufs, values, grid: grid, high: high, tgmem: tgmem)
        }
    }

    private func multiplied(_ product: Product, _ w: GGUFTensor, _ x: [Float],
                            _ columns: Int) -> Rig {
        let count = columns * w.dims[1]
        let from = ctx.makeF32(x), to = ctx.makeF32(count)
        let at = ctx.ref(w)
        return Rig(outs: [(to, count)]) { f in
            switch product {
            case .gemv:
                f.gemmRows(w, X: from, out: to, off: at, N: columns)
            case .gemm:
                f.gemm(w, X: from, out: to, off: at, N: columns)
            case .tile:
                f.gemmTile(w, X: from, out: to, off: at, N: columns)
            }
        }
    }

    private func decoded(_ t: GGUFTensor, _ row: Int) -> Rig {
        let k = t.dims[0]
        let to = ctx.makeF32(k)
        let at = ctx.ref(t) + UInt64(row * GGUF.rowByteCount(t.type, k))
        return Rig(outs: [(to, k)]) { f in
            f.dequantRow(weightOff: at, out: to, n: k, type: t.type)
        }
    }

    private func listed(_ x: [Float],
                        _ build: @escaping (inout Sheet, Operand, Operand)
                            -> Void) -> Rig {
        let from = ctx.makeF32(x), to = ctx.makeF32(x.count)
        return sheet([(to, x.count)]) { s in
            build(&s, s.w.whole(from), s.w.whole(to))
        }
    }

    private func sheet(_ outs: [(buf: MTLBuffer, count: Int)],
                       _ build: @escaping (inout Sheet) -> Void) -> Rig {
        let area = ArgArea(ctx)
        return Rig(outs: outs) { f in
            var s = Sheet.loose(ctx)
            build(&s)
            s.run(f, area, owner: "the kernel lab")
        }
    }

    private func normed(_ x: [Float], _ plus: [Float]?, _ weight: GGUFTensor,
                        _ signs: [Float], _ rows: Int, _ eps: Float,
                        _ fused: Bool) -> Rig {
        let count = x.count, n = count / rows, N = Val.k(rows)
        let xb = ctx.makeF32(x), turned = ctx.makeF32(signs)
        let y = ctx.makeF32(count), rot = ctx.makeF32(count)
        let more = plus.map { r in ctx.makeF32(r) }
        return sheet([(y, count), (rot, count), (xb, count)]) { s in
            let from = s.w.whole(xb), mid = s.w.whole(y)
            let to = s.w.whole(rot), r = more.map { b in s.w.whole(b) }
            if fused {
                Emit.rmsnormHadamard(&s.g, &s.w, x: from, r: r, norm: weight,
                                     y: mid, rot: to, signs: turned, n: n,
                                     rows: N, eps: eps)
            } else {
                if let r {
                    s.g.kernel(.addInplace, [from, r], [N.times(n)],
                               grid: N.times(n))
                }
                Emit.rmsnormBatch(&s.g, &s.w, x: from, norm: weight, y: mid,
                                  n: n, rows: N, eps: eps)
                Emit.hadamard(&s.g, &s.w, x: mid, out: to, signs: turned,
                              K: n, rows: N, block: 512, inverse: false)
            }
        }
    }

    private struct Heads {
        let pool: MetalKVPool
        let hd: Int
        let heads: Int
        let page: Int
        let keys: Int
        let scale: Float
    }

    private func filled(hd: Int, page: Int, _ k: [Float],
                        _ v: [Float]) -> MetalKVPool {
        let keys = k.count / hd
        let pool = MetalKVPool(device: ctx.device, P: page, kvDim: hd)
        try! pool.attachTemp()
        pool.appendBatch(keys)
        for t in 0 ..< keys {
            for (pages, rows) in [(pool.kPages, k), (pool.vPages, v)] {
                let to = pages[t / page].contents()
                    .assumingMemoryBound(to: Float16.self) + (t % page) * hd
                for i in 0 ..< hd { to[i] = Float16(rows[t * hd + i]) }
            }
        }
        pool.refreshTable()
        return pool
    }

    private func table(_ blocks: [(Int, Int)]) -> MTLBuffer {
        let out = ctx.makeU32(2 * (blocks.count + 8))
        let cells = out.u32(2 * (blocks.count + 8))
        for (j, block) in blocks.enumerated() {
            cells[2 * j] = UInt32(block.0)
            cells[2 * j + 1] = UInt32(block.1)
        }
        return out
    }

    private func attended(_ a: Heads, _ q: [Float], _ gate: [Float],
                          _ reach: AttendReach) -> Rig {
        let qb = ctx.makeF32(q), gb = ctx.makeF32(gate)
        let to = ctx.makeF32(q.count)
        let pool = a.pool
        let encode: (MetalEnc) -> Void
        switch reach {
        case .one(let lo, let gated):
            encode = { f in
                f.attnPaged(q: qb, kAddr: pool.kAddr, vAddr: pool.vAddr,
                            pages: pool.residentPages, gate: gb, out: to,
                            hd: a.hd, nH: a.heads, nKV: 1, T: a.keys,
                            kvDim: a.hd, P: a.page, scale: a.scale,
                            gated: gated ? 1 : 0, lo: lo)
            }
        case .batch(let base, let rows, let window, let blocks, let matrix):
            let cells = blocks.map { b in table(b) }
            encode = { f in
                f.attnBatch(qN: qb, kAddr: pool.kAddr, vAddr: pool.vAddr,
                            pages: pool.residentPages, gateN: gb, outN: to,
                            hd: a.hd, nH: a.heads, nKV: 1, kvDim: a.hd,
                            P: a.page, scale: a.scale, basePos: base, N: rows,
                            gated: 0, window: window, blocks: cells,
                            matrix: matrix)
            }
        }
        return Rig(outs: [(to, q.count)], encode: encode)
    }
}
