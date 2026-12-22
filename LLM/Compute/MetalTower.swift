import Accelerate
import Foundation
import Metal

struct HalfMatrix {
    let buf: MTLBuffer
    let k: Int
    let m: Int

    static func halves(_ dev: MTLDevice, _ v: [Float]) -> MTLBuffer {
        let buf = dev.makeBuffer(length: v.count * 2,
                                 options: .storageModeShared)!
        v.withUnsafeBufferPointer { src in
            var s = vImage_Buffer(
                data: UnsafeMutableRawPointer(mutating: src.baseAddress!),
                height: 1, width: vImagePixelCount(v.count),
                rowBytes: v.count * 4)
            var d = vImage_Buffer(data: buf.contents(), height: 1,
                                  width: vImagePixelCount(v.count),
                                  rowBytes: v.count * 2)
            _ = vImageConvert_PlanarFtoPlanar16F(&s, &d, 0)
        }
        return buf
    }
}

enum TowerWeight {
    case half(HalfMatrix)
    case file(GGUFTensor)
}

struct TowerLayer {
    let ln1w, ln1b, outB, ln2w, ln2b, upB, downB: MTLBuffer
    let out, up, down: TowerWeight
    let scale1, scale2: MTLBuffer?

    init(_ at: String, _ f32: (String) throws -> MTLBuffer,
         out: TowerWeight, up: TowerWeight, down: TowerWeight,
         scale1: MTLBuffer? = nil, scale2: MTLBuffer? = nil) throws {
        ln1w = try f32(at + "ln1.weight")
        ln1b = try f32(at + "ln1.bias")
        outB = try f32(at + "attn_out.bias")
        ln2w = try f32(at + "ln2.weight")
        ln2b = try f32(at + "ln2.bias")
        upB = try f32(at + "ffn_up.bias")
        downB = try f32(at + "ffn_down.bias")
        self.out = out
        self.up = up
        self.down = down
        self.scale1 = scale1
        self.scale2 = scale2
    }
}

struct TowerShape {
    let rows: Int
    let embd: Int
    let heads: Int
    let headDim: Int
    let ff: Int
    let eps: Float
    let curve: Kernel
}

struct TowerBufs {
    let capacity: Int
    let rows, x, norm, qkv, ctx, tmp, ff, out: MTLBuffer
    let more: [MTLBuffer]

    init(_ c: MetalContext, capacity n: Int, embd: Int, row: Int, ff wide: Int,
         out last: Int, more extra: Int = 0) {
        capacity = n
        rows = c.makeF32(n * row)
        x = c.makeF32(n * embd)
        norm = c.makeF32(n * embd)
        qkv = c.makeF32(n * 3 * embd)
        ctx = c.makeF32(n * embd)
        tmp = c.makeF32(n * embd)
        ff = c.makeF32(n * wide)
        out = c.makeF32(last)
        more = (0 ..< extra).map { _ in c.makeF32(n * embd) }
    }
}

struct TowerTables {
    let h: Int
    let w: Int
    let order: [Int]
    let posBias: MTLBuffer
    let ropeCos: MTLBuffer
    let ropeSin: MTLBuffer
}

struct Tower {
    let tag: String
    let tables: TowerTables
    let state: MTLBuffer
    let rows: Int
    let lists: [TowerGraph]

    func run(_ list: Int, stop: () -> Bool = { false }) throws {
        try lists[list].run(tag, what: "the vision tower", scratch: [state],
                            rows: rows, stop: stop)
    }
}

struct TowerBuilder {
    let s: TowerShape
    let t: TowerTables
    let b: TowerBufs
    var g = Graph()
    var w: Wires
    private var lists: [TowerGraph] = []

    init(_ ctx: MetalContext, _ shape: TowerShape, _ tables: TowerTables,
         _ bufs: TowerBufs) {
        precondition(ctx.matrixUnits && shape.headDim <= 128,
                     "a tower needs a GPU with matrix units and a head of "
                     + "128 or less, the lanes of vit_attn, and the head is "
                     + "\(shape.headDim)")
        s = shape
        t = tables
        b = bufs
        w = Wires(ctx: ctx, scratch: 1)
    }

    mutating func part() { g.mark(g.marks.count) }

    mutating func close() {
        part()
        lists.append(TowerGraph(w.ctx, g, w, width: s.embd))
        g = Graph()
    }

    mutating func at(_ buf: MTLBuffer, _ floats: Int,
                     skip: Int = 0) -> Operand {
        Operand(slot: buf === b.x ? 0 : w.slot(buf), off: .k(skip * 4),
                len: .k(floats * 4))
    }

    mutating func product(_ weight: TowerWeight, _ x: MTLBuffer,
                          _ out: MTLBuffer, rows n: Int, skip: Int = 0) {
        switch weight {
        case .half(let h):
            let full = h.m % 64 == 0 && n % 32 == 0
            g.kernel(.f16wGemm, [w.whole(h.buf), at(x, n * h.k, skip: skip),
                                 at(out, n * h.m)],
                     [.k(h.k), .k(h.m), .k(n)], grid: .k(n),
                     high: .k((h.m + 63) / 64), per: 32,
                     tgmem: full ? 6144 : 8192)
        case .file(let held):
            g.gemm(w.weight(held), x: at(x, n * held.dims[0], skip: skip),
                   out: at(out, n * held.dims[1]), n: .k(n))
        }
    }

    mutating func bias(_ x: MTLBuffer, _ bias: MTLBuffer, width: Int,
                       rows n: Int) {
        let total = n * width
        g.kernel(.addBiasRows, [at(x, total), w.whole(bias)],
                 [.k(width), .k(total)], grid: .k(total))
    }

    mutating func add(_ x: MTLBuffer, _ y: MTLBuffer) {
        let total = s.rows * s.embd
        g.kernel(.addInplace, [at(x, total), at(y, total)], [.k(total)],
                 grid: .k(total))
    }

    mutating func norm(_ x: MTLBuffer, _ weight: MTLBuffer,
                       _ bias: MTLBuffer, to y: MTLBuffer) {
        let total = s.rows * s.embd
        g.kernel(.vitLayernorm,
                 [at(x, total), w.whole(weight), w.whole(bias), at(y, total)],
                 [.k(s.embd), .f(s.eps)], grid: .k(s.rows))
    }

    mutating func curve(_ x: MTLBuffer, _ total: Int) {
        g.kernel(s.curve, [at(x, total)], [.k(total)], grid: .k(total))
    }

    mutating func turned(_ weights: [TowerWeight], _ biases: [MTLBuffer]) {
        let total = s.rows * s.embd
        var bound: [Operand] = []
        for i in 0 ..< 3 {
            product(weights[i], b.norm, b.more[i], rows: s.rows)
        }
        for i in 0 ..< 3 { bound.append(at(b.more[i], total)) }
        for fixed in biases + [t.ropeCos, t.ropeSin] {
            bound.append(w.whole(fixed))
        }
        bound.append(at(b.qkv, 3 * total))
        g.kernel(.vitRopeAdjacent, bound,
                 [.k(s.embd), .k(s.headDim), .k(s.heads), .k(s.rows)],
                 grid: .k(s.rows * s.heads * (s.headDim / 2)))
    }

    private mutating func attend(_ spans: [Range<Int>]) {
        let lanes = 16
        let floats = (2 * 32 + lanes) * s.headDim
        for span in spans {
            let from = span.lowerBound * s.embd
            let count = span.count * s.embd
            g.kernel(.vitAttn, [at(b.qkv, 3 * count, skip: 3 * from),
                                at(b.ctx, count, skip: from)],
                     [.k(span.count), .k(s.embd), .k(s.headDim), .k(s.heads),
                      .f(1 / Float(s.headDim).squareRoot())],
                     grid: .k(span.count), high: .k(s.heads), per: lanes,
                     tgmem: (floats * 4 + 15) & ~15)
        }
    }

    private mutating func residual(_ shift: MTLBuffer, _ scale: MTLBuffer?) {
        let total = s.rows * s.embd
        if let scale {
            g.kernel(.vitAddScaledRows,
                     [at(b.x, total), at(b.tmp, total), w.whole(shift),
                      w.whole(scale)],
                     [.k(s.embd), .k(total)], grid: .k(total))
        } else {
            bias(b.tmp, shift, width: s.embd, rows: s.rows)
            add(b.x, b.tmp)
        }
    }

    mutating func enter(_ l: TowerLayer) {
        part()
        norm(b.x, l.ln1w, l.ln1b, to: b.norm)
    }

    mutating func leave(_ l: TowerLayer, spans: [Range<Int>]? = nil) {
        attend(spans ?? [0 ..< s.rows])
        product(l.out, b.ctx, b.tmp, rows: s.rows)
        residual(l.outB, l.scale1)
        norm(b.x, l.ln2w, l.ln2b, to: b.norm)
        product(l.up, b.norm, b.ff, rows: s.rows)
        bias(b.ff, l.upB, width: s.ff, rows: s.rows)
        curve(b.ff, s.rows * s.ff)
        product(l.down, b.ff, b.tmp, rows: s.rows)
        residual(l.downB, l.scale2)
    }

    func tower(_ tag: String) -> Tower {
        Tower(tag: tag, tables: t, state: b.x, rows: s.rows, lists: lists)
    }
}

enum TowerGrid {

    static func mergeOrderTable(h: Int, w: Int, merge m: Int) -> [Int] {
        var order: [Int] = []
        order.reserveCapacity(h * w)
        for wi in 0..<(h / m) {
            for wj in 0..<(w / m) {
                for dy in 0..<m {
                    for dx in 0..<m {
                        order.append((m * wi + dy) * w + (m * wj + dx))
                    }
                }
            }
        }
        return order
    }

    static func transposed(_ a: [Float], _ rows: Int, _ cols: Int) -> [Float] {
        var out = [Float](repeating: 0, count: a.count)
        vDSP_mtrans(a, 1, &out, 1, vDSP_Length(cols), vDSP_Length(rows))
        return out
    }
}
