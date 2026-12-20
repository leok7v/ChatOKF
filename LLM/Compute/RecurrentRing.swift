import Foundation
import Metal

struct RecurrentRing {
    private(set) var conv: [Int: MTLBuffer] = [:]
    private(set) var rec: [Int: MTLBuffer] = [:]
    let slots: Int
    var live = 0

    struct Mark: Sendable {
        let conv: [Int: [Float]]
        let rec: [Int: [Float]]
    }

    init(_ ctx: MetalContext, _ s: RecurrentShape, layers: [Int],
         slots: Int) {
        self.slots = slots
        for il in layers {
            conv[il] = ctx.makeF32(slots * s.convDim * (s.dConv - 1))
            rec[il] = ctx.makeF32(slots * s.values * s.state * s.state)
        }
    }

    var buffers: [MTLBuffer] {
        conv.keys.sorted().flatMap { il in [conv[il]!, rec[il]!] }
    }

    var bytes: Int { buffers.reduce(0) { sum, b in sum + b.length } }

    var all: StateRing { StateRing(slot0: live, slots: slots) }

    func after(_ rows: Int, from slot: Int) -> Int { (slot + rows) % slots }

    private func place(_ b: MTLBuffer) -> UnsafeMutableRawPointer {
        b.contents() + live * (b.length / slots)
    }

    mutating func clear() {
        for b in buffers { memset(b.contents(), 0, b.length) }
        live = 0
    }

    mutating func fold() {
        if live != 0 {
            for b in buffers {
                memcpy(b.contents(), place(b), b.length / slots)
            }
            live = 0
        }
    }

    private func copied(_ b: MTLBuffer) -> [Float] {
        Array(UnsafeBufferPointer(
            start: place(b).assumingMemoryBound(to: Float.self),
            count: b.length / slots / MemoryLayout<Float>.stride))
    }

    func mark() -> Mark {
        Mark(conv: conv.mapValues(copied), rec: rec.mapValues(copied))
    }

    mutating func restore(_ m: Mark) {
        live = 0
        for (kept, held) in [(m.conv, conv), (m.rec, rec)] {
            for (il, row) in kept {
                row.withUnsafeBytes { raw in
                    _ = memcpy(held[il]!.contents(), raw.baseAddress!,
                               raw.count)
                }
            }
        }
    }

    func put(_ out: inout Data) {
        for ring in [conv, rec] {
            StateBytes.putKeyed(&out, ring) { out, _, b in
                StateBytes.putRaw(&out, place(b), b.length / slots)
            }
        }
    }

    func read(_ r: inout StateBytes.Reader) -> Bool {
        var whole = true
        for ring in [conv, rec] {
            let blocks = StateBytes.keyed(&r) { r in r.bytes() }
            for (il, b) in ring {
                let src = blocks[il]
                let fits = src?.count == b.length / slots
                    || src?.count == b.length
                whole = whole && fits
                if let src, fits {
                    _ = memcpy(b.contents(), src.baseAddress!, src.count)
                }
            }
        }
        return whole
    }
}
