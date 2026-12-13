import Foundation

public enum VisionPositions {

    public static func visionPositionsMulti(_ n: Int,
        _ spans: [(start: Int, gh: Int, gw: Int)], merge: Int,
        startScalar: Int = 0)
        -> (pos: [(Int32, Int32, Int32)], next: Int) {
        let ordered = spans.sorted { $0.start < $1.start }
        var pos = [(Int32, Int32, Int32)](repeating: (0, 0, 0), count: n)
        var cur = startScalar
        var i = 0
        var si = 0
        while i < n {
            if si < ordered.count && i == ordered[si].start {
                let sp = ordered[si]
                let gm = sp.gh / merge
                let gwm = sp.gw / merge
                let nImg = gm * gwm
                let s = Int32(cur)
                for r in 0 ..< nImg {
                    pos[sp.start + r] = (s, s + Int32(r / gwm), s + Int32(r % gwm))
                }
                cur += max(sp.gh, sp.gw) / merge
                i = sp.start + nImg
                si += 1
            } else {
                pos[i] = (Int32(cur), Int32(cur), Int32(cur))
                cur += 1
                i += 1
            }
        }
        return (pos, cur)
    }
}

public struct SoftPlan {
    public let spans: [(start: Int, gh: Int, gw: Int)]
    public let feats: [[Float]]
    public let places: [(Int32, Int32, Int32)]
    public let shift: Int

    public init(_ ids: [Int32], _ soft: [SoftSpan], merge: Int, base: Int,
                shift: Int) {
        var spans: [(start: Int, gh: Int, gw: Int)] = []
        var feats: [[Float]] = []
        var i = 0
        for span in soft {
            let side = Int(Double(span.rows).squareRoot().rounded()) * merge
            let grid = span.grid ?? (h: side, w: side)
            let per = (grid.h / merge) * (grid.w / merge)
            let width = span.features.count / span.rows
            var done = 0
            while done < span.rows {
                while i < ids.count && ids[i] != span.placeholder { i += 1 }
                spans.append((start: i, gh: grid.h, gw: grid.w))
                feats.append(Array(span.features[
                    (done * width) ..< ((done + per) * width)]))
                i += per
                done += per
            }
        }
        let made = VisionPositions.visionPositionsMulti(
            ids.count, spans, merge: merge, startScalar: base + shift)
        self.spans = spans
        self.feats = feats
        places = made.pos
        self.shift = made.next - (base + ids.count)
    }

    public func feature(_ g: Int, width: Int) -> ArraySlice<Float>? {
        var out: ArraySlice<Float>? = nil
        for (j, s) in spans.enumerated()
        where g >= s.start && g < s.start + feats[j].count / width {
            let at = (g - s.start) * width
            out = feats[j][at ..< at + width]
        }
        return out
    }
}
