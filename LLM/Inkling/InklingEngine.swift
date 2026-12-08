import Foundation

public final class InklingEngine {

    struct Slot: Sendable {
        var k: [[Float]] = []
        var v: [[Float]] = []
        var past: [[Float]]
    }

    public struct Bookmark: @unchecked Sendable {
        let pos: Int
        let slots: [Slot]
    }

    let model: InklingModel
    public let cfg: InklingConfig
    var slots: [Slot]
    public private(set) var pos = 0
    public var sampler: Sampler?
    var tap: ((String, Int, [Float]) -> Void)?
    private let stopSignal = MetalStopSignal()

    static let mixEps: Float = 1e-6
    static let weightEps: Float = 1e-20
    static let streams = 4

    init(_ model: InklingModel) {
        self.model = model
        cfg = model.cfg
        slots = InklingEngine.fresh(model.cfg)
    }

    public convenience init(path: String) throws {
        self.init(try InklingModel(path: path))
    }

    struct Product {
        let weight: GGUFTensor
        let x: [Float]
    }

    func products(_ jobs: [Product]) -> [[Float]] {
        jobs.map { job in InklingEngine.linear(job.weight, job.x) }
    }

    private static func fresh(_ c: InklingConfig) -> [Slot] {
        let widths = [c.kvDim, c.kvDim, c.nEmbd, c.nEmbd]
        let past = widths.map { w in
            [Float](repeating: 0, count: (c.taps - 1) * w)
        }
        return [Slot](repeating: Slot(past: past), count: c.slots)
    }

    public func requestStop() { stopSignal.raise() }
    public func shouldStop() -> Bool { stopSignal.raisedNow }

    public func reset() {
        pos = 0
        stopSignal.clear()
        slots = InklingEngine.fresh(cfg)
    }

    public func bookmark() -> Bookmark { Bookmark(pos: pos, slots: slots) }

    public func restore(_ b: Bookmark) {
        pos = b.pos
        slots = b.slots
    }

    public func extend(_ ids: [Int32]) -> Int32 {
        stopSignal.clear()
        var hidden = [Float]()
        var i = 0
        while i < ids.count && !stopSignal.raisedNow {
            hidden = forward(token: Int(ids[i]))
            i += 1
        }
        return hidden.isEmpty ? 0 : pick(logits(hidden))
    }

    public func decode(_ token: Int32) -> Int32 {
        pick(logits(forward(token: Int(token))))
    }

    func pick(_ logits: [Float]) -> Int32 {
        var out: Int32
        if sampler != nil {
            var work = logits
            let picked = sampler!.sample(&work)
            sampler!.accept(picked)
            out = picked
        } else {
            out = Int32(Vectors.argmax(logits))
        }
        return out
    }

    static func linear(_ w: GGUFTensor, _ x: [Float]) -> [Float] {
        var out = [Float](repeating: 0, count: w.dims[1])
        GQ.matvec(w, x: x, out: &out)
        return out
    }

    static func dot(_ a: [Float], _ b: [Float]) -> Float {
        var out: Float = 0
        for i in 0..<a.count { out += a[i] * b[i] }
        return out
    }

    static func unit(_ x: [Float], _ eps: Float) -> [Float] {
        var ss: Float = 0
        for v in x { ss += v * v }
        let s = 1 / (ss / Float(x.count) + eps).squareRoot()
        return x.map { v in v * s }
    }

    static func mix(_ blocks: [[Float]], _ cur: [Float],
                    _ queries: [[Float]]) -> [[Float]] {
        let states = (blocks + [cur]).map { s in unit(s, mixEps) }
        let scale = 1 / Float(cur.count).squareRoot()
        return queries.map { q in
            let scores = states.map { s in
                InklingEngine.dot(s, q) * scale
            }
            let top = scores.max() ?? 0
            let e = scores.map { s in expf(s - top) }
            let sum = e.reduce(0, +)
            var out = [Float](repeating: 0, count: cur.count)
            for (s, w) in zip(states, e) {
                let p = w / sum
                for i in 0..<out.count { out[i] += p * s[i] }
            }
            return out
        }
    }

    static func clip(_ x: inout [Float], rows: Int, scale: [Float]?,
                     limit: Float) {
        let d = x.count / rows
        for r in 0..<rows {
            var ss: Float = 0
            for i in 0..<d {
                if let scale { x[r * d + i] *= scale[r * d + i] }
                ss += x[r * d + i] * x[r * d + i]
            }
            let k = limit / max(ss.squareRoot(), limit)
            for i in 0..<d { x[r * d + i] *= k }
        }
    }

    func control(_ cur: [Float], _ message: [Float],
                 _ loop: InklingModel.Loop, _ c: Int) -> [Float] {
        let both = InklingEngine.unit(cur, InklingEngine.mixEps)
            + InklingEngine.unit(message, InklingEngine.mixEps)
        let g = InklingEngine.linear(loop.down[c], both)
        let gain = InklingEngine.linear(loop.gain[c], g)
        let forget = InklingEngine.linear(loop.forget[c], g)
        var out = cur
        for i in 0..<out.count {
            out[i] = cur[i] - tanhf(forget[i]) * cur[i]
                + tanhf(gain[i]) * message[i]
        }
        return out
    }

    func convolve(_ cur: [Float], _ weight: [Float], _ dynamic: [Float]?,
                  slot: Int, stream: Int) -> [Float] {
        let taps = cfg.taps
        let width = cur.count
        let past = slots[slot].past[stream]
        var out = [Float](repeating: 0, count: width)
        for c in 0..<width {
            var acc = cur[c] * weight[taps - 1 + taps * c]
            for j in 0..<(taps - 1) {
                acc += past[j * width + c] * weight[j + taps * c]
            }
            out[c] = acc
        }
        if let dynamic {
            let heads = dynamic.count / taps
            let per = width / heads
            for c in 0..<width {
                let h = c / per
                var acc = cur[c] * dynamic[taps * h]
                for lag in 1..<taps {
                    acc += past[(taps - 1 - lag) * width + c]
                        * dynamic[lag + taps * h]
                }
                out[c] += acc
            }
        }
        let scale = 1 / Float((dynamic == nil ? 1 : 2) * taps + 1)
            .squareRoot()
        for c in 0..<width { out[c] = (cur[c] + out[c]) * scale }
        slots[slot].past[stream] = Array(past[width...]) + cur
        return out
    }

    func attention(_ L: InklingModel.Layer, layer: Int, slot: Int,
                   inputs: [[Float]], tau: Float) -> [Float] {
        let hd = cfg.headDim
        let nH = cfg.nHead
        let group = nH / cfg.nHeadKV
        typealias P = Product
        var jobs = [P(weight: L.wq, x: inputs[0]),
                    P(weight: L.wk, x: inputs[1]),
                    P(weight: L.wv, x: inputs[2]),
                    P(weight: L.rel, x: inputs[0]),
                    P(weight: L.sink, x: inputs[0]),
                    P(weight: L.gate, x: inputs[0])]
        if let kTaps = L.kTaps, let vTaps = L.vTaps {
            jobs += [P(weight: kTaps, x: inputs[1]),
                     P(weight: vTaps, x: inputs[2])]
        }
        let got = products(jobs)
        var q = got[0]
        var k = convolve(got[1], L.kConv, L.full ? got[6] : nil,
                         slot: slot, stream: 0)
        var v = convolve(got[2], L.vConv, L.full ? got[7] : nil,
                         slot: slot, stream: 1)
        var r = got[3]
        InklingEngine.clip(&q, rows: nH, scale: L.qClip, limit: cfg.qkClip)
        InklingEngine.clip(&k, rows: cfg.nHeadKV, scale: nil,
                           limit: cfg.qkClip)
        for h in 0..<cfg.nHeadKV {
            let row = InklingEngine.unit(Array(v[(h * hd)..<((h + 1) * hd)]),
                                         cfg.eps)
            for i in 0..<hd { v[h * hd + i] = row[i] }
        }
        InklingEngine.clip(&r, rows: nH, scale: L.relClip,
                           limit: cfg.relClip)
        if L.full {
            for i in 0..<q.count { q[i] *= tau }
            for i in 0..<r.count { r[i] *= tau }
        }
        tap?("Qcur", slot, q)
        tap?("Kcur", slot, k)
        tap?("Vcur", slot, v)
        tap?("Rcur", slot, r)
        let sinks = got[4]
        slots[slot].k.append(k)
        slots[slot].v.append(v)
        let keys = slots[slot].k
        let values = slots[slot].v
        let extent = cfg.extent(layer)
        let reach = L.full ? keys.count : min(keys.count, cfg.window)
        let from = keys.count - reach
        let scale = 1 / Float(hd).squareRoot()
        let nRel = cfg.nRel
        var out = [Float](repeating: 0, count: nH * hd)
        var scores = [Float](repeating: 0, count: reach)
        for h in 0..<nH {
            let kh = h / group
            var top: Float = 0
            for j in 0..<reach {
                let key = keys[from + j]
                var dot: Float = 0
                for i in 0..<hd { dot += q[h * hd + i] * key[kh * hd + i] }
                let distance = keys.count - 1 - (from + j)
                var bias: Float = 0
                if distance < extent {
                    for n in 0..<nRel {
                        bias += L.relBias[n + nRel * distance]
                            * r[h * nRel + n]
                    }
                }
                scores[j] = dot * scale + bias - sinks[h]
                top = max(top, scores[j])
            }
            var sum = expf(-top)
            for j in 0..<reach {
                scores[j] = expf(scores[j] - top)
                sum += scores[j]
            }
            for j in 0..<reach {
                let p = scores[j] / sum
                let value = values[from + j]
                for i in 0..<hd { out[h * hd + i] += p * value[kh * hd + i] }
            }
        }
        let gate = got[5]
        for i in 0..<out.count { out[i] *= 1 / (1 + expf(-gate[i])) }
        let projected = products([P(weight: L.wo, x: out)])[0]
        return convolve(projected, L.postConv, nil, slot: slot, stream: 2)
    }

    func experts(_ L: InklingModel.Layer, _ x: [Float]) -> [Float] {
        let logits = InklingEngine.linear(L.router, x)
        let probs = logits.map { v in 1 / (1 + expf(-v)) }
        let bias: [Float] = L.routerBias
            ?? [Float](repeating: 0, count: probs.count)
        let score: [Float] = zip(probs, bias).map { p, b in p + b }
        let ranked = (0..<probs.count).sorted { a, b in score[a] > score[b] }
        let chosen = Array(ranked.prefix(cfg.nExpertUsed))
        let sum = chosen.reduce(Float(0)) { s, e in s + probs[e] }
        let beta = cfg.situBeta
        let lb = cfg.situLinear
        let n = cfg.nFFExp
        var out = [Float](repeating: 0, count: cfg.nEmbd)
        let gateUp = chosen.map { e in InklingModel.expert(L.gateUp, e) }
        let down = chosen.map { e in InklingModel.expert(L.down, e) }
        let scales = chosen.map { e in L.gateUpScale?[e] ?? 1 }
        let outs: [[Float]] = (0..<chosen.count).map { i in
            let both = InklingEngine.linear(gateUp[i], x)
            var act = [Float](repeating: 0, count: n)
            for j in 0..<n {
                let g = both[j] * scales[i]
                var up = both[n + j] * scales[i]
                if lb > 0 { up = lb * tanhf(up / lb) }
                act[j] = beta * tanhf(g / beta) / (1 + expf(-g)) * up
            }
            return InklingEngine.linear(down[i], act)
        }
        for (i, e) in chosen.enumerated() {
            let weight = probs[e] / (sum + InklingEngine.weightEps)
                * cfg.expertScale
            let s = (L.downScale?[e] ?? 1) * weight
            for j in 0..<out.count { out[j] += s * outs[i][j] }
        }
        return out
    }

    func layer(slot: Int, layer ip: Int, _ input: [Float],
               _ blocks: inout [[Float]], messages: [[Float]]?,
               loop: InklingModel.Loop?, tau: Float) -> [Float] {
        let L = model.layers[ip]
        var inputs = [input, input, input]
        if !L.queries.isEmpty {
            let mixed = InklingEngine.mix(blocks, input, L.queries)
            inputs = (0..<3).map { j in mixed[L.full ? j : 0] }
        }
        if let messages, let loop {
            inputs = (0..<3).map { j in
                control(inputs[j], messages[j], loop, j)
            }
        }
        inputs = (0..<3).map { j in
            GK.rmsnorm(inputs[j], L.norms[L.full ? j : 0], cfg.eps)
        }
        var cur = attention(L, layer: ip, slot: slot, inputs: inputs,
                            tau: tau)
        tap?("attn_out", slot, cur)
        if ip % cfg.block == 0 {
            blocks.append(input)
        } else {
            for i in 0..<cur.count { cur[i] += input[i] }
        }
        let residual = cur
        tap?("ffn_inp", slot, residual)
        var x = InklingEngine.mix(blocks, cur, [L.ffnQuery])[0]
        if let messages, let loop {
            x = control(x, messages[3], loop, 3)
        }
        x = GK.rmsnorm(x, L.ffnNorm, cfg.eps)
        var f = convolve(experts(L, x), L.ffnPostConv, nil, slot: slot,
                         stream: 3)
        tap?("ffn_out", slot, f)
        for i in 0..<f.count { f[i] += residual[i] }
        tap?("l_out", slot, f)
        return f
    }

    func forward(token: Int) -> [Float] {
        let c = cfg
        var x = [Float](repeating: 0, count: c.nEmbd)
        GQ.dequantSpan(model.embed, row: token, from: 0, count: c.nEmbd,
                       into: &x)
        x = GK.rmsnorm(x, model.embedNorm, c.eps)
        let tau = 1 + c.logAlpha
            * logf(max(1, Float(pos + 1) / c.logFloor))
        var blocks: [[Float]] = []
        for il in 0..<c.loopStart {
            x = layer(slot: il, layer: il, x, &blocks, messages: nil,
                      loop: nil, tau: tau)
        }
        let prelude = x
        let preludeBlocks = blocks
        for pass in 0..<c.loopCount {
            var messages: [[Float]]? = nil
            let bank = Array(blocks.dropFirst(preludeBlocks.count + 1))
            let bankOut = x
            if pass > 0 {
                x = prelude
                blocks = preludeBlocks
            }
            for ip in c.loopStart..<c.loopEnd {
                let loop = pass > 0 ? model.loops[ip - c.loopStart] : nil
                if let loop {
                    messages = InklingEngine.mix(bank, bankOut,
                                                 loop.messages)
                }
                x = layer(slot: c.slot(pass: pass, layer: ip), layer: ip, x,
                          &blocks, messages: messages, loop: loop, tau: tau)
            }
        }
        for il in c.loopEnd..<c.nLayer {
            x = layer(slot: il, layer: il, x, &blocks, messages: nil,
                      loop: nil, tau: tau)
        }
        x = InklingEngine.mix(blocks, x, [model.outputQuery])[0]
        x = GK.rmsnorm(x, model.outputNorm, c.eps)
        tap?("result_norm", -1, x)
        pos += 1
        return x
    }

    public func logits(_ hidden: [Float]) -> [Float] {
        var out = InklingEngine.linear(model.output, hidden)
        let cap = cfg.softcap
        if cap > 0 {
            for i in 0..<out.count { out[i] = tanhf(out[i] / cap) * cap }
        }
        return Array(out.prefix(cfg.nVocab))
    }
}

extension InklingEngine.Bookmark: BackendState {}

extension InklingEngine: TextEngine {}
