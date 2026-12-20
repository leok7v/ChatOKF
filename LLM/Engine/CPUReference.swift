import Foundation

package typealias Tap = (String, Int, [Float]) -> Void

package protocol Tapped: Loom {
    func tapped(_ ids: [Int32], _ tap: @escaping Tap) -> [Float]
}

package struct DraftCost {
    package var seconds: Double
    package var calls: Int
}

package struct DraftRead {
    package let logits: [Float]
    package let costs: [String: DraftCost]
}

package struct DraftSteps {
    package let ids: [Int32]
    package let logits: [[Float]]
    package let costs: [String: DraftCost]
}

package protocol DraftReference: AnyObject {
    var size: Int { get }
    func follow(_ token: Int32, on trunk: any Tapped,
                behind: Int) -> DraftRead
    func draft(anchor: Int32, count: Int, rows: Int?,
               along path: [Int32]) -> DraftSteps
}

private func walked(_ ids: [Int32],
                    _ step: (Int, Int) -> [Float]) -> [Float] {
    var hidden: [Float] = []
    for (i, id) in ids.enumerated() { hidden = step(Int(id), i) }
    return hidden
}

extension QwenEngine: Tapped {
    package func tapped(_ ids: [Int32], _ tap: @escaping Tap) -> [Float] {
        logits(walked(ids) { t, p in forward(token: t, pos: p, tap: tap) })
    }
}

extension Gemma4Engine: Tapped {
    package func tapped(_ ids: [Int32], _ tap: @escaping Tap) -> [Float] {
        logits(walked(ids) { t, p in forward(token: t, pos: p, tap: tap) })
    }
}

extension Qwen4Engine: Tapped {
    package func tapped(_ ids: [Int32], _ tap: @escaping Tap) -> [Float] {
        logits(walked(ids) { t, _ in step(Int32(t), tap: tap) })
    }
}

extension InklingEngine: Tapped {
    package func tapped(_ ids: [Int32], _ tap: @escaping Tap) -> [Float] {
        self.tap = tap
        let out = logits(walked(ids) { t, _ in forward(token: t) })
        self.tap = nil
        return out
    }
}

extension InklingMetal: Tapped {
    package func tapped(_ ids: [Int32], _ tap: @escaping Tap) -> [Float] {
        self.tap = tap
        for at in stride(from: 0, to: ids.count, by: width) {
            forward(tokens: ids[at ..< min(ids.count, at + width)])
        }
        let out = logits()
        self.tap = nil
        return out
    }
}

extension InklingDraft: DraftReference {

    package var size: Int { cfg.block }

    private func drained() -> [String: DraftCost] {
        let out = (split ?? [:]).mapValues { c in
            DraftCost(seconds: c.seconds, calls: c.calls)
        }
        split = nil
        return out
    }

    package func follow(_ token: Int32, on engine: any Tapped,
                        behind: Int) -> DraftRead {
        let sources = cfg.targets.map { t in trunk.cfg.source(of: t) }
        var held: [Int: [Float]] = [:]
        let logits = engine.tapped([token]) { name, slot, x in
            let key = name == "result_norm" ? -1 : slot
            if (name == "l_out" || key == -1) && sources.contains(key) {
                held[key] = x
            }
        }
        precondition(held.count == Set(sources).count,
                     "the trunk gave \(held.count) of the taps \(sources)")
        waiting.append(sources.map { slot in held[slot]! })
        split = [:]
        if waiting.count > behind {
            commit(taps: waiting.removeFirst(), position: pos)
        }
        return DraftRead(logits: logits, costs: drained())
    }

    package func draft(anchor: Int32, count: Int, rows: Int?,
                       along path: [Int32]) -> DraftSteps {
        var at = 0
        split = [:]
        let steps = draft(anchor: anchor, count: count, rows: rows) { row in
            let next = at < path.count ? path[at]
                                       : Int32(Vectors.argmax(row))
            at += 1
            return next
        }
        return DraftSteps(ids: steps.map { s in s.token },
                          logits: steps.map { s in s.logits },
                          costs: drained())
    }
}

extension Qwen4Draft: DraftReference {

    package var size: Int { s.block }

    package func follow(_ token: Int32, on engine: any Tapped,
                        behind: Int) -> DraftRead {
        precondition(behind == 0, "this head keeps no row waiting")
        let trunk = engine as? Qwen4Engine
        precondition(trunk != nil, "\(type(of: engine)) gives no features")
        trunk!.tapLayers = s.targets
        let hidden = trunk!.step(token)
        inject(trunk!.taps, pos: trunk!.pos - 1)
        return DraftRead(logits: trunk!.logits(hidden), costs: [:])
    }

    package func draft(anchor: Int32, count: Int, rows: Int?,
                       along path: [Int32]) -> DraftSteps {
        precondition(rows == nil && path.isEmpty,
                     "this head drafts its whole block on its own path")
        let ids = draft(anchor, pos0: keys[0].count)
        return DraftSteps(ids: Array(ids.prefix(count)), logits: [],
                          costs: [:])
    }
}

extension Family {

    package static func reference(head path: String? = nil,
                                  of trunk: any Tapped) throws
        -> any DraftReference {
        let out: any DraftReference
        switch (trunk, path) {
        case (let e as InklingEngine, let path?):
            out = try InklingDraft(path: path, trunk: e.model)
        case (let e as InklingMetal, let path?):
            out = try InklingDraft(path: path, trunk: e.model)
        case (let e as Qwen4Engine, nil):
            let g = e.model.gguf
            out = try Qwen4Draft(
                g, HeaderKey.found(DraftShape(g), "dflash.block_count", g),
                embed: e.model.tokEmbd, head: e.model.output)
        default:
            throw EngineError.missingModel(
                "a CPU draft head \(path ?? "of the file") for "
                + "\(type(of: trunk))")
        }
        return out
    }
}
