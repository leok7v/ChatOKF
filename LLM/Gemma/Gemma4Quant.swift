import Foundation

extension SRQ {

    init(_ g: GGUF, _ weight: String) {
        let site = weight.replacingOccurrences(of: ".weight", with: "")
        input = SRQ.side(g, site, "in")
        output = SRQ.side(g, site, "out")
    }

    private static func side(_ g: GGUF, _ site: String,
                             _ slot: String) -> Side {
        var out = Side.none
        if SRQ.enabled {
            let scale = Float(g.double("gemma4.srq.\(site).\(slot)") ?? 0)
            let lo = g.double("gemma4.clamp.\(site).\(slot)_lo")
            let hi = g.double("gemma4.clamp.\(site).\(slot)_hi")
            if let lo, let hi {
                out = Side(scale: 0, lo: Float(lo), hi: Float(hi))
            } else if scale != 0 {
                out = Side(scale: scale, lo: 0, hi: 0)
            }
        }
        return out
    }
}
