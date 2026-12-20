import Foundation

struct Front {
    let tokens: any Tokenizing
    let template: String
    let presets: SamplingPresets
    let vocab: Int
    let shape: ModelShape
}

package struct WireFacts {
    package let tokens: any Tokenizing
    package let template: String
    package let header: String
}

package struct ModelFacts {
    package let file: GGUF
    package let headDim: Int
    package let fold: String?
}

extension QwenModel {
    package var facts: ModelFacts {
        ModelFacts(file: gguf, headDim: cfg.headDim, fold: hadamard.map { f in
            "block \(f.block) version \(f.version) tied \(f.tied) rotated "
                + "\(f.rotated.count) widths \(f.signs.keys.sorted()) "
                + "grouping \(String(describing: f.grouping))"
        })
    }
}

extension InklingMetal {
    package var facts: ModelFacts {
        ModelFacts(file: model.gguf, headDim: cfg.headDim, fold: nil)
    }
}

package struct AudioFacts {
    package let width: Int
    package let heads: Int
    package let headDim: Int
    package let chunk: Int
    package let context: Int
    package let past: Int
    package let logitCap: Float
}

extension Family {
    package static func audio(_ g: GGUF) throws -> AudioFacts? {
        var out: AudioFacts? = nil
        if g.maybe("a.blk.0.attn_q.weight") != nil {
            let c = try Gemma4AudioConfig(g)
            out = AudioFacts(width: c.embd, heads: c.heads,
                             headDim: c.headDim, chunk: c.chunk,
                             context: c.context, past: c.pastHorizon,
                             logitCap: c.logitCap)
        }
        return out
    }
}

protocol Fronted {
    associatedtype Engine: Steps & Costed
    var engine: Engine { get }
    var file: GGUF { get }
    var shared: Front { get }
    var headCount: Int { get }
    func senses() throws -> (any Senses)?
}
