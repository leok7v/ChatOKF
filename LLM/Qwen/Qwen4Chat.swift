import Foundation

package struct Qwen4Chat: QwenFronted {
    package static let architecture = "qwen4exp"
    package let engine: Qwen4MetalEngine
    package let front: QwenFront
    package static let drafts = MetalEnc.narrowMax - 1

    package init(ggufPath: String) throws {
        let m = try QwenModel(path: ggufPath)
        engine = try Qwen4MetalEngine(m)
        front = try QwenFront(m.gguf, path: ggufPath)
        engine.visionMerge = try front.merge(engine.ctx.matrixUnits)
        if Flags.on("lookup") {
            engine.loadLookup(NgramLookup(longest: Qwen4Chat.drafts),
                              stops: tokenizer.eosIds)
        }
    }

    var file: GGUF { engine.model.gguf }

    var headCount: Int { engine.headed ? Qwen4Chat.drafts : 0 }

    package func backend() -> Lane {
        Lane(engine: engine, tokenizer: tokenizer)
    }

    package var matrixUnits: Bool { engine.ctx.matrixUnits }
}
