import Foundation

public struct Qwen4Chat: QwenFronted {
    public static let architecture = "qwen4exp"
    public let engine: Qwen4MetalEngine
    public let front: QwenFront
    public static let drafts = MetalEnc.narrowMax - 1

    public init(ggufPath: String) throws {
        let m = try QwenModel(path: ggufPath)
        engine = try Qwen4MetalEngine(m)
        front = try QwenFront(m.gguf, path: ggufPath)
        engine.visionMerge = try front.merge(engine.ctx.matrixUnits)
        if Flags.on("lookup") {
            engine.loadLookup(NgramLookup(longest: Qwen4Chat.drafts),
                              stops: tokenizer.eosIds)
        }
    }

    public func weightWarm() -> WeightWarm {
        WeightWarm(engine.model.gguf, drafting: engine.headed)
    }

    public var drafting: Bool {
        engine.headed || engine.spool.look.lookup != nil
    }

    public func backend() -> Lane {
        Lane(engine: engine, tokenizer: tokenizer)
    }

    public var matrixUnits: Bool { engine.ctx.matrixUnits }
}
