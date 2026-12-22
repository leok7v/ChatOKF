import Foundation

package struct MuseChat: Fronted {
    package let engine: MuseMetalEngine
    let shared: Front

    package init(ggufPath: String) throws {
        let made = try MuseMetalEngine(path: ggufPath)
        let g = made.model.gguf
        let tokens = try Tokenizer(gguf: g)
        engine = made
        shared = Front(
            tokens: tokens,
            template: try HeaderKey.text(g, "tokenizer.chat_template"),
            presets: try SamplingPresets.require(gguf: g, path: ggufPath),
            vocab: tokens.vocabCount, shape: ModelShape(gguf: g))
    }

    var file: GGUF { engine.model.gguf }

    var headCount: Int { engine.drafts }

    func senses() throws -> (any Senses)? {
        var out: MuseMedia? = nil
        if file.string("clip.vision.projector_type") != nil,
           engine.ctx.matrixUnits {
            out = try MuseMedia(.held(file, engine.ctx),
                                tokenizer: shared.tokens)
        }
        return out
    }
}
