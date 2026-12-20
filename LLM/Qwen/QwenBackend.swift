import Foundation

package struct QwenChat {
    package let engine: QwenEngine
    package let tokenizer: Tokenizer
    package let chatTemplate: String
    package let samplingPresets: SamplingPresets

    // Minimal ChatML fallback when a GGUF ships no chat_template (rare).
    static let fallbackTemplate = """
        {% for message in messages %}<|im_start|>{{ message.role }}
        {{ message.content }}<|im_end|>
        {% endfor %}{% if add_generation_prompt %}<|im_start|>assistant
        {% endif %}
        """

    package init(ggufPath: String) throws {
        let m = try QwenModel(path: ggufPath)
        engine = QwenEngine(m)
        var tok = try Tokenizer(gguf: m.gguf)
        tok.addStops(Tokenizer.stopIds(besideSet: URL(
            fileURLWithPath: ggufPath).deletingLastPathComponent()))
        tokenizer = tok
        chatTemplate = m.gguf.string("tokenizer.chat_template")
            ?? QwenChat.fallbackTemplate
        samplingPresets = try SamplingPresets.require(gguf: m.gguf,
                                                      path: ggufPath)
    }

    package func backend() -> Lane {
        Lane(engine: engine, tokenizer: tokenizer)
    }
}
