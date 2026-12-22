import Foundation

struct Credit: Identifiable {
    let name: String
    let author: String
    let terms: String
    let source: String
    let changed: String
    var id: String { name }
    var link: URL? { URL(string: source) }

    init(name: String, author: String, terms: String, source: String,
         changed: String) {
        self.name = name
        self.author = Words.say(author)
        self.terms = Words.say(terms)
        self.source = source
        self.changed = Words.say(changed)
    }
}

enum Credits {

    // Apache-2.0 5(b) requires `changed` to state the modification on every
    // model below.

    static let app = Credit(
        name: "ChatOKF",
        author: "leok7v",
        terms: "MIT",
        source: "https://leok7v.github.io/ChatOKF/",
        changed: "Runs every model below on this device. Nothing you type "
            + "leaves it except where a tool you switched on says otherwise.")

    static let all: [Credit] = [
        Credit(name: "Gemma 4",
               author: "Google DeepMind",
               terms: "Apache-2.0",
               source: "https://huggingface.co/google/gemma-4-12B-it",
               changed: "Repacked into a single GGUF. The quantization-aware "
                   + "training left 4-bit codes behind in half precision, and "
                   + "those codes are recovered as they were trained rather "
                   + "than quantized again."),
        Credit(name: "Qwen3.5",
               author: "Qwen, Alibaba",
               terms: "Apache-2.0",
               source: "https://huggingface.co/Qwen/Qwen3.5-4B",
               changed: "Runs from a community GGUF quantization, with our "
                   + "vision tower and sampling card grafted into the one "
                   + "file."),
        Credit(name: "Qwen3.8",
               author: "Qwen, Alibaba",
               terms: "Apache-2.0",
               source: "https://huggingface.co/Qwen/Qwen3.8-27B",
               changed: "Runs from a community GGUF quantization, with our "
                   + "vision tower and sampling card grafted into the one "
                   + "file, and the community's own speculative-decode "
                   + "layer folded in where its build shipped without one."),
        Credit(name: "Qwen4",
               author: "Qwen, Alibaba",
               terms: "Apache-2.0",
               source: "https://huggingface.co/Qwen/Qwen4-35B-A3B",
               changed: "Runs from the Unsloth GGUF quantization, re-hosted "
                   + "as one file with the n-gram table, the draft head and "
                   + "the vision encoder inside, on our own engine in "
                   + "Swift. The draft head is the DFlash file of the "
                   + "folder MTP of unsloth/Qwen4-35B-A3B-GGUF. The text "
                   + "model's weights are unchanged."),
        Credit(name: "Ternary Bonsai",
               author: "PrismML",
               terms: "Apache-2.0",
               source: "https://huggingface.co/prism-ml/"
                   + "Ternary-Bonsai-27B-gguf",
               changed: "Re-hosted as one file: the vision projector and "
                   + "the sampling card ride in the weight file's header, "
                   + "and the tensor data is PrismML's, unchanged."),
        Credit(name: "Inkling 2 Mini",
               author: "Thinking Machines Lab",
               terms: "Apache-2.0",
               source: "https://huggingface.co/thinkingmachines/"
                   + "Inkling-2-Mini",
               changed: "Runs from the Unsloth GGUF quantization, re-hosted "
                   + "as one file with the draft head and the vision encoder "
                   + "inside, on our own engine in Swift. The text model's "
                   + "weights are unchanged; the draft head's projections "
                   + "are rounded to 8 bits."),
        Credit(name: "Muse Glimmer 1.5",
               author: "Meta",
               terms: "Apache-2.0",
               source: "https://huggingface.co/meta-models/"
                   + "Muse-Glimmer-1.5-30B",
               changed: "Runs from the Unsloth GGUF quantization, re-hosted "
                   + "as one file with the draft head and the vision encoder "
                   + "inside, on our own engine in Swift. No weight is "
                   + "changed. Your use of the model is also subject to "
                   + "the Muse Glimmer Usage Policy of Meta."),
        Credit(name: "Supertonic 3",
               author: "Supertone Inc.",
               terms: "Open RAIL-M",
               source: "https://huggingface.co/Supertone/supertonic-3",
               changed: "The voice you hear. The weights are modified copies: "
                   + "repacked into one file and rounded to 8 or 4 bits, at "
                   + "huggingface.co/leok7v/supertonic. Our own engine in "
                   + "Swift speaks them on device with no network. The "
                   + "license's use restrictions, shown below, bind every "
                   + "use of the voice."),
        Credit(name: "Whistle",
               author: "Cactus Compute",
               terms: "Apache-2.0",
               source: "https://huggingface.co/Cactus-Compute/whistle",
               changed: "Hears you for the models that have no ears of "
                   + "their own. The file is the authors' own, downloaded "
                   + "with the first model; our engine in Swift turns your "
                   + "speech into text on this device."),
        Credit(name: "bekko-embedding-v1-a25m",
               author: "Yuichi Tateno (hotchpotch)",
               terms: "MIT",
               source: "https://huggingface.co/hotchpotch/"
                   + "bekko-embedding-v1-a25m",
               changed: "An 8-bit GGUF of the author's weights, downloaded "
                   + "with the first model. It turns your questions and the "
                   + "assistant's memories into vectors on this device."),
        Credit(name: "STIX Two Math",
               author: "The STIX Fonts Project Authors",
               terms: "SIL Open Font License 1.1",
               source: "https://github.com/stipub/stixfonts",
               changed: "Draws the formulas. The font file is the authors' "
                   + "own, unchanged, inside the app; our own layout in "
                   + "Swift reads its math table and places each glyph."),
        Credit(name: "Open Knowledge Format",
               author: "Google Cloud",
               terms: "Apache-2.0",
               source: "https://github.com/GoogleCloudPlatform/"
                   + "open-knowledge-format/blob/main/SPEC.md",
               changed: "The shape of the assistant's memories: one note "
                   + "per file, a short header and plain links, as the "
                   + "specification reads them. The search over them, the "
                   + "drafts and the Keep step are this app's own."),
        Credit(name: "swift-xet",
               author: "Hugging Face",
               terms: "Apache-2.0",
               source: "https://github.com/huggingface/swift-xet",
               changed: "How a model arrives: as deduplicated chunks "
                   + "fetched in parallel and written straight into place. "
                   + "Rewritten over the system's networking in a module of "
                   + "this app, keeping the chunk format and the placement "
                   + "arithmetic of the original."),
        Credit(name: "Parallel",
               author: "Parallel Web Systems",
               terms: "Commercial service",
               source: "https://parallel.ai/privacy-policy",
               changed: "Answers web searches while it is switched on in "
                   + "Settings. What you searched for and your network "
                   + "address reach it; nothing else from the conversation "
                   + "does."),
        Credit(name: "Mwmbl",
               author: "Mwmbl, a non-profit",
               terms: "Open source, independent index",
               source: "https://mwmbl.org/privacy",
               changed: "Answers web searches when Parallel is switched off "
                   + "or comes back empty. It stores no network address and "
                   + "keeps no search that points back to you."),
        Credit(name: "Wikipedia",
               author: "Wikimedia Foundation and contributors",
               terms: "CC BY-SA 4.0",
               source: "https://en.wikipedia.org",
               changed: "Articles and today's headlines come from its own "
                   + "API, the Simple English or the English edition as the "
                   + "assistant chooses; the topic it looks up is sent as a "
                   + "search."),
    ]

}
