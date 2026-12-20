import Chat
import Foundation
import LLM
import MD
import SwiftUI
import UniformTypeIdentifiers

struct ExportFile: FileDocument {

    static let readableContentTypes: [UTType] = []
    static let writableContentTypes: [UTType] = [.pdf, .html]
    let data: Data

    init(data: Data) { self.data = data }
    init(configuration: ReadConfiguration) throws { data = Data() }

    func fileWrapper(configuration: WriteConfiguration) throws -> FileWrapper {
        FileWrapper(regularFileWithContents: data)
    }

}

enum ConversationExport {

    static func filename(_ s: String) -> String {
        let base = s.isEmpty ? Words.say("Conversation") : s
        return base.replacingOccurrences(of: "/", with: "_")
            .replacingOccurrences(of: ":", with: "_")
    }

    static let reasoningKey = "exportReasoning"

    static let credit = Markdown.Credit(
        text: Words.say("Built with Chat\u{1D52}\u{1D4F}F"),
        url: URL(string: "https://leok7v.github.io/ChatOKF/")!)

    static var includesReasoning: Bool {
        UserDefaults.standard.bool(forKey: reasoningKey)
    }

    static func block(fromUser: Bool, text: String, reasoning: String,
                      cut: String = "") -> [String] {
        var head = fromUser ? "**" + Words.say("You") + "**\n\n"
                            : "**Chat\u{1D52}\u{1D4F}F**\n\n"
        if !fromUser, includesReasoning, !reasoning.isEmpty {
            head += "_" + Words.say("Thoughts") + "_\n\n"
            var afterReturn = false
            let thought = MarkdownStream.unixLines(reasoning,
                                                   afterReturn: &afterReturn)
            for line in thought.split(separator: "\n",
                                      omittingEmptySubsequences: false) {
                head += "> " + line + "\n"
            }
            head += "\n"
        }
        let ended = cut == ChatSession.memoryEnd
            ? "_" + Words.say("Stopped: out of memory") + "_\n\n" : ""
        return [head, text, ended]
    }

    private static func joined(_ pieces: [String]) -> Markdown.Document {
        var items: [Markdown.Document.Item] = []
        for piece in pieces {
            for item in document(text: piece).items {
                items.append(Markdown.Document.Item(id: items.count,
                                                    block: item.block))
            }
        }
        return Markdown.Document(items: items)
    }

    static func document(_ convo: ConversationStore.Convo)
        -> Markdown.Document {
        var pieces: [String] = []
        for (i, m) in convo.messages.enumerated() {
            pieces += block(fromUser: m.fromUser, text: m.text,
                            reasoning: m.reasoning, cut: m.cut ?? "")
            pieces.append(attached(m, i))
        }
        return joined(pieces)
    }

    static func document(messages: [Message]) -> Markdown.Document {
        joined(messages.flatMap { m in
            block(fromUser: m.fromUser, text: m.text,
                  reasoning: m.reasoning, cut: m.cut)
        })
    }

    private static func attachURL(_ i: Int, _ kind: String,
                                  _ j: Int) -> URL {
        URL(string: "chatokf://attachment/\(i)/\(kind)/\(j)")!
    }

    private static func attached(_ m: ConversationStore.Msg,
                                 _ i: Int) -> String {
        var out = ""
        for j in m.images.indices {
            out += "![" + Words.say("Picture %lld", j + 1)
                + "](\(attachURL(i, "image", j)))\n\n"
        }
        for j in (m.posters ?? []).indices {
            out += "![" + Words.say("Video %lld", j + 1)
                + "](\(attachURL(i, "video", j)))\n\n"
            out += "_" + Words.say("Video") + "_\n\n"
        }
        for doc in m.docs ?? [] {
            out += "_" + trace(doc) + "_\n\n"
        }
        return out
    }

    static func trace(_ doc: ConversationStore.StoredDoc) -> String {
        let name = doc.path.split(separator: "/").last.map(String.init)
            ?? doc.path
        let total = doc.total ?? doc.bytes
        var out = Words.say("%@ \u{2014} %@", name, size(total))
        if let read = doc.read, read < total {
            out = Words.say("%@ \u{2014} read %@ of %@", name, size(read),
                            size(total))
        }
        if let cut = doc.cut, !cut.isEmpty {
            out += cut == "memory" ? Words.say(", stopped: out of memory")
                                   : Words.say(", stopped by the user")
        }
        return out
    }

    private static func size(_ bytes: Int) -> String {
        ByteCountFormatter.string(fromByteCount: Int64(bytes),
                                  countStyle: .file)
    }

    static func blobs(_ convo: ConversationStore.Convo) -> [URL: Data] {
        var out: [URL: Data] = [:]
        for (i, m) in convo.messages.enumerated() {
            for (j, data) in m.images.enumerated() {
                out[attachURL(i, "image", j)] = data
            }
            for (j, data) in (m.posters ?? []).enumerated() {
                out[attachURL(i, "video", j)] = data
            }
        }
        return out
    }

    static func pdf(_ convo: ConversationStore.Convo) async -> Data? {
        var decoded: [URL: CGImage] = [:]
        for (url, data) in blobs(convo) {
            if let cg = VisionPreprocess.image(data) { decoded[url] = cg }
        }
        return MarkdownPDF.data(document(convo), title: convo.title,
                                images: decoded, credit: credit)
    }

    static func document(text: String) -> Markdown.Document {
        let stream = MarkdownStream()
        stream.append(text)
        return stream.finish()
    }

    static func rendered(messages: [Message], title: String,
                         as type: UTType) async -> Data? {
        let document = document(messages: messages)
        var out: Data? = nil
        if type == .pdf {
            out = await MarkdownPDF.export(document, title: title,
                                           credit: credit)
        } else {
            let html = await Markdown.htmlPrefetching(document, title: title,
                                                      credit: credit)
            out = Data(html.utf8)
        }
        return out
    }

    private static func written(_ data: Data?, folder: String,
                                name: String) throws -> URL {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent(folder, isDirectory: true)
        try FileManager.default.createDirectory(
            at: dir, withIntermediateDirectories: true)
        let url = dir.appendingPathComponent(name)
        if let data, !data.isEmpty {
            try data.write(to: url, options: .atomic)
        } else {
            throw ExportFailure.render
        }
        return url
    }

    static func pdfFile(text: String, title: String) async throws -> URL {
        try written(await MarkdownPDF.export(document(text: text),
                                             title: title, credit: credit),
                    folder: "Answers", name: filename(title) + ".pdf")
    }

    static func pdfFile(_ id: UUID) async throws -> URL {
        let convo = await saved(id)
        var data: Data? = nil
        if let convo { data = await pdf(convo) }
        return try written(data, folder: "Conversations",
                           name: filename(convo?.title ?? "") + ".pdf")
    }

    @MainActor private static func saved(_ id: UUID) async
        -> ConversationStore.Convo? {
        let store = ConversationStore.shared
        var out = await store.load(id)
        if out == nil { out = await store.loadTrashed(id) }
        return out
    }

    static func file(messages: [Message], title: String,
                     as type: UTType) async throws -> URL {
        try written(await rendered(messages: messages, title: title,
                                   as: type),
                    folder: "Transcripts",
                    name: filename(title) + "." + (type == .pdf ? "pdf"
                                                                : "html"))
    }

}

enum ExportFailure: Error { case render }

@MainActor enum MarkdownCopy {

    static func put(messages: [Message], title: String) async {
        await put(title: title) {
            ConversationExport.document(messages: messages)
        }
    }

    static func put(text: String, title: String) async {
        await put(title: title) { ConversationExport.document(text: text) }
    }

    private static func put(title: String,
                            _ make: @escaping @Sendable ()
                                -> Markdown.Document) async {
        let rendered = await Task.detached {
            let document = make()
            return (plain: Markdown.plainText(document),
                    html: Markdown.html(document, title: title))
        }.value
        setClipboard(rendered.plain, html: rendered.html)
    }

}
