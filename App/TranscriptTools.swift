import Chat
import Foundation
import MD
import SwiftUI
import UniformTypeIdentifiers

struct TranscriptActions: View {

    let messages: [Message]
    let title: String
    @Binding var renderMarkdown: Bool
    @Binding var exporting: Bool
    let onFind: () -> Void
    let onShare: (SharedFile) -> Void
    let onDebug: (() -> Void)?
    @State private var exportFile: ExportFile?
    @State private var exportType: UTType = .pdf
    @State private var rendering = false
    @State private var copied = false
    @State private var copiedReset: Task<Void, Never>?

    var body: some View {
        HStack(spacing: 14) {
            Button { renderMarkdown.toggle() } label: {
                Image(systemName: renderMarkdown ? "doc.plaintext"
                                                 : "doc.richtext")
            }
            .tip(renderMarkdown ? "Show as plain text" : "Show as Markdown")
            Button(action: onFind) {
                Image(systemName: "magnifyingglass")
            }
            .tip("Find in chat")
            Button(action: copy) {
                Image(systemName: copied ? "checkmark" : "doc.on.doc")
            }
            .tip("Copy transcript")
            formatMenu("square.and.arrow.up", pdf: "Share as PDF",
                       html: "Share as HTML", tip: "Share as PDF or HTML",
                       pick: beginShare)
            if !isOS {
                formatMenu("square.and.arrow.down", pdf: "Save as PDF",
                           html: "Save as HTML", tip: "Save as PDF or HTML",
                           pick: beginSave)
            }
            if let onDebug {
                Button(action: onDebug) {
                    Image(systemName: "ladybug")
                }
                .tip("For Nerds")
            }
        }
        .fileExporter(isPresented: $exporting, document: exportFile,
                      contentType: exportType,
                      defaultFilename: exportName) { _ in }
    }

    private func formatMenu(_ symbol: String, pdf: LocalizedStringKey,
                            html: LocalizedStringKey, tip: String,
                            pick: @escaping (UTType) -> Void) -> some View {
        Menu {
            Button(pdf) { pick(.pdf) }
            Button(html) { pick(.html) }
        } label: {
            Image(systemName: rendering ? "hourglass" : symbol)
        }
        .menuIndicator(.hidden)
        .disabled(rendering)
        .tip(tip)
    }

    private var exportName: String { ConversationExport.filename(title) }

    private func beginShare(_ type: UTType) {
        rendering = true
        Task { @MainActor in
            let url = try? await ConversationExport.file(
                messages: messages, title: title, as: type)
            rendering = false
            if let url { onShare(SharedFile(url: url)) }
        }
    }

    private func beginSave(_ type: UTType) {
        rendering = true
        Task { @MainActor in
            let data = await ConversationExport.rendered(
                messages: messages, title: title, as: type)
            rendering = false
            if let data, !data.isEmpty {
                exportFile = ExportFile(data: data)
                exportType = type
                exporting = true
            }
        }
    }

    private func copy() {
        copiedReset?.cancel()
        copiedReset = Task { @MainActor in
            await MarkdownCopy.put(messages: messages, title: title)
            copied = true
            try? await Task.sleep(for: .seconds(1.2))
            if !Task.isCancelled { copied = false }
        }
    }

}
