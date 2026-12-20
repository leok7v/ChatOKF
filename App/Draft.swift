import Chat
import Foundation

@MainActor @Observable final class Draft {

    var input = ""
    var caret = 0
    var images: [ImageAttachment] = []
    var docs: [Doc] = []
    var clips: [ClipAttachment] = []
    var converting = 0
    var convertingNames: [String] = []
    @ObservationIgnored private var serials: [String: Int] = [:]

    var hasMedia: Bool { !images.isEmpty || !clips.isEmpty }

    var hasAttachments: Bool { hasMedia || !docs.isEmpty }

    var asks: Bool {
        hasAttachments || !input.trimmingCharacters(
            in: .whitespacesAndNewlines).isEmpty
    }

    var hasVideo: Bool { clips.contains { clip in clip.isVideo } }

    var glyph: String {
        var out = "plus"
        if !clips.isEmpty {
            out = hasVideo ? "film.fill" : "waveform"
        } else if !images.isEmpty {
            out = "photo.fill"
        } else if !docs.isEmpty {
            out = "doc.text.fill"
        }
        return out
    }

    func write(_ text: String) {
        input = text
        caret = text.utf16.count
    }

    func place(_ offset: Int) {
        caret = max(0, min(offset, input.utf16.count))
    }

    func refer(to name: String, at offset: Int) {
        let r = AttachmentRefs.insert(name, into: input, at: offset)
        input = r.text
        caret = r.caret
    }

    func clear() {
        write("")
        images = []
        clips = []
        docs = []
    }

    func dropMedia() {
        for image in images { scrub(image.name) }
        images = []
        clips = []
        serials = [:]
        place(caret)
    }

    func restartNames() { serials = [:] }

    func remove(_ id: UUID) {
        let name = docs.first { doc in doc.id == id }?.name
            ?? images.first { image in image.id == id }?.name
            ?? clips.first { clip in clip.id == id }?.name
        if let name { scrub(name) }
        docs.removeAll { doc in doc.id == id }
        images.removeAll { image in image.id == id }
        clips.removeAll { clip in clip.id == id }
        place(caret)
    }

    func reconcile() {
        let live = Set(AttachmentRefs.names(in: input))
        let names = docs.map { doc in doc.name }
            + images.map { image in image.name }
            + clips.map { clip in clip.name }
        for name in names where !live.contains(name) { scrub(name) }
        docs.removeAll { doc in !live.contains(doc.name) }
        images.removeAll { image in !live.contains(image.name) }
        clips.removeAll { clip in !live.contains(clip.name) }
        place(caret)
    }

    private func scrub(_ name: String) {
        input = AttachmentRefs.scrub(name, from: input)
    }

    func serialName(_ kind: String) -> String {
        let n = (serials[kind] ?? 0) + 1
        serials[kind] = n
        return "\(kind)\(n)"
    }

    func uniqueName(_ name: String) -> String {
        var candidate = name
        var n = 2
        while docs.contains(where: { doc in doc.name == candidate })
            || images.contains(where: { image in image.name == candidate })
            || clips.contains(where: { clip in clip.name == candidate }) {
            candidate = "\(name) (\(n))"
            n += 1
        }
        return candidate
    }

}
