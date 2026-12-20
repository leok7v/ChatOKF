#if os(macOS)
import SwiftUI
import AppKit

// macOS backing for NativeText. Selection expands to whole atomic units
// (code / table / image) so a drag never cuts a highlighted block in half.
extension NativeText: NSViewRepresentable {

    final class Coordinator: NSObject, NSTextViewDelegate {

        private var anchorScope: NSRange? = nil
        var findId: UUID?
        weak var findController: MarkdownFindController?

        func forgetAnchor() {
            anchorScope = nil
        }

        func textView(_ tv: NSTextView, clickedOnLink link: Any,
                      at: Int) -> Bool {
            var url: URL? = nil
            if let u = link as? URL { url = u }
            else if let s = link as? String { url = URL(string: s) }
            if let url, Markdown.safeLink(url) {
                NSWorkspace.shared.open(url)
            }
            return true
        }

        func textView(_ textView: NSTextView,
                      willChangeSelectionFromCharacterRange old: NSRange,
                      toCharacterRange new: NSRange) -> NSRange {
            var result = new
            if let storage = textView.textStorage {
                if new.length == 0 {
                    anchorScope = atomicScope(at: new.location, in: storage)
                } else if let scope = anchorScope,
                          NSMaxRange(scope) <= storage.length {
                    result = extend(new, scope: scope, in: storage)
                } else {
                    result = expand(new, in: storage)
                }
            }
            return result
        }

        private func extend(_ new: NSRange, scope: NSRange,
                            in storage: NSTextStorage) -> NSRange {
            let endLo = new.location
            let endHi = new.location + new.length
            let scopeLo = scope.location
            let scopeHi = scope.location + scope.length
            let inside = endLo >= scopeLo && endHi <= scopeHi
            var result = new
            if !inside {
                let lo = min(endLo, scopeLo)
                let hi = max(endHi, scopeHi)
                result = expand(NSRange(location: lo, length: hi - lo),
                                in: storage)
            }
            return result
        }

        private func atomicScope(at pos: Int,
                                 in storage: NSTextStorage) -> NSRange? {
            var result: NSRange? = nil
            if pos >= 0, pos < storage.length {
                var effective = NSRange(location: 0, length: 0)
                let value = storage.attribute(atomicKindKey, at: pos,
                                              effectiveRange: &effective)
                if value != nil { result = effective }
            }
            return result
        }

        private func expand(_ range: NSRange,
                            in storage: NSTextStorage) -> NSRange {
            var lo = min(range.location, storage.length)
            var hi = min(range.location + range.length, storage.length)
            storage.enumerateAttribute(atomicKindKey,
                                       in: NSRange(location: lo,
                                                   length: hi - lo),
                                       options: []) { value, r, _ in
                if value != nil {
                    if r.location < lo { lo = r.location }
                    let end = r.location + r.length
                    if end > hi { hi = end }
                }
            }
            return NSRange(location: lo, length: hi - lo)
        }
    }

    func makeCoordinator() -> Coordinator { Coordinator() }

    func makeNSView(context: Context) -> ResizingTextView {
        let v = ResizingTextView()
        v.delegate = context.coordinator
        v.isEditable = false
        v.isSelectable = selectable
        v.drawsBackground = false
        v.backgroundColor = .clear
        v.textContainerInset = .zero
        v.textContainer?.lineFragmentPadding = 0
        v.textContainer?.widthTracksTextView = !nowrap
        if nowrap {
            v.textContainer?.containerSize = NSSize(
                width: CGFloat.greatestFiniteMagnitude,
                height: CGFloat.greatestFiniteMagnitude)
        }
        v.isVerticallyResizable = true
        v.isHorizontallyResizable = nowrap
        v.setContentCompressionResistancePriority(.defaultLow,
                                                  for: .horizontal)
        v.linkTextAttributes = [
            .foregroundColor: NSColor.linkColor,
            .underlineStyle: NSUnderlineStyle.single.rawValue,
            .cursor: NSCursor.pointingHand,
        ]
        context.coordinator.findId = findId
        context.coordinator.findController = find
        if let find, let findId { find.register(findId, v) }
        return v
    }

    static func dismantleNSView(_ v: ResizingTextView,
                                coordinator: Coordinator) {
        if let id = coordinator.findId {
            coordinator.findController?.unregister(id, v)
        }
    }

    func updateNSView(_ v: ResizingTextView, context: Context) {
        v.nowrap = nowrap
        v.isSelectable = selectable
        v.applyResolved(resolved())
        v.setSpoken(speaking)
    }

    final class ResizingTextView: NSTextView, FindableTextView {

        var nowrap: Bool = false
        private var lastBounds: NSSize = .zero
        private var contentGeneration = 0
        private var overlayGeneration = -1
        private var copyButtons: [String: CopyRunButton] = [:]
        private var copyRects: [(id: String, rect: NSRect)] = []
        private var marks = FindMarks()

        var liveFindCount: Int { marks.matches.count }

        func applyResolved(_ next: NSAttributedString) {
            if let ts = textStorage, applyIncremental(ts, next) {
                (delegate as? Coordinator)?.forgetAnchor()
                contentGeneration += 1
                invalidateIntrinsicContentSize()
                needsLayout = true
                if !marks.query.isEmpty || marks.spokenText != nil {
                    reapplyFind()
                }
            }
        }

        // The active match's vertical center as a fraction of the laid-out
        // height, so the transcript can scroll the exact line into view.
        func activeMatchFraction() -> CGFloat? {
            var result: CGFloat? = nil
            let len = textStorage?.length ?? 0
            if let match = marks.activeMatch(within: len),
               let lm = layoutManager, let tc = textContainer {
                let gr = lm.glyphRange(forCharacterRange: match,
                                       actualCharacterRange: nil)
                let rect = lm.boundingRect(forGlyphRange: gr, in: tc)
                let h = lm.usedRect(for: tc).height
                if h > 0 { result = min(1, max(0, rect.midY / h)) }
            }
            return result
        }

        private func color(_ tint: FindTint) -> NSColor {
            let c = tint.rgba
            return NSColor(srgbRed: c.red, green: c.green, blue: c.blue,
                           alpha: c.alpha)
        }

        // Highlight EVERY match; the controller activates one later. No
        // selection here, so the other bubbles do not each grab a selection.
        func findAll(_ query: String, caseSensitive: Bool) -> Int {
            let count = marks.findAll(query, caseSensitive: caseSensitive,
                                      in: string)
            highlightAll()
            return count
        }

        func setActive(_ localIndex: Int?) {
            marks.active = localIndex
            highlightAll()
            if let match = marks.activeMatch(
                within: textStorage?.length ?? 0) {
                setSelectedRange(match)
                scrollRangeToVisible(match)
            } else {
                setSelectedRange(NSRange(location: 0, length: 0))
            }
        }

        func clearFind() {
            marks.clear()
            highlightAll()
        }

        func reapplyFind() {
            marks.reapply(in: string)
            highlightAll()
        }

        func setSpoken(_ spoken: String?) {
            if marks.speak(spoken, in: string) { highlightAll() }
        }

        // Temporary attributes rather than real backgrounds, so code and table
        // tints survive a find and applyIncremental's diff is undisturbed.
        private func highlightAll() {
            if let lm = layoutManager, let ts = textStorage {
                let tinted = marks.tints(within: ts.length)
                let full = NSRange(location: 0, length: ts.length)
                lm.removeTemporaryAttribute(.backgroundColor,
                                            forCharacterRange: full)
                for entry in tinted {
                    lm.setTemporaryAttributes(
                        [.backgroundColor: color(entry.tint)],
                        forCharacterRange: entry.range)
                }
            }
        }

        override var intrinsicContentSize: NSSize {
            var result = super.intrinsicContentSize
            if let lm = layoutManager, let tc = textContainer {
                lm.ensureLayout(for: tc)
                let r = lm.usedRect(for: tc)
                let inset = textContainerInset
                let w = nowrap ? r.width + inset.width * 2
                               : NSView.noIntrinsicMetric
                result = NSSize(width: w, height: r.height + inset.height * 2)
            }
            return result
        }

        // A display is a layout, not characters: a rich target gets it as a
        // vector PDF, a plain one gets the TeX it was written from.
        override var writablePasteboardTypes: [NSPasteboard.PasteboardType] {
            var types: [NSPasteboard.PasteboardType] = [.rtfd, .rtf, .string]
            for one in super.writablePasteboardTypes where
                !types.contains(one) {
                types.append(one)
            }
            return types
        }

        // MEASURED: NSTextView does not route copy: through writeSelection, so
        // the flavours are written here, where the command lands.
        override func copy(_ sender: Any?) {
            let picked = selectedRange()
            let store = picked.length > 0 ? textStorage : nil
            if let store {
                let slice = store.attributedSubstring(from: picked)
                let board = NSPasteboard.general
                board.clearContents()
                board.declareTypes([.rtfd, .rtf, .string], owner: nil)
                let rich = Self.illustrated(slice, dark: self.isDark)
                if let data = rich.rtfd(
                    from: NSRange(location: 0, length: rich.length),
                    documentAttributes: [:]) {
                    board.setData(data, forType: .rtfd)
                }
                let text = Self.plain(slice)
                board.setString(text, forType: .string)
                let flat = NSAttributedString(string: text)
                if let data = flat.rtf(
                    from: NSRange(location: 0, length: flat.length),
                    documentAttributes: [:]) {
                    board.setData(data, forType: .rtf)
                }
            } else {
                super.copy(sender)
            }
        }

        override func writeSelection(to pboard: NSPasteboard,
                                     type: NSPasteboard.PasteboardType)
            -> Bool {
            let picked = selectedRange()
            var written = false
            if picked.length > 0, let ts = textStorage {
                let slice = ts.attributedSubstring(from: picked)
                if type == .string {
                    written = pboard.setString(Self.plain(slice), forType: type)
                } else if type == .rtfd {
                    let rich = Self.illustrated(slice, dark: self.isDark)
                    let full = NSRange(location: 0, length: rich.length)
                    if let data = rich.rtfd(from: full,
                                            documentAttributes: [:]) {
                        written = pboard.setData(data, forType: type)
                    }
                } else if type == .rtf {
                    // MEASURED: AppKit's plain-RTF writer embeds no picture for
                    // an image attachment -- 324 bytes and no \pict.
                    let text = NSAttributedString(string: Self.plain(slice))
                    let full = NSRange(location: 0, length: text.length)
                    if let data = text.rtf(from: full,
                                           documentAttributes: [:]) {
                        written = pboard.setData(data, forType: type)
                    }
                }
            }
            if !written {
                written = super.writeSelection(to: pboard, type: type)
            }
            return written
        }

        // The TeX a display was written from, in place of the object
        // replacement character that stands for it.
        private static func plain(_ slice: NSAttributedString) -> String {
            let m = NSMutableAttributedString(attributedString: slice)
            let full = NSRange(location: 0, length: m.length)
            for range in Self.attachments(in: m, full).reversed() {
                let tex = m.attribute(atomicCopyKey, at: range.location,
                                      effectiveRange: nil) as? String
                m.replaceCharacters(in: range, with: tex ?? "")
            }
            return m.string
        }

        // The same selection with every formula swapped for a picture of
        // itself, which is the only form a foreign document can render.
        private var isDark: Bool {
            effectiveAppearance
                .bestMatch(from: [.aqua, .darkAqua]) == .darkAqua
        }

        // The VIEW's appearance decides the theme, never the process: a theme
        // forced in the app is invisible to the system appearance.
        private static func illustrated(_ slice: NSAttributedString,
                                        dark: Bool)
            -> NSAttributedString {
            let m = NSMutableAttributedString(attributedString: slice)
            let full = NSRange(location: 0, length: m.length)
            for range in Self.attachments(in: m, full).reversed() {
                let cell = (m.attribute(.attachment, at: range.location,
                                        effectiveRange: nil)
                            as? NSTextAttachment)?.attachmentCell
                if let math = cell as? MathAttachmentCell,
                   let pdf = math.pdf(dark: dark),
                   let image = NSImage(data: pdf) {
                    let shown = NSTextAttachment()
                    shown.image = image
                    m.replaceCharacters(
                        in: range,
                        with: NSAttributedString(attachment: shown))
                }
            }
            return m
        }

        private static func attachments(in m: NSAttributedString,
                                        _ full: NSRange) -> [NSRange] {
            var found: [NSRange] = []
            m.enumerateAttribute(.attachment, in: full,
                                 options: []) { value, range, _ in
                if value != nil { found.append(range) }
            }
            return found
        }

        override func layout() {
            super.layout()
            let resized = bounds.size != lastBounds
            if resized {
                lastBounds = bounds.size
                invalidateIntrinsicContentSize()
            }
            if resized || overlayGeneration != contentGeneration {
                overlayGeneration = contentGeneration
                rebuildCopyOverlays()
            }
        }

        // A corner Copy button per atomic block, reused across layouts by
        // atomic id so a copy checkmark survives a streaming reflow.
        func rebuildCopyOverlays() {
            copyRects = []
            var live: Set<String> = []
            if let lm = layoutManager, let tc = textContainer,
               let ts = textStorage {
                lm.ensureLayout(for: tc)
                for run in atomicRuns(in: ts) {
                    let frame = copyFrame(of: run, layoutManager: lm,
                                          container: tc)
                    let btn = copyButtons[run.id] ?? makeCopyButton(run.id)
                    btn.frame = frame
                    copyButtons[run.id] = btn
                    live.insert(run.id)
                    copyRects.append((run.id, frame))
                }
            }
            for (id, btn) in copyButtons where !live.contains(id) {
                btn.removeFromSuperview()
                copyButtons[id] = nil
            }
        }

        private func copyFrame(of run: AtomicRun,
                               layoutManager lm: NSLayoutManager,
                               container tc: NSTextContainer) -> NSRect {
            let origin = textContainerOrigin
            let gr = lm.glyphRange(forCharacterRange: run.range,
                                   actualCharacterRange: nil)
            let block = lm.boundingRect(forGlyphRange: gr, in: tc)
            let line = lm.lineFragmentUsedRect(forGlyphAt: gr.location,
                                               effectiveRange: nil)
            let right = run.kind == AtomicKind.math.rawValue
                ? lm.lineFragmentRect(forGlyphAt: gr.location,
                                      effectiveRange: nil).maxX
                : block.maxX
            let x = right + origin.x - copyButtonGutter
            let y = line.minY + origin.y +
                    (line.height - copyButtonSide) / 2
            return NSRect(x: x, y: y, width: copyButtonSide,
                          height: copyButtonSide)
        }

        private func makeCopyButton(_ id: String) -> CopyRunButton {
            let btn = CopyRunButton()
            btn.atomicId = id
            btn.autoresizingMask = [.minXMargin]
            addSubview(btn)
            return btn
        }

        // A click landing in a block's corner button copies that block; a drag
        // (selection) leaves a non-empty selection, so it is never a copy.
        override func mouseDown(with event: NSEvent) {
            let p = convert(event.locationInWindow, from: nil)
            let hit = copyRects.first { rc in NSPointInRect(p, rc.rect) }?.id
            super.mouseDown(with: event)
            if let hit, selectedRange().length == 0 { copyBlock(hit) }
        }

        // The block's CURRENT source by atomic id: ranges shift as tokens
        // stream, the id is stable.
        private func copyBlock(_ id: String) {
            let run = textStorage.flatMap { ts in
                atomicRuns(in: ts).first { run in run.id == id }
            }
            if let run {
                copyRun(run)
                copyButtons[id]?.flashDone()
            }
        }
    }
}

// A small Copy button overlaid at a code / table block's corner.
private final class CopyRunButton: NSButton {
    var atomicId = ""

    init() {
        super.init(frame: .zero)
        isBordered = false
        bezelStyle = .regularSquare
        imagePosition = .imageOnly
        imageScaling = .scaleProportionallyDown
        contentTintColor = .secondaryLabelColor
        toolTip = Bundle.main.localizedString(forKey: "Copy", value: "Copy",
                                             table: nil)
        setSymbol("doc.on.doc")
    }

    required init?(coder: NSCoder) { nil }

    override func hitTest(_ point: NSPoint) -> NSView? { nil }

    private func setSymbol(_ name: String) {
        image = NSImage(systemSymbolName: name,
                        accessibilityDescription: toolTip)
    }

    func flashDone() {
        setSymbol("checkmark")
        DispatchQueue.main.asyncAfter(deadline: .now() + 1.2) {
            [weak self] in self?.setSymbol("doc.on.doc")
        }
    }
}
#endif
