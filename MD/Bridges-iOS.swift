#if os(iOS)
import SwiftUI
import UIKit

// The background color a run carried BEFORE a find tint replaced it, stashed in
// the text storage so clearing a find restores code / table tints.
private let findBaseBgKey = NSAttributedString.Key("MD.find.baseBg")

// iOS backing for NativeText. Self-sizing, non-scrolling, selectable.
extension NativeText: UIViewRepresentable {

    func makeUIView(context: Context) -> ResizingTextView {
        let v = ResizingTextView.textKit1()
        v.isEditable = false
        v.isSelectable = selectable
        // A whole-document surface scrolls internally so Find can
        // scrollRangeToVisible; a per-block chat surface self-sizes.
        v.scrolls = scrolls
        v.isScrollEnabled = scrolls
        v.backgroundColor = .clear
        v.textContainerInset = .zero
        v.textContainer.lineFragmentPadding = 0
        v.adjustsFontForContentSizeCategory = true
        v.linkTextAttributes = [
            .foregroundColor: UIColor.link,
            .underlineStyle: NSUnderlineStyle.single.rawValue,
        ]
        v.setContentCompressionResistancePriority(.defaultLow,
                                                  for: .horizontal)
        v.nowrap = nowrap
        if nowrap {
            v.textContainer.widthTracksTextView = false
            v.textContainer.size = CGSize(
                width: CGFloat.greatestFiniteMagnitude,
                height: CGFloat.greatestFiniteMagnitude)
        }
        v.findId = findId
        v.findController = find
        if let find, let findId { find.register(findId, v) }
        return v
    }

    static func dismantleUIView(_ v: ResizingTextView, coordinator: ()) {
        if let id = v.findId { v.findController?.unregister(id, v) }
    }

    func updateUIView(_ v: ResizingTextView, context: Context) {
        v.nowrap = nowrap
        v.isSelectable = selectable
        let next = MarkdownDiag.timed("resolve") { resolved() }
        MarkdownDiag.timed("setText len=\(next.length)") {
            v.applyResolved(next)
        }
        v.setSpoken(speaking)
    }

    // Height computed for the PROPOSED width: inside a LazyVStack the
    // intrinsic-size invalidation is ignored and every block stays one line.
    func sizeThatFits(_ proposal: ProposedViewSize,
                      uiView v: ResizingTextView,
                      context: Context) -> CGSize? {
        var result: CGSize? = nil
        // A scrolling surface accepts the proposed size (fills its frame); only
        // the self-sizing surface computes a height.
        if !nowrap, !scrolls, let w = proposal.width, w > 0, w.isFinite {
            let fit = MarkdownDiag.timed("size len=\(v.textStorage.length)") {
                v.sizeThatFits(
                    CGSize(width: w, height: .greatestFiniteMagnitude))
            }
            result = CGSize(width: w, height: ceil(fit.height))
        }
        return result
    }

    final class ResizingTextView: UITextView, FindableTextView,
                                  UITextViewDelegate {

        // The designated initializer: usingTextLayoutManager skips a Swift
        // subclass's stored-property initializers (MEASURED on iOS 18).
        static func textKit1() -> ResizingTextView {
            let storage = NSTextStorage()
            let layout = NSLayoutManager()
            let container = NSTextContainer(
                size: CGSize(width: 0,
                             height: CGFloat.greatestFiniteMagnitude))
            storage.addLayoutManager(layout)
            layout.addTextContainer(container)
            let view = ResizingTextView(frame: .zero,
                                        textContainer: container)
            view.delegate = view
            return view
        }

        private func opens(_ item: UITextItem) -> Bool {
            var result = true
            if case .link(let url) = item.content {
                result = Markdown.safeLink(url)
            }
            return result
        }

        func textView(_ textView: UITextView,
                      primaryActionFor textItem: UITextItem,
                      defaultAction: UIAction) -> UIAction? {
            opens(textItem) ? defaultAction : nil
        }

        func textView(_ textView: UITextView,
                      menuConfigurationFor textItem: UITextItem,
                      defaultMenu: UIMenu) -> UITextItem.MenuConfiguration? {
            opens(textItem) ? UITextItem.MenuConfiguration(menu: defaultMenu)
                            : nil
        }

        var nowrap: Bool = false
        var scrolls: Bool = false
        var findId: UUID?
        weak var findController: MarkdownFindController?
        private var lastWidth: CGFloat = 0
        private var contentGeneration = 0
        private var overlayGeneration = -1
        private var marks = FindMarks()
        private var copyButtons: [String: CopyRunButton] = [:]

        var liveFindCount: Int { marks.matches.count }

        // The active match's vertical center as a fraction of the laid-out
        // height, so the transcript can scroll the exact line into view.
        func activeMatchFraction() -> CGFloat? {
            var result: CGFloat? = nil
            if let match = marks.activeMatch(within: textStorage.length) {
                let gr = layoutManager.glyphRange(
                    forCharacterRange: match,
                    actualCharacterRange: nil)
                let rect = layoutManager.boundingRect(forGlyphRange: gr,
                                                      in: textContainer)
                let h = layoutManager.usedRect(for: textContainer).height
                if h > 0 { result = min(1, max(0, rect.midY / h)) }
            }
            return result
        }

        // Find and spoken tints are real backgrounds here: stripped before
        // the diff and re-tinted after, or the splice reads them as edits.
        func applyResolved(_ next: NSAttributedString) {
            let tinted = !marks.query.isEmpty || marks.spokenRange != nil
            if tinted { clearHighlights() }
            let changed = applyIncremental(textStorage, next)
            if changed {
                contentGeneration += 1
                invalidateIntrinsicContentSize()
                setNeedsLayout()
            }
            if tinted || (changed && marks.spokenText != nil) {
                reapplyFind()
            }
        }

        // Concrete (never a dynamic system color, which resolves to nil off a
        // trait environment and aborts the attribute set).
        private func color(_ tint: FindTint) -> UIColor {
            let c = tint.rgba
            return UIColor(red: c.red, green: c.green, blue: c.blue,
                           alpha: c.alpha)
        }

        // Highlight EVERY match; the controller activates one later. No
        // selection here, so other bubbles do not each grab a selection.
        func findAll(_ query: String, caseSensitive: Bool) -> Int {
            let count = marks.findAll(query, caseSensitive: caseSensitive,
                                      in: text)
            highlightAll()
            return count
        }

        func setActive(_ localIndex: Int?) {
            marks.active = localIndex
            highlightAll()
            if let match = marks.activeMatch(within: textStorage.length) {
                selectedRange = match
                scrollRangeToVisible(match)
            } else {
                selectedRange = NSRange(location: 0, length: 0)
            }
        }

        func clearFind() {
            marks.clear()
            highlightAll()
        }

        func reapplyFind() {
            marks.reapply(in: text)
            highlightAll()
        }

        func setSpoken(_ spoken: String?) {
            if marks.speak(spoken, in: text) { highlightAll() }
        }

        // UIKit's NSLayoutManager has no temporary attributes, so find tints
        // are real .backgroundColor.
        private func clearHighlights() {
            let full = NSRange(location: 0, length: textStorage.length)
            var restores: [(range: NSRange, base: Any)] = []
            textStorage.enumerateAttribute(findBaseBgKey, in: full,
                                           options: []) { val, r, _ in
                if let val { restores.append((r, val)) }
            }
            for e in restores {
                if let color = e.base as? UIColor {
                    textStorage.addAttribute(.backgroundColor, value: color,
                                             range: e.range)
                } else {
                    textStorage.removeAttribute(.backgroundColor,
                                                range: e.range)
                }
                textStorage.removeAttribute(findBaseBgKey, range: e.range)
            }
        }

        // The ONE writer of tinted backgrounds. Tints are computed from local
        // copies first: a write can re-enter here and reassign findMatches.
        private func highlightAll() {
            let tinted = marks.tints(within: textStorage.length)
            textStorage.beginEditing()
            clearHighlights()
            for entry in tinted {
                var bases: [(range: NSRange, base: Any)] = []
                textStorage.enumerateAttribute(.backgroundColor,
                                               in: entry.range,
                                               options: []) { val, sub, _ in
                    bases.append((sub, val ?? NSNull()))
                }
                for b in bases where
                    textStorage.attribute(findBaseBgKey, at: b.range.location,
                                          effectiveRange: nil) == nil {
                    textStorage.addAttribute(findBaseBgKey, value: b.base,
                                             range: b.range)
                }
                textStorage.addAttribute(.backgroundColor,
                                         value: color(entry.tint),
                                         range: entry.range)
            }
            textStorage.endEditing()
        }

        override var intrinsicContentSize: CGSize {
            // A scrolling surface fills whatever frame it is given; only the
            // self-sizing per-block surface reports its content height.
            if scrolls {
                return CGSize(width: UIView.noIntrinsicMetric,
                              height: UIView.noIntrinsicMetric)
            }
            layoutManager.ensureLayout(for: textContainer)
            let r = layoutManager.usedRect(for: textContainer)
            let h = r.height + textContainerInset.top +
                    textContainerInset.bottom
            let w = nowrap
                ? r.width + textContainerInset.left + textContainerInset.right
                : UIView.noIntrinsicMetric
            return CGSize(width: w, height: h)
        }

        override func layoutSubviews() {
            super.layoutSubviews()
            let resized = bounds.size.width != lastWidth
            if resized {
                lastWidth = bounds.size.width
                invalidateIntrinsicContentSize()
            }
            if resized || overlayGeneration != contentGeneration {
                overlayGeneration = contentGeneration
                rebuildCopyOverlays()
            }
        }

        // A REAL control, unlike the macOS twin's decorative one: a touch
        // selection begins with a long press, which a button does not steal.
        private func rebuildCopyOverlays() {
            var live: Set<String> = []
            layoutManager.ensureLayout(for: textContainer)
            for run in atomicRuns(in: textStorage) {
                let btn = copyButtons[run.id] ?? makeCopyButton(run.id)
                btn.frame = copyFrame(of: run)
                copyButtons[run.id] = btn
                live.insert(run.id)
            }
            for (id, btn) in copyButtons where !live.contains(id) {
                btn.removeFromSuperview()
                copyButtons[id] = nil
            }
        }

        private func copyFrame(of run: AtomicRun) -> CGRect {
            let inset = textContainerInset
            let gr = layoutManager.glyphRange(forCharacterRange: run.range,
                                              actualCharacterRange: nil)
            let block = layoutManager.boundingRect(forGlyphRange: gr,
                                                   in: textContainer)
            let line = layoutManager.lineFragmentUsedRect(
                forGlyphAt: gr.location, effectiveRange: nil)
            let right = run.kind == AtomicKind.math.rawValue
                ? layoutManager.lineFragmentRect(
                    forGlyphAt: gr.location, effectiveRange: nil).maxX
                : block.maxX
            let side = CopyRunButton.side
            return CGRect(x: right + inset.left - side - 4,
                          y: line.minY + inset.top + (line.height - side) / 2,
                          width: side, height: side)
        }

        private func makeCopyButton(_ id: String) -> CopyRunButton {
            let btn = CopyRunButton()
            btn.atomicId = id
            btn.addAction(UIAction { [weak self] _ in
                self?.copyBlock(id)
            }, for: .touchUpInside)
            addSubview(btn)
            return btn
        }

        // The block's CURRENT source by atomic id: ranges shift as tokens
        // stream, the id is stable.
        private func copyBlock(_ id: String) {
            let run = atomicRuns(in: textStorage)
                .first { run in run.id == id }
            if let run {
                copyRun(run)
                copyButtons[id]?.flashDone()
            }
        }
    }
}

private final class CopyRunButton: UIButton {

    static let side: CGFloat = 26

    var atomicId = ""

    init() {
        super.init(frame: .zero)
        tintColor = .secondaryLabel
        accessibilityLabel = Bundle.main.localizedString(
            forKey: "Copy", value: "Copy", table: nil)
        setSymbol("doc.on.doc")
    }

    required init?(coder: NSCoder) { nil }

    private func setSymbol(_ name: String) {
        setImage(UIImage(systemName: name), for: .normal)
    }

    func flashDone() {
        setSymbol("checkmark")
        DispatchQueue.main.asyncAfter(deadline: .now() + 1.2) {
            [weak self] in self?.setSymbol("doc.on.doc")
        }
    }
}
#endif
