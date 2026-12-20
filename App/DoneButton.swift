import SwiftUI

struct BarGlyph: ViewModifier {

    @Environment(\.appTextScale) private var scale
    @Environment(\.horizontalSizeClass) private var sizeClass

    func body(content: Content) -> some View {
        content
            .font(sizeClass == .compact ? .system(size: 20 * scale) : nil)
            .frame(minWidth: 22, minHeight: 22)
            .contentShape(Rectangle())
    }

}

struct DoneButton: View {

    let action: () -> Void

    var body: some View {
        Button(action: action) {
            Image(systemName: isOS ? "checkmark.circle.fill" : "checkmark")
                .modifier(BarGlyph())
        }
        .modifier(TintedOnPhone())
        .keyboardShortcut(.defaultAction)
        .help("Done")
        .accessibilityLabel("Done")
        .modifier(Tappable(name: "Done", act: action))
    }

}

struct CloseButton: View {

    let action: () -> Void

    var body: some View {
        Button(action: action) {
            Image(systemName: "xmark").modifier(BarGlyph())
        }
        .buttonStyle(.plain)
        .keyboardShortcut(.defaultAction)
        .help("Close")
        .accessibilityLabel("Close")
        .modifier(Tappable(name: "Close", act: action))
    }

}

// The TOOLBAR draws the item's capsule, so no button style reshapes it;
// only sharedBackgroundVisibility(.hidden) removes it.
private struct TintedOnPhone: ViewModifier {

    @ViewBuilder
    func body(content: Content) -> some View {
        if isOS {
            content.buttonStyle(.plain).foregroundStyle(Color.accentColor)
        } else {
            content
        }
    }

}

struct BareToolbarItem<Content: View>: ToolbarContent {

    let placement: ToolbarItemPlacement
    @ViewBuilder let content: () -> Content

    var body: some ToolbarContent {
        if #available(iOS 26.0, macOS 26.0, *) {
            ToolbarItem(placement: placement, content: content)
                .sharedBackgroundVisibility(.hidden)
        } else {
            ToolbarItem(placement: placement, content: content)
        }
    }

}

struct DoneToolbar: ToolbarContent {

    let action: () -> Void

    var body: some ToolbarContent {
        BareToolbarItem(placement: .confirmationAction) {
            DoneButton(action: action)
        }
    }

}

struct CloseToolbar: ToolbarContent {

    let action: () -> Void

    var body: some ToolbarContent {
        BareToolbarItem(placement: .primaryAction) {
            CloseButton(action: action)
        }
    }

}

struct EscapeToClose: View {

    let action: () -> Void

    var body: some View {
        Button("", action: action)
            .keyboardShortcut(.cancelAction)
            .hidden()
    }

}
