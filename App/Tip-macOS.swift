import AppKit
import SwiftUI

private final class TipSurface: NSView {

    override func hitTest(_ point: NSPoint) -> NSView? { nil }

}

private struct TipArea: NSViewRepresentable {

    let text: String

    func makeNSView(context: Context) -> TipSurface {
        let surface = TipSurface()
        surface.toolTip = text
        return surface
    }

    func updateNSView(_ surface: TipSurface, context: Context) {
        surface.toolTip = text
    }

}

extension View {

    func tip(_ english: String) -> some View {
        overlay { TipArea(text: Words.say(english)) }
    }

}
