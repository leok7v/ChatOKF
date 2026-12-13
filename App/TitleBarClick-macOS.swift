import AppKit
import SwiftUI

struct TitleBarClickMonitor: ViewModifier {

    let onClick: () -> Void

    func body(content: Content) -> some View {
        content.modifier(LocalEventMonitor(mask: .leftMouseDown) { event in
            if TitleBarClickMonitor.inTitleBar(event) { onClick() }
        })
    }

    private static func inTitleBar(_ event: NSEvent) -> Bool {
        var out = false
        if let window = event.window {
            out = event.locationInWindow.y > window.contentLayoutRect.maxY
        }
        return out
    }

}
