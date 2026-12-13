import AppKit
import SwiftUI

struct OptionKeyMonitor: ViewModifier {

    @Binding var down: Bool

    func body(content: Content) -> some View {
        content.modifier(LocalEventMonitor(mask: .flagsChanged) { event in
            down = event.modifierFlags.contains(.option)
        })
    }

}
