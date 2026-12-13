import AppKit
import SwiftUI

struct LocalEventMonitor: ViewModifier {

    let mask: NSEvent.EventTypeMask
    let handle: (NSEvent) -> Void
    @State private var monitor: Any?

    func body(content: Content) -> some View {
        content
            .onAppear {
                if monitor == nil {
                    monitor = NSEvent.addLocalMonitorForEvents(
                        matching: mask) { event in
                        MainActor.assumeIsolated { handle(event) }
                        return event
                    }
                }
            }
            .onDisappear {
                if let m = monitor { NSEvent.removeMonitor(m); monitor = nil }
            }
    }

}
