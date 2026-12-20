import LLM
import SwiftUI

@MainActor final class Taps {

    struct Spot {
        let id: UUID
        let frame: CGRect
        let press: Press
    }

    final class Press {
        var live = true
        var act: () -> Void = {}
    }

    static let shared = Taps()
    nonisolated static let least: CGFloat = isOS ? 20 : 12
    static let closers: Set<String> = ["Close", "Done", "Menu Close"]

    var screen = CGRect.zero
    private var spots: [String: [Spot]] = [:]

    func place(_ name: String, _ spot: Spot) {
        drop(name, spot.id)
        spots[name, default: []].append(spot)
    }

    func drop(_ name: String, _ id: UUID) {
        spots[name]?.removeAll { spot in spot.id == id }
    }

    private func holds(_ name: String, _ id: UUID) -> Bool {
        spots[name]?.contains { spot in spot.id == id } ?? false
    }

    nonisolated static func fault(_ frame: CGRect?,
                                  on screen: CGRect) -> String? {
        var out: String? = nil
        if let frame {
            if !screen.insetBy(dx: -1, dy: -1).contains(frame) {
                out = "is at \(frame), outside \(screen)"
            } else if min(frame.width, frame.height) < least {
                out = "is too small for a finger, \(frame.size)"
            }
        } else {
            out = "is not on the screen"
        }
        return out
    }

    func tap(_ name: String, hold: Double) async -> Bool {
        let named = spots[name] ?? []
        let spot = named.last { one in
            Taps.fault(one.frame, on: screen) == nil
        } ?? named.last
        var fault = Taps.fault(spot?.frame, on: screen)
            ?? (spot?.press.live == false ? "is disabled" : nil)
        if fault == nil, let spot {
            spot.press.act()
            try? await Task.sleep(for: .seconds(hold))
            if Taps.closers.contains(name), holds(name, spot.id) {
                fault = "is still there after the tap"
            }
        }
        Diag.shared.report(.turn, "[tap] " + (fault.map { text in
            "FAULT \(name) \(text)"
        } ?? "ok \(name) at \(spot?.frame ?? .zero)"))
        return fault == nil
    }
}

struct Tappable: ViewModifier {

    let name: String
    let act: () -> Void
    @Environment(\.isEnabled) private var live
    @State private var id = UUID()
    @State private var press = Taps.Press()

    func body(content: Content) -> some View {
        press.act = act
        press.live = live
        return content
            .onGeometryChange(for: CGRect.self, of: { geo in
                geo.frame(in: .global)
            }, action: { frame in
                Taps.shared.place(name, Taps.Spot(id: id, frame: frame,
                                                  press: press))
            })
            .onDisappear { Taps.shared.drop(name, id) }
    }
}

struct TapScreen: ViewModifier {

    func body(content: Content) -> some View {
        content.onGeometryChange(for: CGRect.self, of: { geo in
            let inner = geo.frame(in: .global)
            let edge = geo.safeAreaInsets
            return CGRect(x: inner.minX - edge.leading,
                          y: inner.minY - edge.top,
                          width: inner.width + edge.leading + edge.trailing,
                          height: inner.height + edge.top + edge.bottom)
        }, action: { frame in Taps.shared.screen = frame })
    }
}
