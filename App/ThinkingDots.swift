import SwiftUI

struct WaitingMark: View {

    @State private var shown = false

    var body: some View {
        ThinkingDots()
            .padding(10)
            .opacity(shown ? 1 : 0)
            .task {
                try? await Task.sleep(for: .milliseconds(500))
                if !Task.isCancelled {
                    withAnimation(.easeIn(duration: 0.4)) { shown = true }
                }
            }
            .onAppear { ThinkingHaptics.begin() }
            .onDisappear { ThinkingHaptics.end() }
            .accessibilityLabel("Working")
    }

}

struct ThinkingDots: View {

    static let count = 3
    static let cycle: Double = 1.2
    static let size: CGFloat = 7
    @ScaledMetric(relativeTo: .body) private var scale: CGFloat = 1
    @State private var lit = false

    static func wave(_ index: Int) -> Animation {
        .easeInOut(duration: ThinkingDots.cycle / 2)
            .repeatForever(autoreverses: true)
            .delay(ThinkingDots.cycle / Double(ThinkingDots.count)
                   * Double(index))
    }

    var body: some View {
        HStack(spacing: ThinkingDots.size * 0.7 * scale) {
            ForEach(0..<ThinkingDots.count, id: \.self) { index in
                Circle()
                    .frame(width: ThinkingDots.size * scale,
                           height: ThinkingDots.size * scale)
                    .opacity(lit ? 0.95 : 0.3)
                    .offset(y: lit ? -1.5 * scale : 0)
                    .animation(ThinkingDots.wave(index), value: lit)
            }
        }
        .foregroundStyle(.secondary)
        .padding(.horizontal, 12 * scale)
        .padding(.vertical, 9 * scale)
        .background(Color.gray.opacity(0.15), in: Capsule())
        .onAppear { lit = true }
    }

}
