import Chat
import LLM
import SwiftUI

struct ModelCard<Trailing: View>: View {

    let name: String
    let among: [String]
    var note: String? = nil
    var caution: String? = nil
    var fraction: Double? = nil
    var selected = false
    var dimmed = false
    @ViewBuilder let trailing: () -> Trailing

    private var size: String {
        ByteCountFormatter.string(
            fromByteCount: ModelCatalog.source(name)?.bytes ?? 0,
            countStyle: .file)
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 2) {
            HStack(alignment: .firstTextBaseline, spacing: 8) {
                Text(Models.display(name, among: among))
                    .appFont(.headline)
                Text(size)
                    .appFont(.caption)
                    .foregroundStyle(.secondary)
                Spacer(minLength: 8)
                trailing()
            }
            if let fraction {
                ProgressView(value: fraction)
            }
            Text(note ?? Words.say(Models.blurb(name)))
                .appFont(.caption)
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
            if let caution { CautionLine(text: caution) }
        }
        .padding(.horizontal, 12)
        .padding(.vertical, 7)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(Color.primary.opacity(0.055),
                    in: RoundedRectangle(cornerRadius: 10))
        .overlay {
            RoundedRectangle(cornerRadius: 10)
                .stroke(selected ? AnyShapeStyle(Color.accentColor)
                                 : AnyShapeStyle(.separator.opacity(0.6)),
                        lineWidth: selected ? 1.5 : 0.5)
        }
        .opacity(dimmed ? 0.45 : 1)
        .contentShape(Rectangle())
    }

}

struct CautionLine: View {

    let text: String

    var body: some View {
        Label(text, systemImage: "exclamationmark.triangle.fill")
            .appFont(.caption)
            .foregroundStyle(.orange)
            .fixedSize(horizontal: false, vertical: true)
    }

}

struct BeyondMark: View {

    var body: some View {
        HStack(spacing: 5) {
            Text(isOS ? "macOS" : "Needs more memory")
            if isOS { Image(systemName: "macbook") }
        }
        .appFont(.caption)
        .foregroundStyle(.secondary)
        .accessibilityElement(children: .ignore)
        .accessibilityLabel(isOS ? "Available on a Mac"
                                 : "Needs more memory")
    }

}
