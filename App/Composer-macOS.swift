import SwiftUI
import UniformTypeIdentifiers

struct AttachButton: View {

    let model: ChatModel
    @State private var showImporter = false

    var body: some View {
        Button { showImporter = true } label: {
            Image(systemName: model.draft.glyph)
                .frame(width: 22, height: 22)
        }
        .buttonStyle(.plain)
        .foregroundStyle(Color.accentColor)
        .disabled(model.busy)
        .help(model.attachHelp)
        .fileImporter(isPresented: $showImporter,
                      allowedContentTypes: model.attachableTypes,
                      allowsMultipleSelection: true) { result in
            if case let .success(urls) = result {
                model.handleDrop(urls, at: model.draft.caret)
            }
        }
    }

}

struct EffortMenu: View {

    let model: ChatModel

    var body: some View {
        Menu {
            ForEach(model.effortChoices) { level in
                Button(level.label) { model.setReasoningEffort(level) }
            }
        } label: {
            HStack(spacing: 3) {
                Text(model.shownEffort.label)
                Image(systemName: "chevron.down")
                    .imageScale(.small)
            }
            .foregroundStyle(Color.secondary)
        }
        .menuStyle(.borderlessButton)
        .menuIndicator(.hidden)
        .fixedSize()
        .help("Reasoning effort")
    }

}
