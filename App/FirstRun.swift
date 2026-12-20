import Chat
import LLM
import SwiftUI

struct FirstRunView: View {

    @Bindable var model: ChatModel
    @State private var chosen = Models.start
    @State private var helped = false

    private var offered: [String] {
        Models.cards(model.shelf.offered(unlocked: false))
    }

    private var beyond: [String] {
        Models.beyond(model.shelf.offered(unlocked: false))
    }

    var body: some View {
        Group {
            if !helped && !Sidecar.missing.isEmpty && !model.fetch.running {
                helpers
            } else {
                choice
            }
        }
        .frame(maxWidth: 460)
        .padding(.horizontal, 20)
    }

    private static func purpose(_ pack: Sidecar) -> String {
        let out: String
        switch pack {
        case .encoder: out = "Memory, so it can recall earlier chats"
        case .voice: out = "Text to speech, so it can read replies aloud"
        case .hearing: out = "Speech to text, so you can talk to it"
        }
        return Words.say(out)
    }

    private var helpers: some View {
        VStack(spacing: 18) {
            VStack(spacing: 6) {
                Text("Welcome").appFont(.title2).bold()
                Text("A few small helpers first")
                    .appFont(.callout)
                    .foregroundStyle(.secondary)
            }
            VStack(spacing: 0) {
                ForEach(Sidecar.missing, id: \.self) { pack in
                    HStack(alignment: .firstTextBaseline, spacing: 8) {
                        Text(FirstRunView.purpose(pack)).appFont(.callout)
                        Spacer(minLength: 8)
                        Text(pack.sizeText)
                            .appFont(.caption)
                            .foregroundStyle(.secondary)
                        Link("details", destination: pack.page)
                            .appFont(.caption)
                    }
                    .padding(.vertical, 9)
                    Divider()
                }
            }
            Text(Words.say("Everything runs on this device. What you say "
                           + "or type stays on it."))
                .appFont(.callout)
                .foregroundStyle(.secondary)
                .multilineTextAlignment(.center)
            Button("Download", action: help)
                .modifier(Tappable(name: "Download helpers", act: help))
                .buttonStyle(.borderedProminent)
                .controlSize(.large)
                .keyboardShortcut(.defaultAction)
        }
        .padding(.vertical, 32)
    }

    private func help() {
        model.fetchHelpers()
        helped = true
    }

    private var waiting: Bool {
        model.fetch.running && model.fetch.asked == nil
    }

    private var choice: some View {
        VStack(spacing: 14) {
            VStack(spacing: 6) {
                Text(waiting ? "Getting ready" : "Choose a model")
                    .appFont(.title2).bold()
                Text(waiting ? "Keep the app open"
                             : "You can add others later in Settings")
                    .appFont(.callout)
                    .foregroundStyle(.secondary)
            }
            .padding(.top, 24)
            ScrollView {
                VStack(spacing: 6) {
                    ForEach(offered, id: \.self) { name in card(name) }
                    ForEach(beyond, id: \.self) { name in
                        ModelCard(name: name, among: offered,
                                  dimmed: true) {
                            BeyondMark()
                        }
                    }
                }
                .padding(.vertical, 4)
            }
            if let note = model.packs.note, !waiting {
                Text(note).appFont(.caption).foregroundStyle(.tertiary)
            }
            action
                .padding(.bottom, 20)
        }
    }

    private var live: String { model.modelName }

    private var progressNote: String {
        var out = model.packs.note
            ?? Words.say("Preparing the download\u{2026}")
        if let bytes = model.fetch.bytes {
            out = model.fetch.timeLeft.map { eta in
                Words.say("%@, %@", bytes.counter, eta)
            } ?? bytes.counter
        }
        return out
    }

    private var progress: Double {
        model.fetch.bytes?.fraction ?? model.packs.fraction
    }

    @ViewBuilder
    private func card(_ name: String) -> some View {
        if waiting {
            ModelCard(name: name, among: offered,
                      note: name == live ? progressNote : nil,
                      fraction: name == live ? progress : nil,
                      selected: name == live, dimmed: name != live) {
                EmptyView()
            }
        } else {
            Button { chosen = name } label: {
                ModelCard(name: name, among: offered,
                          selected: name == picked) {
                    if name == Models.start {
                        Text("Recommended")
                            .appFont(.caption)
                            .foregroundStyle(Color.accentColor)
                    }
                }
            }
            .buttonStyle(.plain)
            .modifier(Tappable(name: "Choose " + name,
                               act: { chosen = name }))
        }
    }

    private var picked: String {
        offered.contains(chosen) ? chosen : (offered.first ?? chosen)
    }

    @ViewBuilder
    private var action: some View {
        if waiting {
            Button("Cancel and choose again") { model.abortFirst() }
                .modifier(Tappable(name: "Cancel", act: model.abortFirst))
                .controlSize(.large)
                .keyboardShortcut(.cancelAction)
        } else {
            Button(model.fetch.running
                   ? Words.say("Stopping\u{2026}")
                   : Words.say("Download %@",
                               Models.display(picked, among: offered))) {
                model.beginFirst(picked)
            }
            .modifier(Tappable(name: "Download",
                               act: { model.beginFirst(picked) }))
            .buttonStyle(.borderedProminent)
            .controlSize(.large)
            .keyboardShortcut(.defaultAction)
            .disabled(model.fetch.running)
        }
    }

}
