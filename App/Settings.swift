import Chat
import LLM
import SwiftUI
import TTS

struct SettingsView: View {

    @Bindable var model: ChatModel
    let onClose: () -> Void
    @State private var deleteName: String?
    @State private var confirmReset = false
    @State private var confirmClear = false
    @State private var confirmForget = false
    @State private var confirmResumable = false
    @State private var confirmEmpty = false
    @State private var deleteKept: KeptRow?
    @State private var storageSort: StorageSort = .size
    @State private var modelBytes: Int64 = 0
    @ScaledMetric(relativeTo: .body) private var railWidth: CGFloat = 215
    @ScaledMetric(relativeTo: .body) private var railIcon: CGFloat = 20
    @State private var draftZoom: Zoom?
    @State private var gateRevision = 0
    @State private var searchRevision = 0
    @State private var path: [Category] = []
    @State private var useEnglish = UserDefaults.standard
        .stringArray(forKey: "AppleLanguages") == ["en"]

    private var zoom: Zoom { draftZoom ?? model.zoom }

    private func dismiss() {
        if let draftZoom { model.zoom = draftZoom }
        onClose()
    }

    enum Category: String, CaseIterable, Identifiable {
        case system = "Assistant"
        case models = "Models"
        case voice = "Voice"
        case view = "View"
        case intelligence = "Intelligence"
        case privacy = "Privacy"
        case storage = "Storage"
        case misc = "Misc"
        case diagnostics = "Diagnostics"
        case about = "About"
        var id: String { rawValue }
        var label: String { Words.say(rawValue) }
        var symbol: String {
            switch self {
            case .system: return "text.bubble"
            case .models: return "internaldrive"
            case .voice: return "waveform"
            case .view: return "paintbrush"
            case .intelligence: return "brain"
            case .privacy: return "hand.raised"
            case .storage: return "externaldrive"
            case .misc: return "slider.horizontal.3"
            case .diagnostics: return "stethoscope"
            case .about: return "info.circle"
            }
        }
    }

    var body: some View {
        Group {
            if isOS {
                compactBody
            } else {
                regularBody
            }
        }
        .modifier(OptionKeyMonitor(down: $model.optionDown))
        .alert("Factory reset?", isPresented: $confirmReset) {
            Button("Proceed", role: .destructive) { model.factoryReset() }
            Button("Cancel", role: .cancel) { }
        } message: {
            Text(Words.say("Deletes everything this app keeps on this "
               + "device:\n\n- every downloaded model and voice\n- every "
               + "conversation, with its pictures, and the trash\n- every "
               + "memory\n- every setting\n\nThen the app quits. This cannot "
               + "be undone."))
        }
        .alert("Clear all conversations?", isPresented: $confirmClear) {
            Button("Clear", role: .destructive) {
                model.clearAllConversations()
            }
            Button("Cancel", role: .cancel) { }
        } message: {
            Text("Trashes every conversation for 30 days.")
        }
        .alert("Forget everything?", isPresented: $confirmForget) {
            Button("Forget", role: .destructive) {
                model.forgetAllMemories()
            }
            Button("Cancel", role: .cancel) { }
        } message: {
            Text("Deletes every memory. The conversations stay.")
        }
        .alert("Resumable is a preview", isPresented: $confirmResumable) {
            Button("Turn On") {
                model.resumableNoticed = true
                model.resumable = true
            }
            Button("Not Now", role: .cancel) { }
        } message: {
            Text(Words.say("Keeps each conversation ready to continue, up "
               + "to a hundred megabytes for a long one.\n\nA preview of a "
               + "Pro feature: it may change or go away, and what it keeps "
               + "may not carry over. Your conversations are not affected."))
        }
        .alert("Empty the trash?", isPresented: $confirmEmpty) {
            Button("Empty", role: .destructive) {
                model.edit(chats: .emptyTrash)
            }
            Button("Cancel", role: .cancel) { }
        } message: {
            Text("Deletes everything in the trash. This cannot be undone.")
        }
        .alert("Delete \(deleteKept?.title ?? "")?",
               isPresented: Binding(
            get: { deleteKept != nil },
            set: { shown in if !shown { deleteKept = nil } }
        )) {
            Button("Delete", role: .destructive) {
                if let row = deleteKept { model.edit(chats: .trash(row.id)) }
                deleteKept = nil
            }
            Button("Cancel", role: .cancel) { deleteKept = nil }
        } message: {
            Text(Words.say("Moves the conversation to the trash for 30 "
                           + "days and frees %@ now.",
                           SettingsView.bytes(deleteKept?.bytes ?? 0)))
        }
    }

    private var opensModels: Bool { model.screen == .settings(direct: true) }

    private var compactBody: some View {
        NavigationStack(path: $path) {
            List {
                ForEach(categories) { item in
                    NavigationLink(value: item) {
                        Label(item.label, systemImage: item.symbol)
                    }
                }
            }
            .navigationDestination(for: Category.self) { item in
                let direct = opensModels && item == .models
                paneScroll(item)
                    .navigationTitle(item.label)
                    .navigationBarBackButtonHidden(direct)
                    .toolbar { if direct { DoneToolbar(action: dismiss) } }
            }
            .navigationTitle("Settings")
            .toolbar { DoneToolbar(action: dismiss) }
        }
        .onAppear {
            if model.settingsCategory != .system {
                path = [model.settingsCategory]
            }
        }
        .onChange(of: path) { _, now in
            if now.isEmpty, opensModels {
                dismiss()
            } else {
                model.settingsCategory = now.last ?? .system
            }
        }
        .onChange(of: model.settingsCategory) { _, now in
            let wanted: [Category] = now == .system ? [] : [now]
            if path != wanted { path = wanted }
        }
    }

    private var regularBody: some View {
        VStack(spacing: 0) {
            HStack {
                Label("Settings", systemImage: "gearshape")
                    .appFont(.headline)
                Spacer()
                DoneButton(action: dismiss)
                EscapeToClose(action: dismiss)
            }
            .padding(12)
            Divider()
            HStack(spacing: 0) {
                rail
                Divider()
                paneScroll(category)
            }
        }
    }

    private var categories: [Category] {
        Category.allCases.filter { c in
            (c != .voice || model.speech.available)
                && (c != .diagnostics || model.statusLine)
                && (c != .storage || model.showsStorage)
        }
    }

    private var rail: some View {
        let current = category
        return VStack(alignment: .leading, spacing: 4) {
            ForEach(categories) { item in railRow(item, current) }
            Spacer()
        }
        .padding(12)
        .frame(width: min(railWidth, 300) * model.zoom.scale)
    }

    private func railRow(_ item: Category,
                         _ current: Category) -> some View {
        let selected = current == item
        return Button {
            model.settingsCategory = item
        } label: {
            HStack(spacing: 8) {
                Image(systemName: item.symbol).frame(width: railIcon)
                Text(item.label)
                Spacer()
            }
            .padding(.horizontal, 10)
            .padding(.vertical, 7)
            .background(selected ? Color.accentColor : .clear,
                        in: RoundedRectangle(cornerRadius: 7))
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .foregroundStyle(selected ? Color.white : Color.primary)
    }

    private func paneScroll(_ item: Category) -> some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 18) {
                pane(item)
            }
            .padding(20)
            .frame(maxWidth: 720, alignment: .leading)
            .frame(maxWidth: .infinity, alignment: .leading)
        }
    }

    @ViewBuilder
    private func pane(_ item: Category) -> some View {
        switch item {
        case .system: systemPane
        case .models: modelsPane
        case .voice: voicePane
        case .view: viewPane
        case .intelligence: intelligencePane
        case .privacy: privacyPane
        case .storage: storagePane
        case .misc: miscPane
        case .diagnostics: diagnosticsPane
        case .about: aboutPane
        }
    }

    private var cardFill: some ShapeStyle { Color.primary.opacity(0.055) }

    private func card<Content: View>(
        @ViewBuilder _ content: () -> Content) -> some View {
        VStack(spacing: 0) { content() }
            .frame(maxWidth: .infinity, alignment: .leading)
            .background(cardFill, in: RoundedRectangle(cornerRadius: 10))
            .overlay {
                RoundedRectangle(cornerRadius: 10)
                    .stroke(.separator.opacity(0.6), lineWidth: 0.5)
            }
    }

    private var hairline: some View {
        Divider().padding(.leading, 14)
    }

    private func heading(_ text: String) -> some View {
        Text(Words.say(text))
            .appFont(.callout)
            .bold()
            .foregroundStyle(.secondary)
            .padding(.leading, 4)
            .padding(.top, 2)
    }

    private func row<Control: View>(
        _ label: String, _ detail: String? = nil,
        @ViewBuilder control: () -> Control) -> some View {
        rowLayout(label, detail.flatMap { d in
                      d.isEmpty ? nil : Text(Words.say(d))
                  }, control: control)
    }

    private func rowLayout<Control: View>(
        _ label: String, _ detail: Text?,
        @ViewBuilder control: () -> Control) -> some View {
        VStack(alignment: .leading, spacing: 4) {
            HStack(spacing: 12) {
                Text(Words.say(label))
                Spacer(minLength: 12)
                control()
            }
            if let detail { explained(detail) }
        }
        .padding(.horizontal, 14)
        .padding(.vertical, 11)
        .frame(maxWidth: .infinity, alignment: .leading)
    }

    private func wideRow<Control: View>(
        _ label: String?, _ detail: String? = nil,
        @ViewBuilder control: () -> Control) -> some View {
        VStack(alignment: .leading, spacing: 8) {
            if let label { Text(Words.say(label)) }
            control()
            if let detail, !detail.isEmpty { explain(detail) }
        }
        .padding(.horizontal, 14)
        .padding(.vertical, 11)
        .frame(maxWidth: .infinity, alignment: .leading)
    }

    private func switchRow(_ label: String, _ detail: String,
                           _ isOn: Binding<Bool>) -> some View {
        row(label, detail) {
            Toggle("", isOn: isOn)
                .labelsHidden()
                .toggleStyle(.switch)
        }
    }

    static let paneScheme = "chatokf-settings"

    private var webAccessDetail: AttributedString {
        var link = AttributedString(Category.privacy.label)
        link.link = URL(string: SettingsView.paneScheme + ":privacy")
        link.swiftUI.foregroundColor = .accentColor
        let parts = Words.say("Search, Wikipedia, pages, headlines and "
                              + "weather. What is searched for leaves this "
                              + "device. See %@ for details.")
            .components(separatedBy: "%@")
        return AttributedString(parts.first ?? "")
            + link + AttributedString(parts.count > 1 ? parts[1] : "")
    }

    private var webAccessRow: some View {
        rowLayout("Web Access", Text(webAccessDetail)) {
            Toggle("", isOn: Binding(
                get: { model.webAccess },
                set: { on in model.setAccess(web: on) }
            ))
            .labelsHidden()
            .toggleStyle(.switch)
        }
        .environment(\.openURL, OpenURLAction { url in openPane(url) })
    }

    private func openPane(_ url: URL) -> OpenURLAction.Result {
        var out = OpenURLAction.Result.systemAction
        if url.scheme == SettingsView.paneScheme {
            show(.privacy)
            out = .handled
        }
        return out
    }

    private func show(_ pane: Category) {
        if isOS {
            path.append(pane)
        } else {
            model.settingsCategory = pane
        }
    }

    private func note(_ text: String) -> some View {
        explain(text)
            .padding(.horizontal, 4)
    }

    private var aboutPane: some View {
        VStack(alignment: .leading, spacing: 18) {
            title("About")
            card {
                creditRow(Credits.app)
                if !Instrument.built.isEmpty {
                    hairline
                    row("Build") {
                        Text(Instrument.built)
                            .monospacedDigit()
                            .foregroundStyle(.secondary)
                    }
                }
            }
            note("Built on the work below: who made it, its terms, and "
                + "what changed here.")
            card {
                ForEach(Credits.all) { item in
                    if item.id != Credits.all.first?.id { hairline }
                    creditRow(item)
                }
            }
            heading("The reading voice")
            note("Supertonic 3 by Supertone Inc., under the BigScience "
                + "Open RAIL-M License. Its restrictions apply to every use "
                + "of the voice and to whatever it says.")
            card {
                VoiceRestrictions()
                    .padding(.horizontal, 14)
                    .padding(.vertical, 12)
                hairline
                Link("The license on Hugging Face",
                     destination: VoiceTerms.licenceURL)
                    .appFont(.callout)
                    .padding(.horizontal, 14)
                    .padding(.vertical, 11)
                    .frame(maxWidth: .infinity, alignment: .leading)
            }
            heading("Licences")
            card {
                licence("MIT License", Licence.mit)
                hairline
                licence("Apache License 2.0", Licence.apache2)
                hairline
                licence("BigScience Open RAIL-M License", Licence.openRailM)
            }
        }
    }

    private func creditRow(_ item: Credit) -> some View {
        VStack(alignment: .leading, spacing: 3) {
            HStack(spacing: 6) {
                Text(item.name).bold()
                Text(item.terms)
                    .appFont(.caption)
                    .foregroundStyle(.secondary)
            }
            Text(item.author).appFont(.callout)
            if let link = item.link {
                Link(item.source, destination: link).appFont(.caption)
            }
            explained(Text(item.changed))
        }
        .padding(.horizontal, 14)
        .padding(.vertical, 11)
        .frame(maxWidth: .infinity, alignment: .leading)
    }

    private func licence(_ name: String, _ text: String) -> some View {
        DisclosureGroup(name) {
            ScrollView {
                Text(text)
                    .appFont(.caption2)
                    .monospaced()
                    .textSelection(.enabled)
                    .fixedSize(horizontal: false, vertical: true)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .padding(.vertical, 6)
            }
            .frame(maxHeight: 260)
        }
        .padding(.horizontal, 14)
        .padding(.vertical, 11)
    }

    @State private var voiceGroup = "F"

    private var shownVoices: [SpeechVoice] {
        Speech.voices.filter { v in v.id.hasPrefix(voiceGroup) }
    }

    private var voicePane: some View {
        @Bindable var speech = model.speech
        return VStack(alignment: .leading, spacing: 18) {
            title("Voice")
            card {
                wideRow("Speak") {
                    Picker("Speak", selection: Binding(
                        get: { speech.mode },
                        set: { wish in speech.choose(wish) }
                    )) {
                        ForEach(VoiceSession.Mode.allCases) { mode in
                            Text(mode.label).tag(mode)
                        }
                    }
                    .pickerStyle(.segmented)
                    .labelsHidden()
                }
                hairline
                row("Speed") {
                    HStack(spacing: 10) {
                        Slider(value: $speech.speed, in: 0.7...1.5, step: 0.05)
                            .frame(maxWidth: 220)
                        Text(String(format: "%.2fx", speech.speed))
                            .monospacedDigit()
                            .foregroundStyle(.secondary)
                    }
                }
            }
            heading("Voices")
            Picker("Voices", selection: $voiceGroup) {
                Text("Female").tag("F")
                Text("Male").tag("M")
            }
            .pickerStyle(.segmented)
            .labelsHidden()
            card {
                ForEach(shownVoices) { v in
                    if v.id != shownVoices.first?.id { hairline }
                    voiceRow(v)
                }
            }
        }
        .onAppear { voiceGroup = String(pickedVoice.id.prefix(1)) }
    }

    private var pickedVoice: SpeechVoice {
        Speech.voice(named: model.speech.voiceName) ?? Speech.defaultVoice
    }

    private func voiceRow(_ v: SpeechVoice) -> some View {
        let picked = v.id == pickedVoice.id
        return Button {
            model.speech.voiceName = v.name
            model.speech.preview(v)
        } label: {
            HStack(spacing: 8) {
                Image(systemName: picked ? "checkmark.circle.fill" : "circle")
                    .foregroundStyle(picked ? Color.accentColor : .secondary)
                Text(v.name)
                    .frame(minWidth: 64, alignment: .leading)
                Text(Words.say(v.detail))
                    .appFont(.caption)
                    .foregroundStyle(.secondary)
                    .lineLimit(1)
                Spacer()
                Image(systemName: "play.circle")
                    .foregroundStyle(.secondary)
            }
            .padding(.horizontal, 14)
            .padding(.vertical, 6)
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
    }

    private func aboutRow(_ label: String, _ hint: String,
                          _ text: Binding<String>) -> some View {
        row(label) {
            TextField(Words.say(hint), text: text)
                .textFieldStyle(.plain)
                .multilineTextAlignment(.trailing)
                .autocorrectionDisabled()
                .frame(maxWidth: 240)
        }
    }

    private var aboutYouCard: some View {
        @Bindable var you = AboutYou.shared
        return card {
            aboutRow("Name", "What the assistant calls you", $you.name)
        }
    }

    private var systemPane: some View {
        VStack(alignment: .leading, spacing: 18) {
            title("Assistant")
            if !Models.isSimple(model.modelName) { aboutYouCard }
            heading("System Prompt")
            TextEditor(text: $model.systemPrompt)
                .appFont(.body)
                .frame(minHeight: 96)
                .padding(6)
                .background(cardFill, in: RoundedRectangle(cornerRadius: 10))
                .overlay {
                    RoundedRectangle(cornerRadius: 10)
                        .stroke(.separator.opacity(0.6), lineWidth: 0.5)
                }
            if model.systemPrompt != ChatModel.defaultSystemPrompt {
                Button("Reset to default") {
                    model.systemPrompt = ChatModel.defaultSystemPrompt
                }
            }
        }
    }

    private var category: Category {
        categories.contains(model.settingsCategory)
            ? model.settingsCategory : .system
    }

    private var unlocked: Bool { model.unlocked }

    private var resettable: Bool { unlocked || model.experimental }

    private var listed: [String] { model.shelf.offered(unlocked: unlocked) }

    private var modelsPane: some View {
        VStack(alignment: .leading, spacing: 18) {
            title("Models")
            VStack(spacing: 6) {
                ForEach(Models.cards(listed, using: model.modelName),
                        id: \.self) { name in
                    modelCard(name)
                }
                ForEach(Models.beyond(listed), id: \.self) { name in
                    ModelCard(name: name, among: listed, dimmed: true) {
                        BeyondMark()
                    }
                }
            }
            .id(model.shelf.revision)
            if model.shelf.count > 1 {
                note("Select another model to delete the one in use.")
            }
            if unlocked {
                note("Every model this Mac can run, shown while Option is "
                    + "held with Debug on. Normally only the ones its memory "
                    + "allows are offered.")
            }
        }
        .modifier(deletion)
    }

    private var deletion: ModelDeletion {
        ModelDeletion(name: $deleteName, among: listed,
                      detail: deletionDetail) { name in
            model.deleteModel(name)
        }
    }

    private var deletionDetail: String {
        let out: String
        if deleteName == model.modelName {
            out = Words.say("Ends this chat and starts a new one with %@. "
                            + "Frees the space it uses; you can download "
                            + "it again later.",
                            Models.display(model.selectedModel,
                                           among: listed))
        } else if Models.caution(deleteName ?? "") != nil {
            out = Words.say("Frees the space it uses. This device cannot "
                            + "download it again.")
        } else {
            out = Words.say("Frees the space it uses; you can download it "
                            + "again later.")
        }
        return out
    }

    private func modelNote(_ name: String) -> String? {
        var out = model.downloads.failures[name]
        if model.downloads.running(name) {
            out = model.downloads.counter(name)
                + (model.downloads.timeLeft(name).map { left in
                    ", " + left
                } ?? "")
        }
        return out
    }

    private func modelCard(_ name: String) -> some View {
        let running = model.downloads.running(name)
        let usable = name != model.selectedModel && !running
            && model.shelf.holds(name)
        return ModelCard(name: name, among: listed, note: modelNote(name),
                         caution: Models.caution(name).map { text in
                             Words.say(text)
                         },
                         fraction: running ? model.downloads.fraction(name)
                                           : nil,
                         selected: name == model.selectedModel) {
            cardControl(name, running: running)
        }
        .onTapGesture { model.choose(name) }
        .help(usable ? Words.say(name == model.modelName
                                 ? "Click to stay with this model."
                                 : "Click to use. Starts a new chat.") : "")
        .accessibilityAddTraits(usable ? .isButton : [])
    }

    @ViewBuilder
    private func cardControl(_ name: String, running: Bool) -> some View {
        let idle = !model.busy && !model.fetch.running && !model.compiling
        if name == model.selectedModel {
            Image(systemName: model.compiling ? "hourglass" : "checkmark")
                .foregroundStyle(Color.accentColor)
                .frame(width: 22, height: 22)
                .accessibilityLabel("In use")
        } else if running {
            Button { model.downloads.cancel(name) } label: {
                Image(systemName: "xmark.circle.fill")
                    .frame(width: 22, height: 22)
            }
            .buttonStyle(.plain)
            .modifier(Tappable(name: "Cancel " + name,
                               act: { model.downloads.cancel(name) }))
            .foregroundStyle(.secondary)
            .help("Cancel the download")
            .accessibilityLabel("Cancel the download")
        } else if model.shelf.holds(name) {
            removeButton(name, idle: idle)
        } else {
            Button { model.download(name) } label: {
                Image(systemName: "arrow.down.circle")
                    .frame(width: 22, height: 22)
            }
            .buttonStyle(.plain)
            .modifier(Tappable(name: "Download " + name,
                               act: { model.download(name) }))
            .foregroundStyle(Color.accentColor)
            .help("Download")
            .accessibilityLabel("Download")
        }
    }

    private func removeButton(_ name: String, idle: Bool) -> some View {
        Button { deleteName = name } label: {
            Image(systemName: "trash").frame(width: 22, height: 22)
        }
        .buttonStyle(.plain)
        .foregroundStyle(idle ? Color.red : Color.secondary.opacity(0.4))
        .disabled(!idle)
        .help("Delete from this device")
    }

    private var imageRows: some View {
        wideRow("Images",
                model.pictureSeconds.map { s in
                    Words.say("How closely a picture is looked at, %@ a "
                              + "picture. Larger sees more and takes "
                              + "longer.", ChatModel.lookCost(s))
                } ?? "How closely a picture is looked at. Larger sees "
                    + "more and takes longer.") {
            Picker("Image detail", selection: $model.imageBudget) {
                ForEach(ChatModel.ImageBudget.allCases) { size in
                    Text(size.rawValue).tag(size)
                }
            }
            .pickerStyle(.segmented)
            .labelsHidden()
        }
    }

    private var documentRows: some View {
        wideRow("Documents",
                model.docBudget == .UL
                ? Words.say("As much of an attached document as the model "
                    + "holds, about %lld pages. The chat shows the "
                    + "progress, and Stop answers from what was read.",
                    model.docBudgetPages)
                : Words.say("How much of an attached document is read, "
                    + "about %lld pages. The rest is left out and the chat "
                    + "says so.", model.docBudgetPages)) {
            Picker("Document size", selection: $model.docBudget) {
                ForEach(ChatModel.DocBudget.offered) { size in
                    Text(size.rawValue).tag(size)
                }
            }
            .pickerStyle(.segmented)
            .labelsHidden()
        }
    }

    private var viewPane: some View {
        VStack(alignment: .leading, spacing: 18) {
            title("View")
            card {
                switchRow("Markdown",
                          "Show replies with headings, lists, code and "
                          + "tables.", $model.renderMarkdown)
                hairline
                switchRow("Always show sample prompts", "",
                          $model.alwaysShowSamples)
            }
            heading("Zoom")
            card { textSizeRow }
        }
    }

    private var textSizeRow: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack(spacing: 12) {
                Text("a").font(.system(size: 11))
                VStack(spacing: 3) {
                    Slider(value: zoomNotch,
                           in: -Double(Zoom.limit) ... Double(Zoom.limit),
                           step: 1)
                    detents
                }
                .frame(maxWidth: 260)
                Text("A").font(.system(size: 21))
                Spacer()
                Button("Reset Zoom") { draftZoom = Zoom() }
                    .disabled(zoom == Zoom())
            }
            draftSample
        }
        .padding(.horizontal, 14)
        .padding(.vertical, 11)
        .frame(maxWidth: .infinity, alignment: .leading)
    }

    private var zoomNotch: Binding<Double> {
        Binding(get: { Double(zoom.notch) },
                set: { value in draftZoom = Zoom(Int(value)) })
    }

    private var detents: some View {
        HStack(spacing: 0) {
            ForEach(-Zoom.limit ... Zoom.limit, id: \.self) { notch in
                if notch > -Zoom.limit { Spacer(minLength: 0) }
                Capsule()
                    .fill(notch == 0 ? Color.accentColor : Color.secondary)
                    .frame(width: notch == 0 ? 2 : 1,
                           height: notch == 0 ? 9 : 5)
            }
        }
        .padding(.horizontal, isOS ? 13 : 5)
        .allowsHitTesting(false)
    }

    private var draftSample: some View {
        Text("Text and controls size.")
            .font(appTextFont(.callout, zoom.scale))
            .foregroundStyle(.secondary)
            .fixedSize(horizontal: false, vertical: true)
    }

    private var intelligencePane: some View {
        VStack(alignment: .leading, spacing: 18) {
            title("Intelligence")
            if model.modelSupportsThinking {
                card { thinkingRows }
            }
            if Memories.supported {
                card { totalRecallRow }
            }
            card {
                switchRow("Suggest follow-up questions",
                          "Suggests a next question as a hint. "
                          + (isOS ? "Swipe right to ask it."
                                  : "Press Tab to ask it."),
                          $model.suggestFollowups)
                hairline
                webAccessRow
            }
            heading("Attachments")
            card {
                if model.canAttachImages {
                    imageRows
                    hairline
                }
                documentRows
            }
        }
    }

    private var totalRecallRow: some View {
        @Bindable var memories = model.memories
        return switchRow("Total Recall",
                         "Takes notes of our conversations and keeps them on "
                         + "this device.",
                         $memories.enabled)
    }

    private var thinkingRows: some View {
        VStack(spacing: 0) {
            switchRow("Thinking",
                      "Think before answering. Slower, but better on hard "
                      + "questions.", Binding(
                get: { model.thinkingActive },
                set: { on in
                    if on != model.thinking { model.toggleThinking() }
                }
            ))
            hairline
            wideRow("Budget",
                    Words.say("About %lld seconds of thinking.",
                              Int(model.thinkBudget.seconds))) {
                Picker("Thinking budget", selection: $model.thinkBudget) {
                    ForEach(ChatModel.ThinkBudget.allCases) { size in
                        Text(size.rawValue).tag(size)
                    }
                }
                .pickerStyle(.segmented)
                .labelsHidden()
            }
            if model.modelSupportsReasoningEffort {
                hairline
                reasoningEffortRow
            }
            if let kept = model.thoughtsKeptByDefault {
                hairline
                switchRow("Preserve Thinking",
                          "Keeps the thinking of earlier answers in the "
                          + "conversation. Fills memory sooner.", Binding(
                    get: { model.keptThoughts ?? kept },
                    set: { on in model.keptThoughts = on }
                ))
            }
            hairline
            switchRow("Export Reasoning",
                      "Keep the thinking in exported transcripts.",
                      $model.exportReasoning)
        }
    }

    private var privacyPane: some View {
        @Bindable var memories = model.memories
        return VStack(alignment: .leading, spacing: 18) {
            title("Privacy")
            note("Answers are made on this device. These are the only "
                + "places anything leaves it, each only while its switch "
                + "is on.")
            heading("Web search")
            card {
                ForEach(SearchProvider.allCases) { provider in
                    if provider != SearchProvider.allCases.first { hairline }
                    providerRow(provider)
                }
            }
            .id(searchRevision)
            note("With both off there is no web search.")
            if !Sites.allowed.isEmpty {
                card {
                    rowLayout("Allowed Sites", Text(verbatim:
                        Sites.allowed.joined(separator: ", "))) {
                        Button("Reset") {
                            Sites.reset()
                            searchRevision += 1
                        }
                    }
                }
                .id(searchRevision)
            }
            if Memories.supported {
                heading("Memories")
                card {
                    switchRow("Backup Memories",
                              "Include memories in iCloud and local backups. "
                              + "Encrypted backups are a device setting, not "
                              + "this app's.",
                              $memories.backup)
                }
            }
            heading("Also reached")
            card {
                destination("Wikipedia",
                    "The topic looked up, and the date for the headlines.",
                    "https://foundation.wikimedia.org/wiki/"
                        + "Policy:Privacy_policy")
                hairline
                destination("ipinfo.io",
                    "Your network address, to place the weather when you do "
                        + "not name a city.",
                    "https://ipinfo.io/privacy-policy")
                hairline
                destination(Words.say("Open-Meteo and weather.gov"),
                    "The place of the forecast.",
                    "https://open-meteo.com/en/terms")
                hairline
                destination(Words.say("Pages you ask it to read"),
                    "The address of the page.", "")
                hairline
                destination("Hugging Face",
                    "Model downloads only.",
                    "https://huggingface.co/privacy")
            }
        }
    }

    private func providerRow(_ provider: SearchProvider) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack(spacing: 12) {
                Text(provider.label)
                Spacer(minLength: 12)
                Toggle("", isOn: Binding(
                    get: { provider.on },
                    set: { on in
                        model.setSearchProvider(provider, on)
                        searchRevision += 1
                    }
                ))
                .labelsHidden()
                .toggleStyle(.switch)
            }
            explain(provider.detail)
            HStack(spacing: 14) {
                policyLink(provider.home, provider.home)
                policyLink(Words.say("Privacy policy"), provider.privacy)
            }
        }
        .padding(.horizontal, 14)
        .padding(.vertical, 11)
        .frame(maxWidth: .infinity, alignment: .leading)
    }

    private func destination(_ name: String, _ what: String,
                             _ policy: String) -> some View {
        VStack(alignment: .leading, spacing: 3) {
            Text(name)
            explain(what)
            policyLink(Words.say("Privacy policy"), policy)
        }
        .padding(.horizontal, 14)
        .padding(.vertical, 11)
        .frame(maxWidth: .infinity, alignment: .leading)
    }

    @ViewBuilder
    private func policyLink(_ label: String, _ address: String) -> some View {
        if let url = URL(string: address), !address.isEmpty {
            Link(label, destination: url).appFont(.caption)
        }
    }

    private var miscPane: some View {
        VStack(alignment: .leading, spacing: 18) {
            title("Misc")
            card {
                switchRow("Confirm before deleting a conversation",
                          "Off deletes at once.",
                          $model.confirmDeleteConversation)
                hairline
                switchRow("Debug",
                          "Speed and memory under the message box, and the "
                          + "chat details. The log starts at the next "
                          + "launch.", $model.statusLine)
                if model.experimental {
                    hairline
                    switchRow("Experimental features",
                              "Offers models that are still on trial.",
                              $model.experimental)
                }
                if unlocked || model.experimental || model.resumable {
                    hairline
                    resumableRow
                }
                if englishOffered {
                    hairline
                    englishRow
                }
            }
            if Memories.supported, !model.memories.list.isEmpty {
                card {
                    wideRow(nil,
                            "Delete every memory. The conversations stay.") {
                        Button(role: .destructive) {
                            confirmForget = true
                        } label: {
                            Label("Forget Everything", systemImage: "trash")
                        }
                        .disabled(model.busy)
                    }
                }
            }
            if !ConversationStore.shared.list.isEmpty || resettable {
                card {
                    if !ConversationStore.shared.list.isEmpty {
                        wideRow(nil,
                                "Move every saved conversation to the "
                                + "trash.") {
                            Button(role: .destructive) {
                                confirmClear = true
                            } label: {
                                Label("Clear all conversations",
                                      systemImage: "trash")
                            }
                            .disabled(model.busy)
                        }
                    }
                    if resettable {
                        if !ConversationStore.shared.list.isEmpty { hairline }
                        wideRow(nil,
                                "Erase everything this app keeps on this "
                                + "device, then quit.") {
                            Button(role: .destructive) {
                                confirmReset = true
                            } label: {
                                Label("Factory Reset", systemImage: "trash")
                            }
                        }
                    }
                }
            }
        }
    }

    private var resumableRow: some View {
        switchRow("Resumable",
                  "Continue a saved conversation where it stopped. Costs "
                  + "storage, shown under Storage.",
                  Binding(
            get: { model.resumable },
            set: { on in
                if on && !model.resumableNoticed {
                    confirmResumable = true
                } else {
                    model.resumable = on
                }
            }
        ))
    }

    private var englishOffered: Bool {
        useEnglish
            || !(Locale.preferredLanguages.first ?? "en").hasPrefix("en")
    }

    private var englishRow: some View {
        switchRow("Use English",
                  "Takes effect the next time the app starts.",
                  Binding(
            get: { useEnglish },
            set: { on in
                useEnglish = on
                if on {
                    UserDefaults.standard.set(["en"],
                                              forKey: "AppleLanguages")
                } else {
                    UserDefaults.standard.removeObject(
                        forKey: "AppleLanguages")
                }
            }
        ))
    }

    enum StorageSort: String, CaseIterable, Identifiable {
        case size = "Size"
        case age = "Age"
        var id: String { rawValue }
        var label: String { Words.say(rawValue) }
    }

    struct KeptRow: Identifiable {
        let id: UUID
        let title: String
        let updated: Date
        let bytes: Int
    }

    private var keptRows: [KeptRow] {
        let report = model.storage
        var rows: [KeptRow] = []
        for convo in ConversationStore.shared.list {
            let bytes = report.size(of: convo.id)
            if bytes > 0 {
                rows.append(KeptRow(id: convo.id, title: convo.title,
                                    updated: convo.updated, bytes: bytes))
            }
        }
        return rows.sorted { a, b in
            storageSort == .size ? a.bytes > b.bytes : a.updated < b.updated
        }
    }

    static func bytes(_ n: Int) -> String {
        ByteCountFormatter.string(fromByteCount: Int64(n), countStyle: .file)
    }

    private struct StorageKey: Equatable {
        let store: Int
        let disk: Int
    }

    private var storageKey: StorageKey {
        StorageKey(store: ConversationStore.shared.revision,
                   disk: model.shelf.revision)
    }

    private var storagePane: some View {
        let rows = keptRows
        return VStack(alignment: .leading, spacing: 18) {
            title("Storage")
            note("What the app keeps beside the conversations: the state "
                + "that lets one continue, its attachments, and the trash. "
                + "A delete here trashes the conversation and frees its "
                + "state at once.")
            let manyModels = model.shelf.count > 1
            let kept = model.storage.total > 0
            if manyModels || kept || model.storage.trash > 0 {
                card {
                    if manyModels { modelsRow }
                    if kept {
                        if manyModels { hairline }
                        sizeRow("Conversations", model.storage.total)
                    }
                    if model.storage.trash > 0 {
                        if manyModels || kept { hairline }
                        trashRow
                    }
                }
            }
            if !model.shelf.hidden.isEmpty { hiddenModels }
            if !rows.isEmpty {
                HStack {
                    Spacer()
                    Picker("Sort", selection: $storageSort) {
                        ForEach(StorageSort.allCases) { sort in
                            Text(sort.label).tag(sort)
                        }
                    }
                    .pickerStyle(.segmented)
                    .labelsHidden()
                    .frame(maxWidth: 160)
                }
                card {
                    ForEach(rows) { row in
                        if row.id != rows.first?.id { hairline }
                        keptRow(row)
                    }
                }
            }
        }
        .task(id: storageKey) {
            model.refreshStorage()
            modelBytes = Models.downloaded.reduce(0) { sum, name in
                sum + (ModelCatalog.source(name)?.bytes ?? 0)
            }
        }
        .modifier(deletion)
    }

    private var hiddenModels: some View {
        let names = model.shelf.hidden
        let idle = !model.busy && !model.fetch.running && !model.compiling
        return card {
            ForEach(names, id: \.self) { name in
                if name != names.first { hairline }
                row(Models.display(name, among: names),
                    "Not offered here: it needs more memory than this "
                    + "device has.") {
                    HStack(spacing: 12) {
                        Text(SettingsView.bytes(
                            Int(ModelCatalog.source(name)?.bytes ?? 0)))
                            .monospacedDigit()
                            .foregroundStyle(.secondary)
                        removeButton(name,
                                     idle: idle && name != model.modelName)
                    }
                }
            }
        }
    }

    private func sizeRow(_ label: String, _ bytes: Int) -> some View {
        row(label) {
            Text(SettingsView.bytes(bytes))
                .monospacedDigit()
                .foregroundStyle(.secondary)
        }
    }

    private var modelsRow: some View {
        row("Models") {
            HStack(spacing: 12) {
                Text(ByteCountFormatter.string(fromByteCount: modelBytes,
                                               countStyle: .file))
                    .monospacedDigit()
                    .foregroundStyle(.secondary)
                Button("Manage") { show(.models) }
            }
        }
    }

    private var trashRow: some View {
        row("Trash") {
            HStack(spacing: 12) {
                Text(SettingsView.bytes(model.storage.trash))
                    .monospacedDigit()
                    .foregroundStyle(.secondary)
                Button("Empty", role: .destructive) { confirmEmpty = true }
                    .disabled(model.busy)
            }
        }
    }

    private func keptRow(_ kept: KeptRow) -> some View {
        HStack(spacing: 8) {
            VStack(alignment: .leading, spacing: 2) {
                Text(kept.title).lineLimit(1)
                Text(Sidebar.when(kept.updated))
                    .appFont(.caption)
                    .foregroundStyle(.secondary)
            }
            Spacer()
            Text(SettingsView.bytes(kept.bytes))
                .appFont(.caption)
                .monospacedDigit()
                .foregroundStyle(.secondary)
            Button { deleteKept = kept } label: {
                Image(systemName: "trash")
                    .frame(width: 22, height: 22)
            }
            .buttonStyle(.plain)
            .foregroundStyle(model.busy ? Color.secondary.opacity(0.4)
                                        : Color.red)
            .disabled(model.busy)
            .help("Move this conversation to the trash and free its state")
        }
        .padding(.horizontal, 14)
        .padding(.vertical, 9)
    }

    private var reasoningEffortRow: some View {
        wideRow("Reasoning Effort",
                "High thinks longer, Low answers sooner. From the next "
                + "chat.") {
            Picker("Reasoning effort", selection: Binding(
                get: { model.shownEffort },
                set: { level in model.setReasoningEffort(level) }
            )) {
                ForEach(model.effortChoices) { level in
                    Text(level.label).tag(level)
                }
            }
            .pickerStyle(.segmented)
            .labelsHidden()
        }
    }

    private var diagnosticsPane: some View {
        VStack(alignment: .leading, spacing: 18) {
            title("Diagnostics")
            note("More detail in the log. Off costs nothing. The chat "
                + "details say where the log is.")
            card {
                switchRow("All", "Every switch below at once.", Binding(
                    get: { DiagGate.switchable.allSatisfy { g in g.wanted } },
                    set: { on in
                        for gate in DiagGate.switchable { gate.set(on) }
                        gateRevision += 1
                    }
                ))
                ForEach(DiagGate.switchable) { gate in
                    hairline
                    gateRow(gate)
                }
            }
            .id(gateRevision)
        }
    }

    private func gateRow(_ gate: DiagGate) -> some View {
        switchRow(gate.label, gate.detail, Binding(
            get: { gate.wanted },
            set: { on in
                gate.set(on)
                gateRevision += 1
            }
        ))
    }

    @ViewBuilder
    private func title(_ text: String) -> some View {
        if !isOS {
            Text(Words.say(text)).appFont(.title3).bold()
        }
    }

    private func explain(_ text: String) -> some View {
        explained(Text(Words.say(text)))
    }

    private func explained(_ text: Text) -> some View {
        text
            .appFont(.callout)
            .foregroundStyle(.secondary)
            .fixedSize(horizontal: false, vertical: true)
    }

}

struct ModelDeletion: ViewModifier {

    @Binding var name: String?
    let among: [String]
    let detail: String
    let delete: (String) -> Void

    func body(content: Content) -> some View {
        content.alert("Delete \(Models.display(name ?? "", among: among))?",
                      isPresented: Binding(
            get: { name != nil },
            set: { shown in if !shown { name = nil } }
        )) {
            Button("Delete", role: .destructive) {
                if let name { delete(name) }
                name = nil
            }
            Button("Cancel", role: .cancel) { name = nil }
        } message: {
            Text(detail)
        }
    }

}
