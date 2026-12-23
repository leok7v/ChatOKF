import ASR
@preconcurrency import AVFoundation
import Chat
import Foundation
import ImageIO
import LLM
import MD
import OSLog
import UniformTypeIdentifiers

@MainActor @Observable final class ChatModel {

    enum ImageBudget: String, CaseIterable, Identifiable {
        case XS, S, M, L, XL
        var id: String { rawValue }
        var tokens: Int {
            switch self {
            case .XS: return 70
            case .S: return 140
            case .M: return SoftTokens.standard
            case .L: return 560
            case .XL: return SoftTokens.widest
            }
        }
    }

    static let defaultSystemPrompt = "You are a helpful assistant."

    var messages: [Message] = []
    var readOnly = false
    var currentConversationId: UUID?
    var generatedTitle: String?
    var theme: AppTheme = {
        AppTheme(rawValue:
            UserDefaults.standard.string(forKey: "theme") ?? "") ?? .system
    }() {
        didSet { UserDefaults.standard.set(theme.rawValue, forKey: "theme") }
    }
    var zoom = Zoom(UserDefaults.standard.integer(forKey: "textZoom")) {
        didSet { UserDefaults.standard.set(zoom.notch, forKey: "textZoom") }
    }

    private func flashZoom(_ zoom: Zoom) {
        flashHUD(shown: Words.say("Zoom %lld%%", Int(zoom.scale * 100)))
    }

    @ObservationIgnored private var pinchFrom: Zoom?
    @ObservationIgnored private var pinchShown: Zoom?

    func pinch(by magnification: CGFloat) {
        let from = pinchFrom ?? zoom
        pinchFrom = from
        let want = Zoom(nearest: from.scale * magnification)
        if want != pinchShown {
            pinchShown = want
            flashZoom(want)
        }
    }

    func pinchEnded(by magnification: CGFloat) {
        zoom = Zoom(nearest: (pinchFrom ?? zoom).scale * magnification)
        pinchFrom = nil
        pinchShown = nil
    }

    let draft = Draft()
    var status = "loading model..."
    var ready: Bool { session.hasSession && !compiling }
    var busy: Bool { engineBusy || sendTask != nil }
    var replaying = false
    var locked: Bool { busy && !replaying }
    @ObservationIgnored var resumeAfterLoad: UUID?
    var resumeAsk: String? {
        didSet {
            if oldValue != nil, resumeAsk == nil { resumeAfterLoad = nil }
        }
    }

    private var engineBusy: Bool {
        genTask != nil || session.metaTaskRunning
    }

    var lookingAt: VideoPeek?
    var watching = false
    var inTurn: Bool { busy || listening || speech.engaged }

    var voiceReady: Bool {
        lastTurnSpoken && canHear && !busy && !listening
            && !speech.engaged && draft.input.isEmpty
    }

    private(set) var lastTurnSpoken = false
    var statsLabel = ""

    var modelShape: ModelShape? { session.modelShape }

    struct Tower: Identifiable {
        let id: Int
        let symbol: String
        let weight: String
    }

    var modelTowers: [Tower] {
        var out: [Tower] = []
        if let shape = modelShape {
            for (i, t) in shape.towers.enumerated() {
                out.append(Tower(id: i, symbol: ChatModel.towerSymbol(t.name),
                                 weight: ChatModel.weight(t.bytes)))
            }
        }
        return out
    }

    private static func towerSymbol(_ name: String) -> String {
        var out = "text.alignleft"
        if name == "vision" {
            out = "eye"
        } else if name == "audio" {
            out = "waveform.path"
        }
        return out
    }

    var modelFacts: [String] {
        var out: [String] = []
        if let shape = modelShape {
            if shape.trainedContext > 0 {
                var fact = "ctx " + ChatModel.tokens(shape.trainedContext)
                if shape.embedding > 0 {
                    fact += " \u{00D7} " + shape.embedding.formatted(.number)
                }
                out.append(fact)
            } else if shape.embedding > 0 {
                out.append(shape.embedding.formatted(.number) + " dim")
            }
        }
        return out
    }

    private static func tokens(_ n: Int) -> String {
        n >= 1024 && n % 1024 == 0 ? "\(n / 1024)K" : n.formatted(.number)
    }

    private static func weight(_ bytes: Int) -> String {
        let gb = Double(bytes) / 1_073_741_824
        return gb >= 1 ? String(format: "%.1f GB", gb)
                       : String(format: "%.0f MB",
                                Double(bytes) / 1_048_576)
    }
    let speech = VoiceSession()
    private(set) var talk = VoiceTalk.closed
    private var dictating = false
    var conversing: Bool { talk.conversing }
    var listening: Bool {
        get { talk.listening || dictating }
        set { dictating = newValue }
    }

    struct MicReading {
        var seconds = 0.0
        var speech = false
        var level = 0.0
    }

    private(set) var micReading = MicReading()
    var prefilling = false
    var consulting = false
    var thinkLabel = Words.say("Thinking")
    var footStatus = Words.say("Thinking")
    private(set) var agreed = Agreement.stored
    private static func startModel() -> String {
        let asked = Flags.value("model") ?? ""
        let saved = asked.isEmpty
            ? UserDefaults.standard.string(forKey: "modelName") ?? Models.start
            : asked
        let fitting = Models.fitting(Models.all)
        let known = asked.isEmpty ? fitting : Models.every
        return known.contains(saved) ? saved
            : fitting.first { name in Session.isOnDisk(name) } ?? Models.start
    }
    var modelName: String = ChatModel.startModel()
    let fetch = ModelFetch()
    @ObservationIgnored private var fetchTask: Task<Void, Never>?

    enum Scene { case active, inactive, background }

    nonisolated static func sceneEndsConversation(_ scene: Scene,
                                                  phone: Bool) -> Bool {
        phone && scene == .background
    }

    func sceneChanged(_ scene: Scene, phone: Bool = isOS) {
        let active = scene == .active
        if ChatModel.sceneEndsConversation(scene, phone: phone) {
            endConversation()
            endDictation()
        }
        if active { downloads.restartClock() }
        fetch.sceneChanged(active: active)
    }

    private(set) var packs = PackFetch.none
    @ObservationIgnored private var sidecarTask: Task<Void, Never>?

    private func fetchable(_ pack: Sidecar) -> Bool {
        !pack.onDisk && !(pack == .voice && speech.pack == .fetching)
    }

    enum DownloadStep: Equatable {
        case pack(Sidecar)
        case model(String)
    }

    static func downloadSteps(_ name: String, packs: [Sidecar])
        -> [DownloadStep] {
        packs.map { pack in DownloadStep.pack(pack) } + [.model(name)]
    }

    private func fetchSidecars() async {
        for pack in Sidecar.missing
        where !Task.isCancelled && fetchable(pack) {
            await fetchPack(pack)
        }
    }

    private func fetchPack(_ pack: Sidecar) async {
        packs = .running(pack, 0)
        let pace = Paced(milliseconds: 100)
        let failure = await pack.fetch { s in
            if pace.due(final: s.done >= s.total), s.total > 0 {
                let fraction = Double(s.done) / Double(s.total)
                Task { @MainActor in self.carry(pack, fraction) }
            }
        }
        packs = .ended(packs.fraction)
        Diag.shared.report(.net, "[sidecar] \(pack.english): "
            + (failure ?? "landed"))
        adoptSidecars()
    }

    private func fetchSteps(_ steps: [DownloadStep]) async -> String? {
        var failure: String? = "cancelled"
        for step in steps where !Task.isCancelled {
            switch step {
            case .pack(let pack): await fetchPack(pack)
            case .model(let name): failure = await fetchModel(name)
            }
        }
        return failure
    }

    private func fetchModel(_ name: String) async -> String? {
        fetch.restart()
        let pace = Paced(milliseconds: 100)
        return await session.fetch(name: name) { s in
            if pace.due(final: s.done >= s.total) {
                Task { @MainActor in
                    self.fetch.observe(done: s.done, total: s.total)
                }
            }
        }
    }

    private func carry(_ pack: Sidecar, _ fraction: Double) {
        if packs.pack == pack {
            packs = .running(pack, fraction)
            if pack == .voice { speech.carrying(fraction) }
        }
    }

    private func adoptSidecars() {
        speech.adoptPack()
        hearingOnDisk = HearingPack.onDisk
        session.memories.open()
    }

    private func ensureSidecars() {
        if sidecarTask == nil, !fetch.running, !Sidecar.missing.isEmpty {
            sidecarTask = Task { @MainActor in
                await fetchSidecars()
                sidecarTask = nil
            }
        }
    }

    var canSend: Bool {
        ready && (!turnLive || stopPressed) && pendingSend == nil
            && draft.asks
    }

    var turnLive: Bool { genTask != nil || sendTask != nil }
    private(set) var stopPressed = false
    var showsStop: Bool { turnLive && !stopPressed && !priming }
    private(set) var pendingSend: Task<Void, Never>?

    private var prefillRate: Double {
        lastPP > 0 ? lastPP : session.measuredPP
    }

    func readSeconds(_ doc: Doc) -> Double {
        Double(doc.content.utf8.count) / TextTokens.bytesPerToken
            / prefillRate
    }

    static func readCost(_ seconds: Double) -> String {
        var out = Words.say("under a second to read")
        if seconds >= 90 {
            out = Words.say("about %lld minutes to read",
                            Int((seconds / 60).rounded()))
        } else if seconds >= 1.5 {
            out = Words.say("about %lld seconds to read",
                            Int(seconds.rounded()))
        }
        return out
    }

    var pictureSeconds: Double? {
        session.pictureSeconds(imageBudget.tokens)
    }

    static func lookCost(_ seconds: Double) -> String {
        var out = Words.say("under a second")
        if seconds >= 90 {
            out = Words.say("about %lld minutes",
                            Int((seconds / 60).rounded()))
        } else if seconds >= 1.5 {
            out = Words.say("about %lld seconds", Int(seconds.rounded()))
        } else if seconds >= 1 {
            out = Words.say("about a second")
        }
        return out
    }

    var attachmentWarning: String? {
        let docTokens = draft.docs.reduce(0) { sum, doc in
            sum + Int(Double(doc.content.utf8.count)
                      / TextTokens.bytesPerToken)
        }
        let total = draft.images.count * session.perImageTokens + docTokens
        var result: String? = nil
        if total >= Self.warnTokens {
            let secs = Double(total) / prefillRate
            result = Words.say("Large attachment, %@ before the answer "
                               + "starts.", Self.readCost(secs))
        }
        return result
    }

    var canAttachImages: Bool { session.modalities.images }
    var canAttachAudio: Bool { session.modalities.audio }
    var canHear: Bool { canAttachAudio || whistleHears }
    private(set) var hearingOnDisk = HearingPack.onDisk

    var whistleHears: Bool {
        hearingOnDisk && ChatModel.heardLanguage != nil
    }

    static let heardLanguage: String? = {
        let code = Locale.current.language.languageCode?.identifier ?? ""
        return Transcriber.languages.contains(code) ? code : nil
    }()
    var canAttachVideo: Bool {
        session.modalities.video && !draft.hasVideo
    }

    private static let documentTypes: [UTType] = [.plainText, .pdf]
        + Docs2md.readable.compactMap { ext in
            UTType(filenameExtension: ext)
        }

    var attachableTypes: [UTType] {
        var out = ChatModel.documentTypes
        if canAttachImages { out.append(.image) }
        if canAttachAudio { out.append(.audio) }
        if canAttachVideo { out.append(.movie) }
        return out
    }

    var attachHelp: String {
        var out = "Attach a document"
        if canAttachAudio {
            out = "Attach an image, sound, video or document"
        } else if canAttachImages {
            out = "Attach an image or document"
        }
        return Words.say(out)
    }

    var modelSupportsThinking: Bool { session.modelSupportsThinking }

    var voiceMode: Bool { speech.enabled }

    var thinkingActive: Bool {
        benchOrUserThinking && modelSupportsThinking
    }

    var micInUse: Bool { listening || conversing || micOpening.pending }

    let siteQuestion = SiteQuestion()

    init() {
        session.siteAsker = siteQuestion
        siteQuestion.handsFree = { [weak self] in self?.conversing ?? false }
        siteQuestion.chat = { [weak self] in self?.messages ?? [] }
        fetch.onPhase = { [weak self] in self?.holdAwake() }
        speech.onEnabledChanged = { [weak self] in self?.voiceChanged() }
        speech.onMuted = { [weak self] in
            self?.flashNote(ChatModel.mutedNote, seconds: 6)
        }
        speech.onCancelCarried = { [weak self] in
            self?.sidecarTask?.cancel()
        }
        speech.onDuplexLost = { [weak self] in self?.step(.lost) }
    }

    private func voiceChanged() {
        if !speech.enabled { endConversation() }
        if ready, speech.enabled != session.voiceRules {
            applySettings()
            if !messages.isEmpty || busy {
                flashNote(speech.enabled
                          ? "Voice rules from the next new chat"
                          : "Voice rules off from the next new chat")
            }
        }
    }

    private var benchOrUserThinking: Bool {
        Self.benchPrompt.isEmpty ? thinking : Self.benchThinking
    }

    var compiling = false

    var loadError: String? = nil

    var webAccess = true {
        didSet { session.webAccess = webAccess }
    }

    var memories: Memories { session.memories }

    func forgetAllMemories() {
        session.forgetMemories(begun: !messages.isEmpty,
                               current: currentConversationId)
        flashNote("Memories forgotten")
    }

    func edit(memories edit: TrashEdit<String>) {
        Task {
            switch edit {
            case .trash(let id): await memories.trash(id)
            case .restore(let id): await memories.restore(id)
            case .deleteForever(let id): await memories.deleteForever(id)
            case .emptyTrash: await memories.emptyTrash()
            }
        }
    }

    enum Access { case offline, full }
    var accessState: Access { webAccess ? .full : .offline }

    func cycleAccess() {
        setAccess(web: !webAccess)
        flashHUD(webAccess ? "Web Access" : "Airplane Mode")
    }

    struct Flash: Equatable {
        let text: String
        let prominent: Bool
    }

    private(set) var hud: Flash?
    @ObservationIgnored private var hudTask: Task<Void, Never>?

    func flashHUD(_ text: String, prominent: Bool = false,
                  seconds: Double = 3) {
        flashHUD(shown: Words.say(text), prominent: prominent,
                 seconds: seconds)
    }

    func flashHUD(shown text: String, prominent: Bool = false,
                  seconds: Double = 3) {
        hudTask?.cancel()
        hud = Flash(text: text, prominent: prominent)
        hudTask = Task { @MainActor in
            try? await Task.sleep(for: .seconds(seconds))
            if !Task.isCancelled { hud = nil }
        }
    }

    func clearHUD(_ text: String) {
        if hud?.text == text {
            hudTask?.cancel()
            hud = nil
        }
    }

    private(set) var notice: String?
    @ObservationIgnored private var noticeTask: Task<Void, Never>?

    func flashNote(_ text: String, seconds: Double = 4) {
        flashNote(shown: Words.say(text), seconds: seconds)
    }

    func flashNote(shown text: String, seconds: Double = 4) {
        noticeTask?.cancel()
        notice = text
        noticeTask = Task { @MainActor in
            try? await Task.sleep(for: .seconds(seconds))
            if !Task.isCancelled { notice = nil }
        }
    }

    var waiting: Bool {
        recalling || prefilling || reasoningLive
            || (genTask == nil && session.metaTaskRunning)
    }

    private(set) var reasoningLive = false

    var working: Bool { waiting || replaying || draft.converting > 0 }

    private(set) var recalling = false
    var priming: Bool { session.priming }

    var primingNote: String {
        let out: String
        if voiceMode {
            out = Words.say("Reading the instructions once for voice mode"
                            + "\u{2026}")
        } else if !thinkingActive {
            out = Words.say("Reading the instructions once for quick answer "
                            + "mode\u{2026}")
        } else if modelSupportsReasoningEffort {
            out = Words.say("Reading the instructions once for reasoning "
                            + "effort %@\u{2026}",
                            reasoningEffort.label.lowercased())
        } else {
            out = Words.say("Reading the instructions once for thinking mode"
                            + "\u{2026}")
        }
        return out
    }
    @ObservationIgnored private var pendingAsk: UUID?

    private func showAsk(_ display: String, prompt: String,
                         docs: [DocRef]) {
        var shown = Message(fromUser: true, text: display, prompt: prompt)
        shown.docs = docs
        shown.web = webAccess
        messages.append(shown)
        pendingAsk = shown.id
    }

    private func dropPendingAsk() {
        if let id = pendingAsk {
            messages.removeAll { m in m.id == id }
            pendingAsk = nil
        }
    }

    func downloadForResume() {
        if let name = resumeAsk {
            let id = resumeAfterLoad
            resumeAsk = nil
            if !fetch.running, !downloads.running(name),
               ModelCatalog.source(name) != nil {
                resumeAfterLoad = id
                fetch.ask(name)
            }
        }
    }

    func setSearchProvider(_ provider: SearchProvider, _ on: Bool) {
        provider.set(on)
        applySettings()
    }

    func setAccess(web: Bool) {
        webAccess = web
        applySettings()
    }

    private func applySettings() { session.apply(sessionConfig()) }

    var thinking: Bool = UserDefaults.standard
        .object(forKey: "thinking") as? Bool ?? false {
        didSet { UserDefaults.standard.set(thinking, forKey: "thinking") }
    }
    var systemPrompt: String = UserDefaults.standard
        .string(forKey: "systemPrompt") ?? ChatModel.defaultSystemPrompt {
        didSet {
            UserDefaults.standard.set(systemPrompt, forKey: "systemPrompt")
            session.systemPrompt = systemPrompt
            Session.wipePrecook()
            cookSoon()
        }
    }
    @ObservationIgnored private var promptCook: Task<Void, Never>?
    static let cookDelay = 2.0

    private func cookSoon() {
        promptCook?.cancel()
        promptCook = Task { @MainActor in
            try? await Task.sleep(for: .seconds(ChatModel.cookDelay))
            if !Task.isCancelled, ready, !busy, !listening, !conversing {
                if messages.isEmpty {
                    newChat()
                } else {
                    flashNote("New instructions from the next new chat")
                }
            }
            promptCook = nil
        }
    }
    var imageBudget: ImageBudget = {
        let raw = UserDefaults.standard.string(forKey: "imageBudget") ?? ""
        return ImageBudget(rawValue: raw) ?? .M
    }() {
        didSet {
            UserDefaults.standard.set(imageBudget.rawValue,
                                      forKey: "imageBudget")
        }
    }
    var exportReasoning: Bool = UserDefaults.standard
        .bool(forKey: ConversationExport.reasoningKey) {
        didSet {
            UserDefaults.standard.set(exportReasoning,
                                      forKey: ConversationExport.reasoningKey)
        }
    }
    var renderMarkdown: Bool = UserDefaults.standard
        .object(forKey: "renderMarkdown") as? Bool ?? true {
        didSet {
            UserDefaults.standard.set(renderMarkdown,
                                      forKey: "renderMarkdown")
        }
    }
    var confirmDeleteConversation: Bool = UserDefaults.standard
        .object(forKey: "confirmDeleteConversation") as? Bool ?? true {
        didSet {
            UserDefaults.standard.set(confirmDeleteConversation,
                                      forKey: "confirmDeleteConversation")
        }
    }
    var statusLine: Bool = UserDefaults.standard.bool(forKey: "statusLine") {
        didSet { UserDefaults.standard.set(statusLine, forKey: "statusLine") }
    }
    var experimental: Bool = Models.trials {
        didSet {
            Models.trials = experimental
            shelf.changed()
        }
    }
    var resumable: Bool = Flags.on("resumable") {
        didSet { Flags.store("resumable", resumable) }
    }
    static let resumableNoticeKey = "resumableNoticed"
    var resumableNoticed: Bool = UserDefaults.standard
        .bool(forKey: ChatModel.resumableNoticeKey) {
        didSet {
            UserDefaults.standard.set(resumableNoticed,
                                      forKey: ChatModel.resumableNoticeKey)
        }
    }
    var storage: StorageReport { session.storage }
    var showsStorage: Bool {
        session.storage.anything || shelf.count > 1 || !shelf.hidden.isEmpty
    }

    let shelf = ModelShelf()

    func refreshStorage() { session.refreshStorage() }

    enum Screen: Equatable {
        case chat
        case settings(direct: Bool)
        case debug
    }

    var screen = Screen.chat
    var settingsCategory: SettingsView.Category = .system
    var optionDown = false
    var unlocked: Bool { statusLine && optionDown }
    var traceEvents: [TraceEvent] = []
    var tracePath: String { session.tracePath }
    var diagPath: String { session.diagPath }
    private static let traceCap = 2000

    enum ThinkBudget: String, CaseIterable, Identifiable {
        case XS, S, M, L, XL
        var id: String { rawValue }
        var seconds: Double {
            switch self {
            case .XS: return 10
            case .S: return 30
            case .M: return 60
            case .L: return 120
            case .XL: return 240
            }
        }
    }

    var thinkBudget: ThinkBudget = {
        let raw = UserDefaults.standard.string(forKey: "thinkBudget") ?? ""
        return ThinkBudget(rawValue: raw) ?? .S
    }() {
        didSet {
            UserDefaults.standard.set(thinkBudget.rawValue,
                                      forKey: "thinkBudget")
        }
    }

    enum ReasoningEffort: String, CaseIterable, Identifiable {
        case low = "Low", medium = "Medium", high = "High", max = "Max"
        var id: String { rawValue }
        var label: String { Words.say(rawValue) }
        func wire(_ levels: [String]) -> String {
            effortSpelling(rawValue.lowercased(),
                           slot: Self.allCases.firstIndex(of: self) ?? 0,
                           in: levels)
        }
    }

    private static func effortKey(_ name: String) -> String {
        "reasoningEffort.\(name)"
    }

    private static func effort(for name: String) -> ReasoningEffort {
        let raw = UserDefaults.standard.string(forKey: effortKey(name)) ?? ""
        return ReasoningEffort(rawValue: raw) ?? .medium
    }

    var modelSupportsReasoningEffort: Bool {
        session.modelSupportsReasoningEffort
    }

    var effortChoices: [ReasoningEffort] {
        let all = ReasoningEffort.allCases
        return session.effortLevels.count > 3 ? all : Array(all.prefix(3))
    }

    var shownEffort: ReasoningEffort {
        effortChoices.contains(reasoningEffort) ? reasoningEffort : .high
    }

    var thoughtsKeptByDefault: Bool? { session.thoughtsKeptByDefault }

    var keptThoughts: Bool? = Flags.value("reasoning-preserve")
        .flatMap { text in
            text.isEmpty ? nil : Flags.on("reasoning-preserve")
        } {
        didSet {
            if let keptThoughts {
                Flags.store("reasoning-preserve", keptThoughts)
            }
        }
    }

    private(set) var reasoningEffort: ReasoningEffort =
        ChatModel.effort(for: ChatModel.startModel())

    func setReasoningEffort(_ level: ReasoningEffort) {
        if level != reasoningEffort {
            reasoningEffort = level
            UserDefaults.standard.set(level.rawValue,
                                      forKey: Self.effortKey(modelName))
            applySettings()
            flashHUD(shown: messages.isEmpty
                     ? Words.say("Reasoning: %@", level.label)
                     : Words.say("Reasoning: %@, from the next chat",
                                 level.label))
        }
    }

    var thinkTokenCap: Int {
        ChatSettings.thinkCap(seconds: thinkBudget.seconds,
                              rate: session.measuredTG)
    }

    let session = Session(
        modelName: ChatModel.startModel(),
        systemPrompt: UserDefaults.standard.string(forKey: "systemPrompt")
            ?? ChatModel.defaultSystemPrompt)
    var genTask: Task<Void, Never>? {
        didSet {
            stopPressed = stopPressed && turnLive
            holdAwake()
            writeOwedNote()
        }
    }
    var sendTask: Task<Void, Never>? {
        didSet {
            stopPressed = stopPressed && turnLive
            writeOwedNote()
        }
    }

    private func writeOwedNote() {
        if !turnLive, benchTask == nil {
            session.writeOwedNote { [weak self] in self?.noted() }
        }
    }

    private func noted() {
        extractedAt = Date()
        transcriptDirty = true
        commitCurrent()
    }
    private static let benchPrompt = Flags.value("bench-prompt") ?? ""
    private static let benchTokens = Flags.int("bench-tokens") ?? 128
    private static let benchCool = Flags.int("bench-cool") ?? 90
    private static let benchThinking = Flags.on("bench-thinking")
    @ObservationIgnored private var benchTask: Task<Void, Never>?
    private static let readFiles = Flags.values("read-file")
    private static let readPrompt = Flags.value("read-prompt") ?? ""
    @ObservationIgnored private var readTask: Task<Void, Never>?
    private static let hearFiles = Flags.values("hear-file")
    @ObservationIgnored private var hearTask: Task<Void, Never>?
    struct Demo {
        let prompts: [String]
        let ask: String
        let answer: String
        let delay: Double
        let gap: Double
        let pause: Double
        let system: String
        let mute: Bool
        let capture: Bool
        var spoken: Bool { !ask.isEmpty || !answer.isEmpty }
    }

    static let armedKey = "demo.armed"

    private static func launchDemo() -> Demo? {
        let d = UserDefaults.standard
        let argued = Flags.values("prompt")
        var out: Demo? = nil
        if !argued.isEmpty {
            out = Demo(prompts: argued,
                       ask: Flags.value("demo-ask-voice") ?? "",
                       answer: Flags.value("demo-answer-voice") ?? "",
                       delay: Flags.double("prompt-delay") ?? 0,
                       gap: Flags.double("demo-gap") ?? 0,
                       pause: Flags.double("demo-pause") ?? 0,
                       system: Flags.value("demo-system") ?? "",
                       mute: Flags.on("demo-mute"),
                       capture: Flags.on("demo-capture"))
        } else if let armed = d.dictionary(forKey: ChatModel.armedKey),
                  let prompts = armed["prompts"] as? [String] {
            d.removeObject(forKey: ChatModel.armedKey)
            out = Demo(prompts: prompts,
                       ask: armed["ask"] as? String ?? "",
                       answer: armed["answer"] as? String ?? "",
                       delay: armed["delay"] as? Double ?? 0,
                       gap: armed["gap"] as? Double ?? 0,
                       pause: armed["pause"] as? Double ?? 0,
                       system: armed["system"] as? String ?? "",
                       mute: armed["mute"] as? Bool ?? false,
                       capture: armed["capture"] as? Bool ?? false)
        }
        return out
    }

    private static func arm(_ demo: Demo) {
        UserDefaults.standard.set(
            ["prompts": demo.prompts, "ask": demo.ask, "answer": demo.answer,
             "delay": demo.delay, "gap": demo.gap, "pause": demo.pause,
             "system": demo.system, "mute": demo.mute,
             "capture": demo.capture] as [String: Any],
            forKey: ChatModel.armedKey)
    }

    struct StageCue: Equatable {
        let serial: Int
        let step: String
    }

    private(set) var cue: StageCue?
    @ObservationIgnored private var cues = 0
    @ObservationIgnored private var scripted = false
    static let stageHold = 2.5
    static let captureConsent = 600.0
    static let viewSteps: Set<String> = [
        "sidebar", "chats", "memories", "trash", "back", "note", "closenote",
        "delete", "confirm", "restore",
    ]

    private func stage(_ step: String) {
        cues += 1
        cue = StageCue(serial: cues, step: step)
    }

    private func staged(_ line: String) async -> Bool {
        let parts = line.split(separator: ":", maxSplits: 1)
            .map { part in String(part) }
        let head = parts.first ?? ""
        var handled = true
        if head == "settings" {
            let name = parts.count > 1 ? parts[1].lowercased() : ""
            settingsCategory = SettingsView.Category.allCases.first { c in
                c.rawValue.lowercased() == name
            } ?? .system
            stage("close")
            openSettings()
        } else if head == "picker" {
            showModels()
        } else if head == "close" {
            closeSettings()
            stage("close")
        } else if head == "wait" {
            let seconds = Double(parts.count > 1 ? parts[1] : "") ?? 1
            try? await Task.sleep(for: .seconds(seconds))
        } else if head == "tap" {
            _ = await Taps.shared.tap(parts.count > 1 ? parts[1] : "",
                                      hold: ChatModel.stageHold)
        } else if head == "option" {
            optionDown = true
            _ = await Taps.shared.tap(parts.count > 1 ? parts[1] : "",
                                      hold: ChatModel.stageHold)
            optionDown = false
        } else if ChatModel.viewSteps.contains(head) {
            stage(head)
        } else {
            let rest = parts.count > 1 ? parts[1] : ""
            let spoken = await voiced(head, rest)
            handled = spoken || drafted(head, rest) || networked(head)
        }
        if handled, head != "wait", !ChatModel.liveSteps.contains(head) {
            try? await Task.sleep(for: .seconds(ChatModel.stageHold))
        }
        return handled
    }

    static let liveSteps: Set<String> = ["say", "when", "mic", "send"]
    static let whenLimit = 90.0

    var talkName: String {
        String("\(talk)".prefix { c in c != "(" })
    }

    private func voiced(_ head: String, _ rest: String) async -> Bool {
        var handled = true
        if head == "room" {
            SoundTape.shared.open()
        } else if head == "say" {
            SoundTape.shared.say(
                ChatModel.audio(ChatModel.cachedFile(rest)))
        } else if head == "when" {
            await reach(rest)
        } else if head == "mic" {
            toggleMic()
        } else if head == "send" {
            send()
        } else if head == "home" {
            sceneChanged(.background, phone: true)
        } else if head == "unplug" {
            step(.lost)
        } else {
            handled = false
        }
        return handled
    }

    private func reach(_ name: String) async {
        let began = Date()
        var waited = 0.0
        while talkName != name, waited < ChatModel.whenLimit {
            try? await Task.sleep(for: .milliseconds(50))
            waited = Date().timeIntervalSince(began)
        }
        Diag.shared.report(.turn, String(
            format: "[when] %@ %@ after %.2fs",
            talkName == name ? "ok" : "FAULT", name, waited))
    }

    private func drafted(_ head: String, _ rest: String) -> Bool {
        var handled = true
        if head == "pinch", let size = Double(rest) {
            pinch(by: size)
            pinchEnded(by: size)
        } else if head == "attach",
                  let sample = PictureSample.all.first(where: { s in
                      s.id == rest
                  }), let data = sample.data {
            attachImage(data, name: sample.file + ".jpg", at: draft.caret)
        } else if head == "type" {
            draft.write(draft.input + rest)
        } else {
            handled = false
        }
        return handled
    }

    private func networked(_ head: String) -> Bool {
        var handled = true
        if head == "offline" {
            WebTape.cut()
        } else if head == "online" {
            WebTape.stop()
        } else if head == "dismiss" {
            dismissFailure()
        } else {
            handled = false
        }
        return handled
    }

    static func interruption(_ line: String)
        -> (after: Double, said: String)? {
        let parts = line.split(separator: ":", maxSplits: 2)
            .map { part in String(part) }
        return parts.count == 3 && parts[0] == "interrupt"
            ? (Double(parts[1]) ?? 3, parts[2]) : nil
    }

    private func interrupt(after seconds: Double) async {
        var waited = 0.0
        while !speech.speaking && waited < 15 {
            try? await Task.sleep(for: .milliseconds(100))
            waited += 0.1
        }
        try? await Task.sleep(for: .seconds(seconds))
        Diag.shared.report(.turn, "[script] interrupt, the voice stops")
        speech.stopSpeaking()
        flashHUD("Interrupted")
    }

    private static let arming = Flags.on("demo-arm")
    let demo: Demo? = ChatModel.launchDemo()
    private(set) var scriptedVoice = false
    @ObservationIgnored private var scriptTask: Task<Void, Never>?
    @ObservationIgnored private var benchPieces = 0
    @ObservationIgnored private var benchMetrics: TurnMetrics?
    // The last NON-ZERO rates: the ticker samples every 400ms from turn start,
    // where tg is still 0, so the raw metric blinks 0.0 at the reader.
    private var lastPP = 0.0
    private var lastTG = 0.0

    func agree(to agreement: Agreement) {
        agreed.insert(agreement)
        agreement.store()
        if agreement == .eula { load(name: modelName) }
    }

    func mayFetch(_ name: String) -> Bool {
        !GemmaTerms.applies(to: name) || agreed.contains(.gemma)
    }

    func load(name: String) {
        if !compiling {
            loadError = nil
            Task.detached {
                _ = PictureSample.thumbs
                _ = Sample.clipThumb
            }
            Session.pruneUnavailable(keeping: keptOnLoad(name))
            let setDir = ModelCatalog.localSet(name, in: Bundle.modelStore())
            if previewFirst, ModelCatalog.source(name) != nil {
                fetch.ask(name)
                status = "download required"
                startScript()
            } else if let setDir, ModelCatalog.isComplete(setDir) {
                if let path = ModelCatalog.ggufPath(name,
                                                    in: Bundle.modelStore()) {
                    compiling = true
                    Task { @MainActor in
                        await self.loadReady(name: name, path: path)
                    }
                } else {
                    loadError = Words.say(Session.prepFailed)
                }
            } else if ModelCatalog.source(name) != nil {
                fetch.ask(name)
                status = "download required"
                if Flags.on("download") { beginFirst(name) }
            } else {
                loadError = Words.say("Model %@ is not available.", name)
            }
        }
    }

    func keptOnLoad(_ name: String) -> Set<String> {
        Set(downloads.items.keys).union(downloads.stored).union([name])
    }

    func sessionConfig() -> Session.SessionConfig {
        Session.SessionConfig(
            thinking: benchOrUserThinking,
            reasoningEffortRaw: reasoningEffort.rawValue.lowercased(),
            reasoningEffortSlot:
                ReasoningEffort.allCases.firstIndex(of: reasoningEffort) ?? 0,
            thinkTokenCap: thinkTokenCap, voice: speech.enabled)
    }

    private func loadReady(name: String, path: String) async {
        compiling = true
        loadError = nil
        let error = await session.buildGguf(name: name, path: path)
        if let error {
            compiling = false
            loadError = Words.say(error)
        } else {
            if let demo, !demo.system.isEmpty {
                session.systemPrompt = demo.system
            }
            if let demo, !Self.arming, !demo.answer.isEmpty {
                speech.demoVoice = demo.answer
            }
            if !Self.benchPrompt.isEmpty {
                session.toolRunnerOverride = ToolSet([])
            }
            Instrument.timed("makeSession") {
                session.makeSession(sessionConfig()) { [weak self] e in
                    self?.recordTrace(e)
                }
            }
            Instrument.timed("show chat") {
                compiling = false
                status = ""
                previewFirst = false
            }
            session.primeSession()
            ensureSidecars()
            resumeDownloads()
            await ConversationStore.shared.settled()
            session.pruneParked(
                keeping: Set(ConversationStore.shared.list.map { c in c.id }))
            session.refreshStorage()
            if let id = resumeAfterLoad {
                resumeAfterLoad = nil
                openConversation(id)
            }
            if !Self.benchPrompt.isEmpty, benchTask == nil {
                benchTask = Task { @MainActor in await self.runBench() }
            }
            if !Self.readFiles.isEmpty, readTask == nil {
                readTask = Task { @MainActor in await self.runReadFiles() }
            }
            if !Self.hearFiles.isEmpty, hearTask == nil {
                hearTask = Task { @MainActor in await self.runHearFiles() }
            }
            if let demo, Self.arming {
                Self.arm(demo)
                flashNote("Demo armed: quit, start recording, tap the icon",
                          seconds: 30)
            } else {
                startScript()
            }
        }
    }

    private func startScript() {
        if demo != nil, scriptTask == nil, !scripted {
            scripted = true
            scriptTask = Task { @MainActor in await self.runScript() }
        }
    }

    private func settled() async {
        await sendTask?.value
        await genTask?.value
        await session.awaitMeta()
        await session.awaitPrimed()
        await ConversationStore.shared.settled()
    }

    private func spokenOut() async {
        while speech.engaged || speech.speaking {
            try? await Task.sleep(for: .milliseconds(100))
        }
    }

    private func runScript() async {
        let demo = demo ?? Demo(prompts: [], ask: "", answer: "", delay: 0,
                                gap: 0, pause: 0, system: "", mute: false,
                                capture: false)
        await readTask?.value
        await session.awaitPrimed()
        if let tape = Flags.value("web-tape"), !tape.isEmpty {
            WebTape.play(ChatModel.cachedFile(tape))
        }
        scriptedVoice = demo.spoken
        if demo.spoken {
            speech.warm()
            speech.record(to: ChatModel.cachedFile("demo.wav"),
                          muted: demo.mute)
        }
        if demo.capture {
            let began = Date()
            DemoCapture.shared.start(to: ChatModel.cachedFile("demo.mp4")) {
                error in
                Diag.shared.report(.turn, "[demo] capture " + (error ?? "on"))
            }
            while DemoCapture.shared.waiting
                    && Date().timeIntervalSince(began)
                        < ChatModel.captureConsent {
                try? await Task.sleep(for: .milliseconds(200))
            }
        }
        try? await Task.sleep(for: .seconds(demo.delay))
        var step = 0
        for (at, given) in demo.prompts.enumerated() {
            step += 1
            let began = Date()
            let line = ChatModel.interruption(given)?.said ?? given
            let next = at + 1 < demo.prompts.count ? demo.prompts[at + 1] : ""
            let cut = ChatModel.interruption(next)?.after
            if await staged(line) {
                Diag.shared.report(.turn, "[script] stage " + line)
            } else if line == "new" {
                newChat()
            } else if line == "think" {
                toggleThinking()
            } else if line == "web" {
                cycleAccess()
            } else if line.hasPrefix("site:") {
                siteQuestion.script(step: String(line.dropFirst(5)))
            } else if line == "video" {
                run(.video)
            } else if line == "picture" {
                if let sample = pictureSample ?? PictureSample.all.first {
                    run(.picture(sample))
                }
            } else if line == "document" {
                await run(.document)?.value
            } else if line == "listen" {
                voice()
            } else if line == "reopen" {
                if let id = ConversationStore.shared.list.first?.id {
                    openConversation(id)
                    try? await Task.sleep(for: .seconds(2))
                }
            } else {
                draft.write(line)
                if !demo.ask.isEmpty {
                    Diag.shared.report(.turn, "[demo] ask \(step)")
                    await speech.read(line, voice: demo.ask)
                    try? await Task.sleep(for: .seconds(demo.pause))
                }
                send()
            }
            if !ChatModel.liveSteps.contains(
                line.split(separator: ":").first.map(String.init) ?? "") {
                await settled()
            }
            if let cut {
                await interrupt(after: cut)
            } else if demo.spoken || demo.gap > 0 {
                await spokenOut()
                try? await Task.sleep(for: .seconds(demo.gap))
            }
            Diag.shared.report(.turn, String(
                format: "[script] %d %@ in %.1fs: ctx %@, %d message(s)",
                step, String(line.prefix(40)).debugDescription,
                Date().timeIntervalSince(began),
                statsLabel.isEmpty ? "-" : statsLabel, messages.count))
            Diag.shared.report(.turn, "[facts] \(step) "
                               + ScreenFacts(self).line)
        }
        if demo.spoken { speech.endRecording() }
        if demo.capture {
            let ended: String = await withCheckedContinuation { k in
                DemoCapture.shared.stop { report in
                    k.resume(returning: report)
                }
            }
            Diag.shared.report(.turn, "[demo] " + ended)
        }
        scriptedVoice = false
        speech.demoVoice = nil
        Diag.shared.report(.turn, "[script] done")
        scriptTask = nil
    }

    static func cachedFile(_ name: String) -> URL {
        FileManager.default.urls(for: .cachesDirectory, in: .userDomainMask)[0]
            .appendingPathComponent(name)
    }

    private func runReadFiles() async {
        await session.awaitPrimed()
        let budget = docBudget
        docBudget = .UL
        var first = true
        for file in Self.readFiles {
            if !first {
                newChat()
                await settled()
            }
            first = false
            let url = ChatModel.cachedFile(file)
            let name = url.lastPathComponent
            let text = Self.docExts.contains(url.pathExtension.lowercased())
                ? try? String(contentsOf: url, encoding: .utf8)
                : await ChatModel.markdown(of: url)
            if let text {
                Diag.shared.report("[read-file] \(name): \(text.utf8.count) bytes")
                attachDoc(name, text, at: 0, from: ChatModel.keep(url, name))
                draft.write(draft.input + (Self.readPrompt.isEmpty
                    ? "Summarize this document." : Self.readPrompt))
                send()
                await settled()
            } else {
                Diag.shared.report("[read-file] cannot read \(url.path)")
            }
        }
        docBudget = budget
        readTask = nil
    }

    private func runHearFiles() async {
        await readTask?.value
        await session.awaitPrimed()
        await sidecarTask?.value
        for file in Self.hearFiles {
            let samples = ChatModel.audio(ChatModel.cachedFile(file))
            let said = listenFormat.map { format in
                ChatModel.gated(samples, format)
            } ?? []
            Diag.shared.report(.voice, String(
                format: "[hear-file] %@: %.1fs, %d utterance(s)", file,
                Double(samples.count) / Double(Transcriber.sampleRate),
                said.count))
            if said.isEmpty {
                flashNote(shown: Words.say("Nothing was heard in %@", file))
            } else if canAttachAudio {
                sendSpoken(said)
            } else {
                resetHeard()
                heard.add(said)
                sendHeard()
            }
            await sendTask?.value
            await settled()
        }
        hearTask = nil
    }

    nonisolated static let roomTone = 0.5

    static func heardName() -> String {
        let f = DateFormatter()
        f.locale = Locale(identifier: "en_US_POSIX")
        f.dateFormat = "yyyy-MM-dd_HH-mm-ss"
        return "heard-" + f.string(from: Date()) + ".wav"
    }

    nonisolated static func audio(_ url: URL) -> [Float] {
        var out: [Float] = []
        if let file = try? AVAudioFile(forReading: url),
           let buffer = AVAudioPCMBuffer(
               pcmFormat: file.processingFormat,
               frameCapacity: AVAudioFrameCount(file.length)),
           (try? file.read(into: buffer)) != nil,
           let channel = buffer.floatChannelData {
            let frames = Array(UnsafeBufferPointer(
                start: channel[0], count: Int(buffer.frameLength)))
            out = Transcriber.resampled(
                frames, rate: file.processingFormat.sampleRate)
        }
        return out
    }

    nonisolated static func gated(_ samples: [Float],
                                  _ format: (rate: Double, seconds: Double))
        -> [SpeechGate.Utterance] {
        var out: [SpeechGate.Utterance] = []
        if format.rate == Double(Transcriber.sampleRate), !samples.isEmpty {
            let gate = SpeechGate(rate: format.rate,
                                  maxSeconds: format.seconds)
            var noise = SplitNoise()
            let lead = (0..<Int(format.rate * roomTone)).map { _ in
                noise.next() * 1e-4
            }
            let fed = lead + samples
            var at = 0
            while at < fed.count {
                let end = min(at + 4096, fed.count)
                out += gate.push(Array(fed[at..<end]))
                at = end
            }
            out += gate.finish()
        }
        return out
    }

    private func runBench() async {
        let text = Self.benchPrompt == "512" ? Self.benchText
                                             : Self.benchPrompt
        await session.awaitPrimed()
        for arm in ["drafted", "plain"] {
            if arm == "plain" {
                newChat()
                await sendTask?.value
                await genTask?.value
                await session.awaitPrimed()
                var plain = sessionConfig()
                plain.drafts = false
                await session.apply(plain).value
                Diag.shared.report("[bench] cooling \(Self.benchCool)s")
                try? await Task.sleep(for: .seconds(Self.benchCool))
            }
            benchPieces = 0
            benchMetrics = nil
            draft.write(text)
            let faulted = ChatModel.majorFaults()
            send()
            await sendTask?.value
            await genTask?.value
            if let m = benchMetrics {
                Diag.shared.report(String(
                    format: "[bench] %@ %@ pp %.1f tg %.1f tokens %d end=%@ "
                        + "faults %d hint %@",
                    arm, modelName, m.pp, m.tg,
                    m.thinkTokens + m.contentTokens, m.endReason,
                    ChatModel.majorFaults() - faulted,
                    Flags.value("gather-hint") ?? ""))
            }
        }
        Diag.shared.report("[bench] done")
        benchTask = nil
    }

    private static func majorFaults() -> Int {
        var usage = rusage()
        getrusage(RUSAGE_SELF, &usage)
        return usage.ru_majflt
    }

    private func benchPiece() {
        if benchTask != nil {
            benchPieces += 1
            if benchPieces == Self.benchTokens { session.requestStop() }
        }
    }

    private(set) var prepFailures = 0

    var prepReport: String {
        session.prepDetail + "\ndiag: " + diagPath
    }

    static let issuesURL = URL(string:
        "https://github.com/leok7v/ChatOKF/issues")!
    static let reportMail = "leo.kuznetsov@gmail.com"

    func copyPrepReport() {
        setClipboard(prepReport)
        flashNote("Details copied")
    }

    func retry() {
        if loadError != nil {
            prepFailures += 1
            statusLine = true
            for gate in DiagGate.switchable { gate.set(true) }
        }
        loadError = nil
        load(name: modelName)
    }

    func confirmDownload() {
        if let name = fetch.asked, ModelCatalog.source(name) != nil,
           !downloads.running(name) {
            let back = Session.isOnDisk(modelName)
                ? modelName : downloadedFallback()
            let voice = speech.yieldFetch()
            let quiet = sidecarTask
            quiet?.cancel()
            commitSwitch(name)
            fetch.begin(planned: ModelFetch.planned(name), back: back)
            status = "downloading \(name)…"
            fetchTask = Task { @MainActor in
                await voice?.value
                await quiet?.value
                let failure = await fetchSteps(ChatModel.downloadSteps(
                    name, packs: Sidecar.missing.filter { pack in
                        fetchable(pack)
                    }))
                await fetchEnded(name, failure, back: back)
            }
        }
    }

    private func fetchEnded(_ name: String, _ failure: String?,
                            back: String?) async {
        fetch.end()
        if failure == nil { shelf.changed() }
        if !Task.isCancelled {
            if let failure {
                fetch.end(ModelFetch.Failure(
                    text: Words.say("%@: %@", Models.display(name),
                                    Words.say(failure)), back: back))
            } else if let path = ModelCatalog.ggufPath(
                name, in: Bundle.modelStore()) {
                await loadReady(name: name, path: path)
            } else {
                fetch.end(ModelFetch.Failure(
                    text: Words.say(
                        "%@: download failed, check your connection",
                        Models.display(name)), back: back))
            }
        }
    }

    func switchModel(_ name: String) {
        if name != modelName, !busy, Models.all.contains(name) {
            if Session.isOnDisk(name) {
                commitSwitch(name)
                status = "loading model…"
                load(name: name)
            } else {
                fetch.ask(name)
            }
        }
    }

    func cancelDownload() {
        let fallback = ready ? nil : downloadedFallback()
        fetch.withdraw()
        resumeAfterLoad = nil
        if let fallback {
            commitSwitch(fallback)
            status = "loading model…"
            load(name: fallback)
        }
    }

    func abortDownload() {
        fetchTask?.cancel()
        restorePrior(fetch.back)
    }

    func dismissFailure() {
        let back = fetch.failure?.back
        fetch.forgive()
        restorePrior(back)
    }

    private func restorePrior(_ back: String?) {
        if let back, Session.isOnDisk(back) {
            fetch.withdraw()
            commitSwitch(back)
            status = "loading model…"
            load(name: back)
        }
    }

    var canCancelDownload: Bool { ready || downloadedFallback() != nil }

    private func downloadedFallback() -> String? {
        Session.isOnDisk(Models.start)
            ? Models.start
            : Models.fitting(Models.all).first { name in
                Session.isOnDisk(name)
            }
    }

    // Named for this: the outgoing conversation is SAVED before the switch
    // clears it, exactly as New Chat saves before starting one.
    private func commitSwitch(_ name: String) {
        commitCurrent()
        precondition(readOnly || genTask == nil,
                     "a model switch never interrupts a live turn; every "
                     + "way in is gated on !busy")
        genTask?.cancel()
        endConversation()
        session.releaseSession(parking: liveConversation)
        draft.dropMedia()
        fetch.end()
        compiling = false
        loadError = nil
        // The identity goes with the messages, or the next conversation
        // commits into this one's id and overwrites it.
        transcriptSerial += 1
        messages = []
        traceEvents = []
        currentConversationId = nil
        readOnly = false
        generatedTitle = nil
        followupHint = ""
        remembered = []
        extractedAt = nil
        statsLabel = ""
        // Not the outgoing model's rates; pp has no EMA, so it reads "-".
        lastPP = 0
        lastTG = Session.storedTG(name)
        modelName = name
        session.modelName = name
        UserDefaults.standard.set(name, forKey: "modelName")
        usedSamples = ChatModel.usedSamples(for: name)
        reasoningEffort = ChatModel.effort(for: name)
    }

    @ObservationIgnored private var removing: Set<String> = []

    @discardableResult
    func deleteModel(_ name: String) -> Task<Void, Never>? {
        var removal: Task<Void, Never>? = nil
        let free = !busy && !fetch.running && !downloads.running(name)
        if free, name == modelName, let next = chosenModel {
            chosenModel = nil
            switchModel(next)
        }
        if free, name != modelName {
            if chosenModel == name { chosenModel = nil }
            removing.insert(name)
            let erased = session.remove(name)
            removal = Task { @MainActor in
                await erased.value
                removing.remove(name)
                shelf.changed()
            }
        }
        return removal
    }

    let downloads = Downloads()
    var termsFor: String?
    var firstTerms = false

    private var previewFirst = Flags.on("first-run")

    var fetching: Bool { fetch.running || downloads.active }

    var firstRun: Bool { previewFirst || shelf.count == 0 }

    func fetchHelpers() { ensureSidecars() }

    func beginFirst(_ name: String) {
        fetch.ask(name)
        if mayFetch(name) {
            confirmDownload()
        } else {
            firstTerms = true
        }
    }

    func agreeFirstTerms() {
        agree(to: .gemma)
        firstTerms = false
        confirmDownload()
    }

    func abortFirst() {
        fetchTask?.cancel()
        fetch.ask(modelName)
        status = "download required"
    }

    private(set) var chosenModel: String?

    var selectedModel: String { chosenModel ?? modelName }

    func choose(_ name: String) {
        if !compiling, !fetch.running, Session.isOnDisk(name),
           !downloads.running(name), !removing.contains(name) {
            chosenModel = name == modelName ? nil : name
        }
    }

    private func applyChoice() {
        if let name = chosenModel {
            chosenModel = nil
            if busy {
                flashNote("Still answering, the model was not changed")
            } else {
                switchModel(name)
            }
        }
    }

    func showModels() {
        settingsCategory = .models
        screen = .settings(direct: true)
    }

    func download(_ name: String) {
        if !Session.isOnDisk(name), ModelCatalog.source(name) != nil,
           !downloads.running(name) {
            if mayFetch(name) {
                downloads.start(name, with: session) {
                    [weak self] name, failure, cancelled in
                    self?.fetched(name, failure, cancelled)
                }
                holdAwake()
            } else {
                termsFor = name
            }
        }
    }

    @ObservationIgnored private var erasures = Flags.values("erase")
    @ObservationIgnored private var fetches = Flags.values("fetch")

    private func resumeDownloads() {
        let removals = erasures.compactMap { name in deleteModel(name) }
        erasures = []
        let names = downloads.stored + fetches
        fetches = []
        Task { @MainActor in
            for removal in removals { await removal.value }
            for name in names where !downloads.running(name) {
                Diag.shared.report("[downloads] \(name) starts after a launch")
                downloads.store(name, running: false)
                download(name)
            }
        }
    }

    func agreeTerms() {
        agree(to: .gemma)
        if let name = termsFor {
            termsFor = nil
            download(name)
        }
    }

    func fetched(_ name: String, _ failure: String?, _ cancelled: Bool) {
        if failure == nil, !cancelled {
            shelf.changed()
            flashNote(shown: Words.say("%@ is ready", Models.display(name)),
                      seconds: 6)
        } else if let failure, !cancelled {
            flashNote(shown: Words.say("%@: %@", Models.display(name),
                                       Words.say(failure)),
                      seconds: 8)
        } else if cancelled {
            shelf.changed()
        }
        holdAwake()
    }

    private func holdAwake() { KeepAwake.hold(fetching || engineBusy) }

    func recordTrace(_ e: TraceEvent) {
        traceEvents.append(e)
        if traceEvents.count > Self.traceCap {
            traceEvents.removeFirst(traceEvents.count - Self.traceCap)
        }
    }

    var liveConversation: UUID? {
        readOnly || !Session.worthAFile(messages)
            ? nil : currentConversationId
    }

    func newChat() {
        Footprint.report(.load, "newChat begin")
        pictureTurn += 1
        followupHint = ""
        remembered = []
        extractedAt = nil
        lastTurnSpoken = false
        endConversation()
        speech.stopSpeaking()
        commitCurrent()
        let leaving = liveConversation
        readOnly = false
        currentConversationId = nil
        generatedTitle = nil
        messages = []
        traceEvents = []
        statsLabel = ""
        draft.restartNames()
        transcriptSerial += 1
        let running = genTask
        if let running {
            session.requestStop()
            running.cancel()
        }
        let made = session.newChat(parking: leaving, sessionConfig()) {
            [weak self] e in self?.recordTrace(e)
        }
        genSerial += 1
        let serial = genSerial
        genTask = Task { @MainActor in
            _ = await running?.value
            await made.value
            if genSerial == serial { genTask = nil }
            Footprint.report(.load, "newChat end")
        }
    }

    private func runMetaTurns() {
        let remembers = session.memories.active && messages.count >= 2
            && (!scriptedVoice || Memories.folder != ChatModel.ownNotes)
        var asks: [Session.MetaAsk] = []
        if generatedTitle == nil, Session.worthAFile(messages) {
            asks.append(.title)
        }
        if offersFollowupHint, !scriptedVoice { asks.append(.followup) }
        if remembers, !lastTurnImages.isEmpty {
            asks.append(.picture(Session.PictureNote(
                names: lastTurnImages.map { img in img.file },
                stamp: NoteFind.stamp(lastTurnImages.first?.data ?? Data()),
                answer: messages.last?.text ?? "")))
        }
        if remembers, let note = conversationNote { asks.append(.note(note)) }
        lastTurnImages = []
        if !readOnly, !asks.isEmpty {
            session.runMetaTurns(asks) { [weak self] answer in
                self?.take(answer)
            }
        }
    }

    private func take(_ answer: Session.MetaAnswer) {
        switch answer {
        case .title(let title):
            generatedTitle = title
            transcriptDirty = true
            commitCurrent()
        case .followup(let hint):
            followupHint = hint
            if !hint.isEmpty {
                transcriptDirty = true
                commitCurrent()
            }
        case .noted:
            noted()
        }
    }

    static let ownNotes = "memories.noindex"

    private var conversationNote: ConversationNote? {
        currentConversationId.flatMap { id in
            session.note(
                id, title: conversationTitle(),
                said: messages.filter { m in m.fromUser && !m.placeholder }
                    .map { m in m.text },
                last: lastSaid, samples: Sample.prompts,
                writes: !Models.isSimple(modelName))
        }
    }

    private var lastSaid: String {
        messages.suffix(2).first { m in m.fromUser }?.text ?? ""
    }

    var remembered: [Memories.Remembered] = []
    var extractedAt: Date?
    @ObservationIgnored private var lastTurnImages: [ImageAttachment] = []

    var suggestFollowups: Bool = UserDefaults.standard
        .object(forKey: "suggestFollowups") as? Bool ?? true {
        didSet {
            UserDefaults.standard.set(suggestFollowups,
                                      forKey: "suggestFollowups")
            if !suggestFollowups { followupHint = "" }
        }
    }

    var offersFollowupHint: Bool { suggestFollowups }

    var followupHint = ""

    func acceptFollowupHint() {
        if !followupHint.isEmpty { draft.write(followupHint) }
    }

    func openSettings() { screen = .settings(direct: false) }

    func toggleExperimental() {
        experimental.toggle()
        flashHUD(experimental ? "Experimental Features On"
                              : "Experimental Features Off")
        if experimental {
            if statusLine { optionDown = true }
            settingsCategory = .misc
            openSettings()
        }
    }

    func closeSettings() {
        switch screen {
        case .settings: screen = .chat
        case .chat, .debug: break
        }
        applyChoice()
        if isOS {
            optionDown = false
            settingsCategory = .system
        }
    }

    func toggleThinking() {
        if modelSupportsThinking, !micInUse {
            thinking.toggle()
            applySettings()
            flashHUD(thinking ? "Thinking: On" : "Thinking: Off")
        }
    }

    private(set) var quickAsked = false

    func quickAnswer() {
        quickAsked = true
        session.requestQuickAnswer()
    }

    func attachImage(_ data: Data, name: String, at offset: Int) {
        let dup = draft.images.contains { img in img.data == data }
        if canAttachImages, draft.images.count < Self.maxImages, !dup {
            let unique = draft.uniqueName(draft.serialName("Image"))
            let attachment = ImageAttachment(name: unique, file: name,
                                             data: data)
            draft.images.append(attachment)
            draft.refer(to: unique, at: offset)
            decoding[attachment.id] = Task { @MainActor in
                let decoded = await ChatModel.decoded(data)
                if let at = draft.images.firstIndex(where: { img in
                    img.id == attachment.id
                }) {
                    draft.images[at].preview = decoded.preview
                    draft.images[at].thumbnail = decoded.thumbnail
                }
                decoding[attachment.id] = nil
                return decoded
            }
        }
    }

    typealias Decoded = (preview: CGImage?, thumbnail: CGImage?)

    @ObservationIgnored private var decoding: [UUID: Task<Decoded, Never>] = [:]

    nonisolated private static func decoded(_ data: Data) async -> Decoded {
        await Task.detached {
            let preview = VisionPreprocess.thumbnail(data, maxPx: 640)
            return (preview, preview.flatMap { cg in
                VisionPreprocess.scaled(cg, maxPx: 96)
            })
        }.value
    }

    private func shown(_ images: [ImageAttachment]) async
        -> [ImageAttachment] {
        var out = images
        for i in out.indices where out[i].preview == nil {
            if let pending = decoding[out[i].id] {
                let decoded = await pending.value
                out[i].preview = decoded.preview
                out[i].thumbnail = decoded.thumbnail
            }
        }
        return out
    }

    func attachClip(_ url: URL, isVideo: Bool, at offset: Int,
                    file: String? = nil) {
        let allowed = isVideo ? canAttachVideo : canAttachAudio
        let dup = draft.clips.contains { c in c.url == url }
        let seenVideo = isVideo && draft.hasVideo
        if allowed, draft.clips.count < Self.maxClips, !dup, !seenVideo {
            let unique = draft.uniqueName(
                draft.serialName(isVideo ? "Video" : "Audio"))
            let clip = ClipAttachment(
                name: unique, file: file ?? url.lastPathComponent, url: url,
                isVideo: isVideo, thumbnail: nil)
            draft.clips.append(clip)
            draft.refer(to: unique, at: offset)
            if isVideo { loadPoster(clip.id, url) }
        }
    }

    private func loadPoster(_ id: UUID, _ url: URL) {
        Task { @MainActor in
            let data = await VideoFrames.poster(url: url, maxPx: 640)
            if let data, let cg = VisionPreprocess.image(data) {
                adoptPoster(cg, id: id, url: url)
            }
        }
    }

    private func adoptPoster(_ cg: CGImage, id: UUID, url: URL) {
        if let at = draft.clips.firstIndex(where: { c in c.id == id }) {
            draft.clips[at].thumbnail = cg
        }
        for i in messages.indices
        where messages[i].posters.isEmpty && messages[i].clips.contains(url) {
            messages[i].posters = [cg]
            transcriptDirty = true
        }
    }

    func attachDoc(_ name: String, _ content: String, at offset: Int,
                   from url: URL? = nil) {
        let capped = Self.capDoc(content, docBudgetBytes)
        if !draft.docs.contains(where: { d in d.content == capped }) {
            let unique = draft.uniqueName(name)
            draft.docs.append(
                Doc(name: unique, content: capped, url: url,
                    short: content.utf8.count > docBudgetBytes,
                    total: content.utf8.count))
            draft.refer(to: unique, at: offset)
        }
    }

    static let pasteAttachBytes = 2048

    func attachPastedText(_ text: String, at offset: Int) -> Bool {
        let room = draft.docs.count < Self.maxDocs
        if room {
            let name = draft.uniqueName(draft.serialName("Text"))
            let kept = ChatModel.keepText(text, name + ".txt")
            if kept == nil {
                flashNote(shown: Words.say("Could not keep %@", name))
            }
            attachDoc(name, text, at: offset, from: kept)
        }
        return room
    }

    private static func keepText(_ text: String, _ file: String) -> URL? {
        let fm = FileManager.default
        let dir = Session.attachments.appendingPathComponent(
            UUID().uuidString, isDirectory: true)
        try? fm.createDirectory(at: dir, withIntermediateDirectories: true)
        let to = dir.appendingPathComponent(file)
        var kept: URL? = to
        do {
            try text.write(to: to, atomically: true, encoding: .utf8)
        } catch {
            Diag.shared.report("[keep] \(file) not written: \(error)")
            kept = nil
        }
        return kept
    }

    private func convertDoc(_ kept: URL, _ name: String) {
        draft.converting += 1
        draft.convertingNames.append(name)
        let t0 = Date()
        Task { @MainActor in
            let text = await ChatModel.markdown(of: kept)
            draft.converting -= 1
            draft.convertingNames.removeAll { seen in seen == name }
            ChatModel.read(name, text, t0,
                           docBudgetBytes)
            if let text {
                attachDoc(name, text, at: draft.caret, from: kept)
            } else {
                try? FileManager.default.removeItem(at: kept)
                flashNote(shown: Words.say("Cannot read %@", name))
            }
        }
    }

    private static func read(_ name: String, _ text: String?,
                             _ since: Date, _ limit: Int) {
        let bytes = text?.utf8.count ?? 0
        let cut = bytes > limit ? ", TRUNCATED to \(limit)" : ""
        Diag.shared.report(.turn, String(
            format: "attach document %@ -> %d bytes%@ (%.1fs)", name, bytes,
            cut, Date().timeIntervalSince(since)))
    }

    nonisolated private static func keep(_ from: URL,
                                         _ name: String) -> URL? {
        let fm = FileManager.default
        let dir = Session.attachments.appendingPathComponent(
            UUID().uuidString, isDirectory: true)
        try? fm.createDirectory(at: dir, withIntermediateDirectories: true)
        let to = dir.appendingPathComponent(name)
        var kept: URL? = to
        do {
            try fm.copyItem(at: from, to: to)
        } catch {
            Diag.shared.report("[keep] \(name) not copied: \(error)")
            kept = nil
        }
        return kept
    }

    private static func markdown(of url: URL) async -> String? {
        await Task.detached(priority: .userInitiated) {
            url.pathExtension.lowercased() == "pdf"
                ? try? await Pdf2md.markdown(of: url)
                : try? Docs2md.markdown(of: url)
        }.value
    }

    private static func capDoc(_ content: String, _ limit: Int) -> String {
        var out = content
        if content.utf8.count > limit {
            var take = limit
            var head: String? = nil
            while head == nil && take > 0 {
                head = String(content.utf8.prefix(take))
                take -= 1
            }
            out = (head ?? "")
                + "\n[... truncated at \(limit >> 10) KB of "
                + "\(content.utf8.count >> 10) KB]"
        }
        return out
    }

    nonisolated static let imageExts: Set<String> =
        ["png", "jpg", "jpeg", "heic", "heif", "gif", "webp", "bmp", "tiff"]
    static let docExts: Set<String> = ["txt", "md", "markdown", "text"]
    static let convertExts: Set<String> = Set(["pdf"] + Docs2md.readable)
    static func clipKind(_ url: URL) -> Bool? {
        let type = UTType(filenameExtension:
                            url.pathExtension.lowercased())
        var out: Bool? = nil
        if type?.conforms(to: .movie) == true {
            out = true
        } else if type?.conforms(to: .audio) == true {
            out = false
        }
        return out
    }
    static let maxDocs = 6
    static let maxImages = 4
    static let maxClips = 2
    enum DocBudget: String, CaseIterable, Identifiable {
        case XS, S, M, L, XL, UL
        var id: String { rawValue }
        var bytes: Int {
            switch self {
            case .XS: return 8 << 10
            case .S: return 16 << 10
            case .M: return 32 << 10
            case .L: return 64 << 10
            case .XL: return 128 << 10
            case .UL: return Int.max
            }
        }
        static var offered: [DocBudget] { allCases }
    }

    static let answerReserveTokens = 8192

    var docBudgetBytes: Int {
        var out = docBudget.bytes
        if docBudget == .UL {
            let context = modelShape?.trainedContext ?? 32768
            let tokens = max(context - ChatModel.answerReserveTokens, 8192)
            out = Int(Double(tokens) * TextTokens.bytesPerToken)
        }
        return out
    }

    var docBudgetPages: Int { docBudgetBytes / 2000 }

    struct PrefillProgress: Equatable {
        let done: Int
        let total: Int
        let secondsLeft: Double
    }

    private(set) var prefillProgress: PrefillProgress?

    var docBudget: DocBudget = {
        let raw = UserDefaults.standard.string(forKey: "docBudget") ?? ""
        return DocBudget(rawValue: raw) ?? .M
    }() {
        didSet {
            UserDefaults.standard.set(docBudget.rawValue, forKey: "docBudget")
        }
    }
    static let warnTokens = 4000

    func handleDrop(_ urls: [URL], at offset: Int) {
        draft.place(offset)
        var refused: [String] = []
        var reading: [URL] = []
        var images = draft.images.count
        var docs = draft.docs.count + draft.converting
        for url in urls where ready {
            let ext = url.pathExtension.lowercased()
            let clips = draft.clips.count
            let queued = reading.count
            if Self.imageExts.contains(ext), canAttachImages,
               images < Self.maxImages {
                images += 1
                reading.append(url)
            } else if Self.docExts.contains(ext) || Self.convertExts
                        .contains(ext), docs < Self.maxDocs {
                docs += 1
                reading.append(url)
            } else if let isVideo = Self.clipKind(url) {
                attachClip(url, isVideo: isVideo, at: draft.caret)
            }
            if reading.count == queued, draft.clips.count == clips {
                refused.append(ext.isEmpty ? Words.say("file") : ext)
            }
        }
        draft.converting += reading.count
        if !reading.isEmpty {
            Task { @MainActor in await attachDropped(reading) }
        }
        if !refused.isEmpty { flashNote(shown: refusedText(refused)) }
    }

    private func attachDropped(_ urls: [URL]) async {
        for url in urls {
            let scoped = url.startAccessingSecurityScopedResource()
            let ext = url.pathExtension.lowercased()
            let name = url.lastPathComponent
            let read = await ChatModel.dropped(url, converting:
                Self.convertExts.contains(ext))
            draft.converting -= 1
            if Self.imageExts.contains(ext), let data = read.data {
                attachImage(data, name: name, at: draft.caret)
            } else if let kept = read.kept, Self.convertExts.contains(ext) {
                convertDoc(kept, name)
            } else if let text = read.text {
                if read.kept == nil {
                    flashNote(shown: Words.say("Could not keep %@", name))
                }
                attachDoc(name, text, at: draft.caret, from: read.kept)
            } else {
                flashNote(shown: Words.say("Cannot read %@", name))
            }
            if scoped { url.stopAccessingSecurityScopedResource() }
        }
    }

    nonisolated private static func dropped(_ url: URL, converting: Bool)
        async -> (data: Data?, text: String?, kept: URL?) {
        await Task.detached {
            let name = url.lastPathComponent
            var out: (data: Data?, text: String?, kept: URL?) =
                (nil, nil, nil)
            let ext = url.pathExtension.lowercased()
            if ChatModel.imageExts.contains(ext) {
                out.data = try? Data(contentsOf: url)
            } else if converting {
                out.kept = ChatModel.keep(url, name)
            } else if let text = try? String(contentsOf: url,
                                             encoding: .utf8) {
                out = (nil, text, ChatModel.keep(url, name))
            }
            return out
        }.value
    }

    private func refusedText(_ kinds: [String]) -> String {
        let what = Set(kinds).sorted()
            .map { k in "." + k }.joined(separator: " ")
        var out = Words.say("Cannot read %@", what)
        if kinds.contains(where: { k in Self.imageExts.contains(k) }) {
            out = canAttachImages
                ? Words.say("Already at %lld images", Self.maxImages)
                : Words.say("%@ cannot see images", Models.display(modelName))
        } else if kinds.contains(where: { k in Self.clipKind(
            URL(fileURLWithPath: "x." + k)) != nil }) {
            out = canAttachAudio
                ? Words.say("Already at %lld clips", Self.maxClips)
                : Words.say("%@ cannot hear or watch",
                            Models.display(modelName))
        }
        return out
    }

    typealias Built = (prompt: String, spans: [String: Range<String.Index>])

    private func promptFor(_ raw: String) -> String {
        built(raw).prompt
    }

    private func built(_ raw: String) -> Built {
        AttachmentRefs.substituted(raw) { name in
            var out = "@\(name)"
            if let doc = self.draft.docs.first(
                where: { d in d.name == name }) {
                let md = doc.name.hasSuffix(".md")
                    || doc.name.hasSuffix(".markdown")
                out = "\n\n\(doc.name):\n```\(md ? "markdown" : "")\n"
                    + "\(doc.content)\n```\n\n"
            } else if self.draft.images.contains(
                            where: { img in img.name == name })
                || self.draft.clips.contains(
                            where: { c in c.name == name }) {
                out = ""
            }
            return out
        }
    }

    @ObservationIgnored private var mic: Microphone?
    @ObservationIgnored private var gate: SpeechGate?
    @ObservationIgnored private var ear: VoiceEar?
    @ObservationIgnored let heard = HeardSpeech()
    @ObservationIgnored private var formatInUse: ListenFormat = (1, 0)
    private var rateInUse: Double { formatInUse.rate }
    @ObservationIgnored private var endOfTurn: Task<Void, Never>?
    @ObservationIgnored private var micPhrases: Task<Void, Never>?
    @ObservationIgnored private let micOpening = MicOpening()
    @ObservationIgnored var micAllowed: @MainActor () async -> Bool = {
        var allowed = false
        if !VoiceSession.testHost { allowed = await Microphone.permission() }
        return allowed
    }

    var microphoneOpen: Bool { mic != nil }

    func voice() {
        if conversing {
            step(.sendTapped)
        } else if dictating {
            endListening()
        } else {
            beginListening()
        }
    }

    func step(_ event: VoiceTalk.Event) {
        let next = VoiceTalk.next(talk, event)
        if next.state != talk { talk = next.state }
        for effect in next.effects { run(effect) }
    }

    private func run(_ effect: VoiceTalk.Effect) {
        switch effect {
        case .open: beginConversation(formatInUse)
        case .withdraw: micOpening.withdraw()
        case .close: closeConversation()
        case .finishWords: finishWords()
        case .deafen: deafen()
        case .send: sendConversationTurn()
        case .watch:
            ear?.voiceStarted()
            Diag.shared.report(.voice, "[mic] the voice starts, the watch "
                + (ear?.watching == true ? "is on" : "is off"))
        case .unwatch:
            ear?.voiceStopped()
            Diag.shared.report(.voice, "[mic] the voice is silent, the "
                + "watch is off")
        case .decline: ear?.declined()
        case .interrupt: interruptAnswer()
        case .hush:
            Diag.shared.report("[mic] the voice never ended, back to the "
                + "user")
            speech.stopSpeaking()
        case .hear:
            ear?.reads(false)
            resetHeard()
        case .phrases: cyclePhrases()
        case .apologize: speech.announce(Words.say(ChatModel.notCaught))
        case .typedNext: lastTurnSpoken = false
        case .note(let note): flashNote(ChatModel.text(note))
        }
    }

    private static func text(_ note: VoiceTalk.Note) -> String {
        let out: String
        switch note {
        case .micOff: out = "Microphone off"
        case .nothingSaid: out = "Nothing was said"
        case .oneMoment: out = "One moment"
        }
        return out
    }

    private func cyclePhrases() {
        micPhrases?.cancel()
        micPhrases = phraseCycler()
    }

    private func beginListening() {
        speech.stopSpeaking()
        if ready, !busy, !micOpening.pending,
           let format = listenFormat {
            if !canAttachAudio { warmTranscriber() }
            formatInUse = format
            resetHeard()
            micReading.seconds = 0
            if speech.enabled && speech.available {
                step(.wished)
            } else {
                beginDictation(format)
            }
        }
    }

    private func beginDictation(_ format: ListenFormat) {
        let rate = format.rate
        let gate = SpeechGate(rate: rate, maxSeconds: format.seconds)
        let mic = Microphone(rate: rate)
        mic.onLost = { [weak self] why in
            Task { @MainActor in self?.micLost(why) }
        }
        let heard = self.heard
        micOpening.begin(allowed: micAllowed, open: {
            AudioSession.beginRecording()
            var failure: String? = nil
            do {
                try mic.start { block in
                    heard.captured(block.count)
                    heard.observe(block)
                    heard.add(gate.push(block))
                }
            } catch {
                AudioSession.endRecording()
                failure = "\(error)"
            }
            return failure
        }, close: {
            mic.stop()
            AudioSession.endRecording()
        }, then: { outcome in
            self.micOpened(outcome, "listening", rate: rate) {
                self.mic = mic
                self.gate = gate
                self.dictating = true
                self.cyclePhrases()
                self.watchForEndOfTurn()
            }
        })
    }

    private func beginConversation(_ format: ListenFormat) {
        let ear = VoiceEar(rate: format.rate, maxSeconds: format.seconds,
                           settleSeconds: AudioSession.settleSeconds,
                           laterSeconds: AudioSession.resettleSeconds)
        let heard = self.heard
        micOpening.begin(allowed: micAllowed, open: {
            await self.speech.beginDuplex(rate: format.rate) { block in
                heard.captured(block.count)
                heard.observe(block)
                let got = ear.push(block)
                heard.add(got.said)
                if got.barged {
                    Task { @MainActor in
                        self.step(.barged(at: ChatModel.now,
                                          sending: self.sendTask != nil))
                    }
                }
            }
        }, close: {
            self.speech.endDuplex()
        }, then: { outcome in
            self.micOpened(outcome, "conversation", rate: format.rate) {
                self.ear = ear
                self.step(.opened(at: ChatModel.now, idle: self.noTurn))
                self.converse()
            }
            if outcome != .opened { self.step(.refused) }
        })
    }

    private static var now: Double { Date().timeIntervalSinceReferenceDate }

    private func micOpened(_ outcome: MicOpening.Outcome, _ what: String,
                           rate: Double, _ adopt: () -> Void) {
        switch outcome {
        case .denied:
            flashNote("Microphone access is off")
        case .failed(let failure):
            Diag.shared.report("[mic] \(what) FAILED: " + failure)
            flashNote(failure)
        case .withdrawn:
            Diag.shared.report(.voice, "[mic] the open was withdrawn")
        case .opened:
            adopt()
            Diag.shared.report(.voice, "[mic] \(what) at "
                + "\(Int(rate)) Hz " + AudioSession.describe())
        }
    }

    private func converse() {
        endOfTurn?.cancel()
        endOfTurn = Task { @MainActor in
            var ticks = 0
            while conversing && !Task.isCancelled {
                try? await Task.sleep(for: .milliseconds(60))
                ticks += 1
                if ticks % 16 == 0, DiagGate.voice.on, let ear {
                    Diag.shared.report(.voice, "[mic] .. "
                        + (listening ? "listening " : "reading ")
                        + ear.state)
                    for clip in ear.takeDropped() {
                        Microphone.keep([clip], rate: rateInUse,
                                        to: ChatModel.cachedFile(
                                            "dropped-" + ChatModel.heardName()
                                                .dropFirst(6)))
                    }
                }
                if conversing {
                    if listening { sampleTheUser() }
                    step(.tick(look()))
                }
            }
        }
    }

    private func sampleTheUser() {
        micReading = MicReading(seconds: heard.seconds,
                                speech: ear?.hearing ?? false,
                                level: Double(ear?.level ?? 0))
        transcribeFresh()
    }

    private func silenceReading() {
        micReading = MicReading(seconds: micReading.seconds)
    }

    private func look() -> VoiceTalk.Look {
        VoiceTalk.Look(
            at: ChatModel.now,
            heardAt: heard.hasSpeech
                ? heard.lastAt.timeIntervalSinceReferenceDate : nil,
            hearing: micReading.speech,
            free: canAttachAudio ? canRunTurn : (!turnLive || stopPressed),
            sounding: speech.sounding, engaged: speech.engaged,
            idle: noTurn)
    }

    private var noTurn: Bool { !turnLive && pendingSend == nil }

    private func deafen() {
        heard.add(ear?.finish() ?? [])
        ear?.reads(true)
        silenceReading()
    }

    private func finishWords() {
        heard.add(ear?.finish() ?? [])
        if heard.hasSpeech { session.hurryMeta() }
        step(.finished(spoke: heard.hasSpeech, free: spokenTurnMayRun))
    }

    private func sendConversationTurn() {
        if DiagGate.voice.on {
            let kept = ChatModel.cachedFile(ChatModel.heardName())
            Microphone.keep(heard.peek(from: 0).map { u in u.samples },
                            rate: rateInUse, to: kept)
        }
        Diag.shared.report(.voice, String(
            format: "[mic] turn: %d utterance(s), %.1fs of speech",
            heard.utteranceCount, heard.seconds))
        sendWords()
    }

    private func sendWords() {
        flashHUD(shown: Whimsical.current(.heard, hold: 0),
                 prominent: true, seconds: 2)
        if canAttachAudio {
            step(.understood)
            sendSpoken(heard.take())
        } else {
            sendHeard()
        }
    }

    private func interruptAnswer() {
        Diag.shared.report(.voice, "[mic] barge-in, the voice stops")
        let unanswered = turnLive ? ChatModel.unanswered(messages) : ""
        speech.stopSpeaking()
        if turnLive { stop() }
        if !unanswered.isEmpty {
            draft.write(draft.input.isEmpty
                        ? unanswered : draft.input + " " + unanswered)
        }
    }

    nonisolated static func unanswered(_ messages: [Message]) -> String {
        let pair = messages.suffix(2)
        let asked = pair.first.map { m in
            m.fromUser && !m.placeholder ? m.text : ""
        } ?? ""
        let silent = pair.count == 2 && pair.last.map { m in
            !m.fromUser && m.text.isEmpty
        } == true
        return silent ? asked : ""
    }

    func endConversation() {
        if talk == .closed { micOpening.withdraw() }
        step(.ended)
    }

    private func closeConversation() {
        endOfTurn?.cancel()
        endOfTurn = nil
        micPhrases?.cancel()
        micPhrases = nil
        silenceReading()
        ear = nil
        speech.endDuplex()
        Diag.shared.report(.voice, "[mic] conversation ended")
    }

    private func watchForEndOfTurn() {
        endOfTurn?.cancel()
        var ticks = 0
        endOfTurn = Task { @MainActor in
            while dictating && !Task.isCancelled {
                try? await Task.sleep(for: .milliseconds(60))
                micReading = MicReading(seconds: heard.seconds,
                                        speech: gate?.hearing ?? false,
                                        level: Double(gate?.level ?? 0))
                if dictating { transcribeFresh() }
                ticks += 1
                if ticks % 16 == 0, let gate, DiagGate.voice.on {
                    Diag.shared.report(.voice, String(
                        format: "[mic] .. %4.1fs open, hearing %@, bar %.5f, "
                            + "loudestFrame %.5f (%.1fx bar), peak %.5f, "
                            + "kept %.1fs, %d utt",
                        Double(heard.samples) / max(rateInUse, 1),
                        gate.hearing ? "YES" : "no ", gate.speechThreshold,
                        gate.loudestFrameEnergy,
                        gate.speechThreshold > 0
                            ? gate.loudestFrameEnergy / gate.speechThreshold
                            : 0,
                        heard.peak, heard.seconds,
                        heard.utteranceCount))
                }
                let quiet = Date().timeIntervalSince(heard.lastAt)
                if dictating && heard.hasSpeech && !(gate?.hearing ?? false)
                    && quiet >= VoiceTalk.endOfTurnSilence
                    && spokenTurnMayRun {
                    endListening()
                }
            }
        }
    }

    private var spokenTurnMayRun: Bool {
        !canAttachAudio || (canRunTurn && sendTask == nil)
    }

    private func endListening() {
        if spokenTurnMayRun {
            stopListening(send: true)
        } else {
            flashNote("One moment")
        }
    }

    private func micLost(_ why: String) {
        Diag.shared.report("[mic] lost: " + why)
        endDictation()
    }

    private func endDictation() {
        if dictating { stopListening(send: false) }
    }

    func toggleMic() {
        if talk != .closed {
            step(.tapped)
        } else if dictating {
            stopListening(send: false)
            lastTurnSpoken = false
        } else if micOpening.pending {
            endConversation()
            flashNote("Microphone off")
        } else if voiceReady || speech.engaged {
            speech.stopSpeaking()
            lastTurnSpoken = false
        } else {
            beginListening()
        }
    }

    private func stopListening(send: Bool) {
        endOfTurn?.cancel()
        endOfTurn = nil
        micPhrases?.cancel()
        micPhrases = nil
        mic?.stop()
        AudioSession.endRecording()
        heard.add(gate?.finish() ?? [])
        let bar = gate?.speechThreshold ?? 0
        mic = nil
        gate = nil
        dictating = false
        silenceReading()
        let said = heard.peek(from: 0)
        if DiagGate.voice.on, !said.isEmpty {
            Microphone.keep(said.map { u in u.samples }, rate: rateInUse,
                            to: ChatModel.cachedFile(ChatModel.heardName()))
        }
        let secs = Double(heard.samples) / max(rateInUse, 1)
        Diag.shared.report(.voice, String(
            format: "[mic] stopped: %.1fs captured, %d utterance(s), "
                + "%.1fs of speech, bar %.5f, peak %.6f, rms %.6f, send=%@, "
                + "%@", secs, said.count,
            said.reduce(0.0) { sum, u in sum + u.seconds }, bar,
            heard.peak, heard.rms, send ? "yes" : "no",
            AudioSession.describe()))
        if !send {
            flashNote("Microphone off")
        } else if said.isEmpty {
            flashNote(secs < 0.5 ? "No audio from the microphone"
                                 : "Nothing was said")
        } else {
            sendWords()
        }
    }

    typealias ListenFormat = (rate: Double, seconds: Double)

    private var listenFormat: ListenFormat? {
        var out: ListenFormat? = nil
        if canAttachAudio, let rate = session.audioSampleRate,
           let seconds = session.maxAudioSeconds {
            out = (rate, seconds)
        } else if whistleHears {
            out = (Double(Transcriber.sampleRate), Transcriber.windowSeconds)
        }
        return out
    }

    @ObservationIgnored private var transcriber: Task<Transcriber?, Never>?
    @ObservationIgnored private let hearing = Warmed<Transcriber>()
    @ObservationIgnored private var transcribing: Task<Void, Never>?
    @ObservationIgnored private var transcribedTo = 0
    @ObservationIgnored private var heardTexts: [String] = []
    @ObservationIgnored private var doubted = 0
    @ObservationIgnored private var noisy = 0

    static let notCaught = "Sorry, I did not catch that."
    static let mutedNote = "Sound is muted, so the reply is not read aloud"

    private func warmTranscriber() {
        if let path = HearingPack.path {
            transcriber = hearing.take { Transcriber(pack: path) }
        }
    }

    private func resetHeard() {
        heard.clear()
        transcribedTo = 0
        heardTexts = []
        doubted = 0
        noisy = 0
    }

    private func transcribeFresh() {
        let fresh = heard.peek(from: transcribedTo)
        if !canAttachAudio, transcribing == nil, !fresh.isEmpty {
            transcribedTo += fresh.count
            warmTranscriber()
            let pending = transcriber
            let language = ChatModel.heardLanguage
            transcribing = Task { @MainActor in
                let began = Date()
                let got = await ChatModel.transcribed(
                    fresh, by: await pending?.value, language: language)
                heardTexts += got.texts
                doubted += got.doubted
                noisy += got.noise
                Diag.shared.report(.voice, String(
                    format: "[hearing] %d utterance(s) -> %d chars, %d "
                        + "doubted, in %.2fs: ", fresh.count,
                    got.texts.reduce(0) { sum, t in sum + t.count },
                    got.doubted, Date().timeIntervalSince(began))
                    + got.notes.joined(separator: " | "))
                draft.write(([draft.input] + got.texts)
                    .filter { text in !text.isEmpty }
                    .joined(separator: " "))
                transcribing = nil
            }
        }
    }

    private func sendHeard() {
        if sendTask == nil {
            sendTask = Task { @MainActor in
                await self.transcribing?.value
                self.transcribeFresh()
                await self.transcribing?.value
                let understood = !self.heardTexts.isEmpty
                let doubtful = self.doubted > 0
                let noise = self.noisy > 0
                self.heard.clear()
                self.transcribedTo = 0
                self.heardTexts = []
                self.doubted = 0
                self.noisy = 0
                self.sendTask = nil
                if !understood && noise && !doubtful {
                    Diag.shared.report(.voice, "[mic] noise dropped, "
                        + "still listening")
                } else if !understood {
                    self.missed(doubtful)
                } else if !Task.isCancelled {
                    self.step(.understood)
                    self.send(heard: true)
                }
            }
        }
    }

    private func missed(_ doubtful: Bool) {
        flashNote(doubtful ? "I did not catch that"
                           : "Nothing was understood")
        step(.missed)
    }

    typealias Heard = (texts: [String], doubted: Int, noise: Int,
                       notes: [String])

    nonisolated private static func transcribed(
        _ said: [SpeechGate.Utterance], by transcriber: Transcriber?,
        language: String?) async -> Heard {
        await Task.detached {
            var out: Heard = ([], 0, 0, [])
            for utterance in said {
                if let got = transcriber?.transcribe(utterance.samples,
                                                     language: language) {
                    let text = got.text.trimmingCharacters(
                        in: .whitespacesAndNewlines)
                    let scores = got.pieces.map { piece in piece.score }
                    let score = scores.isEmpty ? nil
                        : scores.reduce(0, +) / Float(scores.count)
                    let why = VoiceEar.doubt(text, score: score,
                                             seconds: utterance.seconds)
                    if why == "score" {
                        out.doubted += 1
                    } else if why != nil {
                        out.noise += 1
                    } else if !text.isEmpty {
                        out.texts.append(text)
                    }
                    out.notes.append(String(
                        format: "%@ %.1fs %.2f ", why ?? "kept",
                        utterance.seconds, score ?? 0)
                        + text.debugDescription)
                }
            }
            return out
        }.value
    }

    var readingDocument: Bool {
        prefilling && activePrefillStage == .documents
            && (prefillProgress != nil || stopAsked)
    }

    private(set) var stopAsked = false

    func stop() {
        speech.stopSpeaking()
        if readingDocument {
            session.requestStop()
            stopAsked = true
            prefillProgress = nil
        } else {
            stopPressed = true
            sendTask?.cancel()
            session.stop()
        }
    }

    func factoryReset() {
        let d = UserDefaults.standard
        if let id = Bundle.main.bundleIdentifier {
            d.removePersistentDomain(forName: id)
        }
        ConversationStore.shared.eraseAll()
        let fm = FileManager.default
        try? fm.removeItem(at: Session.attachments)
        try? fm.removeItem(at: SoftFile.dir)
        try? fm.removeItem(at: Bundle.modelStore())
        VoicePack.erase()
        EncoderPack.erase()
        Session.eraseParked()
        Memories.erase()
        Diag.eraseCaches()
        quitApp()
    }

    private var canRunTurn: Bool {
        session.hasSession && ready && !engineBusy && !readOnly
    }

    @ObservationIgnored var transcriptSerial = 0
    @ObservationIgnored var genSerial = 0
    @ObservationIgnored var transcriptDirty = false

    func send(heard: Bool = false) {
        if talk.listening { self.heard.add(ear?.finish() ?? []) }
        step(.typed(words: canAttachAudio && spokenTurnMayRun
                        && self.heard.hasSpeech))
        if dictating, canAttachAudio, spokenTurnMayRun {
            stopListening(send: true)
        }
        let asks = draft.asks
        if asks, !turnLive { session.hurryMeta() }
        let winding = turnLive ? stopPressed : session.metaTaskRunning
        if winding {
            if asks, pendingSend == nil {
                pendingSend = Task { @MainActor in
                    await self.sendTask?.value
                    await self.genTask?.value
                    self.session.hurryMeta()
                    await self.session.awaitMeta()
                    self.pendingSend = nil
                    self.send(heard: heard)
                }
            }
        } else if draft.hasMedia, canRunTurn {
            sendSoft(heard: heard)
        } else {
            sendText(heard: heard)
        }
    }

    private func sendSoft(heard: Bool) {
        let raw = draft.input
        let typed = promptFor(raw)
            .trimmingCharacters(in: .whitespacesAndNewlines)
        var scrubbed = raw
        for item in draft.images {
            scrubbed = AttachmentRefs.scrub(item.name, from: scrubbed)
        }
        for item in draft.clips {
            scrubbed = AttachmentRefs.scrub(item.name, from: scrubbed)
        }
        let display = AttachmentRefs.stripped(scrubbed)
            .trimmingCharacters(in: .whitespacesAndNewlines)
        if canRunTurn, sendTask == nil {
            let images = draft.images
            let clips = draft.clips
            let docs = keptDocs()
            lastTurnImages = images
            draft.clear()
            let cue: SpokenCue.Kind
            if clips.contains(where: { clip in clip.isVideo }) {
                cue = .watching
            } else if !images.isEmpty {
                cue = .looking
            } else {
                cue = .reading
            }
            let serial = transcriptSerial
            sendTask = Task { [weak self] in
                if let self {
                    let previewed = await self.shown(images)
                    if self.canRunTurn, serial == self.transcriptSerial,
                       !Task.isCancelled,
                       let (asked, events) = self.session.sendSoft(
                           typed: typed, display: display, images: previewed,
                           clips: clips, docs: docs,
                           budget: self.imageBudget.tokens, labelled: true,
                           placeholder: false, preface: self.aboutPreface,
                           thinkTokenCap: self.thinkTokenCap,
                           thinkingActive: self.thinkingActive) {
                        self.beginTurn(asked, spoken: heard, cue: cue,
                                       stage: .vision, events: events)
                    }
                }
                self?.sendTask = nil
            }
        }
    }

    private func keptDocs() -> [DocRef] {
        session.keepDocuments(draft.docs)
        return Session.refs(draft.docs)
    }

    private func sendSpoken(_ said: [SpeechGate.Utterance]) {
        session.hurryMeta()
        if canRunTurn, sendTask == nil {
            let typed = promptFor(draft.input)
                .trimmingCharacters(in: .whitespacesAndNewlines)
            let images = draft.images
            let clips = draft.clips
            let docs = keptDocs()
            lastTurnImages = images
            draft.clear()
            let serial = transcriptSerial
            sendTask = Task { [weak self] in
                if let self {
                    let previewed = await self.shown(images)
                    if self.canRunTurn, serial == self.transcriptSerial,
                       !Task.isCancelled,
                       let (asked, events) = self.session.sendSpoken(
                           said: said,
                           typed: self.aboutPreface
                               + (typed.isEmpty ? Session.spokenPrompt : typed),
                           images: previewed, clips: clips, docs: docs,
                           budget: self.imageBudget.tokens,
                           thinkTokenCap: self.thinkTokenCap,
                           thinkingActive: false) {
                        self.beginTurn(asked, spoken: true,
                                       cue: images.isEmpty ? .thinking
                                                           : .looking,
                                       stage: .vision, events: events)
                    }
                }
                self?.sendTask = nil
            }
        }
    }

    private func beginTurn(_ asked: Message, spoken: Bool,
                           cue: SpokenCue.Kind, stage: Whimsical.Stage,
                           events: AsyncStream<TurnEvent>) {
        stopPressed = false
        quickAsked = false
        followupHint = ""
        spokenTurn = spoken
        lastTurnSpoken = spoken
        prefilling = true
        stopAsked = false
        activePrefillStage = stage
        var told = asked
        if let id = pendingAsk,
           let at = messages.firstIndex(where: { m in m.id == id }) {
            told.web = messages[at].web
            messages[at] = told
        } else {
            told.web = webAccess
            messages.append(told)
        }
        pendingAsk = nil
        messages.append(Message(fromUser: false, text: ""))
        let idx = messages.count - 1
        resetLiveBuffers()
        speech.beginTurn(cue: cue)
        let phrases = phraseCycler()
        genSerial += 1
        let serial = genSerial
        let shown = transcriptSerial
        genTask = Task { @MainActor in
            for await event in events {
                if self.transcriptSerial == shown {
                    self.apply(event, at: idx)
                }
            }
            phrases.cancel()
            self.releaseWhenSettled()
            if self.genSerial == serial { self.genTask = nil }
            self.prefilling = false
            self.reasoningLive = false
            self.prefillProgress = nil
            self.consulting = false
            self.watching = false
            self.lookingAt = nil
            if self.session.metaTaskRunning { _ = self.phraseCycler() }
        }
    }

    private func releaseWhenSettled() {
        Task { @MainActor in
            await session.awaitMeta()
            holdAwake()
        }
    }

    private func apply(_ event: TurnEvent, at idx: Int) {
        switch event {
        case .reasoning(let piece):
            benchPiece()
            if prefilling { prefilling = false }
            if consulting { consulting = false }
            reasoningLive = true
            speech.reasoningArrived(piece)
            if messages.indices.contains(idx) {
                liveReason += piece
                reasoningStream.append(piece)
                flushLive(idx)
            }
        case .answer(let piece):
            benchPiece()
            if prefilling { prefilling = false }
            if consulting { consulting = false }
            reasoningLive = false
            speech.answerArrived(piece)
            if messages.indices.contains(idx) {
                liveAnswer += piece
                answerStream.append(piece)
                moveRethought(idx)
                flushLive(idx)
            }
        case .rethought(let text):
            rethought.append(text)
            moveRethought(idx)
        case .toolStarting:
            consulting = true
            prefilling = true
            reasoningLive = false
        case .toolRound(let round):
            applyToolRound(round, at: idx)
        case .toolProgress:
            prefilling = true
        case .looking(let peek):
            lookingAt = peek
            watching = true
        case .doneLooking:
            watching = false
        case .soft(let url):
            if messages.indices.contains(idx - 1), messages[idx - 1].fromUser {
                messages[idx - 1].soft = url
                transcriptDirty = true
            }
        case .stats(let metrics):
            if !prefilling { refreshDocs() }
            applyStats(metrics)
        case .finished(let outcome, let metrics):
            speech.endTurn()
            moveRethought(idx)
            flushLive(idx, force: true)
            finishDocs(idx)
            finishTurn(outcome, metrics, idx)
        case .cancelled:
            speech.stopSpeaking()
            if messages.count >= 2 { messages.removeLast(2) }
        case .failed(let message):
            speech.stopSpeaking()
            if messages.indices.contains(idx) {
                messages[idx].text = message
                transcriptDirty = true
            }
        }
    }

    nonisolated static func without(_ text: String,
                                    in answer: String) -> String? {
        var out: String? = nil
        if !text.isEmpty,
           let at = answer.range(of: text, options: .backwards) {
            var rest = answer[at.upperBound...]
            while let first = rest.first, first.isWhitespace {
                rest = rest.dropFirst()
            }
            out = String(answer[..<at.lowerBound]) + rest
        }
        return out
    }

    private func moveRethought(_ idx: Int) {
        var waiting: [String] = []
        for text in rethought {
            if let kept = ChatModel.without(text, in: liveAnswer),
               messages.indices.contains(idx) {
                let piece = (liveReason.isEmpty ? "" : "\n\n") + text
                liveAnswer = kept
                liveReason += piece
                reasoningStream.append(piece)
                answerStream.reset()
                answerStream.append(kept)
                flushLive(idx, force: true)
            } else {
                waiting.append(text)
            }
        }
        rethought = waiting
    }

    private func adoptNoted() {
        let written = session.memories.takeNoted()
        if !written.isEmpty {
            remembered.removeAll { note in
                written.contains { draft in draft.id == note.id }
            }
            remembered += written
        }
    }

    private func finishTurn(_ outcome: ChatSession.TurnOutcome,
                            _ metrics: TurnMetrics, _ idx: Int) {
        settledTurns += 1
        transcriptDirty = true
        if benchTask != nil { benchMetrics = metrics }
        adoptNoted()
        let starved = metrics.endReason == ChatSession.memoryEnd
            || outcome == .memory
        if outcome == .stopped {
            if messages.count >= 2 { messages.removeLast(2) }
        } else {
            applyStats(metrics)
            if messages.indices.contains(idx),
               Session.loopStopped(metrics,
                                   textEmpty: messages[idx].text.isEmpty) {
                messages[idx].loopStopped = true
            }
            if metrics.readFraction < 1, messages.indices.contains(idx - 1) {
                messages[idx - 1].docs = ChatModel.readUpTo(
                    metrics.readFraction, messages[idx - 1].docs,
                    cut: metrics.readStop)
                if metrics.readStop == "memory" {
                    flashNote("Out of memory, so I answered from what I "
                              + "could read", seconds: 6)
                }
            }
            if starved, messages.indices.contains(idx) {
                messages[idx].cut = ChatSession.memoryEnd
            }
            commitCurrent()
            if benchTask == nil, !starved { runMetaTurns() }
        }
    }

    static func readUpTo(_ fraction: Double, _ docs: [DocRef],
                         cut: String) -> [DocRef] {
        let total = docs.reduce(0) { sum, doc in sum + doc.bytes }
        var left = Int(Double(total) * fraction)
        return docs.map { doc in
            let read = min(doc.bytes, left)
            left -= read
            return DocRef(url: doc.url, bytes: doc.bytes, short: doc.short,
                          total: doc.total, read: read, cut: cut)
        }
    }

    static func stoppableSpan(_ built: Built, _ docs: [Doc]) -> String? {
        var out: String? = nil
        if let first = docs.first, let last = docs.last,
           let head = built.spans[first.name],
           let tail = built.spans[last.name],
           head.lowerBound < tail.upperBound {
            out = String(built.prompt[head.lowerBound..<tail.upperBound])
        }
        return out
    }

    private func applyToolRound(_ event: ToolRoundEvent, at idx: Int) {
        if messages.indices.contains(idx) {
            if event.result == nil {
                speech.toolStarted(event.look?.spoken)
            } else {
                speech.toolFinished()
            }
            let at = messages[idx].toolRounds.firstIndex { row in
                row.id == event.round
            }
            if let at {
                if let outcome = event.outcome {
                    messages[idx].toolRounds[at].result = outcome.text
                    messages[idx].toolRounds[at].status = outcome.status
                    messages[idx].toolRounds[at].artifacts = outcome.artifacts
                }
            } else {
                messages[idx].toolRounds.append(ToolRound(event))
            }
        }
    }

    private func sendText(heard: Bool) {
        let raw = draft.input
        let made = built(raw)
        let prompt = made.prompt
        let display = AttachmentRefs.stripped(raw)
            .trimmingCharacters(in: .whitespacesAndNewlines)
        if !prompt.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty,
           canRunTurn, sendTask == nil {
            let stage: Whimsical.Stage = draft.docs.isEmpty
                ? .prefill : .documents
            let stoppable = ChatModel.stoppableSpan(made, draft.docs)
            let docs = keptDocs()
            lastTurnImages = []
            draft.clear()
            let serial = transcriptSerial
            let preface = aboutPreface
            showAsk(display, prompt: prompt, docs: docs)
            sendTask = Task { [weak self] in
                await self?.sendRecalled(prompt: prompt, preface: preface,
                                         display: display, docs: docs,
                                         stoppable: stoppable, stage: stage,
                                         serial: serial, heard: heard)
                self?.sendTask = nil
            }
        }
    }

    private func sendRecalled(prompt: String, preface: String,
                              display: String, docs: [DocRef],
                              stoppable: String?, stage: Whimsical.Stage,
                              serial: Int, heard: Bool) async {
        recalling = true
        let recall = await session.recall(
            display, also: [], within: currentConversationId,
            thinking: thinkingActive && !heard)
        recalling = false
        if canRunTurn, serial == transcriptSerial, !Task.isCancelled {
            let text = TypedTurn.text(prompt, preface: preface,
                                      block: recall?.block ?? "")
            submitText(prompt: text, display: display, docs: docs,
                       stoppable: stoppable, stage: stage, heard: heard)
        } else if serial == transcriptSerial {
            dropPendingAsk()
        }
    }

    private var aboutPreface: String {
        let first = messages.isEmpty
        let about = first && !Models.isSimple(modelName)
            ? AboutYou.shared.line : ""
        let told = messages.last { m in m.fromUser }?.web ?? webAccess
        return TypedTurn.preface(
            first: first, model: modelName, about: about,
            turned: told == webAccess ? "" : session.webTurned)
    }

    private func submitText(prompt: String, display: String,
                            docs: [DocRef], stoppable: String?,
                            stage: Whimsical.Stage, heard: Bool) {
        let thinks = thinkingActive && !heard
        if let (asked, events) = session.sendText(
            prompt: prompt, display: display, docs: docs,
            stoppable: stoppable,
            thinkTokenCap: thinkTokenCap, thinkingActive: thinks) {
            beginTurn(asked, spoken: heard, cue: .thinking, stage: stage,
                     events: events)
        }
    }

    private func applyStats(_ t: TurnMetrics) {
        if t.pp > 0 { lastPP = t.pp }
        if t.tg > 0 { lastTG = t.tg }
        if prefilling, !stopAsked, activePrefillStage == .documents,
           t.prefillTotal > 0, t.prefillDone < t.prefillTotal {
            let left = Double(t.prefillTotal - t.prefillDone)
            prefillProgress = PrefillProgress(
                done: t.prefillDone, total: t.prefillTotal,
                secondsLeft: t.pp > 0 ? left / t.pp : 0)
        } else {
            prefillProgress = nil
        }
        if t.ctx > 0 {
            statsLabel = ChatModel.statsText(
                ctx: t.ctx, think: t.thinkTokens, content: t.contentTokens,
                split: thinkingActive, pp: lastPP, tg: lastTG,
                ram: Self.footprintGiB(),
                thermal: ChatModel.thermalGlyph(GPUGate.shared.thermal),
                drafter: session.headDrafts ? ChatModel.drafterGlyph : "")
        }
    }

    nonisolated static func thermalGlyph(
        _ state: ProcessInfo.ThermalState) -> String {
        let out: String
        switch state {
        case .nominal: out = ""
        case .fair: out = "♨️"
        case .serious: out = "🥵"
        case .critical: out = "🔥"
        @unknown default: out = ""
        }
        return out
    }

    nonisolated static let drafterGlyph = "🪄"

    nonisolated static func statsText(ctx: Int, think: Int, content: Int,
                                      split: Bool, pp: Double, tg: Double,
                                      ram: Double?, thermal: String = "",
                                      drafter: String = "") -> String {
        let tokens = split ? "🤔 \(think) 💬 \(content)"
                           : "💬 \(think + content)"
        let memory = ram.map { gb in String(format: "🐏 %.1fGB ", gb) } ?? ""
        return "⇄ \(ctx.formatted(.number))  \(tokens) " + memory
            + "t/s: \(Session.rate(pp))/\(Session.rate(tg))"
            + (drafter.isEmpty ? "" : " " + drafter)
            + (thermal.isEmpty ? "" : "  " + thermal)
    }

    struct SavedStats: Equatable {
        let ctx: Int
        let think: Int
        let content: Int
        let pp: Double
        let tg: Double
        let turns: Int
    }

    nonisolated private static let splitPattern = try! NSRegularExpression(
        pattern: "think (\\d+), content (\\d+)")

    nonisolated static func savedStats(_ events: [TraceEvent]) -> SavedStats? {
        var prefilled = (tokens: 0, seconds: 0.0)
        var decoded = (tokens: 0, seconds: 0.0)
        var think = 0
        var content = 0
        var turns = 0
        var ctx = 0
        for e in events {
            let seconds = e.t1.timeIntervalSince(e.t0)
            if e.ctx > ctx { ctx = e.ctx }
            switch e.kind {
            case .user:
                turns += 1
            case .prefill:
                prefilled.tokens += e.tokens
                prefilled.seconds += seconds
            case .decode:
                decoded.tokens += e.tokens
                decoded.seconds += seconds
                let split = ChatModel.split(e.summary)
                think += split?.think ?? 0
                content += split?.content ?? e.tokens
            default:
                break
            }
        }
        var out: SavedStats? = nil
        if prefilled.tokens + decoded.tokens > 0 {
            out = SavedStats(
                ctx: ctx, think: think, content: content,
                pp: prefilled.seconds > 0
                    ? Double(prefilled.tokens) / prefilled.seconds : 0,
                tg: decoded.seconds > 0
                    ? Double(decoded.tokens) / decoded.seconds : 0,
                turns: turns)
        }
        return out
    }

    nonisolated private static func split(_ summary: String)
        -> (think: Int, content: Int)? {
        var out: (think: Int, content: Int)? = nil
        let ns = summary as NSString
        let all = NSRange(location: 0, length: ns.length)
        if let m = splitPattern.firstMatch(in: summary, range: all),
           let think = Int(ns.substring(with: m.range(at: 1))),
           let content = Int(ns.substring(with: m.range(at: 2))) {
            out = (think, content)
        }
        return out
    }

    nonisolated static func savedLabel(_ events: [TraceEvent]) -> String {
        savedStats(events).map { s in
            statsText(ctx: s.ctx, think: s.think, content: s.content,
                      split: s.think > 0, pp: s.pp, tg: s.tg, ram: nil)
                + (s.turns > 1 ? "  " + Words.say("%lld turns", s.turns)
                               : "")
        } ?? ""
    }

    var savedLabel = ""

    private func refreshDocs() {
        if let idx = messages.indices.last, !messages[idx].fromUser {
            Instrument.timed("refreshDocs") {
                messages[idx].answerDoc = answerStream.snapshot()
                messages[idx].reasoningDoc = reasoningStream.snapshot()
            }
        }
    }

    @ObservationIgnored var titleCache: (key: TitleKey, title: String)?
    @ObservationIgnored var settledTurns = 0
    @ObservationIgnored private var liveAnswer = ""
    @ObservationIgnored private var liveReason = ""
    @ObservationIgnored private var rethought: [String] = []
    @ObservationIgnored private let answerStream = MarkdownStream()
    @ObservationIgnored private let reasoningStream = MarkdownStream()
    @ObservationIgnored private var lastFlushNs: UInt64 = 0
    private static let flushIntervalNs: UInt64 = 100_000_000

    private func resetLiveBuffers() {
        liveAnswer = ""
        liveReason = ""
        rethought = []
        answerStream.reset()
        reasoningStream.reset()
        lastFlushNs = 0
    }

    private func flushLive(_ idx: Int, force: Bool = false) {
        let now = DispatchTime.now().uptimeNanoseconds
        let due = force || now - lastFlushNs >= Self.flushIntervalNs
        if due, messages.indices.contains(idx) {
            lastFlushNs = now
            if messages[idx].text != liveAnswer {
                messages[idx].text = liveAnswer
            }
            if messages[idx].reasoning != liveReason {
                messages[idx].reasoning = liveReason
            }
        }
    }

    private func finishDocs(_ idx: Int) {
        if messages.indices.contains(idx), !messages[idx].fromUser {
            messages[idx].answerDoc = answerStream.finish()
            messages[idx].reasoningDoc = reasoningStream.finish()
        }
    }

    private var activePrefillStage: Whimsical.Stage = .prefill
    private var spokenTurn = false
    private var whimsicalStage: Whimsical.Stage {
        let out: Whimsical.Stage
        if listening {
            out = .listening
        } else if genTask == nil && session.metaTaskRunning {
            out = .remembering
        } else if consulting {
            out = .consulting
        } else if prefilling {
            out = spokenTurn ? .listening : activePrefillStage
        } else {
            out = spokenTurn ? .mulling : .reasoning
        }
        return out
    }

    private func phraseCycler() -> Task<Void, Never> {
        Task { @MainActor in
            while (busy || listening) && !Task.isCancelled {
                let p = Whimsical.pair(whimsicalStage)
                thinkLabel = p.first
                footStatus = p.second
                try? await Task.sleep(for: .seconds(listening ? 2 : 5))
            }
        }
    }

    private static func footprintGiB() -> Double {
        Double(Machine.footprint) / 1_073_741_824
    }

    static let benchText = Texts.text("bench-512")

    private static let launchSerial: Int = {
        let key = "sampleLaunches"
        let n = UserDefaults.standard.integer(forKey: key)
        UserDefaults.standard.set(n + 1, forKey: key)
        return n
    }()

    private var pictureTurn = ChatModel.launchSerial

    private var pictureSample: PictureSample? {
        var out: PictureSample? = nil
        if canAttachImages {
            let open = PictureSample.all.filter { sample in
                PictureSample.thumbs[sample.id] != nil
                    && fresh(.picture(sample))
            }
            if !open.isEmpty {
                out = open[pictureTurn % open.count]
            }
        }
        return out
    }

    var alwaysShowSamples: Bool =
        UserDefaults.standard.bool(forKey: "alwaysShowSamples") {
        didSet {
            UserDefaults.standard.set(alwaysShowSamples,
                                      forKey: "alwaysShowSamples")
        }
    }
    private static func samplesKey(_ name: String) -> String {
        "usedSamples.\(name)"
    }

    private static func usedSamples(for name: String) -> Set<String> {
        Set(UserDefaults.standard.stringArray(forKey: samplesKey(name)) ?? [])
    }

    private var usedSamples: Set<String> =
        ChatModel.usedSamples(for: ChatModel.startModel())

    private var calcSample: Sample {
        let out: Sample
        if optionDown {
            out = .euler
        } else if modelName != Models.fallback {
            out = .interest
        } else {
            out = .cookies
        }
        return out
    }

    private var freshSamples: [Sample] {
        var out: [Sample] = []
        if accessState != .offline { out.append(.research) }
        out.append(calcSample)
        if let picture = pictureSample { out.append(.picture(picture)) }
        if ChatModel.watches(gigabytes: installedGB), canAttachVideo,
           Sample.clip != nil {
            out.append(.video)
        }
        if Sample.report != nil { out.append(.document) }
        return out.filter { sample in fresh(sample) }
    }

    nonisolated static func watches(gigabytes gb: Int) -> Bool { gb >= 4 }

    var samples: [Sample] {
        ready && !busy && messages.isEmpty && draft.input.isEmpty
            && !draft.hasAttachments && !listening && draft.converting == 0
            ? freshSamples : []
    }

    private func fresh(_ sample: Sample) -> Bool {
        alwaysShowSamples || !usedSamples.contains(sample.mark)
    }

    private func markUsed(_ sample: Sample) {
        usedSamples.insert(sample.mark)
        UserDefaults.standard.set(Array(usedSamples),
                                  forKey: Self.samplesKey(modelName))
        draft.write("")
    }

    @discardableResult func run(_ sample: Sample) -> Task<Void, Never>? {
        var out: Task<Void, Never>? = nil
        switch sample {
        case .research, .euler, .interest, .cookies:
            markUsed(sample)
            draft.write(sample.prompt)
            send()
        case .picture(let picture):
            if let data = picture.data {
                markUsed(sample)
                attachImage(data, name: picture.file + ".jpg", at: 0)
                draft.input += sample.prompt
                send()
            }
        case .video:
            if let url = Sample.clip {
                markUsed(sample)
                attachClip(url, isVideo: true, at: 0)
                draft.input += sample.prompt
                send()
            }
        case .document:
            if let url = Sample.report {
                markUsed(sample)
                flashNote("Reading the report")
                out = Task { @MainActor in await readReport(url) }
            }
        }
        return out
    }

    private func readReport(_ url: URL) async {
        if let text = await ChatModel.markdown(of: url) {
            attachDoc("harvest-report.pdf", text, at: 0, from: url)
            draft.input += Sample.document.prompt
            send()
        } else {
            flashNote("Cannot read the report")
        }
    }

}

@MainActor final class MicOpening {

    enum Outcome: Equatable { case denied, failed(String), withdrawn, opened }

    private var task: Task<Void, Never>?

    var pending: Bool { task != nil }

    func begin(allowed: @escaping @MainActor () async -> Bool,
               open: @escaping @MainActor () async -> String?,
               close: @escaping @MainActor () -> Void,
               then: @escaping @MainActor (Outcome) -> Void) {
        if task == nil {
            task = Task { @MainActor in
                var out = Outcome.denied
                let granted = await allowed()
                if Task.isCancelled {
                    out = .withdrawn
                } else if granted {
                    out = await self.settled(open, close)
                }
                self.task = nil
                then(out)
            }
        }
    }

    private func settled(_ open: @MainActor () async -> String?,
                         _ close: @MainActor () -> Void) async -> Outcome {
        var out = Outcome.opened
        if let failure = await open() {
            out = .failed(failure)
        } else if Task.isCancelled {
            close()
            out = .withdrawn
        }
        return out
    }

    func withdraw() { task?.cancel() }
}

@MainActor final class Warmed<T: Sendable> {
    private var task: Task<T?, Never>?

    func take(_ make: @escaping @Sendable () -> T?) -> Task<T?, Never> {
        let out = task ?? Task.detached { make() }
        if task == nil {
            task = out
            forgetIfEmpty(out)
        }
        return out
    }

    private func forgetIfEmpty(_ job: Task<T?, Never>) {
        Task { @MainActor in
            if await job.value == nil, task == job { task = nil }
        }
    }
}

final class Paced: @unchecked Sendable {
    private let lock = NSLock()
    private let gap: UInt64
    private var last: UInt64 = 0

    init(milliseconds: UInt64) {
        gap = milliseconds * 1_000_000
    }

    func due(final: Bool) -> Bool {
        lock.lock()
        defer { lock.unlock() }
        let now = DispatchTime.now().uptimeNanoseconds
        let ready = final || now - last >= gap
        if ready { last = now }
        return ready
    }
}

final class HeardSpeech: @unchecked Sendable {
    private let lock = NSLock()
    private var said: [SpeechGate.Utterance] = []
    private var count = 0
    private var at = Date()

    var lastAt: Date {
        lock.lock()
        defer { lock.unlock() }
        return at
    }

    var hasSpeech: Bool {
        lock.lock()
        defer { lock.unlock() }
        return !said.isEmpty
    }

    var utteranceCount: Int {
        lock.lock()
        defer { lock.unlock() }
        return said.count
    }

    var seconds: Double {
        lock.lock()
        defer { lock.unlock() }
        return said.reduce(0.0) { sum, u in sum + u.seconds }
    }

    var samples: Int {
        lock.lock()
        defer { lock.unlock() }
        return count
    }

    func captured(_ n: Int) {
        lock.lock()
        count += n
        lock.unlock()
    }

    private var loudest: Float = 0
    private var square: Double = 0

    func observe(_ block: [Float]) {
        var top: Float = 0
        var sum: Double = 0
        for s in block {
            let a = abs(s)
            if a > top { top = a }
            sum += Double(s) * Double(s)
        }
        lock.lock()
        if top > loudest { loudest = top }
        square += sum
        lock.unlock()
    }

    var peak: Float {
        lock.lock()
        defer { lock.unlock() }
        return loudest
    }

    var rms: Double {
        lock.lock()
        defer { lock.unlock() }
        return count > 0 ? (square / Double(count)).squareRoot() : 0
    }

    func add(_ more: [SpeechGate.Utterance]) {
        if !more.isEmpty {
            lock.lock()
            said.append(contentsOf: more)
            at = Date()
            lock.unlock()
        }
    }

    func clear() {
        lock.lock()
        said = []
        count = 0
        loudest = 0
        square = 0
        at = Date()
        lock.unlock()
    }

    func take() -> [SpeechGate.Utterance] {
        lock.lock()
        defer { lock.unlock() }
        let out = said
        said = []
        return out
    }

    func peek(from index: Int) -> [SpeechGate.Utterance] {
        lock.lock()
        defer { lock.unlock() }
        return Array(said.dropFirst(index))
    }

}
