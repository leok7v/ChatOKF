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
            case .M: return 280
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
    var textZoom: Int = ChatModel.clampZoom(
        UserDefaults.standard.integer(forKey: "textZoom")) {
        didSet { UserDefaults.standard.set(textZoom, forKey: "textZoom") }
    }
    static let zoomLimit = 2

    static func clampZoom(_ notches: Int) -> Int {
        min(max(notches, -zoomLimit), zoomLimit)
    }

    var textScale: CGFloat { ChatModel.zoomScale(textZoom) }

    static func zoomScale(_ notch: Int) -> CGFloat {
        1 + CGFloat(notch) / 10
    }

    static func zoomNotch(nearest scale: CGFloat) -> Int {
        clampZoom(Int(((min(max(scale, 0.5), 2) - 1) * 10).rounded()))
    }

    func flashZoom(_ notch: Int) {
        flashHUD(shown: Words.say("Zoom %lld%%",
                                  Int(ChatModel.zoomScale(notch) * 100)))
    }

    var canZoomIn: Bool { textZoom < ChatModel.zoomLimit }
    var canZoomOut: Bool { textZoom > -ChatModel.zoomLimit }
    var atDefaultZoom: Bool { textZoom == 0 }

    func zoomIn() { if canZoomIn { textZoom += 1 } }
    func zoomOut() { if canZoomOut { textZoom -= 1 } }
    func resetZoom() { textZoom = 0 }

    var input = ""
    var caret = 0
    var attachedImages: [ImageAttachment] = []
    var attachedDocs: [Doc] = []
    private(set) var converting = 0
    var attachedClips: [ClipAttachment] = []
    var status = "loading model..."
    var ready: Bool { session.hasSession && !compiling }
    var busy: Bool { engineBusy || sendTask != nil }
    var replaying = false
    var locked: Bool { busy && !replaying }
    @ObservationIgnored var resumeAfterLoad: UUID?
    var resumeAsk: String?

    private var engineBusy: Bool {
        genTask != nil || session.metaTaskRunning
    }

    var lookingAt: VideoPeek?
    var watching = false
    var inTurn: Bool { busy || listening || speech.engaged }

    var voiceReady: Bool {
        lastTurnSpoken && canHear && !busy && !listening
            && !speech.engaged && input.isEmpty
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
    var listening = false
    var heardSeconds = 0.0
    var hearingSpeech = false
    var speechLevel = 0.0
    var prefilling = false
    var consulting = false
    var thinkLabel = Words.say("Thinking")
    var footStatus = Words.say("Thinking")
    var eulaAccepted = UserDefaults.standard.bool(forKey: ChatModel.eulaKey)
    var accepted = UserDefaults.standard.bool(forKey: "disclaimerAccepted")
    private static func startModel() -> String {
        let asked = Flags.value("model") ?? ""
        let saved = asked.isEmpty
            ? UserDefaults.standard.string(forKey: "modelName") ?? Models.start
            : asked
        let known = asked.isEmpty ? Models.all : Models.every
        return known.contains(saved) ? saved : Models.start
    }
    var modelName: String = ChatModel.startModel()
    var downloadName: String? = nil
    var downloading = false {
        didSet { holdAwake() }
    }
    var downloadDone: Int64 = 0
    var downloadTotal: Int64 = 0
    @ObservationIgnored private var downloadBase: Int64 = -1
    var downloadFailure: String? = nil
    @ObservationIgnored private var downloadFallback: String? = nil
    @ObservationIgnored private var fetchTask: Task<Void, Never>?
    @ObservationIgnored private var downloadBegan = Date()
    @ObservationIgnored private var parkedAt: Date?
    @ObservationIgnored private var parkedSeconds = 0.0

    func sceneActive(_ active: Bool) {
        if !active && isOS { endConversation() }
        if active { downloads.restartClock() }
        if downloading, !active, parkedAt == nil {
            parkedAt = Date()
        } else if downloading, active, let since = parkedAt {
            parkedSeconds += Date().timeIntervalSince(since)
            parkedAt = nil
            phaseStart = Date()
            downloadBase = downloadDone
        }
    }

    var downloadFailed: Bool {
        get { downloadFailure != nil }
        set {
            if !newValue {
                downloadFailure = nil
                restorePrior()
            }
        }
    }

    enum Sidecar: CaseIterable {
        case encoder, voice, hearing

        var label: String { Words.say(english) }

        var english: String {
            let out: String
            switch self {
            case .encoder: out = "memory encoder"
            case .voice: out = "text to speech"
            case .hearing: out = "speech to text"
            }
            return out
        }

        var bytes: Int64 {
            let out: Int64
            switch self {
            case .encoder: out = EncoderPack.bytes
            case .voice: out = VoicePack.chosen.bytes
            case .hearing: out = HearingPack.bytes
            }
            return out
        }

        var onDisk: Bool {
            let out: Bool
            switch self {
            case .encoder: out = EncoderPack.onDisk
            case .voice: out = VoicePack.onDisk
            case .hearing: out = HearingPack.onDisk
            }
            return out
        }

        var page: URL {
            let out: URL
            switch self {
            case .encoder: out = EncoderPack.page
            case .voice: out = VoicePack.page
            case .hearing: out = HearingPack.page
            }
            return out
        }

        var sizeText: String {
            ByteCountFormatter.string(fromByteCount: bytes, countStyle: .file)
        }

        func fetch(_ onProgress: @escaping @Sendable (HubFetch.Status) -> Void)
            async -> String? {
            let out: String?
            switch self {
            case .encoder:
                out = await EncoderPack.fetch(background: isOS,
                                              onProgress: onProgress)
            case .voice:
                out = await VoicePack.fetch(onProgress: onProgress)
            case .hearing:
                out = await HearingPack.fetch(onProgress: onProgress)
            }
            return out
        }
    }

    var sidecarsMissing: [Sidecar] {
        Sidecar.allCases.filter { pack in !pack.onDisk }
    }

    private(set) var packFetch: Sidecar?
    private(set) var packFraction = 0.0
    @ObservationIgnored private var plannedBytes: Int64 = 0
    @ObservationIgnored private var sidecarTask: Task<Void, Never>?

    var packNote: String? {
        packFetch.map { pack in
            Words.say("Downloading %@, %lld%%", pack.label,
                      Int(packFraction * 100))
        }
    }

    static func barProgress(done: Int64, total: Int64, planned: Int64)
        -> (done: Int64, total: Int64) {
        (done, max(planned, total))
    }

    static func plannedBytes(_ name: String) -> Int64 {
        ModelCatalog.source(name)?.bytes ?? 0
    }

    func observeDownload(_ s: HubFetch.Status) {
        if downloadBase < 0 {
            downloadBase = s.done
        }
        let bar = ChatModel.barProgress(done: s.done, total: s.total,
                                        planned: plannedBytes)
        downloadDone = bar.done
        downloadTotal = bar.total
    }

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
        for pack in sidecarsMissing
        where !Task.isCancelled && fetchable(pack) {
            await fetchPack(pack)
        }
    }

    private func fetchPack(_ pack: Sidecar) async {
        packFetch = pack
        packFraction = 0
        let pace = Paced(milliseconds: 100)
        let failure = await pack.fetch { s in
            if pace.due(final: s.done >= s.total), s.total > 0 {
                let fraction = Double(s.done) / Double(s.total)
                Task { @MainActor in self.carry(pack, fraction) }
            }
        }
        packFetch = nil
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
        phaseStart = Date()
        downloadBegan = phaseStart
        downloadBase = -1
        parkedSeconds = 0
        parkedAt = parkedAt.map { _ in phaseStart }
        let pace = Paced(milliseconds: 100)
        return await session.fetch(name: name) { s in
            if pace.due(final: s.done >= s.total) {
                Task { @MainActor in self.observeDownload(s) }
            }
        }
    }

    private func carry(_ pack: Sidecar, _ fraction: Double) {
        if packFetch == pack {
            packFraction = fraction
            if pack == .voice { speech.carrying(fraction) }
        }
    }

    private func adoptSidecars() {
        speech.adoptPack()
        hearingOnDisk = HearingPack.onDisk
        session.memories.open()
    }

    private func ensureSidecars() {
        if sidecarTask == nil, !downloading, !sidecarsMissing.isEmpty {
            sidecarTask = Task { @MainActor in
                await fetchSidecars()
                sidecarTask = nil
            }
        }
    }

    var downloadFraction: Double {
        downloadTotal > 0 ? Double(downloadDone) / Double(downloadTotal) : 0
    }

    var downloadCounter: String {
        Words.say("%@ of %@ GB",
                  String(format: "%.1f", Double(downloadDone) / 1_000_000_000),
                  String(format: "%.1f",
                         Double(downloadTotal) / 1_000_000_000))
    }

    var canSend: Bool {
        let text = input.trimmingCharacters(
            in: .whitespacesAndNewlines)
        let has = !text.isEmpty || !attachedImages.isEmpty
            || !attachedDocs.isEmpty || !attachedClips.isEmpty
        return ready && (!turnLive || stopPressed) && pendingSend == nil
            && has
    }

    var turnLive: Bool { genTask != nil || sendTask != nil }
    private(set) var stopPressed = false
    var showsStop: Bool { turnLive && !stopPressed && !priming }
    private(set) var pendingSend: Task<Void, Never>?

    var typing: Bool { !input.isEmpty }

    static let bytesPerToken = 3.5

    private var prefillRate: Double {
        lastPP > 0 ? lastPP : session.measuredPP
    }

    func readSeconds(_ doc: Doc) -> Double {
        Double(doc.content.utf8.count) / Self.bytesPerToken / prefillRate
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
        let docTokens = attachedDocs.reduce(0) { sum, doc in
            sum + Int(Double(doc.content.utf8.count) / Self.bytesPerToken)
        }
        let total = attachedImages.count * session.perImageTokens + docTokens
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
        session.modalities.video
            && !attachedClips.contains { c in c.isVideo }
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

    var hasAttachments: Bool {
        !attachedImages.isEmpty || !attachedClips.isEmpty
            || !attachedDocs.isEmpty
    }

    var attachGlyph: String {
        var out = "plus"
        if !attachedClips.isEmpty {
            out = attachedClips.contains(where: { c in c.isVideo })
                ? "film.fill" : "waveform"
        } else if !attachedImages.isEmpty {
            out = "photo.fill"
        } else if !attachedDocs.isEmpty {
            out = "doc.text.fill"
        }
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

    init() {
        speech.onEnabledChanged = { [weak self] in self?.voiceChanged() }
        speech.onMuted = { [weak self] in
            self?.flashNote(ChatModel.mutedNote, seconds: 6)
        }
        speech.onDuplexLost = { [weak self] in
            if self?.conversing == true {
                self?.endConversation()
                self?.flashNote("Microphone off")
            }
        }
    }

    private func voiceChanged() {
        if !speech.enabled { endConversation() }
        if ready, speech.enabled != session.voiceRules {
            if messages.isEmpty, !busy {
                newChat()
            } else {
                session.pushThinking(thinkingActive, resetIfFresh: false)
                flashNote(speech.enabled
                          ? "Voice rules from the next new chat"
                          : "Voice rules off from the next new chat")
            }
        }
    }

    private var benchOrUserThinking: Bool {
        Self.benchPrompt.isEmpty ? thinking : Self.benchThinking
    }

    var downloadSizeText: String {
        let bytes = downloadName.flatMap { name in
            ModelCatalog.source(name)?.bytes
        } ?? 0
        return ByteCountFormatter.string(fromByteCount: bytes,
                                         countStyle: .file)
    }

    var downloadPage: URL? {
        downloadName.flatMap { name in ModelCatalog.source(name) }
            .flatMap { src in
                URL(string: "https://huggingface.co/" + src.repo)
            }
    }

    var compiling = false

    var loadError: String? = nil

    var webAccess = true {
        didSet { session.webAccess = webAccess }
    }

    var totalRecall: Bool {
        get { session.memories.enabled }
        set { session.memories.enabled = newValue }
    }

    var backupMemories: Bool {
        get { session.memories.backup }
        set { session.memories.backup = newValue }
    }

    var memoriesSupported: Bool { Memories.supported }

    func forgetAllMemories() {
        session.memories.forgetAll()
        flashNote("Memories forgotten")
    }

    var memoriesOn: Bool { session.memories.active }

    var memoryList: [MemoryRow] { session.memories.list }

    var memoryTrash: [MemoryRow] { session.memories.trashed }

    var memoryRevision: Int { session.memories.revision }

    func memoryNote(_ id: String) -> MemoryNote? {
        session.memories.note(detail: id)
    }

    func memories(from conversation: UUID) -> [MemoryRow] {
        session.memories.notes(from: conversation)
    }

    func forgetMemory(_ id: String) {
        Task { await session.memories.trash(id) }
    }

    func restoreMemory(_ id: String) {
        Task { await session.memories.restore(id) }
    }

    func deleteMemoryForever(_ id: String) {
        Task { await session.memories.deleteForever(id) }
    }

    func emptyMemoriesTrash() {
        Task { await session.memories.emptyTrash() }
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

    var working: Bool { waiting || replaying || converting > 0 }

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
            resumeAsk = nil
            if !downloading, !downloads.running(name),
               ModelCatalog.source(name) != nil {
                downloadName = name
            }
        }
    }

    func setSearchProvider(_ provider: SearchProvider, _ on: Bool) {
        provider.set(on)
        session.pushTools()
    }

    func setAccess(web: Bool) {
        webAccess = web
        session.pushTools()
    }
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
    var showsStorage: Bool { session.storage.anything || downloadedModels > 1 }

    @ObservationIgnored private var downloadedCache:
        (revision: Int, count: Int)?

    var downloadedModels: Int {
        var count: Int
        if let cached = downloadedCache, cached.revision == diskRevision {
            count = cached.count
        } else {
            count = Models.downloaded.count
            downloadedCache = (diskRevision, count)
        }
        return count
    }

    func refreshStorage() { session.refreshStorage() }
    var showSettings = false
    var showDebug = false
    var settingsCategory: SettingsView.Category = .system
    var optionDown = false
    var unlocked: Bool { statusLine && optionDown }
    var traceEvents: [TraceEvent] = []
    var tracePath: String { session.tracePath }
    var diagPath: String { session.diagPath }
    private static let traceCap = 2000
    // A static logit bias on reasoning branch-openers while thinking. Robust
    // across 0.5-4.0. TODO: surface as a setting.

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
        case low = "Low", medium = "Medium", high = "High"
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

    private(set) var reasoningEffort: ReasoningEffort =
        ChatModel.effort(for: ChatModel.startModel())

    func setReasoningEffort(_ level: ReasoningEffort) {
        if level != reasoningEffort {
            reasoningEffort = level
            UserDefaults.standard.set(level.rawValue,
                                      forKey: Self.effortKey(modelName))
            Session.wipePrecook()
            session.pushReasoningEffort(level.wire(session.effortLevels))
            flashHUD(shown: messages.isEmpty
                     ? Words.say("Reasoning: %@", level.label)
                     : Words.say("Reasoning: %@, from the next chat",
                                 level.label))
        }
    }

    var thinkTokenCap: Int {
        let raw = thinkBudget.seconds * session.measuredTG
        return max(300, Int((raw / 100).rounded()) * 100)
    }

    let session = Session(
        modelName: ChatModel.startModel(),
        systemPrompt: UserDefaults.standard.string(forKey: "systemPrompt")
            ?? ChatModel.defaultSystemPrompt)
    var genTask: Task<Void, Never>? {
        didSet {
            stopPressed = stopPressed && turnLive
            holdAwake()
        }
    }
    var sendTask: Task<Void, Never>? {
        didSet { stopPressed = stopPressed && turnLive }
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
        "delete", "confirm",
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
        } else if head == "close" {
            closeSettings()
            stage("close")
        } else if head == "wait" {
            let seconds = Double(parts.count > 1 ? parts[1] : "") ?? 1
            try? await Task.sleep(for: .seconds(seconds))
        } else if ChatModel.viewSteps.contains(head) {
            stage(head)
        } else {
            handled = false
        }
        if handled, head != "wait" {
            try? await Task.sleep(for: .seconds(ChatModel.stageHold))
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
    @ObservationIgnored private var phaseStart = Date()

    static let eulaKey = "eulaAccepted.2026-09-12"

    func acceptEULA() {
        eulaAccepted = true
        UserDefaults.standard.set(true, forKey: ChatModel.eulaKey)
        load(name: modelName)
    }

    func accept() {
        accepted = true
        UserDefaults.standard.set(true, forKey: "disclaimerAccepted")
    }

    var gemmaTermsAccepted = GemmaTerms.accepted

    func acceptGemmaTerms() {
        GemmaTerms.accept()
        gemmaTermsAccepted = true
    }

    func load(name: String) {
        if !compiling {
            loadError = nil
            Task.detached {
                _ = ChatModel.pictureThumbs
                _ = ChatModel.sampleClipThumb
            }
            Session.pruneUnavailable(
                keeping: Set(downloads.items.keys).union([name]))
            let setDir = ModelCatalog.localSet(name, in: Bundle.modelStore())
            if previewFirst, ModelCatalog.source(name) != nil {
                downloadName = name
                status = "download required"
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
                downloadName = name
                status = "download required"
                if Flags.on("download") { beginFirst(name) }
            } else {
                loadError = Words.say("Model %@ is not available.", name)
            }
        }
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
        phaseStart = Date()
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
                session.toolRunnerOverride = BenchRunner()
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
            } else if demo != nil, scriptTask == nil, !scripted {
                scripted = true
                scriptTask = Task { @MainActor in await self.runScript() }
            }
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
            } else if line == "video" {
                runVideoSample()
            } else if line == "picture" {
                runPictureSample()
            } else if line == "document" {
                await runDocumentSample()?.value
            } else if line == "listen" {
                voice()
            } else if line == "reopen" {
                if let id = ConversationStore.shared.list.first?.id {
                    openConversation(id)
                    try? await Task.sleep(for: .seconds(2))
                }
            } else {
                input = line
                caret = input.utf16.count
                if !demo.ask.isEmpty {
                    Diag.shared.report(.turn, "[demo] ask \(step)")
                    await speech.read(line, voice: demo.ask)
                    try? await Task.sleep(for: .seconds(demo.pause))
                }
                send()
            }
            await settled()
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
                input += Self.readPrompt.isEmpty ? "Summarize this document."
                                                 : Self.readPrompt
                caret = input.utf16.count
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
                await session.pushSpeculation(false)
                Diag.shared.report("[bench] cooling \(Self.benchCool)s")
                try? await Task.sleep(for: .seconds(Self.benchCool))
            }
            benchPieces = 0
            benchMetrics = nil
            input = text
            caret = input.utf16.count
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
        if let name = downloadName, ModelCatalog.source(name) != nil,
           !downloads.running(name) {
            downloadFallback = Session.isOnDisk(modelName)
                ? modelName : downloadedFallback()
            speech.cancelFetch()
            let quiet = sidecarTask
            quiet?.cancel()
            commitSwitch(name)
            downloadName = nil
            downloading = true
            downloadDone = 0
            downloadTotal = 0
            downloadBase = -1
            plannedBytes = ChatModel.plannedBytes(name)
            phaseStart = Date()
            downloadBegan = phaseStart
            parkedAt = nil
            parkedSeconds = 0
            status = "downloading \(name)…"
            fetchTask = Task { @MainActor in
                await quiet?.value
                let failure = await fetchSteps(ChatModel.downloadSteps(
                    name, packs: sidecarsMissing.filter { pack in
                        fetchable(pack)
                    }))
                downloading = false
                if failure == nil { diskRevision += 1 }
                if failure == nil, !Task.isCancelled {
                    Self.saveSeconds("download", name,
                        Date().timeIntervalSince(self.downloadBegan)
                            - self.parkedSeconds)
                    if let path = ModelCatalog.ggufPath(
                        name, in: Bundle.modelStore()) {
                        await self.loadReady(name: name, path: path)
                    } else {
                        self.downloadFailure = Words.say(
                            "%@: download failed, check your connection",
                            Models.display(name))
                    }
                } else if let failure, !Task.isCancelled {
                    self.downloadFailure = Words.say(
                        "%@: %@", Models.display(name), Words.say(failure))
                }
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
                downloadName = name
            }
        }
    }

    func cancelDownload() {
        let fallback = ready ? nil : downloadedFallback()
        downloadName = nil
        if let fallback {
            commitSwitch(fallback)
            status = "loading model…"
            load(name: fallback)
        }
    }

    var canAbortDownload: Bool { downloadFallback != nil }

    func abortDownload() {
        fetchTask?.cancel()
        restorePrior()
    }

    private func restorePrior() {
        if let back = downloadFallback, Session.isOnDisk(back) {
            downloadName = nil
            commitSwitch(back)
            status = "loading model…"
            load(name: back)
        }
    }

    var canCancelDownload: Bool { ready || downloadedFallback() != nil }

    private func downloadedFallback() -> String? {
        Session.isOnDisk(Models.start)
            ? Models.start : Models.all.first { name in Session.isOnDisk(name) }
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
        for img in attachedImages {
            input = AttachmentRefs.scrub(img.name, from: input)
        }
        attachedImages = []
        attachedClips = []
        attachmentSerials = [:]
        clampCaret()
        downloading = false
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
        installedCache = nil
        session.modelName = name
        UserDefaults.standard.set(name, forKey: "modelName")
        usedSamples = ChatModel.usedSamples(for: name)
        reasoningEffort = ChatModel.effort(for: name)
    }

    private(set) var diskRevision = 0

    @ObservationIgnored private var offeredCache:
        (revision: Int, unlocked: Bool, names: [String])?

    func offered(unlocked: Bool) -> [String] {
        var names: [String]
        if let cached = offeredCache, cached.revision == diskRevision,
           cached.unlocked == unlocked {
            names = cached.names
        } else {
            names = Models.offered(unlocked: unlocked)
            offeredCache = (diskRevision, unlocked, names)
        }
        return names
    }

    func isDownloaded(_ name: String) -> Bool { Session.isOnDisk(name) }

    func deleteModel(_ name: String) {
        let free = !busy && !downloading && !downloads.running(name)
        if free, name == modelName, let next = chosenModel {
            chosenModel = nil
            switchModel(next)
        }
        if free, name != modelName {
            if chosenModel == name { chosenModel = nil }
            Session.erase(name)
            diskRevision += 1
        }
    }

    let downloads = Downloads()
    var termsFor: String?
    var firstTerms = false

    private var previewFirst = Flags.on("first-run")

    var fetching: Bool { downloading || downloads.active }

    var firstRun: Bool { previewFirst || downloadedModels == 0 }

    func fetchHelpers() { ensureSidecars() }

    func beginFirst(_ name: String) {
        downloadName = name
        if GemmaTerms.applies(to: name), !gemmaTermsAccepted {
            firstTerms = true
        } else {
            confirmDownload()
        }
    }

    func agreeFirstTerms() {
        acceptGemmaTerms()
        firstTerms = false
        confirmDownload()
    }

    func abortFirst() {
        fetchTask?.cancel()
        downloadName = modelName
        status = "download required"
    }

    @ObservationIgnored private var installedCache:
        (revision: Int, names: [String])?

    var installedModels: [String] {
        var names: [String]
        if let cached = installedCache, cached.revision == diskRevision {
            names = cached.names
        } else {
            names = Models.cards(Models.all, using: modelName)
                .filter { name in Session.isOnDisk(name) }
            installedCache = (diskRevision, names)
        }
        return names
    }

    private(set) var chosenModel: String?
    private(set) var settingsDirect = false

    var selectedModel: String { chosenModel ?? modelName }

    func choose(_ name: String) {
        if !compiling, !downloading, Session.isOnDisk(name),
           !downloads.running(name) {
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
        openSettings()
        settingsDirect = true
    }

    func download(_ name: String) {
        if !Session.isOnDisk(name), ModelCatalog.source(name) != nil,
           !downloads.running(name) {
            if GemmaTerms.applies(to: name), !gemmaTermsAccepted {
                termsFor = name
            } else {
                downloads.start(name, with: session) {
                    [weak self] name, failure, cancelled in
                    self?.fetched(name, failure, cancelled)
                }
                holdAwake()
            }
        }
    }

    @ObservationIgnored private var erasures = Flags.values("erase")
    @ObservationIgnored private var fetches = Flags.values("fetch")

    private func resumeDownloads() {
        for name in erasures { deleteModel(name) }
        erasures = []
        let names = downloads.stored + fetches
        fetches = []
        for name in names where !downloads.running(name) {
            Diag.shared.report("[downloads] \(name) starts after a launch")
            downloads.store(name, running: false)
            download(name)
        }
    }

    func agreeTerms() {
        acceptGemmaTerms()
        if let name = termsFor {
            termsFor = nil
            download(name)
        }
    }

    func fetched(_ name: String, _ failure: String?, _ cancelled: Bool) {
        if failure == nil, !cancelled {
            diskRevision += 1
            flashNote(shown: Words.say("%@ is ready", Models.display(name)),
                      seconds: 6)
        } else if let failure, !cancelled {
            flashNote(shown: Words.say("%@: %@", Models.display(name),
                                       Words.say(failure)),
                      seconds: 8)
        } else if cancelled {
            diskRevision += 1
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

    var liveConversation: UUID? { readOnly ? nil : currentConversationId }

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
        attachmentSerials = [:]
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
        let chars = messages.reduce(0) { sum, m in sum + m.text.count }
        let titled = !readOnly && generatedTitle == nil
            && messages.count >= 2 && chars > 200
        let remembers = session.memories.active && messages.count >= 2
            && (!scriptedVoice || Memories.folder != ChatModel.ownNotes)
        let extraction = remembers && !Models.isSimple(modelName)
            && !ChatModel.sampleTexts.contains(lastSaid)
            ? Session.Extraction(said: lastSaid, exchange: lastExchange,
                                 conversation: currentConversationId)
            : nil
        let conversation = remembers ? conversationNote : nil
        let pictures = remembers && !lastTurnImages.isEmpty
            ? Session.PictureNote(
                names: lastTurnImages.map { img in img.file },
                stamp: NoteFind.stamp(lastTurnImages.first?.data ?? Data()),
                answer: messages.last?.text ?? "")
            : nil
        lastTurnImages = []
        let hinted = offersFollowupHint && !scriptedVoice
        if !readOnly, titled || hinted || extraction != nil
            || conversation != nil || pictures != nil {
            session.runMetaTurns(
                titled: titled, wantsFollowup: hinted,
                extraction: extraction, conversation: conversation,
                pictures: pictures,
                onTitle: { [weak self] t in
                    self?.generatedTitle = t
                    self?.transcriptDirty = true
                    self?.commitCurrent()
                },
                onFollowup: { [weak self] hint in
                    self?.followupHint = hint
                    if !hint.isEmpty {
                        self?.transcriptDirty = true
                        self?.commitCurrent()
                    }
                },
                onRemembered: { [weak self] notes in
                    self?.remembered += notes
                    self?.extractedAt = Date()
                    self?.transcriptDirty = true
                    self?.commitCurrent()
                })
        }
    }

    static let ownNotes = "memories.noindex"

    static let sampleTexts: Set<String> = Set(
        ([sampleResearch, sampleClip, sampleEuler, sampleInterest,
          sampleCookies, sampleReport]
            + pictureSamples.map { sample in sample.prompt }).map { text in
            text.split(whereSeparator: { c in c.isWhitespace })
                .joined(separator: " ")
        })

    private var conversationNote: ConversationNote? {
        let asked = ConversationNote.asked(
            messages.filter { m in m.fromUser && !m.placeholder }
                .map { m in m.text },
            samples: ChatModel.sampleTexts)
        let heard = ([AboutYou.shared.line] + messages.flatMap { m in
            [m.text] + m.toolRounds.compactMap { round in round.result }
        }).joined(separator: "\n")
        return currentConversationId.flatMap { id in
            asked.isEmpty ? nil : ConversationNote(
                conversation: id, title: conversationTitle(), asked: asked,
                exchange: heard,
                concludes: !Models.isSimple(modelName)
                    && ConversationNote.asked([lastSaid], samples: [])
                        == asked.suffix(1))
        }
    }

    private var lastSaid: String {
        messages.suffix(2).first { m in m.fromUser }?.text ?? ""
    }

    private var lastExchange: String {
        let tail = messages.suffix(2)
        return tail.map { m in
            (m.fromUser ? "User: " : "Assistant: ")
                + String(m.text.prefix(1500))
        }.joined(separator: "\n\n")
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
        if !followupHint.isEmpty {
            input = followupHint
            caret = input.utf16.count
        }
    }

    func toggleSettings() {
        if showSettings {
            closeSettings()
        } else {
            openSettings()
        }
    }

    func openSettings() {
        showDebug = false
        settingsDirect = false
        showSettings = true
    }

    func revealHidden() {
        if statusLine {
            optionDown = true
            settingsCategory = .misc
            openSettings()
        }
    }

    func closeSettings() {
        showSettings = false
        settingsDirect = false
        applyChoice()
        if isOS {
            optionDown = false
            settingsCategory = .system
        }
    }

    func toggleDebug() {
        showDebug.toggle()
        if showDebug { showSettings = false }
    }

    func toggleThinking() {
        if modelSupportsThinking, !micInUse {
            thinking.toggle()
            session.pushThinking(thinking, resetIfFresh: messages.isEmpty)
            flashHUD(thinking ? "Thinking: On" : "Thinking: Off")
        }
    }

    private(set) var quickAsked = false

    func quickAnswer() {
        quickAsked = true
        session.requestQuickAnswer()
    }

    func attachImage(_ data: Data, name: String, at offset: Int) {
        let dup = attachedImages.contains { img in img.data == data }
        if canAttachImages, attachedImages.count < Self.maxImages, !dup {
            let unique = uniqueName(serialName("Image"))
            let attachment = ImageAttachment(name: unique, file: name,
                                             data: data)
            attachedImages.append(attachment)
            insertRef(unique, at: offset)
            decoding[attachment.id] = Task { @MainActor in
                let decoded = await ChatModel.decoded(data)
                if let at = attachedImages.firstIndex(where: { img in
                    img.id == attachment.id
                }) {
                    attachedImages[at].preview = decoded.preview
                    attachedImages[at].thumbnail = decoded.thumbnail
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
        let dup = attachedClips.contains { c in c.url == url }
        let seenVideo = isVideo
            && attachedClips.contains { c in c.isVideo }
        if allowed, attachedClips.count < Self.maxClips, !dup, !seenVideo {
            let unique = uniqueName(serialName(isVideo ? "Video" : "Audio"))
            let clip = ClipAttachment(
                name: unique, file: file ?? url.lastPathComponent, url: url,
                isVideo: isVideo, thumbnail: nil)
            attachedClips.append(clip)
            insertRef(unique, at: offset)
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
        if let at = attachedClips.firstIndex(where: { c in c.id == id }) {
            attachedClips[at].thumbnail = cg
        }
        for i in messages.indices
        where messages[i].posters.isEmpty && messages[i].clips.contains(url) {
            messages[i].posters = [cg]
            transcriptDirty = true
        }
    }

    @ObservationIgnored private var attachmentSerials: [String: Int] = [:]

    private func serialName(_ kind: String) -> String {
        let n = (attachmentSerials[kind] ?? 0) + 1
        attachmentSerials[kind] = n
        return "\(kind)\(n)"
    }

    func attachDoc(_ name: String, _ content: String, at offset: Int,
                   from url: URL? = nil) {
        let capped = Self.capDoc(content, docBudgetBytes)
        if !attachedDocs.contains(where: { d in d.content == capped }) {
            let unique = uniqueName(name)
            attachedDocs.append(
                Doc(name: unique, content: capped, url: url,
                    short: content.utf8.count > docBudgetBytes,
                    total: content.utf8.count))
            insertRef(unique, at: offset)
        }
    }

    static let pasteAttachBytes = 2048

    func attachPastedText(_ text: String, at offset: Int) -> Bool {
        let room = attachedDocs.count < Self.maxDocs
        if room {
            let name = uniqueName(serialName("Text"))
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

    private(set) var convertingNames: [String] = []

    private func convertDoc(_ kept: URL, _ name: String) {
        converting += 1
        convertingNames.append(name)
        let t0 = Date()
        Task { @MainActor in
            let text = await ChatModel.markdown(of: kept)
            converting -= 1
            convertingNames.removeAll { seen in seen == name }
            ChatModel.read(name, text, t0,
                           docBudgetBytes)
            if let text {
                attachDoc(name, text, at: caret, from: kept)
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

    func clearImage(_ id: UUID) {
        if let img = attachedImages.first(where: { i in i.id == id }) {
            input = AttachmentRefs.scrub(img.name, from: input)
        }
        attachedImages.removeAll { i in i.id == id }
        clampCaret()
    }

    func clearClip(_ id: UUID) {
        if let clip = attachedClips.first(where: { c in c.id == id }) {
            input = AttachmentRefs.scrub(clip.name, from: input)
        }
        attachedClips.removeAll { c in c.id == id }
        clampCaret()
    }

    func clearDoc(_ id: UUID) {
        if let doc = attachedDocs.first(where: { d in d.id == id }) {
            input = AttachmentRefs.scrub(doc.name, from: input)
        }
        attachedDocs.removeAll { d in d.id == id }
        clampCaret()
    }

    func reconcileAttachments() {
        let live = Set(AttachmentRefs.names(in: input))
        for doc in attachedDocs where !live.contains(doc.name) {
            input = AttachmentRefs.scrub(doc.name, from: input)
        }
        attachedDocs.removeAll { d in !live.contains(d.name) }
        for img in attachedImages where !live.contains(img.name) {
            input = AttachmentRefs.scrub(img.name, from: input)
        }
        attachedImages.removeAll { i in !live.contains(i.name) }
        for clip in attachedClips where !live.contains(clip.name) {
            input = AttachmentRefs.scrub(clip.name, from: input)
        }
        attachedClips.removeAll { c in !live.contains(c.name) }
        clampCaret()
    }

    private func insertRef(_ name: String, at offset: Int) {
        let r = AttachmentRefs.insert(name, into: input, at: offset)
        input = r.text
        caret = r.caret
    }

    private func clampCaret() {
        caret = max(0, min(caret, input.utf16.count))
    }

    private func uniqueName(_ name: String) -> String {
        var candidate = name
        var n = 2
        while attachedDocs.contains(where: { d in d.name == candidate })
            || attachedImages.contains(where: { i in i.name == candidate })
            || attachedClips.contains(where: { c in c.name == candidate }) {
            candidate = "\(name) (\(n))"
            n += 1
        }
        return candidate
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
            out = Int(Double(tokens) * ChatModel.bytesPerToken)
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
        caret = max(0, min(offset, input.utf16.count))
        var refused: [String] = []
        var reading: [URL] = []
        var images = attachedImages.count
        var docs = attachedDocs.count + converting
        for url in urls where ready {
            let ext = url.pathExtension.lowercased()
            let clips = attachedClips.count
            let queued = reading.count
            if Self.imageExts.contains(ext), images < Self.maxImages {
                images += 1
                reading.append(url)
            } else if Self.docExts.contains(ext) || Self.convertExts
                        .contains(ext), docs < Self.maxDocs {
                docs += 1
                reading.append(url)
            } else if let isVideo = Self.clipKind(url) {
                attachClip(url, isVideo: isVideo, at: caret)
            }
            if reading.count == queued, attachedClips.count == clips {
                refused.append(ext.isEmpty ? Words.say("file") : ext)
            }
        }
        converting += reading.count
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
            converting -= 1
            if Self.imageExts.contains(ext), let data = read.data {
                attachImage(data, name: name, at: caret)
            } else if let kept = read.kept, Self.convertExts.contains(ext) {
                convertDoc(kept, name)
            } else if let text = read.text {
                if read.kept == nil {
                    flashNote(shown: Words.say("Could not keep %@", name))
                }
                attachDoc(name, text, at: caret, from: read.kept)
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
            if let doc = self.attachedDocs.first(
                where: { d in d.name == name }) {
                let md = doc.name.hasSuffix(".md")
                    || doc.name.hasSuffix(".markdown")
                out = "\n\n\(doc.name):\n```\(md ? "markdown" : "")\n"
                    + "\(doc.content)\n```\n\n"
            } else if self.attachedImages.contains(
                            where: { img in img.name == name })
                || self.attachedClips.contains(
                            where: { c in c.name == name }) {
                out = ""
            }
            return out
        }
    }

    @ObservationIgnored private var mic: Microphone?
    @ObservationIgnored private var gate: SpeechGate?
    @ObservationIgnored private var ear: VoiceEar?
    @ObservationIgnored private let heard = HeardSpeech()
    @ObservationIgnored private var rateInUse: Double = 1
    @ObservationIgnored private var endOfTurn: Task<Void, Never>?
    @ObservationIgnored private var micPhrases: Task<Void, Never>?
    @ObservationIgnored private var listenSince = Date()
    @ObservationIgnored private var voiceSounding = false
    @ObservationIgnored private var soundEndedAt = Date.distantPast
    @ObservationIgnored private let micOpening = MicOpening()
    @ObservationIgnored private var misses = 0
    @ObservationIgnored private var apologizing = false
    private(set) var conversing = false
    private static let endOfTurnSilence = 1.5
    static let conversationIdle = 60.0
    static let soundGap = 1.0
    static let missesAllowed = 3
    static let voiceCeiling = 20.0
    @ObservationIgnored private var quietSince = Date()

    func voice() {
        if conversing {
            if listening { sendConversationTurn() }
        } else if listening {
            endListening()
        } else {
            beginListening()
        }
    }

    private func beginListening() {
        speech.stopSpeaking()
        if ready, !busy, !micOpening.pending,
           let format = listenFormat {
            if !canAttachAudio { warmTranscriber() }
            rateInUse = format.rate
            resetHeard()
            heardSeconds = 0
            if speech.enabled && speech.available {
                beginConversation(format)
            } else {
                beginDictation(format)
            }
        }
    }

    private func beginDictation(_ format: (rate: Double, seconds: Double)) {
        let rate = format.rate
        let gate = SpeechGate(rate: rate, maxSeconds: format.seconds)
        let mic = Microphone(rate: rate)
        Task { @MainActor in
            if await Microphone.permission() {
                AudioSession.beginRecording()
                do {
                    try mic.start { [heard] block in
                        heard.captured(block.count)
                        heard.observe(block)
                        heard.add(gate.push(block))
                    }
                    self.mic = mic
                    self.gate = gate
                    listening = true
                    micPhrases?.cancel()
                    micPhrases = phraseCycler()
                    watchForEndOfTurn()
                    Diag.shared.report(.voice,
                        "[mic] listening at \(Int(rate)) Hz "
                        + AudioSession.describe())
                } catch {
                    AudioSession.endRecording()
                    Diag.shared.report("[mic] FAILED to start: \(error)")
                    flashNote("\(error)")
                }
            } else {
                flashNote("Microphone access is off")
            }
        }
    }

    private func beginConversation(_ format: (rate: Double,
                                              seconds: Double)) {
        let ear = VoiceEar(rate: format.rate, maxSeconds: format.seconds,
                           settleSeconds: AudioSession.settleSeconds,
                           laterSeconds: AudioSession.resettleSeconds)
        let heard = self.heard
        micOpening.begin(allowed: {
            await Microphone.permission()
        }, open: {
            await self.speech.beginDuplex(rate: format.rate) { block in
                heard.captured(block.count)
                heard.observe(block)
                let got = ear.push(block)
                heard.add(got.said)
                if got.barged {
                    Task { @MainActor in self.barged() }
                }
            }
        }, close: {
            self.speech.endDuplex()
        }, then: { outcome in
            self.micOpened(outcome, ear, rate: format.rate)
        })
    }

    private func micOpened(_ outcome: MicOpening.Outcome, _ ear: VoiceEar,
                           rate: Double) {
        switch outcome {
        case .denied:
            flashNote("Microphone access is off")
        case .failed(let failure):
            Diag.shared.report("[mic] duplex FAILED: " + failure)
            flashNote(failure)
        case .withdrawn:
            Diag.shared.report(.voice, "[mic] the open was withdrawn")
        case .opened:
            self.ear = ear
            conversing = true
            listening = true
            listenSince = Date()
            misses = 0
            micPhrases?.cancel()
            micPhrases = phraseCycler()
            converse()
            Diag.shared.report(.voice, "[mic] conversation at "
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
                if conversing && listening {
                    awaitTheUser()
                } else if conversing {
                    awaitTheVoice()
                }
            }
        }
    }

    private func awaitTheUser() {
        heardSeconds = heard.seconds
        hearingSpeech = ear?.hearing ?? false
        speechLevel = Double(ear?.level ?? 0)
        transcribeFresh()
        let now = Date()
        let free = canAttachAudio ? canRunTurn : (!turnLive || stopPressed)
        if heard.hasSpeech && !hearingSpeech && free
            && now.timeIntervalSince(heard.lastAt)
                >= ChatModel.endOfTurnSilence {
            sendConversationTurn()
        } else if !heard.hasSpeech && !hearingSpeech
            && now.timeIntervalSince(listenSince)
                >= ChatModel.conversationIdle {
            endConversation()
            flashNote("Microphone off")
        }
    }

    private func awaitTheVoice() {
        let sounds = speech.sounding
        if sounds && !voiceSounding && !apologizing
            && Date().timeIntervalSince(soundEndedAt) >= ChatModel.soundGap {
            ear?.voiceStarted()
            Diag.shared.report(.voice, "[mic] the voice starts, the watch "
                + (ear?.watching == true ? "is on" : "is off"))
        }
        if !sounds && voiceSounding { soundEndedAt = Date() }
        if !sounds && ear?.watching == true
            && Date().timeIntervalSince(soundEndedAt) >= ChatModel.soundGap {
            ear?.voiceStopped()
            Diag.shared.report(.voice, "[mic] the voice is silent, the "
                + "watch is off")
        }
        voiceSounding = sounds
        let idle = genTask == nil && sendTask == nil && pendingSend == nil
        if sounds || !idle { quietSince = Date() }
        if idle && speech.engaged && Date().timeIntervalSince(quietSince)
            >= ChatModel.voiceCeiling {
            Diag.shared.report("[mic] the voice never ended, back to the "
                + "user")
            speech.stopSpeaking()
        }
        if genTask == nil && sendTask == nil && pendingSend == nil
            && !speech.engaged {
            apologizing = false
            ear?.reads(false)
            resetHeard()
            awaitUser()
        }
    }

    private func awaitUser() {
        listening = true
        listenSince = Date()
        micPhrases?.cancel()
        micPhrases = phraseCycler()
    }

    private func leaveTheUser() {
        heard.add(ear?.finish() ?? [])
        ear?.reads(true)
        voiceSounding = false
        soundEndedAt = Date.distantPast
        quietSince = Date()
        listening = false
        hearingSpeech = false
        speechLevel = 0
    }

    private func sendConversationTurn() {
        heard.add(ear?.finish() ?? [])
        if !heard.hasSpeech {
            flashNote("Nothing was said")
        } else if canAttachAudio && !(canRunTurn && sendTask == nil) {
            flashNote("One moment")
        } else {
            leaveTheUser()
            if DiagGate.voice.on {
                let kept = ChatModel.cachedFile(ChatModel.heardName())
                Microphone.keep(heard.peek(from: 0).map { u in u.samples },
                                rate: rateInUse, to: kept)
            }
            Diag.shared.report(.voice, String(
                format: "[mic] turn: %d utterance(s), %.1fs of speech",
                heard.utteranceCount, heard.seconds))
            flashHUD(shown: Whimsical.current(.heard, hold: 0),
                     prominent: true, seconds: 2)
            if canAttachAudio {
                misses = 0
                sendSpoken(heard.take())
            } else {
                sendHeard()
            }
        }
    }

    private func barged() {
        if conversing && !listening && sendTask == nil {
            Diag.shared.report(.voice, "[mic] barge-in, the voice stops")
            let unanswered = turnLive ? ChatModel.unanswered(messages) : ""
            speech.stopSpeaking()
            if turnLive { stop() }
            if !unanswered.isEmpty {
                input = input.isEmpty ? unanswered : input + " " + unanswered
                caret = input.utf16.count
            }
            awaitUser()
        } else if conversing && !listening {
            ear?.declined()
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
        micOpening.withdraw()
        apologizing = false
        if conversing {
            endOfTurn?.cancel()
            endOfTurn = nil
            micPhrases?.cancel()
            micPhrases = nil
            conversing = false
            listening = false
            hearingSpeech = false
            speechLevel = 0
            ear = nil
            speech.endDuplex()
            Diag.shared.report(.voice, "[mic] conversation ended")
        }
    }

    private func watchForEndOfTurn() {
        endOfTurn?.cancel()
        var ticks = 0
        endOfTurn = Task { @MainActor in
            while listening && !Task.isCancelled {
                try? await Task.sleep(for: .milliseconds(60))
                heardSeconds = heard.seconds
                hearingSpeech = gate?.hearing ?? false
                speechLevel = Double(gate?.level ?? 0)
                if listening { transcribeFresh() }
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
                if listening && heard.hasSpeech && !(gate?.hearing ?? false)
                    && quiet >= ChatModel.endOfTurnSilence {
                    endListening()
                }
            }
        }
    }

    private func endListening() {
        stopListening(send: true)
    }

    func toggleMic() {
        if conversing {
            endConversation()
            lastTurnSpoken = false
            flashNote("Microphone off")
        } else if listening {
            stopListening(send: false)
            lastTurnSpoken = false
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
        listening = false
        hearingSpeech = false
        speechLevel = 0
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
            flashHUD(shown: Whimsical.current(.heard, hold: 0),
                     prominent: true, seconds: 2)
            if canAttachAudio {
                sendSpoken(heard.take())
            } else {
                sendHeard()
            }
        }
    }

    private var listenFormat: (rate: Double, seconds: Double)? {
        var out: (rate: Double, seconds: Double)? = nil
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
    @ObservationIgnored private var heardTurn = false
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
                input = ([input] + got.texts)
                    .filter { text in !text.isEmpty }
                    .joined(separator: " ")
                caret = input.utf16.count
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
                    self.misses = 0
                    self.heardTurn = true
                    self.send()
                }
            }
        }
    }

    private func missed(_ doubtful: Bool) {
        misses += 1
        flashNote(doubtful ? "I did not catch that"
                           : "Nothing was understood")
        if conversing && misses >= ChatModel.missesAllowed {
            endConversation()
            flashNote("Microphone off")
        } else if conversing {
            apologizing = true
            speech.announce(Words.say(ChatModel.notCaught))
        }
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

    func send() {
        if conversing && listening { leaveTheUser() }
        let attached = !attachedImages.isEmpty || !attachedClips.isEmpty
        let winding = turnLive ? stopPressed : session.metaTaskRunning
        if winding {
            if pendingSend == nil {
                pendingSend = Task { @MainActor in
                    await self.sendTask?.value
                    await self.genTask?.value
                    await self.session.awaitMeta()
                    self.pendingSend = nil
                    self.send()
                }
            }
        } else if attached, canRunTurn {
            sendSoft()
        } else {
            sendText()
        }
    }

    private func sendSoft() {
        let raw = input
        let typed = promptFor(raw)
            .trimmingCharacters(in: .whitespacesAndNewlines)
        var scrubbed = raw
        for item in attachedImages {
            scrubbed = AttachmentRefs.scrub(item.name, from: scrubbed)
        }
        for item in attachedClips {
            scrubbed = AttachmentRefs.scrub(item.name, from: scrubbed)
        }
        let display = AttachmentRefs.stripped(scrubbed)
            .trimmingCharacters(in: .whitespacesAndNewlines)
        if canRunTurn, sendTask == nil {
            let images = attachedImages
            let clips = attachedClips
            let docs = Session.refs(attachedDocs)
            session.keepDocuments(attachedDocs)
            lastTurnImages = images
            input = ""
            caret = 0
            attachedImages = []
            attachedClips = []
            attachedDocs = []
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
                    self.session.pushThinking(self.thinkingActive,
                                              resetIfFresh: false)
                    if self.canRunTurn, serial == self.transcriptSerial,
                       !Task.isCancelled,
                       let (asked, events) = self.session.sendSoft(
                           typed: typed, display: display, images: previewed,
                           clips: clips, docs: docs,
                           budget: self.imageBudget.tokens, labelled: true,
                           placeholder: false, preface: self.aboutPreface,
                           thinkTokenCap: self.thinkTokenCap,
                           thinkingActive: self.thinkingActive) {
                        self.beginTurn(asked, spoken: false, cue: cue,
                                       stage: .vision, events: events)
                    }
                }
                self?.sendTask = nil
            }
        }
    }

    private func sendSpoken(_ said: [SpeechGate.Utterance]) {
        if canRunTurn, sendTask == nil {
            let typed = promptFor(input)
                .trimmingCharacters(in: .whitespacesAndNewlines)
            let images = attachedImages
            let clips = attachedClips
            let docs = Session.refs(attachedDocs)
            session.keepDocuments(attachedDocs)
            lastTurnImages = images
            input = ""
            caret = 0
            attachedImages = []
            attachedClips = []
            attachedDocs = []
            let serial = transcriptSerial
            sendTask = Task { [weak self] in
                if let self {
                    let previewed = await self.shown(images)
                    self.session.pushThinking(false, resetIfFresh: false)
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
        let voiced = spoken || heardTurn
        heardTurn = false
        stopPressed = false
        quickAsked = false
        followupHint = ""
        spokenTurn = voiced
        lastTurnSpoken = voiced
        prefilling = true
        stopAsked = false
        activePrefillStage = stage
        if let id = pendingAsk,
           let at = messages.firstIndex(where: { m in m.id == id }) {
            messages[at] = asked
        } else {
            messages.append(asked)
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
                speech.toolStarted(event.resolved ?? event.name)
            } else {
                speech.toolFinished()
            }
            let at = messages[idx].toolRounds.firstIndex { row in
                row.id == event.round
            }
            if let at {
                if event.result != nil {
                    messages[idx].toolRounds[at].result = event.result
                }
            } else {
                messages[idx].toolRounds.append(ToolRound(
                    id: event.round, emitted: event.name,
                    label: Session.toolLabel(event),
                    symbol: Session.toolSymbol(event),
                    args: Session.toolArgs(event), result: event.result))
            }
        }
    }

    private func sendText() {
        let raw = input
        let made = built(raw)
        let prompt = made.prompt
        let display = AttachmentRefs.stripped(raw)
            .trimmingCharacters(in: .whitespacesAndNewlines)
        if !prompt.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty,
           canRunTurn, sendTask == nil {
            let stage: Whimsical.Stage = attachedDocs.isEmpty
                ? .prefill : .documents
            input = ""
            caret = 0
            let docs = Session.refs(attachedDocs)
            let stoppable = ChatModel.stoppableSpan(made, attachedDocs)
            session.keepDocuments(attachedDocs)
            lastTurnImages = []
            attachedDocs = []
            let serial = transcriptSerial
            let preface = aboutPreface
            showAsk(display, prompt: prompt, docs: docs)
            sendTask = Task { [weak self] in
                await self?.sendRecalled(prompt: prompt, preface: preface,
                                         display: display, docs: docs,
                                         stoppable: stoppable, stage: stage,
                                         serial: serial)
                self?.sendTask = nil
            }
        }
    }

    private func sendRecalled(prompt: String, preface: String,
                              display: String, docs: [DocRef],
                              stoppable: String?, stage: Whimsical.Stage,
                              serial: Int) async {
        recalling = true
        let recall = await session.recall(display, also: [],
                                          within: currentConversationId)
        recalling = false
        if canRunTurn, serial == transcriptSerial, !Task.isCancelled {
            let text = recall.map { r in r.block + prompt } ?? prompt
            submitText(prompt: preface + text, display: display, docs: docs,
                       stoppable: stoppable, stage: stage)
        } else if serial == transcriptSerial {
            dropPendingAsk()
        }
    }

    private var aboutPreface: String {
        let first = messages.isEmpty
        let about = first && !Models.isSimple(modelName)
            ? AboutYou.shared.line : ""
        let lines = first ? [Flags.todayLine(), about] : []
        let said = lines.filter { line in !line.isEmpty }
        return said.isEmpty ? "" : said.joined(separator: " ") + "\n\n"
    }

    private func submitText(prompt: String, display: String,
                            docs: [DocRef], stoppable: String?,
                            stage: Whimsical.Stage) {
        let thinks = thinkingActive && !heardTurn
        session.pushThinking(thinks, resetIfFresh: false)
        if let (asked, events) = session.sendText(
            prompt: prompt, display: display, docs: docs,
            stoppable: stoppable,
            thinkTokenCap: thinkTokenCap, thinkingActive: thinks) {
            beginTurn(asked, spoken: false, cue: .thinking, stage: stage,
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
        var info = task_vm_info_data_t()
        var count = mach_msg_type_number_t(
            MemoryLayout<task_vm_info_data_t>.stride
                / MemoryLayout<natural_t>.stride)
        let kr = withUnsafeMutablePointer(to: &info) { p in
            p.withMemoryRebound(to: integer_t.self,
                                capacity: Int(count)) { raw in
                task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), raw,
                          &count)
            }
        }
        let gib = 1_073_741_824.0
        return kr == KERN_SUCCESS ? Double(info.phys_footprint) / gib : 0
    }

    var downloadETA: String? {
        let had = max(0, downloadBase)
        return Self.eta(phaseStart, downloadDone - had,
                        downloadTotal - had)
    }

    private static func eta(_ start: Date, _ done: Int64,
                            _ total: Int64) -> String? {
        var result: String? = nil
        let fraction = total > 0 ? Double(done) / Double(total) : 0
        if fraction > 0.02 {
            let elapsed = Date().timeIntervalSince(start)
            result = formatETA(elapsed * (1 - fraction) / fraction)
        }
        return result
    }

    static func formatETA(_ seconds: Double) -> String {
        let s = max(1, Int(seconds.rounded()))
        let m = Int((Double(s) / 60).rounded())
        return s < 60 ? Words.say("ETA: ~%lld seconds", s)
            : m == 1 ? Words.say("ETA: ~1 minute")
            : Words.say("ETA: ~%lld minutes", m)
    }

    func estimatedMinutes(_ name: String) -> (download: Int, optimize: Int)? {
        var result: (download: Int, optimize: Int)? = nil
        let base = Models.fallback
        let dl0 = Self.savedSeconds("download", base)
        let opt0 = Self.savedSeconds("optimize", base)
        if dl0 > 0, opt0 > 0, let bytes = ModelCatalog.source(name)?.bytes,
           let base0 = ModelCatalog.source(base)?.bytes, base0 > 0 {
            let ratio = Double(bytes) / Double(base0)
            let dl = Self.savedSeconds("download", name)
            let opt = Self.savedSeconds("optimize", name)
            let gpuOnly = ModelCatalog.source(name)?.files != nil
            result = (Self.minutes(dl > 0 ? dl : dl0 * ratio),
                      gpuOnly ? 0
                              : Self.minutes(opt > 0 ? opt
                                                     : opt0 * pow(ratio, 1.3)))
        }
        return result
    }

    private static func minutes(_ seconds: Double) -> Int {
        max(1, Int((seconds / 60).rounded()))
    }

    private static func timeKey(_ phase: String, _ name: String) -> String {
        "seconds.\(phase).\(name)"
    }

    private static func saveSeconds(_ phase: String, _ name: String,
                                    _ seconds: Double) {
        UserDefaults.standard.set(seconds, forKey: timeKey(phase, name))
    }

    private static func savedSeconds(_ phase: String,
                                     _ name: String) -> Double {
        UserDefaults.standard.double(forKey: timeKey(phase, name))
    }

    static let sampleResearch = Texts.text("sample-research")
    static let sampleClip = Texts.text("sample-clip")
    static let sampleEuler = Texts.text("sample-euler")
    static let sampleInterest = Texts.text("sample-interest")
    static let sampleCookies = Texts.text("sample-cookies")
    var calcSampleIsInterest: Bool { modelName != Models.fallback }

    static let benchText = Texts.text("bench-512")
    struct PictureSample: Sendable {
        let id: String
        let file: String
        let prompt: String
        let title: String
        let subtitle: String

        var data: Data? {
            Bundle.main.url(forResource: file, withExtension: "jpg")
                .flatMap { url in try? Data(contentsOf: url) }
        }
    }

    nonisolated static let pictureSamples: [PictureSample] = [
        PictureSample(id: "picture", file: "dogs-beach",
                      prompt: Texts.text("sample-story"),
                      title: Words.say("Picture Understanding"),
                      subtitle: Words.say(
                          "It writes a story about this photo")),
        PictureSample(id: "earth", file: "IMG_4127",
                      prompt: Texts.text("sample-earth"),
                      title: Words.say("Where on Earth?"),
                      subtitle: Words.say("A view from orbit")),
        PictureSample(id: "roses", file: "roses-ab",
                      prompt: Texts.text("sample-roses"),
                      title: Words.say("Real or AI?"),
                      subtitle: Words.say(
                          "One rose grew, one was generated")),
        PictureSample(id: "room", file: "living-room",
                      prompt: Texts.text("sample-room"),
                      title: Words.say("Count What's There"),
                      subtitle: Words.say(
                          "Glasses, plants, and where they stand")),
    ]

    nonisolated static let pictureThumbs: [String: CGImage] = {
        var out: [String: CGImage] = [:]
        for sample in pictureSamples {
            if let thumb = sample.data.flatMap({ data in
                VisionPreprocess.thumbnail(data, maxPx: 128)
            }) {
                out[sample.id] = thumb
            }
        }
        return out
    }()

    private static let launchSerial: Int = {
        let key = "sampleLaunches"
        let n = UserDefaults.standard.integer(forKey: key)
        UserDefaults.standard.set(n + 1, forKey: key)
        return n
    }()

    private var pictureTurn = ChatModel.launchSerial

    var pictureSample: PictureSample? {
        var out: PictureSample? = nil
        if canAttachImages {
            let open = ChatModel.pictureSamples.filter { sample in
                ChatModel.pictureThumbs[sample.id] != nil
                    && showSample(sample.id)
            }
            if !open.isEmpty {
                out = open[pictureTurn % open.count]
            }
        }
        return out
    }

    static let sampleVideo: URL? = Bundle.main
        .url(forResource: "dogs-beach", withExtension: "mp4")

    static let sampleReport = Texts.text("sample-report")
    static let samplePdf: URL? = Bundle.main
        .url(forResource: "harvest-report", withExtension: "pdf")

    nonisolated static let sampleClipThumb: CGImage? = Bundle.main
        .url(forResource: "dogs-beach-poster", withExtension: "jpg")
        .flatMap { url in try? Data(contentsOf: url) }
        .flatMap { data in VisionPreprocess.thumbnail(data, maxPx: 128) }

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

    private var applicableSampleIds: [String] {
        var ids = ["calc"]
        if accessState != .offline { ids.append("research") }
        if let picture = pictureSample { ids.append(picture.id) }
        if canOfferVideoSample { ids.append("video") }
        if canOfferDocumentSample { ids.append("document") }
        return ids
    }

    var canOfferDocumentSample: Bool { ChatModel.samplePdf != nil }

    var canOfferVideoSample: Bool {
        installedGB >= 4 && canAttachVideo && ChatModel.sampleVideo != nil
    }

    var showSamples: Bool {
        ready && !busy && messages.isEmpty && input.isEmpty
            && !hasAttachments && !listening && converting == 0
            && applicableSampleIds.contains { id in showSample(id) }
    }

    func showSample(_ id: String) -> Bool {
        alwaysShowSamples || !usedSamples.contains(id)
    }

    private func markSampleUsed(_ id: String) {
        usedSamples.insert(id)
        UserDefaults.standard.set(Array(usedSamples),
                                  forKey: Self.samplesKey(modelName))
    }

    func runResearchSample() {
        markSampleUsed("research")
        input = ChatModel.sampleResearch
        caret = input.utf16.count
        send()
    }

    func runEulerSample() {
        markSampleUsed("calc")
        input = ChatModel.sampleEuler
        caret = input.utf16.count
        send()
    }

    func runInterestSample() {
        markSampleUsed("calc")
        input = ChatModel.sampleInterest
        caret = input.utf16.count
        send()
    }

    func runCookiesSample() {
        markSampleUsed("calc")
        input = ChatModel.sampleCookies
        caret = input.utf16.count
        send()
    }

    func runPictureSample() {
        if let sample = pictureSample ?? ChatModel.pictureSamples.first,
           let data = sample.data {
            markSampleUsed(sample.id)
            input = ""
            caret = 0
            attachImage(data, name: sample.file + ".jpg", at: 0)
            input += sample.prompt
            send()
        }
    }

    @discardableResult func runDocumentSample() -> Task<Void, Never>? {
        var out: Task<Void, Never>? = nil
        if let url = ChatModel.samplePdf {
            markSampleUsed("document")
            input = ""
            caret = 0
            flashNote("Reading the report")
            out = Task { @MainActor in
                if let text = await ChatModel.markdown(of: url) {
                    attachDoc("harvest-report.pdf", text, at: 0,
                              from: url)
                    input += ChatModel.sampleReport
                    send()
                } else {
                    flashNote("Cannot read the report")
                }
            }
        }
        return out
    }

    func runVideoSample() {
        if let url = ChatModel.sampleVideo {
            markSampleUsed("video")
            input = ""
            caret = 0
            attachClip(url, isVideo: true, at: 0)
            input += ChatModel.sampleClip
            send()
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
                if await allowed() {
                    out = .withdrawn
                    if !Task.isCancelled {
                        out = await self.settled(open, close)
                    }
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

struct SplitNoise {
    private var state: UInt64 = 0x9E37_79B9_7F4A_7C15

    mutating func next() -> Float {
        state = state &* 6364136223846793005 &+ 1442695040888963407
        return Float(Int64(bitPattern: state >> 1) % 2001 - 1000) / 1000
    }
}

struct BenchRunner: ToolRunner {
    var tools: [ToolSpec] { [] }

    func execute(_ name: String, _ args: [ToolArg]) async -> String {
        "error: the bench offers no tools"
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
