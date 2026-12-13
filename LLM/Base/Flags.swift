import Foundation

public enum Flags {

    public enum Scope: Sendable { case engine, diagnostic, experiment }

    public struct Knob: Sendable {
        public let name: String
        public let takesValue: Bool
        public let help: String
        public let scope: Scope
        public let defaultValue: String
    }

    public static let registry: [Knob] = [
        Knob(name: "spec-n", takesValue: true, help:
            "speculative/MTP draft token count", scope: .engine,
            defaultValue: ""),
        Knob(name: "srq", takesValue: false, help:
            "gemma4 static-range activation clamps", scope: .experiment,
            defaultValue: "1"),
        Knob(name: "gemma-batch", takesValue: true, help:
            "gemma4 prefill chunk width", scope: .engine, defaultValue: ""),
        Knob(name: "tool-grammar", takesValue: true, help:
            "off | structural | full tool-call grammar mask", scope: .engine,
            defaultValue: "structural"),
        Knob(name: "prefill-chunk", takesValue: true, help:
            "ternary-model prefill chunk width", scope: .engine,
            defaultValue: "512"),
        Knob(name: "skip", takesValue: true, help:
            "comma-separated kernel groups to omit from the forward",
            scope: .diagnostic, defaultValue: ""),
        Knob(name: "seed", takesValue: true, help:
            "sampler seed", scope: .engine, defaultValue: "0"),
        Knob(name: "metal-timing", takesValue: false, help:
            "per-commit GPU-vs-wall milliseconds on stderr",
            scope: .diagnostic, defaultValue: "0"),
        Knob(name: "mtp-drafts", takesValue: true, help:
            "MTP draft count for the ternary self-speculative decode",
            scope: .engine, defaultValue: ""),
        Knob(name: "lookup", takesValue: false, help:
            "n-gram lookup drafts from the chat's own tokens beside decode; "
            + "--no-lookup decodes without it", scope: .engine,
            defaultValue: "1"),
        Knob(name: "inkling-head", takesValue: false, help:
            "draft Inkling with its draft head when the head lies in the "
            + "model file or beside it; --no-inkling-head decodes "
            + "without it",
            scope: .engine, defaultValue: "1"),
        Knob(name: "mtp-ring-share", takesValue: true, help:
            "max fraction of device RAM the MTP state ring may cost",
            scope: .engine, defaultValue: "0.05"),
        Knob(name: "hess-wide", takesValue: false, help:
            "collect the ffn_down Hessian site too", scope: .diagnostic,
            defaultValue: "0"),
        Knob(name: "gpu-labels", takesValue: false, help:
            "name every dispatch with a debug group for Instruments",
            scope: .diagnostic, defaultValue: "0"),
        Knob(name: "top-clusters", takesValue: true, help:
            "gemma4 assist-head clustered lm_head candidate count",
            scope: .engine, defaultValue: "32"),
        Knob(name: "prefill-layers", takesValue: true, help:
            "gemma4 decoder layers per prefill command buffer",
            scope: .experiment, defaultValue: "1"),
        Knob(name: "centroids", takesValue: false, help:
            "gemma4 clustered lm_head decode", scope: .engine,
            defaultValue: "0"),
        Knob(name: "digit-exempt", takesValue: false, help:
            "exempt digit tokens from repetition penalties", scope: .engine,
            defaultValue: "1"),
        Knob(name: "title-instruction", takesValue: true, help:
            "override the auto-title generation instruction", scope: .engine,
            defaultValue: ""),
        Knob(name: "followup-instruction", takesValue: true, help:
            "override the follow-up-question generation instruction",
            scope: .engine, defaultValue: ""),
        Knob(name: "stall-probe", takesValue: false, help:
            "arm the transcript stall-detection shimmer", scope: .diagnostic,
            defaultValue: "0"),
        Knob(name: "speech-floor", takesValue: true, help:
            "gigabytes of RAM the reading voice requires", scope: .experiment,
            defaultValue: "3"),
        Knob(name: "recall-budget", takesValue: true, help:
            "seconds of prefill a silent memory recall may add to a turn",
            scope: .engine, defaultValue: "5"),
        Knob(name: "read-budget", takesValue: true, help:
            "seconds of prefill one fetched page or article may cost at "
            + "this device's measured rate; a turn may read two and a half "
            + "of them", scope: .engine, defaultValue: "12"),
        Knob(name: "read-floor-mb", takesValue: true, help:
            "megabytes of jetsam headroom under which a document read stops "
            + "and answers from what was read (iOS)", scope: .engine,
            defaultValue: "300"),
        Knob(name: "chat-floor-mb", takesValue: true, help:
            "megabytes of jetsam headroom under which a chat turn ends and "
            + "keeps what it answered (iOS); empty is 50 a gigabyte of RAM, "
            + "250 at most", scope: .engine, defaultValue: ""),
        Knob(name: "search-parallel", takesValue: false, help:
            "use the Parallel web search service", scope: .engine,
            defaultValue: "1"),
        Knob(name: "search-mwmbl", takesValue: false, help:
            "use the Mwmbl web search index", scope: .engine,
            defaultValue: "1"),
        Knob(name: "debug", takesValue: false, help:
            "the diagnostics master switch, equal to --verbosity 1",
            scope: .diagnostic, defaultValue: ""),
        Knob(name: "verbosity", takesValue: true, help:
            "0 faults, 1 +load/turn, 2 +net/tools/voice, 3 +everything",
            scope: .diagnostic, defaultValue: ""),
        Knob(name: "diagnostics", takesValue: true, help:
            "comma-separated categories, replacing the verbosity set",
            scope: .diagnostic, defaultValue: ""),
        Knob(name: "log-load", takesValue: false, help:
            "launch, model prepare, prime and release", scope: .diagnostic,
            defaultValue: ""),
        Knob(name: "log-net", takesValue: false, help:
            "download lanes", scope: .diagnostic, defaultValue: ""),
        Knob(name: "log-turn", takesValue: false, help:
            "one line per reply, and one per attachment",
            scope: .diagnostic, defaultValue: ""),
        Knob(name: "log-tools", takesValue: false, help:
            "tool rounds and the network traffic they cause",
            scope: .diagnostic, defaultValue: ""),
        Knob(name: "log-voice", takesValue: false, help:
            "microphone capture and speech playback", scope: .diagnostic,
            defaultValue: ""),
        Knob(name: "log-perf", takesValue: false, help:
            "main-thread stalls and screen rebuild counts",
            scope: .diagnostic, defaultValue: ""),
        Knob(name: "log-memory", takesValue: false, help:
            "a memory line per download and prefill chunk", scope: .diagnostic,
            defaultValue: ""),
        Knob(name: "log-pressure", takesValue: false, help:
            "system memory-pressure warnings", scope: .diagnostic,
            defaultValue: ""),
        Knob(name: "log-transcript", takesValue: false, help:
            "every render/prefill/decode with its full text",
            scope: .diagnostic, defaultValue: ""),
        Knob(name: "gpu-capture", takesValue: true, help:
            "write a .gputrace document to this path (kernel-bench)",
            scope: .diagnostic, defaultValue: ""),
        Knob(name: "gpu-capture-only", takesValue: true, help:
            "restrict kernel-bench to tensor names containing this",
            scope: .diagnostic, defaultValue: ""),
        Knob(name: "bench-prompt", takesValue: true, help:
            "the app runs this prompt drafted and plain at launch, 512 = "
            + "the built-in 512-token text", scope: .diagnostic,
            defaultValue: ""),
        Knob(name: "bench-tokens", takesValue: true, help:
            "tokens per bench arm", scope: .diagnostic, defaultValue: "128"),
        Knob(name: "bench-cool", takesValue: true, help:
            "seconds idle between the bench arms", scope: .diagnostic,
            defaultValue: "90"),
        Knob(name: "bench-thinking", takesValue: false, help:
            "reason during the bench arms; off, as the app ships, "
            + "measures the answer channel alone",
            scope: .diagnostic, defaultValue: "0"),
        Knob(name: "memories", takesValue: false, help:
            "the memory store; --no-memories runs a turn on the context "
            + "alone, neither recalling nor writing a note",
            scope: .engine, defaultValue: "1"),
        Knob(name: "memory-writes", takesValue: false, help:
            "a turn may write notes; --no-memory-writes recalls and writes "
            + "no fact, no conversation note and no caption, so a scripted "
            + "run of questions leaves the notes as it found them",
            scope: .diagnostic, defaultValue: "1"),
        Knob(name: "note-tools", takesValue: false, help:
            "offer the model the tools that write, replace and retire "
            + "notes; off, the extraction turn is the only writer",
            scope: .experiment, defaultValue: ""),
        Knob(name: "memory-lines", takesValue: false, help:
            "the extraction keeps events and changes as well as lasting "
            + "facts, and a note keeps each write as a dated line in its "
            + "body; off, a write replaces the note", scope: .engine,
            defaultValue: "1"),
        Knob(name: "ground-meaning", takesValue: false, help:
            "a draft note is kept when the encoder's cosine of the note and "
            + "the message clears a cut and its digits are in the message; "
            + "off, the note's words must appear in the message",
            scope: .experiment, defaultValue: "0"),
        Knob(name: "ground-cut", takesValue: true, help:
            "the least encoder cosine of a draft note and the message that "
            + "ground-meaning keeps", scope: .experiment, defaultValue: "0.35"),
        Knob(name: "recall-tokens", takesValue: false, help:
            "a recall ranks every note by MaxSim over the encoder's token "
            + "states of the message and of the note, with no word pass; "
            + "a note under recall-floor stays out", scope: .experiment,
            defaultValue: "0"),
        Knob(name: "recall-floor", takesValue: true, help:
            "the least MaxSim a note needs to ride a recall under "
            + "recall-tokens; under it the judge decides", scope: .experiment,
            defaultValue: "0.35"),
        Knob(name: "recall-notes", takesValue: true, help:
            "the most notes a silent recall sends with a turn",
            scope: .experiment, defaultValue: "3"),
        Knob(name: "memory-dated", takesValue: false, help:
            "a recalled note of dated lines rides as those lines, each "
            + "with its age in days, with no title and no noted date",
            scope: .experiment, defaultValue: "0"),
        Knob(name: "about-you", takesValue: true, help:
            "the line that introduces the user in the first turn, in place "
            + "of the one built from Settings, System",
            scope: .diagnostic, defaultValue: ""),
        Knob(name: "today", takesValue: true, help:
            "the date and time the app takes for now, as 2026-11-03 or "
            + "2026-11-03T08:30, running on from launch; the first turn's "
            + "date line and the dates notes are stamped with follow it",
            scope: .diagnostic, defaultValue: ""),
        Knob(name: "memories-folder", takesValue: true, help:
            "the folder under Application Support the notes live in, so a "
            + "scripted run leaves the user's own notes alone",
            scope: .diagnostic, defaultValue: "memories.noindex"),
        Knob(name: "encoder-folder", takesValue: true, help:
            "the folder the memory encoder lives in, in place of encoder "
            + "under Application Support; a tool outside the app's "
            + "container names the container's",
            scope: .diagnostic, defaultValue: ""),
        Knob(name: "read-file", takesValue: true, help:
            "a file in the app's Caches folder the app attaches under UL "
            + "and sends at launch; repeatable, each in its own chat",
            scope: .diagnostic, defaultValue: ""),
        Knob(name: "read-prompt", takesValue: true, help:
            "the question sent with read-file, default a summary request",
            scope: .diagnostic, defaultValue: ""),
        Knob(name: "hear-file", takesValue: true, help:
            "a 16 kHz WAV in the app's Caches folder the app hears at "
            + "launch as if spoken into the microphone, through the speech "
            + "gate; repeatable, one turn each", scope: .diagnostic,
            defaultValue: ""),
        Knob(name: "tts-lang", takesValue: true, help:
            "the language tag the reading voice wraps a sentence in: na is "
            + "Supertonic's language-agnostic tag, or one of its 31 codes",
            scope: .experiment, defaultValue: "na"),
        Knob(name: "answer-tokens", takesValue: true, help:
            "the most content tokens an answer may run to, as the CLI's "
            + "-n; a scripted run with thinking off ends before the "
            + "universe does", scope: .diagnostic, defaultValue: ""),
        Knob(name: "context", takesValue: true, help:
            "the tokens a chat may hold; past three quarters of it the "
            + "oldest exchanges drop and the rest is laid again; empty is "
            + "the model's trained context", scope: .diagnostic,
            defaultValue: ""),
        Knob(name: "shift", takesValue: true, help:
            "exact | soft | off: how a full context drops its oldest "
            + "exchanges; soft keeps the recurrent state of a hybrid model "
            + "and moves the attention rows down in place, exact lays the "
            + "rest again, off drops nothing and ends the turn before its "
            + "prompt; empty is the model's own", scope: .experiment,
            defaultValue: ""),
        Knob(name: "judged-recall", takesValue: false, help:
            "when recall finds nothing, read yes or no off the prefill: is "
            + "the message about the memory itself, and does a near note "
            + "help; --no-judged-recall leaves recall to similarity alone",
            scope: .engine, defaultValue: "1"),
        Knob(name: "judge-cuts", takesValue: true, help:
            "the yes shares that count as yes, about-memory then note-helps",
            scope: .engine, defaultValue: "0.3,0.6"),
        Knob(name: "judge", takesValue: true, help:
            "a task file in the app's Caches folder; the app reads each "
            + "item's answer shares off the prefill at launch and logs them",
            scope: .diagnostic, defaultValue: ""),
        Knob(name: "prompt", takesValue: true, help:
            "a turn the app sends at launch, repeatable and in order; "
            + "'new' leaves the conversation, 'reopen' brings it back, "
            + "'think' taps the lightbulb, 'listen' taps the microphone, "
            + "'video', 'picture' and 'document' tap those sample cards; "
            + "'settings:models' opens Settings at a page, 'close' shuts it "
            + "and the sidebar, 'sidebar', 'chats', 'memories', 'trash', "
            + "'back', 'note', 'closenote', 'delete' and 'confirm' work the "
            + "sidebar, 'wait:3' pauses, and 'interrupt:4:Wait, stop.' "
            + "stops the answer 4 s into its voice and says that line",
            scope: .diagnostic, defaultValue: ""),
        Knob(name: "demo-ask-voice", takesValue: true, help:
            "a voice that reads each scripted prompt aloud before it is "
            + "sent; the script then waits for the spoken answer to end",
            scope: .diagnostic, defaultValue: ""),
        Knob(name: "demo-answer-voice", takesValue: true, help:
            "the voice that reads each scripted answer, for this launch "
            + "only; the saved voice and the speaker switch are untouched",
            scope: .diagnostic, defaultValue: ""),
        Knob(name: "demo-arm", takesValue: false, help:
            "store the scripted demo instead of running it; the next "
            + "launch, from the icon, runs it once with the recorder "
            + "already watching", scope: .diagnostic, defaultValue: "0"),
        Knob(name: "demo-system", takesValue: true, help:
            "the system prompt a scripted demo runs under, this launch "
            + "only; the saved one is untouched", scope: .diagnostic,
            defaultValue: ""),
        Knob(name: "demo-pause", takesValue: true, help:
            "seconds between a scripted prompt being read aloud and its "
            + "send, so a viewer can read it", scope: .diagnostic,
            defaultValue: "0"),
        Knob(name: "demo-capture", takesValue: false, help:
            "record the scripted demo's screen and sound on the phone "
            + "itself, to demo.mp4 in Caches; asks once for permission",
            scope: .diagnostic, defaultValue: "0"),
        Knob(name: "demo-mute", takesValue: false, help:
            "keep the speaker silent through a scripted demo; the sound "
            + "still goes to demo.wav, taken before the mixer",
            scope: .diagnostic, defaultValue: "0"),
        Knob(name: "demo-gap", takesValue: true, help:
            "seconds of silence between one scripted turn's spoken answer "
            + "and the next prompt", scope: .diagnostic, defaultValue: "0"),
        Knob(name: "reasoning-note", takesValue: true, help:
            "text injected before the </think> the reasoning budget forces, "
            + "so the cut reads as a decision rather than a truncation",
            scope: .experiment, defaultValue: "\n\nOkay, I am out of time "
                + "to think. Let me give the final answer based on what I "
                + "have worked out so far.\n"),
        Knob(name: "dry-multiplier", takesValue: true, help:
            "DRY repetition penalty a turn samples under when the model's "
            + "card sets none; 0 turns it off", scope: .experiment,
            defaultValue: "0.8"),
        Knob(name: "prompt-delay", takesValue: true, help:
            "seconds the prompt script waits before its first turn, the "
            + "time a person spends typing", scope: .diagnostic,
            defaultValue: "0"),
        Knob(name: "warm", takesValue: false, help:
            "page in what every token reads while the model loads; "
            + "--no-warm leaves the first prompt to fault it in",
            scope: .diagnostic, defaultValue: "1"),
        Knob(name: "model", takesValue: true, help:
            "the catalog name the app selects at launch, in place of the "
            + "one it remembers; a model that the memory of the device "
            + "does not offer is taken too", scope: .diagnostic,
            defaultValue: ""),
        Knob(name: "gather-hint", takesValue: true, help:
            "random | normal | sequential | willneed: the madvise a table "
            + "that a token reads one row of gets, as the per-layer "
            + "embedding of gemma", scope: .experiment,
            defaultValue: "random"),
        Knob(name: "download", takesValue: false, help:
            "start the download of the launch model with no tap on the "
            + "Download button, for a scripted run; terms that a model "
            + "asks for still wait for a person", scope: .diagnostic,
            defaultValue: "0"),
        Knob(name: "fetch", takesValue: true, help:
            "a catalog name whose download starts behind the chat after "
            + "the launch model loads, with no tap; repeatable",
            scope: .diagnostic, defaultValue: ""),
        Knob(name: "erase", takesValue: true, help:
            "a catalog name the app deletes from this device after the "
            + "launch model loads, before a fetch; repeatable",
            scope: .diagnostic, defaultValue: ""),
        Knob(name: "thermal", takesValue: true, help:
            "nominal | fair | serious | critical: the thermal state the GPU "
            + "gate paces by, in place of the device's",
            scope: .diagnostic, defaultValue: ""),
        Knob(name: "gpu-contender", takesValue: true, help:
            "background lanes that hammer the GPU on their own queue, to "
            + "provoke the interactivity abort a long buffer earns; 0 off, "
            + "8 at most", scope: .diagnostic, defaultValue: "0"),
        Knob(name: "resumable", takesValue: false, help:
            "keep every left conversation's state and its attachments' "
            + "soft tokens, so a saved chat reopens live; --no-resumable "
            + "keeps one state as before", scope: .experiment,
            defaultValue: "0"),
        Knob(name: "voice-pack", takesValue: true, help:
            "q4 | q8: the reading voice's weights, in place of the pack the "
            + "device's memory picks", scope: .diagnostic, defaultValue: ""),
        Knob(name: "xet", takesValue: false, help:
            "fetch a model as Xet chunks, in parallel and written in place; "
            + "off, the whole blob comes from the LFS bridge, which measured "
            + "faster", scope: .engine, defaultValue: "0"),
        Knob(name: "tensor", takesValue: false, help:
            "prefill through the Metal 4 tensor tile on an Apple10 GPU; "
            + "--no-tensor keeps the simdgroup tile", scope: .diagnostic,
            defaultValue: "1"),
        Knob(name: "exact-tiles", takesValue: false, help:
            "read a prompt through 32-bit tiles for Q8_0 and NVFP4 weights: "
            + "the values of the one-token kernels, at the speed of the "
            + "simdgroup tile; off, an Apple10 GPU takes the tensor tile "
            + "in reduced precision", scope: .engine, defaultValue: "0"),
        Knob(name: "unsupported-gpu", takesValue: false, help:
            "treat this GPU as below Apple family 6, to see the screen an "
            + "A12 device gets", scope: .diagnostic, defaultValue: "0"),
        Knob(name: "wipe", takesValue: false, help:
            "erase at launch every chat, note, park and attachment under "
            + "Application Support; the models and the voice and encoder "
            + "packs stay", scope: .diagnostic, defaultValue: "0"),
        Knob(name: "first-run", takesValue: false, help:
            "show the first-run screens at launch as if no model were on "
            + "this device; nothing is erased", scope: .diagnostic,
            defaultValue: "0"),
        Knob(name: "gpu-fault-rate", takesValue: true, help:
            "the fraction of command buffers reported as failed, drawn from "
            + "the --seed generator, to drive the retry and the cancel on a "
            + "cool device; 0 off, 1 fails every one",
            scope: .diagnostic, defaultValue: "0"),
        Knob(name: "q4-floor", takesValue: true, help:
            "the least softmax share of a token that the draft head of "
            + "Qwen4 drafts; the walk of a draft stops below it",
            scope: .diagnostic, defaultValue: "0.5"),
        Knob(name: "q4-at", takesValue: true, help:
            "tokens that --q4-profile lays before the chunk it profiles",
            scope: .diagnostic, defaultValue: "5"),
        Knob(name: "q4-loop", takesValue: false, help:
            "run the experts of a Qwen4 prompt one expert a product in "
            + "--q4-prefill, in place of the grouped tiles",
            scope: .diagnostic, defaultValue: "0"),
        Knob(name: "rounds", takesValue: true, help:
            "times that --q4-prefill repeats its prompt in one process",
            scope: .diagnostic, defaultValue: "1"),
        Knob(name: "wide-experts", takesValue: false, help:
            "run a product of 64 rows or fewer through the wide tensor "
            + "tile in the bench of Inkling, in place of the narrow one",
            scope: .diagnostic, defaultValue: "0"),
    ]

    private static let byName: [String: Knob] = {
        var out: [String: Knob] = [:]
        for knob in registry { out[knob.name] = knob }
        return out
    }()

    public static let arguments = ProcessInfo.processInfo.arguments

    public static func value(_ name: String) -> String? {
        parsed[name]
            ?? UserDefaults.standard.string(forKey: Flags.storeKey(name))
            ?? byName[name]?.defaultValue
    }

    public static func int(_ name: String) -> Int? {
        value(name).flatMap { text in Int(text) }
    }

    public static func values(_ name: String) -> [String] {
        var out: [String] = []
        var i = 1
        while i < arguments.count {
            let token = arguments[i]
            if token == "--" + name, i + 1 < arguments.count {
                out.append(arguments[i + 1])
                i += 1
            } else if token.hasPrefix("--" + name + "=") {
                out.append(String(token.dropFirst(name.count + 3)))
            }
            i += 1
        }
        return out
    }

    public static func double(_ name: String) -> Double? {
        value(name).flatMap { text in Double(text) }
    }

    public static func uint64(_ name: String) -> UInt64? {
        value(name).flatMap { text in UInt64(text) }
    }

    public static func truthy(_ text: String) -> Bool {
        !text.isEmpty && text != "0" && text.lowercased() != "false"
    }

    public static func on(_ name: String) -> Bool {
        Flags.truthy(value(name) ?? "")
    }

    public static func store(_ name: String, _ value: Bool) {
        UserDefaults.standard.set(value ? "1" : "0",
                                  forKey: Flags.storeKey(name))
    }

    private static func storeKey(_ name: String) -> String { "flag.\(name)" }

    public static let launched = Date()

    public static func day(_ text: String) -> Date? {
        let f = DateFormatter()
        f.locale = Locale(identifier: "en_US_POSIX")
        f.timeZone = TimeZone.current
        let shapes = ["yyyy-MM-dd'T'HH:mm", "yyyy-MM-dd"]
        return shapes.lazy.compactMap { shape in
            f.dateFormat = shape
            return f.date(from: text)
        }.first
    }

    public static let today: Date? = Flags.value("today").flatMap { text in
        Flags.day(text)
    }

    private final class Moved: @unchecked Sendable {
        private let lock = NSLock()
        private var start: (day: Date, at: Date)? = nil
        func set(_ day: Date) {
            lock.lock()
            start = (day, Date())
            lock.unlock()
        }
        var value: (day: Date, at: Date)? {
            lock.lock()
            defer { lock.unlock() }
            return start
        }
    }

    private static let moved = Moved()

    public static func moveToday(to day: Date) { moved.set(day) }

    public static func now() -> Date {
        let start = moved.value ?? today.map { day in (day, launched) }
        return start.map { day, at in
            day.addingTimeInterval(Date().timeIntervalSince(at))
        } ?? Date()
    }

    public static func todayLine(_ at: Date = Flags.now()) -> String {
        let f = DateFormatter()
        f.locale = Locale(identifier: "en_US_POSIX")
        f.dateFormat = "EEEE, d MMMM yyyy, h:mm a"
        return "It is " + f.string(from: at) + " for me now."
    }

    public static var given: String {
        arguments.dropFirst().joined(separator: " ")
    }

    // argv cannot change while the process runs, so it is read once, lock-free.
    private static let parsed: [String: String] = {
        var out: [String: String] = [:]
        var i = 1
        while i < arguments.count {
            let token = arguments[i]
            var consumed = 1
            if token.hasPrefix("--") {
                let body = String(token.dropFirst(2))
                if let cut = body.firstIndex(of: "=") {
                    out[String(body[..<cut])] =
                        String(body[body.index(after: cut)...])
                } else if body.hasPrefix("no-") {
                    out[String(body.dropFirst(3))] = "0"
                } else if let knob = byName[body], knob.takesValue,
                          i + 1 < arguments.count,
                          !arguments[i + 1].hasPrefix("--") {
                    out[body] = arguments[i + 1]
                    consumed = 2
                } else {
                    out[body] = "1"
                }
            }
            i += consumed
        }
        return out
    }()

}
