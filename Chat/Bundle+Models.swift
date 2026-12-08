import Foundation
import LLM

public var installedGB: Int {
    Int((ProcessInfo.processInfo.physicalMemory + (1 << 29)) >> 30)
}

#if DEBUG
public let debugBuild = true
#else
public let debugBuild = false
#endif

public extension Bundle {

    private static let store: URL = {
        let fm = FileManager.default
        let support = (try? fm.url(for: .applicationSupportDirectory,
                                   in: .userDomainMask, appropriateFor: nil,
                                   create: true))
            ?? fm.temporaryDirectory
        return support.appendingPathComponent("models", isDirectory: true)
    }()

    static func modelStore() -> URL { store }

    static var appName: String {
        (Bundle.main.object(forInfoDictionaryKey: "CFBundleDisplayName")
            as? String)
            ?? (Bundle.main.object(forInfoDictionaryKey: "CFBundleName")
                as? String)
            ?? "ChatOKF"
    }

}

public enum Models {

    private static func gemmaRung(_ gb: Int) -> String? {
        let out: String?
        switch gb {
        case ..<4: out = nil
        case ..<7: out = "gemma-4-E2B"
        default: out = e4b
        }
        return out
    }

    public static var every: [String] {
        isOS
            ? ["gemma-4-E2B", "gemma-4-E4B",
               "Qwen3.5-2B", "Qwen3.5-4B", "Ternary-Bonsai-1.7B",
               "Ternary-Bonsai-2-2B", "Ternary-Bonsai-2-4B",
               "Ternary-Bonsai-2-9B"]
            : ["Qwen3.5-4B", "Qwen3.5-9B",
               "Qwen3.8-27B-IQ1_S", "Qwen3.8-27B-IQ2_XXS",
               "Qwen3.8-27B-IQ3_XXS", "Qwen3.8-27B-IQ4_XS",
               "Qwen3.8-27B-Q4_K_S",
               "Ternary-Bonsai-27B", "Ternary-Bonsai-1.7B",
               "Ternary-Bonsai-2-2B", "Ternary-Bonsai-2-4B",
               "Ternary-Bonsai-2-9B", "Ternary-Bonsai-2-27B",
               "Ternary-Bonsai-2.5-27B", inkling,
               "gemma-4-E2B", "gemma-4-E4B", "gemma-4-12B"]
    }

    public static var downloaded: Set<String> {
        var out: Set<String> = []
        for name in every {
            if let dir = ModelCatalog.localSet(name, in: Bundle.modelStore()),
               ModelCatalog.isComplete(dir) {
                out.insert(name)
            }
        }
        return out
    }

    public static var all: [String] {
        let gb = installedGB
        var band: Set<String> = []
        if isOS {
            if let rung = gemmaRung(gb) { band.insert(rung) }
            if gb >= 7 { band.insert("Ternary-Bonsai-2-4B") }
            if gb >= 7 { band.insert("Ternary-Bonsai-2-9B") }
            if gb <= 4 { band.insert("Ternary-Bonsai-2-2B") }
        } else {
            if gb >= 8 { band.insert("Ternary-Bonsai-2-4B") }
            if gb >= 8 { band.insert("Ternary-Bonsai-2-9B") }
            if gb >= 9 { band.insert("Ternary-Bonsai-2.5-27B") }
            band.insert(fallback)
            if gb >= 8 { band.insert(e4b) }
            if gb >= 16 { band.insert("gemma-4-12B") }
            if gb >= inklingFloor { band.insert(inkling) }
        }
        let keep = band.union(downloaded)
        return every.filter { name in keep.contains(name) }
    }

    public static func offered(unlocked: Bool) -> [String] {
        unlocked ? every : all
    }

    public static var supported: Bool {
        !all.isEmpty && MetalContext.supported
    }

    public static let fallback = "Ternary-Bonsai-2-2B"

    static let simple: Set<String> = ["Ternary-Bonsai-1.7B"]

    static let unjudged: Set<String> = ["Ternary-Bonsai-1.7B", "Qwen3.5-2B",
                                        "Ternary-Bonsai-2-2B"]

    static let softShift: Set<String> = [
        "Qwen3.5-4B", "Qwen3.5-9B", "Ternary-Bonsai-2-4B",
        "Ternary-Bonsai-2-9B", "Ternary-Bonsai-2-27B",
        "Ternary-Bonsai-2.5-27B",
    ]

    public static func shift(_ name: String) -> ChatSession.ShiftMode {
        ChatSession.ShiftMode(rawValue: Flags.value("shift") ?? "")
            ?? (softShift.contains(name) ? .soft : .off)
    }

    public static var offersNoteTools: Bool { Flags.on("note-tools") }

    public static func alwaysThinks(_ name: String) -> Bool {
        name == inkling
    }

    public static func isSimple(_ name: String) -> Bool {
        simple.contains(name)
    }

    public static func judges(_ name: String) -> Bool {
        !unjudged.contains(name) && Flags.on("judged-recall")
    }

    public static let shown: [String] = [
        "Ternary-Bonsai-2.5-27B", "Ternary-Bonsai-2-9B",
        "Ternary-Bonsai-2-4B", "Ternary-Bonsai-2-2B", inkling,
        "gemma-4-12B", e4b, e2b,
    ]

    public static var start: String {
        let list = all
        return shown.first { name in list.contains(name) }
            ?? (list.contains(fallback) ? fallback : (list.first ?? fallback))
    }

    public static func cards(_ offered: [String],
                             using: String = "") -> [String] {
        let known = shown.filter { name in offered.contains(name) }
        return known + offered.filter { name in
            !shown.contains(name) && name == using
        }
    }

    public static func beyond(_ offered: [String]) -> [String] {
        shown.filter { name in
            !offered.contains(name) && (isOS || name != e2b)
        }.sorted { a, b in
            (ModelCatalog.source(a)?.bytes ?? 0)
                < (ModelCatalog.source(b)?.bytes ?? 0)
        }
    }

    public static func blurb(_ name: String) -> String {
        let out: String
        switch name {
        case "Ternary-Bonsai-2.5-27B":
            out = "The most capable. Deep reasoning for hard questions."
        case "Ternary-Bonsai-2-9B":
            out = "A good balance of speed and depth."
        case "Ternary-Bonsai-2-4B":
            out = "Fast answers and a small download."
        case "Ternary-Bonsai-2-2B":
            out = "Quick everyday answers. The lightest."
        case inkling:
            out = "Thinks before every answer. Quick in long conversations."
        case "gemma-4-12B":
            out = "Understands pictures, sound and video. The most thorough."
        case e4b:
            out = "Understands pictures, sound and video."
        case e2b:
            out = "Understands pictures and sound. Light."
        default:
            out = "An earlier model, kept on this device."
        }
        return out
    }

    public static let inkling = "Inkling-2-Mini"
    static let inklingFloor = 24
    private static let e2b = "gemma-4-E2B"
    private static let e4b = "gemma-4-E4B"

    private static func family(_ name: String) -> String {
        var out = name
        if name.hasPrefix("Qwen3.8-27B") { out = "Qwen3.8-27B" }
        if name.hasSuffix(mtp) { out = String(name.dropLast(mtp.count)) }
        return out
    }

    private static let mtp = "-MTP"

    private static func variant(_ name: String) -> String? {
        let out: String?
        switch name {
            case "Qwen3.8-27B-IQ1_S": out = "1-bit"
            case "Qwen3.8-27B-IQ2_XXS": out = "2-bit"
            case "Qwen3.8-27B-IQ3_XXS": out = "3-bit"
            case "Qwen3.8-27B-IQ4_XS": out = "4-bit IQ"
            case "Qwen3.8-27B-Q4_K_S": out = "4-bit K"
            default: out = name.hasSuffix(mtp) ? "MTP" : nil
        }
        return out
    }

    public static func display(_ name: String) -> String {
        var out = name
        switch name {
            case "Qwen3.5-2B": out = "Qwen3.5 2B"
            case "Qwen3.5-4B": out = "Qwen3.5 4B"
            case "Qwen3.5-9B": out = "Qwen3.5 9B"
            case "Qwen3.8-27B-IQ1_S", "Qwen3.8-27B-IQ2_XXS",
                 "Qwen3.8-27B-IQ3_XXS", "Qwen3.8-27B-IQ4_XS",
                 "Qwen3.8-27B-Q4_K_S": out = "Qwen3.8 27B"
            case "Ternary-Bonsai-27B": out = "Bonsai 27B"
            case "Ternary-Bonsai-1.7B": out = "Bonsai 1.7B"
            case "Ternary-Bonsai-2-2B": out = "Bonsai2 2B"
            case "Ternary-Bonsai-2-4B": out = "Bonsai2 4B"
            case "Ternary-Bonsai-2-9B": out = "Bonsai2 9B"
            case "Ternary-Bonsai-2-27B": out = "Bonsai2 27B"
            case "Ternary-Bonsai-2.5-27B": out = "Bonsai2.5 27B"
            case inkling: out = "Inkling"
            case "gemma-4-E2B", "gemma-4-E2B-MTP": out = "Gemma E2B"
            case "gemma-4-E4B", "gemma-4-E4B-MTP": out = "Gemma E4B"
            case "gemma-4-12B", "gemma-4-12B-MTP": out = "Gemma 12B"
            default: out = name
        }
        return out
    }

    public static func qualified(_ name: String) -> String {
        var out = display(name)
        if let tag = variant(name) { out += " " + tag }
        return out
    }

    public static func display(_ name: String,
                               among visible: [String]) -> String {
        let kin = visible.filter { other in
            family(other) == family(name)
        }
        return kin.count > 1 ? qualified(name) : display(name)
    }

}
