import Foundation
import LLM

public var installedGB: Int { Machine.gigabytes }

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

    public static func known(phone: Bool) -> [String] {
        rows.filter { row in
            phone ? row.phone != nil || row.keptPhone
                  : row.mac != nil || row.keptMac
        }.map { row in row.name }
    }

    public static func band(gb: Int, phone: Bool,
                            trials: Bool = false) -> Set<String> {
        band(gb: gb, phone: phone, trials: trials, of: rows)
    }

    static func band(gb: Int, phone: Bool, trials: Bool,
                     of rows: [Card]) -> Set<String> {
        Set(rows.filter { row in
            (trials || !row.trial)
                && (phone ? row.phone?.contains(gb) ?? false
                          : row.mac.map { least in gb >= least } ?? false)
        }.map { row in row.name })
    }

    public static var trials: Bool {
        get { UserDefaults.standard.bool(forKey: "experimental") }
        set { UserDefaults.standard.set(newValue, forKey: "experimental") }
    }

    public static var every: [String] { known(phone: isOS) }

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

    public struct Offer: Equatable {
        public let tier: [String]
        public let held: [String]
        public let listed: [String]
        public let hidden: [String]
    }

    public static func outgrows(_ name: String, gb: Int,
                                phone: Bool) -> Bool {
        let card = cards[name]
        return ((phone ? card?.phone?.lowerBound : card?.mac) ?? 0) > gb
    }

    public static func offer(gb: Int, phone: Bool, trials: Bool,
                             held: Set<String>) -> Offer {
        let tier = band(gb: gb, phone: phone, trials: trials)
        let large = held.subtracting(tier).filter { name in
            !trials && outgrows(name, gb: gb, phone: phone)
        }
        let keep = tier.union(held).subtracting(large)
        let known = known(phone: phone)
        return Offer(tier: known.filter { name in tier.contains(name) },
                     held: known.filter { name in held.contains(name) },
                     listed: known.filter { name in keep.contains(name) },
                     hidden: known.filter { name in large.contains(name) })
    }

    public static var offer: Offer {
        offer(gb: installedGB, phone: isOS, trials: trials, held: downloaded)
    }

    public static var all: [String] { offer.listed }

    public static var kept: Set<String> {
        let now = offer
        return Set(now.listed).union(now.held)
    }

    public static let oversize = "Needs more memory than this device has. "
        + "The system can end the app."

    public static func caution(_ name: String, gb: Int = installedGB,
                               phone: Bool = isOS) -> String? {
        outgrows(name, gb: gb, phone: phone) ? oversize : nil
    }

    public static func fitting(_ listed: [String], gb: Int = installedGB,
                               phone: Bool = isOS) -> [String] {
        listed.filter { name in !outgrows(name, gb: gb, phone: phone) }
    }

    public static func offered(unlocked: Bool) -> [String] {
        unlocked ? every : all
    }

    public static var supported: Bool {
        !all.isEmpty && MetalContext.supported
    }

    public static let fallback = "Ternary-Bonsai-2-2B"

    struct Card {
        let name: String
        let display: String
        var variant: String? = nil
        var blurb = Models.earlier
        var trial = false
        var phone: ClosedRange<Int>? = nil
        var mac: Int? = nil
        var keptPhone = false
        var keptMac = false
    }

    static let earlier = "An earlier model, kept on this device."

    static let rows: [Card] = [
        Card(name: "Ternary-Bonsai-2.5-27B", display: "Bonsai2.5 27B",
             blurb: "The most capable. Deep reasoning for hard questions.",
             mac: 9),
        Card(name: "Ternary-Bonsai-2-9B", display: "Bonsai2 9B",
             blurb: "A good balance of speed and depth.",
             phone: 7...Int.max, mac: 8),
        Card(name: "Ternary-Bonsai-2-4B", display: "Bonsai2 4B",
             blurb: "Fast answers and a small download.",
             phone: 7...Int.max, mac: 8),
        Card(name: fallback, display: "Bonsai2 2B",
             blurb: "Quick everyday answers. The lightest.", phone: 0...4,
             mac: 0),
        Card(name: ModelTraits.inkling, display: "Inkling",
             blurb: "Thinks before every answer. Quick in long "
                 + "conversations.", mac: 24),
        Card(name: "Qwen4-35B-A3B", display: "Qwen4 35B",
             blurb: "Reads text, pictures and video. The largest, for a "
                 + "Mac with much memory.", mac: 48),
        Card(name: ModelTraits.glimmer, display: "Glimmer",
             blurb: "Thinks before every answer. Reads pictures and video.",
             mac: 32),
        Card(name: "gemma-4-31B", display: "Gemma 31B",
             blurb: "Understands pictures and video. Careful and slow.",
             mac: 32),
        Card(name: "gemma-4-26B-A4B", display: "Gemma 26B",
             blurb: "Understands pictures and video. Quick for its size.",
             mac: 24),
        Card(name: "gemma-4-12B", display: "Gemma 12B",
             blurb: "Understands pictures, sound and video. The most "
                 + "thorough.", mac: 16),
        Card(name: e4b, display: "Gemma E4B",
             blurb: "Understands pictures, sound and video.",
             phone: 7...Int.max, mac: 8),
        Card(name: e2b, display: "Gemma E2B",
             blurb: "Understands pictures and sound. Light.", phone: 4...6,
             keptMac: true),
        Card(name: "Qwen3.5-2B", display: "Qwen3.5 2B",
             keptPhone: true),
        Card(name: "Qwen3.5-4B", display: "Qwen3.5 4B",
             keptPhone: true, keptMac: true),
        Card(name: "Qwen3.5-9B", display: "Qwen3.5 9B",
             keptMac: true),
        Card(name: "Qwen3.8-27B-IQ1_S", display: "Qwen3.8 27B",
             variant: "1-bit", keptMac: true),
        Card(name: "Qwen3.8-27B-IQ2_XXS", display: "Qwen3.8 27B",
             variant: "2-bit", keptMac: true),
        Card(name: "Qwen3.8-27B-IQ3_XXS", display: "Qwen3.8 27B",
             variant: "3-bit", keptMac: true),
        Card(name: "Qwen3.8-27B-IQ4_XS", display: "Qwen3.8 27B",
             variant: "4-bit IQ", keptMac: true),
        Card(name: "Qwen3.8-27B-Q4_K_S", display: "Qwen3.8 27B",
             variant: "4-bit K", keptMac: true),
        Card(name: "Ternary-Bonsai-27B", display: "Bonsai 27B",
             keptMac: true),
        Card(name: "Ternary-Bonsai-1.7B", display: "Bonsai 1.7B",
             keptPhone: true, keptMac: true),
        Card(name: "Ternary-Bonsai-2-27B", display: "Bonsai2 27B",
             keptMac: true),
        Card(name: "gemma-4-E2B-MTP", display: "Gemma E2B"),
        Card(name: "gemma-4-E4B-MTP", display: "Gemma E4B"),
        Card(name: "gemma-4-12B-MTP", display: "Gemma 12B"),
    ]

    static let cards: [String: Card] = Dictionary(
        uniqueKeysWithValues: rows.map { row in (row.name, row) })

    public static let shown: [String] = rows.filter { row in
        row.phone != nil || row.mac != nil
    }.map { row in row.name }

    public static var offersNoteTools: Bool { Flags.on("note-tools") }

    public static func alwaysThinks(_ name: String) -> Bool {
        ModelTraits.of(name).thinks
    }

    public static func isSimple(_ name: String) -> Bool {
        ModelTraits.of(name).simple
    }

    public static func isBrief(_ name: String) -> Bool {
        ModelTraits.of(name).brief
    }

    public static func judges(_ name: String) -> Bool {
        ModelTraits.of(name).judges && Flags.on("judged-recall")
    }

    public static var start: String {
        let list = fitting(all)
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
                && (trials || cards[name]?.trial != true)
        }.sorted { a, b in
            (ModelCatalog.source(a)?.bytes ?? 0)
                < (ModelCatalog.source(b)?.bytes ?? 0)
        }
    }

    public static func blurb(_ name: String) -> String {
        cards[name]?.blurb ?? earlier
    }

    private static let e2b = "gemma-4-E2B"
    private static let e4b = "gemma-4-E4B"

    public static func family(_ name: String) -> String {
        ModelTraits.of(name).family
    }

    private static func variant(_ name: String) -> String? {
        cards[name]?.variant
            ?? (ModelTraits.of(name).headOf == nil ? nil : "MTP")
    }

    public static func display(_ name: String) -> String {
        cards[name]?.display ?? name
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
