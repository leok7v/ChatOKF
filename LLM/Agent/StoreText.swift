import Foundation

package enum StoreText {

    package static func flags(_ concept: Concept) -> String {
        var out = concept.isStale ? " [stale]" : ""
        if concept.status == "deprecated" { out += " [deprecated]" }
        if concept.trust != .unverified {
            out += " [" + concept.trust.rawValue + "]"
        }
        return out
    }

    package static func line(_ store: Store, _ hit: Hit) -> String {
        var flags = flags(hit.concept)
        if !hit.terms.isEmpty {
            flags += " [" + hit.terms.joined(separator: " ") + "]"
        }
        if !store.relevant(hit) { flags += " [unrelated]" }
        var out = String(format: "%@  %.3f%@\n", hit.concept.id,
                         hit.relevance, flags)
        out += "  " + hit.concept.title + "\n"
        if !hit.concept.description.isEmpty {
            out += "  " + hit.concept.description + "\n"
        }
        return out
    }

    package static func advice(_ store: Store, _ id: String) -> String {
        var out = ""
        if let report = store.report(for: id) {
            if !report.strayArea.isEmpty {
                out += "note: its content sits nearest "
                out += report.strayArea + "/, not "
                out += Store.area(of: id) + "/\n"
            }
            if !report.candidates.isEmpty {
                out += "consider linking: "
                out += report.candidates.joined(separator: " ") + "\n"
            }
        }
        return out
    }

    package static func saved(_ store: Store, id: String,
                              existed: Bool) -> String {
        var out = "\(existed ? "updated" : "created") \(id)"
            + "  (\(store.concepts.count) concepts,"
            + " re-embedded \(store.embeddedCount))\n"
        out += advice(store, id)
        return out
    }

    package static func retired(_ store: Store, id: String,
                        referrers: [String]) -> String {
        let live = store.concepts.filter { concept in
            !concept.isDeprecated
        }.count
        var out = "retired \(id)  (\(live) live concepts)\n"
        if !referrers.isEmpty {
            out += "still linking to it, and still resolving: "
            out += referrers.joined(separator: " ") + "\n"
        }
        return out
    }
}
