import Chat
import Foundation
import LLM

@MainActor @Observable final class ModelShelf {

    private(set) var revision = 0
    @ObservationIgnored private var counted: (revision: Int, count: Int)?
    @ObservationIgnored private var offer:
        (revision: Int, unlocked: Bool, names: [String])?
    @ObservationIgnored private var held:
        (revision: Int, used: String, names: [String])?

    func changed() { revision += 1 }

    func holds(_ name: String) -> Bool { Session.isOnDisk(name) }

    var count: Int {
        let out: Int
        if let counted, counted.revision == revision {
            out = counted.count
        } else {
            out = Models.downloaded.count
            counted = (revision, out)
        }
        return out
    }

    func offered(unlocked: Bool) -> [String] {
        let out: [String]
        if let offer, offer.revision == revision,
           offer.unlocked == unlocked {
            out = offer.names
        } else {
            out = Models.offered(unlocked: unlocked)
            offer = (revision, unlocked, out)
        }
        return out
    }

    func installed(using name: String) -> [String] {
        let out: [String]
        if let held, held.revision == revision, held.used == name {
            out = held.names
        } else {
            out = Models.cards(Models.all, using: name).filter { one in
                holds(one)
            }
            held = (revision, name, out)
        }
        return out
    }

}
