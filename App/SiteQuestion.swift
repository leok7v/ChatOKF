import Chat
import Foundation
import LLM

@MainActor @Observable final class SiteQuestion: SiteAsker {

    static let scriptedDelay = 0.5

    private(set) var site: String?
    private(set) var page = ""
    private(set) var cargo: String?
    @ObservationIgnored var scripted = Sites.scripted
    @ObservationIgnored var handsFree: () -> Bool = { false }
    @ObservationIgnored var chat: () -> [Message] = { [] }
    @ObservationIgnored private var waiting:
        CheckedContinuation<SiteAnswer, Never>?
    @ObservationIgnored private var ticket = 0

    func answer(for site: String, page: String,
                cargo: String? = nil) async -> SiteAnswer {
        let out: SiteAnswer
        if handsFree() && scripted == nil {
            out = .deny
        } else {
            press(.deny)
            ticket += 1
            let mine = ticket
            out = await withTaskCancellationHandler {
                await withCheckedContinuation { reply in
                    waiting = reply
                    self.page = page
                    self.cargo = cargo
                    self.site = site
                    if Task.isCancelled { press(.deny) } else { script(mine) }
                }
            } onCancel: {
                Task { @MainActor in self.press(.deny, for: mine) }
            }
        }
        return out
    }

    func typed(_ page: String) async -> Bool {
        chat().contains { m in m.fromUser && Sites.typed(page, in: m.text) }
    }

    func cargo(of page: String) async -> String? {
        let all = chat()
        let address = Sites.bare(page)
        let given = all.filter { m in m.fromUser }
        let results = all.flatMap { m in m.toolRounds }
            .compactMap { round in round.result }
        let seen = (given.map { m in m.laid } + results)
            .contains { text in text.contains(address) }
        return seen ? nil : Sites.cargo(
            of: page, own: given.flatMap { m in [m.laid, m.text] },
            asked: given.last?.text ?? "")
    }

    func script(step: String) {
        if step == "reset" {
            Sites.reset()
        } else {
            scripted = SiteAnswer(rawValue: step) ?? .deny
        }
    }

    private func script(_ mine: Int) {
        if let scripted {
            Task {
                try? await Task.sleep(for: .seconds(Self.scriptedDelay))
                press(scripted, for: mine)
            }
        }
    }

    private func press(_ answer: SiteAnswer, for mine: Int) {
        if mine == ticket { press(answer) }
    }

    func press(_ answer: SiteAnswer) {
        let reply = waiting
        waiting = nil
        site = nil
        reply?.resume(returning: answer)
    }
}
