enum VoiceTalk: Equatable {

    case closed
    case opening
    case listening(since: Double, misses: Int)
    case waiting(misses: Int, quiet: Double?)
    case speaking(misses: Int)
    case pausing(misses: Int, ended: Double, quiet: Double?)
    case apologizing(misses: Int, quiet: Double?)

    struct Look: Equatable {
        var at: Double
        var heardAt: Double?
        var hearing = false
        var free = true
        var sounding = false
        var engaged = false
        var idle = true
    }

    enum Event: Equatable {
        case wished
        case opened(at: Double, idle: Bool)
        case refused
        case tick(Look)
        case sendTapped
        case finished(spoke: Bool, free: Bool)
        case typed(words: Bool)
        case understood
        case missed
        case barged(at: Double, sending: Bool)
        case tapped
        case ended
        case lost
    }

    enum Note: Equatable { case micOff, nothingSaid, oneMoment }

    enum Effect: Equatable {
        case open, withdraw, close
        case finishWords, deafen, send
        case watch, unwatch, decline
        case interrupt, hush, hear, phrases
        case apologize, typedNext
        case note(Note)
    }

    typealias Step = (state: VoiceTalk, effects: [Effect])

    static let endOfTurnSilence = 1.5
    static let conversationIdle = 60.0
    static let soundGap = 1.0
    static let missesAllowed = 3
    static let voiceCeiling = 20.0

    private static let off: Step = (.closed, [.close, .note(.micOff)])

    var conversing: Bool {
        let out: Bool
        switch self {
        case .closed, .opening: out = false
        case .listening, .waiting, .speaking, .pausing, .apologizing:
            out = true
        }
        return out
    }

    var listening: Bool {
        let out: Bool
        switch self {
        case .listening: out = true
        case .closed, .opening, .waiting, .speaking, .pausing, .apologizing:
            out = false
        }
        return out
    }

    private var misses: Int {
        let out: Int
        switch self {
        case .closed, .opening: out = 0
        case .listening(_, let misses), .waiting(let misses, _),
             .speaking(let misses), .pausing(let misses, _, _),
             .apologizing(let misses, _):
            out = misses
        }
        return out
    }

    private var quiet: Double? {
        let out: Double?
        switch self {
        case .closed, .opening, .listening, .speaking: out = nil
        case .waiting(_, let quiet), .pausing(_, _, let quiet),
             .apologizing(_, let quiet):
            out = quiet
        }
        return out
    }

    private var watched: Bool {
        let out: Bool
        switch self {
        case .speaking, .pausing: out = true
        case .closed, .opening, .listening, .waiting, .apologizing:
            out = false
        }
        return out
    }

    private var forgiven: VoiceTalk {
        let out: VoiceTalk
        switch self {
        case .closed, .opening: out = self
        case .listening(let since, _): out = .listening(since: since,
                                                        misses: 0)
        case .waiting(_, let quiet): out = .waiting(misses: 0, quiet: quiet)
        case .speaking: out = .speaking(misses: 0)
        case .pausing(_, let ended, let quiet):
            out = .pausing(misses: 0, ended: ended, quiet: quiet)
        case .apologizing(_, let quiet):
            out = .apologizing(misses: 0, quiet: quiet)
        }
        return out
    }

    static func next(_ state: VoiceTalk, _ event: Event) -> Step {
        let out: Step
        switch state {
        case .closed: out = closed(event)
        case .opening: out = opening(event)
        case .listening(let since, _): out = listening(state, since, event)
        case .waiting, .speaking, .pausing, .apologizing:
            out = away(state, event)
        }
        return out
    }

    private static func closed(_ event: Event) -> Step {
        let out: Step
        switch event {
        case .wished: out = (.opening, [.open])
        case .opened, .refused, .tick, .sendTapped, .finished, .typed,
             .understood, .missed, .barged, .tapped, .ended, .lost:
            out = (.closed, [])
        }
        return out
    }

    private static func opening(_ event: Event) -> Step {
        let out: Step
        switch event {
        case .opened(let at, let idle):
            out = idle ? (.listening(since: at, misses: 0), [.phrases])
                : (.waiting(misses: 0, quiet: nil), [.deafen])
        case .refused: out = (.closed, [])
        case .tapped: out = (.opening, [.withdraw, .note(.micOff)])
        case .ended: out = (.opening, [.withdraw])
        case .wished, .tick, .sendTapped, .finished, .typed, .understood,
             .missed, .barged, .lost:
            out = (.opening, [])
        }
        return out
    }

    private static func listening(_ state: VoiceTalk, _ since: Double,
                                  _ event: Event) -> Step {
        let sent = VoiceTalk.waiting(misses: state.misses, quiet: nil)
        let out: Step
        switch event {
        case .tick(let look): out = heard(state, since, look)
        case .sendTapped: out = (state, [.finishWords])
        case .finished(let spoke, let free):
            if !spoke {
                out = (state, [.note(.nothingSaid)])
            } else if !free {
                out = (state, [.note(.oneMoment)])
            } else {
                out = (sent, [.deafen, .send])
            }
        case .typed(let words):
            out = (sent, words ? [.deafen, .send] : [.deafen])
        case .understood: out = (state.forgiven, [])
        case .missed: out = missed(state, [.deafen])
        case .tapped, .ended, .lost: out = over(state, event)
        case .wished, .opened, .refused, .barged: out = (state, [])
        }
        return out
    }

    private static func heard(_ state: VoiceTalk, _ since: Double,
                              _ look: Look) -> Step {
        let out: Step
        if look.hearing {
            out = (state, [])
        } else if let last = look.heardAt {
            let sends = look.free && look.at - last >= endOfTurnSilence
            out = (state, sends ? [.finishWords] : [])
        } else if look.at - since >= conversationIdle {
            out = off
        } else {
            out = (state, [])
        }
        return out
    }

    private static func away(_ state: VoiceTalk, _ event: Event) -> Step {
        let out: Step
        switch event {
        case .tick(let look): out = followed(state, look)
        case .understood: out = (state.forgiven, [])
        case .missed: out = missed(state, state.watched ? [.unwatch] : [])
        case .barged(let at, let sending):
            if sending {
                out = (state, state.watched ? [.decline]
                                            : [.decline, .unwatch])
            } else {
                out = (.listening(since: at, misses: state.misses),
                       [.interrupt, .phrases])
            }
        case .tapped, .ended, .lost: out = over(state, event)
        case .wished, .opened, .refused, .sendTapped, .finished, .typed:
            out = (state, [])
        }
        return out
    }

    private static func followed(_ state: VoiceTalk, _ look: Look) -> Step {
        let quiet = look.sounding || !look.idle ? nil : state.quiet ?? look.at
        let stuck = look.engaged
            && quiet.map { since in look.at - since >= voiceCeiling } == true
        var out = voiced(state, look, quiet)
        if look.idle && (stuck || !look.engaged) {
            out = (.listening(since: look.at, misses: state.misses),
                   out.effects + (stuck ? [.hush] : []) + [.hear, .phrases])
        }
        return out
    }

    private static func voiced(_ state: VoiceTalk, _ look: Look,
                               _ quiet: Double?) -> Step {
        let out: Step
        switch state {
        case .closed, .opening, .listening: out = (state, [])
        case .waiting(let misses, _):
            out = look.sounding ? (.speaking(misses: misses), [.watch])
                : (.waiting(misses: misses, quiet: quiet), [])
        case .speaking(let misses):
            out = (look.sounding ? state
                : .pausing(misses: misses, ended: look.at, quiet: quiet), [])
        case .pausing(let misses, let ended, _):
            let long = look.at - ended >= soundGap
            if look.sounding {
                out = (.speaking(misses: misses), long ? [.watch] : [])
            } else if long {
                out = (.waiting(misses: misses, quiet: quiet), [.unwatch])
            } else {
                out = (.pausing(misses: misses, ended: ended, quiet: quiet),
                       [])
            }
        case .apologizing(let misses, _):
            out = (look.idle ? .apologizing(misses: misses, quiet: quiet)
                : .waiting(misses: misses, quiet: nil), [])
        }
        return out
    }

    private static func missed(_ state: VoiceTalk,
                               _ first: [Effect]) -> Step {
        let misses = state.misses + 1
        return misses >= missesAllowed ? off
            : (.apologizing(misses: misses, quiet: nil), first + [.apologize])
    }

    private static func over(_ state: VoiceTalk, _ event: Event) -> Step {
        let out: Step
        switch event {
        case .tapped:
            out = (.closed, [.close, .typedNext, .note(.micOff)])
        case .ended: out = (.closed, [.close])
        case .lost: out = off
        case .wished, .opened, .refused, .tick, .sendTapped, .finished,
             .typed, .understood, .missed, .barged:
            out = (state, [])
        }
        return out
    }
}
