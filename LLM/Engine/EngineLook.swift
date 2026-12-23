import Foundation

package enum EngineLook {
    case profile([Int32])
    case headProfile(anchor: Int32, count: Int)
    case host
    case scores([Int32], all: Bool)
    case hidden(Int32)
    case headDraft(anchor: Int32, count: Int)
    case prefill([Int32], chunk: Int)
}

package struct EngineSeen {
    package var rows: [ProfileRow] = []
    package var logits: [[Float]] = []
    package var hidden: [Float] = []
    package var ids: [Int32] = []
}

package protocol Looked: Loom {
    func look(_ at: EngineLook) -> EngineSeen?
}

package struct InklingSettings {
    package var batch: Int?
    package var tensors: Bool?
    package var narrows: Bool?
    package var narrowed: Int?
    package var floor: Float?

    package init() {}

    package static var drafting: InklingSettings {
        var out = InklingSettings()
        out.floor = InklingChat.headFloor
        out.narrowed = MetalEnc.narrowMax
        return out
    }
}

private func spent(_ ms: [String: Double]) -> EngineSeen {
    EngineSeen(rows: ms.sorted { a, b in a.key < b.key }.map { name, ms in
        ProfileRow(kernel: name, tensor: "", bytes: 0, ms: ms)
    })
}

extension QwenMetalEngine: Looked {
    package func look(_ at: EngineLook) -> EngineSeen? {
        var out: EngineSeen? = nil
        switch at {
        case .profile(let ids):
            if ids.count == 1 {
                out = EngineSeen(rows: profileDecode(ids[0]))
            }
        case .hidden(let token):
            let row = forward(token: Int(token), pos: pos)
            out = EngineSeen(logits: [logits(row)],
                             hidden: Array(row.f32(cfg.nEmbd)))
        case .prefill(let ids, let chunk):
            out = EngineSeen(ids: [prefillBatch(ids, chunk: chunk)])
        case .headProfile, .host, .scores, .headDraft:
            out = nil
        }
        return out
    }
}

extension Qwen4MetalEngine: Looked {
    package func look(_ at: EngineLook) -> EngineSeen? {
        let out: EngineSeen?
        switch at {
        case .profile(let ids):
            out = EngineSeen(rows: profiled(ids))
        case .host:
            out = spent(hostMs)
            clearHost()
        case .headProfile, .scores, .hidden, .headDraft, .prefill:
            out = nil
        }
        return out
    }
}

extension MuseMetalEngine: Looked {
    package func look(_ at: EngineLook) -> EngineSeen? {
        let out: EngineSeen?
        switch at {
        case .profile(let ids):
            out = EngineSeen(rows: profiled(ids))
        case .headProfile, .host, .scores, .hidden, .headDraft, .prefill:
            out = nil
        }
        return out
    }
}

extension InklingMetal: Looked {
    package func look(_ at: EngineLook) -> EngineSeen? {
        let out: EngineSeen?
        switch at {
        case .profile(let ids):
            out = kernels {
                forward(tokens: ids[...])
                _ = logits()
            }
        case .headProfile(let anchor, let count):
            out = head.map { h in
                kernels { _ = h.draft(anchor: anchor, count: count) }
            }
        case .host:
            out = spent((split ?? [:]).mapValues { s in s * 1000 })
            split = [:]
        case .scores(let ids, let all):
            forward(tokens: ids[...])
            out = EngineSeen(logits: ((all ? 0 : rows - 1) ..< rows)
                .map { row in logits(row: row) })
        case .headDraft(let anchor, let count):
            out = head.map { h in
                EngineSeen(ids: h.draft(anchor: anchor, count: count))
            }
        case .hidden, .prefill:
            out = nil
        }
        return out
    }

    private func kernels(_ body: () -> Void) -> EngineSeen {
        flush()
        profile = [:]
        body()
        let out = spent((profile ?? [:]).mapValues { s in s * 1000 })
        profile = nil
        return out
    }

    package func tune(_ s: InklingSettings) {
        width = s.batch ?? width
        tensors = s.tensors ?? tensors
        narrows = s.narrows ?? narrows
        narrowed = s.narrowed ?? narrowed
        if let floor = s.floor { head?.floor = floor }
    }
}
