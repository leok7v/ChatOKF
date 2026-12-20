import Metal

protocol GraphSlot: CaseIterable, RawRepresentable where RawValue == Int {}

extension GraphSlot {

    static var end: Int {
        allCases.reduce(0) { most, slot in max(most, slot.rawValue + 1) }
    }

    func span(_ len: Val, off: Val = Val()) -> Operand {
        Operand(slot: rawValue, off: off, len: len)
    }
}

struct SlotTable {
    private var held: [MTLBuffer?]

    init(_ count: Int) { held = [MTLBuffer?](repeating: nil, count: count) }

    private mutating func put(_ slot: Int, _ buffer: MTLBuffer) {
        precondition(held[slot] == nil, "slot \(slot) has two buffers")
        held[slot] = buffer
    }

    mutating func put<S: GraphSlot>(_ kind: S.Type, at first: Int = 0,
                                    _ pairs: KeyValuePairs<S, MTLBuffer>) {
        for (slot, buffer) in pairs { put(first + slot.rawValue, buffer) }
    }

    mutating func idle<S: GraphSlot>(_ slots: [S], _ spare: MTLBuffer) {
        for slot in slots { put(slot.rawValue, spare) }
    }

    var list: [MTLBuffer] {
        held.enumerated().map { slot, buffer in
            precondition(buffer != nil, "slot \(slot) has no buffer")
            return buffer!
        }
    }
}
