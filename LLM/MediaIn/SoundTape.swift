import Foundation

public struct SplitNoise: Sendable {
    private var state: UInt64 = 0x9E37_79B9_7F4A_7C15

    public init() {}

    public mutating func next() -> Float {
        state = state &* 6364136223846793005 &+ 1442695040888963407
        return Float(Int64(bitPattern: state >> 1) % 2001 - 1000) / 1000
    }
}

public final class SoundTape: @unchecked Sendable {

    public static let shared = SoundTape()
    static let room: Float = 1e-4

    private let lock = NSLock()
    private var on = false
    private var queue: [Float] = []
    private var noise = SplitNoise()

    package init() {}

    public func open() { lock.withLock { on = true } }

    public func say(_ samples: [Float]) {
        lock.withLock {
            on = true
            queue += samples
        }
    }

    public func close() {
        lock.withLock {
            on = false
            queue = []
        }
    }

    package func block(_ count: Int) -> [Float]? {
        lock.withLock {
            var out: [Float]? = nil
            if on {
                let taken = min(count, queue.count)
                var next = Array(queue[0 ..< taken])
                queue.removeFirst(taken)
                next.reserveCapacity(count)
                while next.count < count {
                    next.append(SoundTape.room * noise.next())
                }
                out = next
            }
            return out
        }
    }
}
