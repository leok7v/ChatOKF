import Foundation

enum HeaderKey {

    static func absent(_ key: String) -> GGUFErr {
        .parse("the model file has no key \(key)")
    }

    static func found<T>(_ value: T?, _ key: String) throws -> T {
        if value == nil { throw absent(key) }
        return value!
    }

    static func int(_ g: GGUF, _ key: String) throws -> Int {
        try found(g.int(key), key)
    }

    static func need(_ g: GGUF, _ key: String) throws -> Int {
        try found(g.int(key).flatMap { v in v > 0 ? v : nil }, key)
    }

    static func real(_ g: GGUF, _ key: String) throws -> Float {
        Float(try found(g.double(key), key))
    }

    static func ints(_ g: GGUF, _ key: String) throws -> [Int] {
        try found(g.ints(key), key)
    }

    static func text(_ g: GGUF, _ key: String) throws -> String {
        try found(g.string(key), key)
    }
}
