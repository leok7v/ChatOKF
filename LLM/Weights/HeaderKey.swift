import Foundation

enum HeaderKey {

    static func absent(_ key: String, _ g: GGUF) -> GGUFErr {
        .parse("the model file \(g.file) has no key \(key)")
    }

    static func found<T>(_ value: T?, _ key: String,
                         _ g: GGUF) throws -> T {
        if value == nil { throw absent(key, g) }
        return value!
    }

    static func int(_ g: GGUF, _ key: String) throws -> Int {
        try found(g.int(key), key, g)
    }

    static func need(_ g: GGUF, _ key: String) throws -> Int {
        try found(g.int(key).flatMap { v in v > 0 ? v : nil }, key, g)
    }

    static func real(_ g: GGUF, _ key: String) throws -> Float {
        Float(try found(g.double(key), key, g))
    }

    static func ints(_ g: GGUF, _ key: String) throws -> [Int] {
        try found(g.ints(key), key, g)
    }

    static func reals(_ g: GGUF, _ key: String) throws -> [Float] {
        try found(g.doubles(key), key, g).map { v in Float(v) }
    }

    static func text(_ g: GGUF, _ key: String) throws -> String {
        try found(g.string(key), key, g)
    }
}
