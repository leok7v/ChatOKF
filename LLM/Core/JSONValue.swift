import Foundation

package indirect enum JSONValue: Codable, Sendable, Equatable {
    case null
    case bool(Bool)
    case number(Double)
    case string(String)
    case array([JSONValue])
    case object([String: JSONValue])

    package init(_ value: Any) {
        if let s = value as? String {
            self = .string(s)
        } else if let n = value as? NSNumber {
            self = CFGetTypeID(n) == CFBooleanGetTypeID()
                ? .bool(n.boolValue) : .number(n.doubleValue)
        } else if let items = value as? [Any] {
            self = .array(items.map { item in JSONValue(item) })
        } else if let fields = value as? [String: Any] {
            self = .object(fields.mapValues { item in JSONValue(item) })
        } else {
            self = .null
        }
    }

    package init(from decoder: any Decoder) throws {
        let box = try decoder.singleValueContainer()
        if box.decodeNil() {
            self = .null
        } else if let b = try? box.decode(Bool.self) {
            self = .bool(b)
        } else if let d = try? box.decode(Double.self) {
            self = .number(d)
        } else if let s = try? box.decode(String.self) {
            self = .string(s)
        } else if let items = try? box.decode([JSONValue].self) {
            self = .array(items)
        } else {
            self = .object(try box.decode([String: JSONValue].self))
        }
    }

    package func encode(to encoder: any Encoder) throws {
        var box = encoder.singleValueContainer()
        switch self {
        case .null: try box.encodeNil()
        case .bool(let b): try box.encode(b)
        case .number(let d): try box.encode(d)
        case .string(let s): try box.encode(s)
        case .array(let items): try box.encode(items)
        case .object(let fields): try box.encode(fields)
        }
    }

    func mapped(_ change: (String) -> String) -> JSONValue {
        let out: JSONValue
        switch self {
        case .string(let s):
            out = .string(change(s))
        case .array(let items):
            out = .array(items.map { item in item.mapped(change) })
        case .object(let fields):
            out = .object(Dictionary(fields.map { key, item in
                (change(key), item.mapped(change))
            }, uniquingKeysWith: { first, _ in first }))
        case .null, .bool, .number:
            out = self
        }
        return out
    }

    func read(as type: String) -> JSONValue {
        var out = self
        if case .string(let s) = self, !type.isEmpty, type != "string" {
            let text = type == "boolean" ? s.lowercased() : s
            let found = (try? JSONSerialization.jsonObject(
                with: Data(text.utf8), options: .fragmentsAllowed))
                .map { value in JSONValue(value) }
            switch (type, found) {
            case ("integer", .number), ("number", .number),
                 ("boolean", .bool), ("array", .array), ("object", .object):
                out = found ?? self
            default:
                out = self
            }
        }
        return out
    }

    static func whole(_ d: Double) -> Bool {
        d == d.rounded() && abs(d) < 1e15
    }

    private var foundation: Any {
        let out: Any
        switch self {
        case .null: out = NSNull()
        case .bool(let b): out = b
        case .number(let d): out = JSONValue.whole(d) ? Int64(d) : d
        case .string(let s): out = s
        case .array(let items): out = items.map { item in item.foundation }
        case .object(let fields):
            out = fields.mapValues { item in item.foundation }
        }
        return out
    }

    package var text: String {
        let out: String
        switch self {
        case .null: out = ""
        case .bool(let b): out = b ? "true" : "false"
        case .number(let d):
            out = JSONValue.whole(d) ? String(Int64(d)) : "\(d)"
        case .string(let s): out = s
        case .array, .object:
            let data = try? JSONSerialization.data(
                withJSONObject: foundation, options: .sortedKeys)
            out = String(decoding: data ?? Data(), as: UTF8.self)
        }
        return out
    }
}

