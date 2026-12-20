import Foundation

package struct LocalTools: ToolRunner {
    private let calculator = Calculator()

    package init() {}

    package var tools: [Tool] {
        let calculator = calculator
        return [
            Tool(Tools.getCurrentTimeSpec, look: ToolLook(
                label: "Current Time", symbol: "clock",
                spoken: "Let me check the time.")) { _, _ in
                ToolResult(Tools.getCurrentTime())
            },
            Tool(Tools.calculatorSpec, look: ToolLook(
                label: "Calculator", symbol: "function",
                spoken: "Let me work that out.")) { args, turn in
                await calculator.answer(
                    Tools.firstValue(args, "expression") ?? "",
                    in: turn.conversation)
            },
        ]
    }
}

extension Tools {

    static func getCurrentTime() -> String {
        let fmt = DateFormatter()
        fmt.locale = Locale(identifier: "en_US_POSIX")
        fmt.dateFormat = "EEE MMM dd HH:mm:ss yyyy zzz"
        return fmt.string(from: Date())
    }

    static let getCurrentTimeSpec = ToolSpec(
        name: "get_current_time",
        description: "Returns the current date and time. Use for any "
            + "'what is the date / time / today / now' question.",
        parametersJSON:
            "{\"type\":\"object\",\"properties\":{},\"required\":[]}")

    static let calculatorSpec = ToolSpec(
        name: "calculator",
        description: "Evaluate a math expression and return the number. Use it "
            + "for ANY arithmetic instead of computing by hand. Supports "
            + "+ - * / ^, parentheses, the constants pi/e/tau/i, and functions "
            + "sin cos tan asin acos atan exp ln log log2 sqrt cbrt abs floor "
            + "ceil round min max pow mod hypot atan2 (ln = natural log, log = "
            + "base 10, log(x,b) = base b, round(x,n) = n decimals). Function "
            + "arguments go in "
            + "parentheses separated by commas: pow(1.05, 22). Names are not "
            + "case-sensitive. Complex numbers work: i is the "
            + "imaginary unit, e.g. 'exp(i*pi)' -> -1, 'i^i', 'sqrt(-1)' -> i, "
            + "'ln(-1)'; abs = modulus, plus re im conj arg. Has variable "
            + "memory: send 'x = 5' to store x, then reuse it ('x * 3'), or "
            + "update it ('x = x + 1'). Write multiplication explicitly: "
            + "'2 * x', never '2x'. Send plain numbers: no $ signs, no "
            + "thousands separators. It EVALUATES, it does not solve: send "
            + "'(1.10 - 1) / 2', not 'b + (b + 1) = 1.10'. Send ONE "
            + "expression, not a list of equations.",
        parametersJSON: "{\"type\":\"object\",\"properties\":{"
            + "\"expression\":{\"type\":\"string\",\"description\":\"A math "
            + "expression or an assignment, e.g. 'x = 5' or 'sqrt(x) * pi'. "
            + "Multiplication must be explicit: '2 * x', not '2x'. No $ "
            + "signs.\"}},"
            + "\"required\":[\"expression\"]}")
}
