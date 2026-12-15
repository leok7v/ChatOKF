import Foundation
import LLM

@MainActor func runQwen4(_ path: String, _ args: CommandArgs) throws {
    let count = args.int("--count")
    let prompt = probeText() ?? "The capital of France is"
    if args.flag("--q4-draft") {
        print(try Qwen4Probe.drafter(path: path, prompt: prompt))
    } else if args.flag("--q4-kernels") {
        print(try Qwen4Probe.kernels(path: path))
    } else if args.flag("--q4-router") {
        print(try Qwen4Probe.router(path: path, text: prompt))
    } else if args.flag("--q4-prefill") {
        print(try Qwen4Probe.prefill(path: path, width: count ?? 512))
    } else {
        let on = try Qwen4Probe.perplexity(path: path, text: prompt,
                                           count: count ?? 1024, table: true)
        let off = try Qwen4Probe.perplexity(path: path, text: prompt,
                                            count: count ?? 1024,
                                            table: false)
        print(String(format: "ppl with table %.4f, without %.4f", on, off))
    }
    exit(0)
}
