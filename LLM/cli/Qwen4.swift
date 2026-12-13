import Foundation
import LLM

func runQwen4(_ path: String, _ args: CommandArgs) throws {
    let file = args.value("--prompt-file").flatMap { path in
        try? String(contentsOfFile: path, encoding: .utf8)
    }
    let prompt = file ?? args.value("--prompt") ?? "The capital of France is"
    if args.flag("--q4-park") {
        print(try Qwen4Probe.park(path: path, prompt: prompt,
                                  count: args.int("--count") ?? 24,
                                  draft: args.flag("--spec")))
    } else if args.flag("--q4-mdraft") {
        print(try Qwen4Probe.metalDrafter(path: path, prompt: prompt))
    } else if args.flag("--q4-draft") {
        print(try Qwen4Probe.drafter(path: path, prompt: prompt))
    } else if args.flag("--q4-kernels") {
        print(try Qwen4Probe.kernels(path: path))
    } else if args.flag("--q4-router") {
        print(try Qwen4Probe.router(path: path, text: prompt))
    } else if args.flag("--q4-prefill") {
        print(try Qwen4Probe.prefill(path: path,
                                     width: args.int("--count") ?? 512))
    } else if args.flag("--q4-profile") {
        print(try Qwen4Probe.profile(path: path,
                                    width: args.int("--count") ?? 1))
    } else if args.flag("--q4-ab") {
        let n = args.int("--count") ?? 1024
        let on = try Qwen4Probe.perplexity(path: path, text: prompt,
                                           count: n, table: true)
        let off = try Qwen4Probe.perplexity(path: path, text: prompt,
                                            count: n, table: false)
        print(String(format: "ppl with table %.4f, without %.4f", on, off))
    } else if args.flag("--q4-taps") {
        print(try Qwen4Probe.taps(path: path, prompt: prompt))
    } else {
        let n = args.int("--count") ?? 16
        let ids = try Qwen4Probe.greedy(path: path, prompt: prompt, count: n,
                                        metal: args.flag("--metal"),
                                        draft: args.flag("--spec"),
                                        look: args.flag("--look"))
        print(ids.map { id in String(id) }.joined(separator: " "))
    }
    exit(0)
}
