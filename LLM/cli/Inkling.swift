import Foundation
import LLM

func tuneInkling(_ engine: any Loom, _ args: CommandArgs) {
    InklingGate.tune(engine, batch: args.int("--batch"),
                     tensors: !args.flag("--plain-attention"))
}

private func textIds(_ path: String, _ file: String) throws -> [Int32] {
    try InklingGate.tokenize(
        path: path, String(contentsOfFile: file, encoding: .utf8))
}

@MainActor private func runHead(_ path: String, _ flag: String,
                                _ file: String,
                                _ args: CommandArgs) throws {
    let ids = try args.value("--ask").map { user in
        try InklingGate.asked(path: path, user)
    } ?? Array(try textIds(path, file).prefix(benchCtxVal ?? 512))
    let head = args.value("--head") ?? ""
    let depth = args.int("--depth") ?? 4
    let rows = args.int("--rows")
    let gpu = !args.flag("--cpu-trunk")
    if flag == "--draft-metal" {
        print(try InklingDraftGate.metal(
            trunkPath: path, headPath: head, ids: ids, depth: depth,
            rounds: args.int("--rounds") ?? 9))
    } else if flag == "--draft-timing" {
        print(try InklingDraftGate.timing(
            trunkPath: path, headPath: head, ids: ids, depth: depth,
            rows: rows, rounds: args.int("--rounds") ?? 5, gpu: gpu))
    } else {
        print(try InklingDraftGate.quality(
            trunkPath: path, headPath: head, ids: ids, depth: depth,
            decode: args.int("--decode") ?? 256, rows: rows, gpu: gpu))
    }
    exit(0)
}

@MainActor func runInkling(_ path: String, _ args: CommandArgs) throws {
    if let deepest = args.int("--draft-depths") {
        print(try InklingDraftGate.depths(
            trunkPath: path, headPath: args.value("--head") ?? "",
            deepest: deepest, drafts: args.int("--depth") ?? 3))
        exit(0)
    }
    for flag in ["--draft-quality", "--draft-timing", "--draft-metal"] {
        if let file = args.value(flag) {
            try runHead(path, flag, file, args)
        }
    }
    if let file = args.value("--verify") {
        print(try InklingGate.verify(
            path: path, ids: try textIds(path, file),
            depth: benchCtxVal ?? 1024,
            rounds: args.int("--rounds") ?? 5,
            narrowed: args.int("--narrowed") ?? 0))
        exit(0)
    }
    if let file = args.value("--real") {
        print(try InklingGate.real(
            path: path,
            ids: Array(try textIds(path, file).prefix(benchCtxVal ?? 8192)),
            decode: args.int("--decode") ?? 128,
            batch: args.int("--batch") ?? 512, half: args.flag("--kv16"),
            hints: args.value("--hints") ?? "none"))
        exit(0)
    }
    if let file = args.value("--drift") {
        print(try InklingGate.drift(
            path: path,
            ids: Array(try textIds(path, file).prefix(benchCtxVal ?? 512)),
            batch: args.int("--batch") ?? 512, half: args.flag("--kv16"),
            narrowed: args.int("--narrowed") ?? 0))
        exit(0)
    }
}
