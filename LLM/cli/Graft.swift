import Foundation
import LLM

func runMeta(_ args: CommandArgs) {
    let v = args.values("--meta", 3)
    let src = v.count > 0 ? v[0] : ""
    let out = v.count > 1 ? v[1] : ""
    let cfg = v.count > 2 ? v[2] : ""
    var status: Int32 = 0
    if src.isEmpty || out.isEmpty || cfg.isEmpty {
        err("usage: chatokf-cli x --meta <src.gguf> <out.gguf> "
            + "<generation_config.json>\n")
        status = 2
    } else {
        do {
            let report = try GGUFGraft.meta(src, to: out, config: cfg)
            err(String(format: "[meta] %d tensors, %d keys, %d eos, "
                       + "%.1f GB\n", report.text, report.keys,
                       report.tower, Double(report.bytes) / 1e9))
        } catch {
            err("[meta] \(error)\n")
            status = 1
        }
    }
    exit(status)
}

private struct GraftMode {
    let flag: String
    let tag: String
    let usage: String
    let part: String
    let lacks: String?
    let run: (String, String, String) throws -> GGUFGraft.Report
}

private func graftStatus(_ args: CommandArgs, _ m: GraftMode) -> Int32 {
    let v = args.values(m.flag, 3)
    let text = v.count > 0 ? v[0] : ""
    let donor = v.count > 1 ? v[1] : ""
    let out = v.count > 2 ? v[2] : ""
    var status: Int32 = 0
    if text.isEmpty || donor.isEmpty || out.isEmpty {
        err("usage: chatokf-cli x \(m.flag) \(m.usage)\n")
        status = 2
    } else {
        let t0 = Date()
        do {
            let report = try m.run(text, donor, out)
            err(String(format: "[\(m.tag)] %d text + %d \(m.part) tensors, "
                       + "%d keys, %.1f GB in %.1fs\n", report.text,
                       report.tower, report.keys,
                       Double(report.bytes) / 1e9,
                       Date().timeIntervalSince(t0)))
            if let lacks = m.lacks, report.tower == 0 {
                err("[\(m.tag)] FAIL -- the donor adds no \(lacks)\n")
                status = 1
            }
        } catch {
            err("[\(m.tag)] \(error)\n")
            status = 1
        }
    }
    return status
}

func runDrafter(_ args: CommandArgs) {
    exit(graftStatus(args, GraftMode(
        flag: "--drafter", tag: "drafter",
        usage: "<text.gguf> <donor.gguf> <out.gguf>", part: "drafter",
        lacks: "block") { text, donor, out in
        try GGUFGraft.graft(
            text: text, donor: donor, to: out, tensors: ["blk."],
            keys: ["qwen35.block_count", "qwen35.nextn_predict_layers"])
    }))
}

func runHead(_ args: CommandArgs) {
    exit(graftStatus(args, GraftMode(
        flag: "--head-in", tag: "head",
        usage: "<text.gguf> <head.gguf> <out.gguf>", part: "head",
        lacks: "head") { text, donor, out in
        try GGUFGraft.graft(
            text: text, donor: donor, to: out, tensors: [""],
            keys: ["dflash."], prefix: "dflash.")
    }))
}

func runAssist(_ args: CommandArgs) {
    exit(graftStatus(args, GraftMode(
        flag: "--assist", tag: "assist",
        usage: "<text.gguf> <donor.gguf> <out.gguf>", part: "head",
        lacks: "head") { text, donor, out in
        try GGUFGraft.graft(
            text: text, donor: donor, to: out,
            tensors: ["assist."], keys: ["gemma4.assist."])
    }))
}

func runDraftHead(_ args: CommandArgs) {
    exit(graftStatus(args, GraftMode(
        flag: "--draft-head", tag: "draft-head",
        usage: "<model.ggxf> <dflash.gguf> <out.ggxf>", part: "head",
        lacks: "head") { text, donor, out in
        try GGUFGraft.graft(
            text: text, donor: donor, to: out, tensors: [""],
            keys: ["dflash.", "tokenizer.ggml.mask_token_id"],
            prefix: "dflash.")
    }))
}

func runTable(_ args: CommandArgs) {
    exit(graftStatus(args, GraftMode(
        flag: "--table", tag: "table",
        usage: "<first.gguf> <table.gguf> <out.ggxf>", part: "table",
        lacks: "table") { text, donor, out in
        try GGUFGraft.graft(
            text: text, donor: donor, to: out,
            tensors: ["per_layer_token_embd."], keys: [], drop: ["split."])
    }))
}

func runGraft(_ args: CommandArgs) {
    exit(graftStatus(args, GraftMode(
        flag: "--graft", tag: "graft",
        usage: "<text.gguf> <donor.gguf> <out.gguf>", part: "tower",
        lacks: nil) { text, donor, out in
        try GGUFGraft.graft(text: text, donor: donor, to: out)
    }))
}
