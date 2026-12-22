import Foundation
import LLM

private func dump(_ path: String, _ head: (Int, Int), _ values: [Float]) {
    var data = Data()
    for v in [Int32(head.0), Int32(head.1)] {
        withUnsafeBytes(of: v) { b in data.append(contentsOf: b) }
    }
    values.withUnsafeBytes { b in data.append(contentsOf: b) }
    FileManager.default.createFile(atPath: path, contents: data)
}

@MainActor func probeMuseVit() throws {
    if args.flag("--muse-vit") {
        let image = args.value("--muse-vit") ?? ""
        let tokens = args.int("--image-tokens") ?? MusePicture.defaultTokens
        let vit = try MuseViT(path: args.rest.first ?? "")
        let c = vit.cfg
        let px = try vit.pixels(
            try Data(contentsOf: URL(fileURLWithPath: image)),
            tokens: tokens)
        err("[muse-vit] \(c.layers) blocks, \(c.embd) wide, grid "
            + "\(px.width / c.patch)x\(px.height / c.patch) -> "
            + "\(vit.tokens(px)) rows of \(c.projDim)\n")
        if let path = args.value("--vit-pixels-out") {
            dump(path, (px.width, px.height), px.pixels)
        }
        let t0 = Date()
        let out = vit.forward(px, tap: tapSums)
        err(String(format: "[muse-vit] forward %.2fs\n",
                   Date().timeIntervalSince(t0)))
        let d = c.projDim
        print("MUSEVIT tokens=\(out.count / d) embd=\(d)")
        if let path = args.value("--vit-out") {
            dump(path, (out.count / d, d), out)
        }
        let found = try args.value("--vit-ref").map { path in
            try rowsApartFromDump("MUSEVIT", out, width: d, dump: path)
        }
        exit(verdict("MUSEVIT", found, found.map { f in
            f.median > 0.9999 && f.whole > 0.99
        } ?? true))
    }
    if args.flag("--muse-vit-metal") {
        exit(try museVitMetal(args.value("--muse-vit-metal") ?? ""))
    }
}

@MainActor private func museVitMetal(_ image: String) throws -> Int32 {
    let model = args.rest.first ?? ""
    let cpu = try MuseViT(path: model)
    let px = try cpu.pixels(
        try Data(contentsOf: URL(fileURLWithPath: image)),
        tokens: args.int("--image-tokens") ?? MusePicture.defaultTokens)
    let before = Machine.footprint
    let t0 = Date()
    let gpu = try MuseMetalViT(path: model)
    let t1 = Date()
    let got = try gpu.forward(px)
    let t2 = Date()
    _ = try gpu.forward(px)
    let t3 = Date()
    let c = cpu.cfg, d = c.projDim
    err(String(format: "[muse-vit-metal] grid %dx%d, %d rows: load %.2fs, "
               + "first %.2fs, warm %.2fs, halves %d MB, footprint +%d MB\n",
               px.width / c.patch, px.height / c.patch, got.count / d,
               t1.timeIntervalSince(t0), t2.timeIntervalSince(t1),
               t3.timeIntervalSince(t2), gpu.halfBytes >> 20,
               (Machine.footprint - before) >> 20))
    if let path = args.value("--vit-out") {
        dump(path, (got.count / d, d), got)
    }
    let found = try args.value("--vit-ref").map { path in
        try rowsApartFromDump("MUSEVITM", got, width: d, dump: path)
    } ?? rowsApart("MUSEVITM", got, cpu.forward(px), width: d)
    return verdict("MUSEVITM", found,
                   found.median > 0.9999 && found.whole > 0.99)
}
